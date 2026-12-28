//! prl-router: the one endpoint the orchestrator talks to. It routes inference
//! requests to vLLM engines with sticky least-loaded placement, runs
//! disaggregated prefill/decode turns, and fans admin requests out to every
//! engine (`/admin/<path>`), so nothing else needs the engines' addresses.

mod body;
mod handles;
mod metrics;
mod pd;
mod policy;
mod upstream;

use std::convert::Infallible;
use std::net::{SocketAddr, ToSocketAddrs};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use clap::Parser;
use futures_util::future::join_all;
use http_body_util::{BodyExt, Full, LengthLimitError, Limited};
use hyper::body::Incoming;
use hyper::header::{HeaderMap, HeaderName, HeaderValue, CONTENT_LENGTH, CONTENT_TYPE};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode, Uri};
use hyper_util::rt::TokioIo;
use serde_json::value::RawValue;
use tokio::net::TcpListener;

use body::{ReqBody, RespBody};
use handles::Handles;
use metrics::Metrics;
use policy::{Lease, Pool};
use upstream::Upstream;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

const SESSION_HEADER: &str = "x-session-id";
const DP_RANK_HEADER: HeaderName = HeaderName::from_static("x-data-parallel-rank");
const REQUEST_ID_HEADER: HeaderName = HeaderName::from_static("x-request-id");
/// `per-engine`: the body is a JSON array with one request body per engine, in `/engines` order.
const FANOUT_HEADER: &str = "x-prl-fanout";
/// Comma-separated `/engines` indices: fan out to these engines only (a retry of the ones that failed).
const ENGINES_HEADER: &str = "x-prl-engines";
/// Seconds each engine may take before its result is a 504; unset waits as long as the client does.
const TIMEOUT_HEADER: &str = "x-prl-timeout-s";
/// How long a session without a request in flight stays pinned if nothing calls `/finish_session`.
const SESSION_TTL: Duration = Duration::from_secs(2 * 60 * 60);
/// How often a disaggregated turn reruns after a connection error.
const PD_TURN_RETRIES: u32 = 2;
/// Sessions that may hold a live decode KV handle at once (bidirectional KV transfer).
const MAX_HANDLES: usize = 100_000;
/// Maximum request body size buffered in memory for P/D and `/admin/*` endpoints.
const MAX_BUFFERED_BODY_BYTES: usize = 256 * 1024 * 1024;
/// Largest read buffer of a client or engine connection. hyper's default (~400 KiB) lets each of thousands of
/// agent connections hold that much after one large prompt: 32 KiB cut the router's memory 2.5-4.5x and its p99
/// latency under 2k concurrent streams, at the same throughput for 64-512 KiB request bodies.
const MAX_BUF_SIZE: usize = 32 * 1024;
const HOP_HEADERS: [&str; 8] = [
    "connection",
    "keep-alive",
    "proxy-connection",
    "transfer-encoding",
    "te",
    "trailer",
    "upgrade",
    "host",
];

#[derive(Parser)]
#[command(version, about)]
struct Args {
    #[arg(long, default_value = "0.0.0.0")]
    host: String,
    #[arg(long, default_value_t = 8000)]
    port: u16,
    /// Engine URLs of a colocated deployment.
    #[arg(long, num_args = 1..)]
    worker_urls: Vec<String>,
    /// Prefill engine URLs of a disaggregated deployment.
    #[arg(long, num_args = 1..)]
    prefill_urls: Vec<String>,
    /// Decode engine URLs of a disaggregated deployment.
    #[arg(long, num_args = 1..)]
    decode_urls: Vec<String>,
    /// Data-parallel ranks behind each engine URL, addressed with `x-data-parallel-rank`.
    #[arg(long, default_value_t = 1)]
    intra_node_data_parallel_size: u32,
    /// Bidirectional KV transfer: how long to keep a session's decode KV handle for its next
    /// prefill. Must be shorter than decode's `decoder_kv_blocks_ttl`. Unset disables it.
    #[arg(long)]
    pd_bidirectional_ttl_secs: Option<u64>,
    /// Port of the Prometheus endpoint (`GET /metrics`) on `--host`. Unset disables it.
    #[arg(long)]
    prometheus_port: Option<u16>,
}

/// One engine process, as admin requests address it.
struct Engine {
    base: String,
    role: &'static str,
}

/// A session turn that can use and keep a decode KV handle.
struct BidirectionalTurn {
    session: String,
    request_key: u64,
    prompt: Vec<u32>,
}

struct Router {
    client: Upstream,
    /// The colocated pool, or the prefill and decode pools.
    pools: Vec<Arc<Pool>>,
    disaggregated: bool,
    engines: Vec<Engine>,
    /// Decode KV handles per session, with bidirectional KV transfer.
    handles: Option<Arc<Handles>>,
    next_request_id: AtomicU64,
    metrics: Metrics,
}

type Resp = Response<RespBody>;

fn text(status: StatusCode, body: impl Into<Bytes>) -> Resp {
    let mut response = Response::new(RespBody::full(body));
    *response.status_mut() = status;
    response
}

fn json(status: StatusCode, body: Vec<u8>) -> Resp {
    let mut response = text(status, body);
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    response
}

fn strip_hop_headers(headers: &mut HeaderMap) {
    for name in HOP_HEADERS {
        headers.remove(name);
    }
}

fn session_id(headers: &HeaderMap) -> Option<&str> {
    headers
        .get(SESSION_HEADER)
        .and_then(|v| v.to_str().ok())
        .filter(|v| !v.is_empty())
}

fn upstream_uri(base: &str, path: &str) -> Result<Uri, Resp> {
    format!("{base}{path}").parse().map_err(|e| {
        text(
            StatusCode::BAD_REQUEST,
            format!("invalid path {path:?}: {e}"),
        )
    })
}

/// The decoded value of the query parameter `name`: clients percent-encode a `trace:agent` session id.
fn query_param(uri: &Uri, name: &str) -> Option<String> {
    let raw = uri
        .query()?
        .split('&')
        .find_map(|pair| pair.strip_prefix(name)?.strip_prefix('='))?;
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = |b: u8| (b as char).to_digit(16).map(|d| d as u8);
        match bytes[i] {
            b'%' => match (
                bytes.get(i + 1).and_then(|&b| hex(b)),
                bytes.get(i + 2).and_then(|&b| hex(b)),
            ) {
                (Some(high), Some(low)) => {
                    out.push(high << 4 | low);
                    i += 3;
                    continue;
                }
                _ => out.push(b'%'),
            },
            b'+' => out.push(b' '),
            b => out.push(b),
        }
        i += 1;
    }
    String::from_utf8(out).ok()
}

impl Router {
    fn new(args: &Args) -> Result<Self, String> {
        let dp = args.intra_node_data_parallel_size.max(1);
        let disaggregated = !args.prefill_urls.is_empty() || !args.decode_urls.is_empty();
        let groups: Vec<(&'static str, &Vec<String>)> = if disaggregated {
            if !args.worker_urls.is_empty()
                || args.prefill_urls.is_empty()
                || args.decode_urls.is_empty()
            {
                return Err(
                    "give either --worker-urls, or both --prefill-urls and --decode-urls".into(),
                );
            }
            vec![
                ("prefill", &args.prefill_urls),
                ("decode", &args.decode_urls),
            ]
        } else {
            if args.worker_urls.is_empty() {
                return Err("give --worker-urls, or --prefill-urls and --decode-urls".into());
            }
            vec![("worker", &args.worker_urls)]
        };
        let mut engines = Vec::new();
        let mut pools = Vec::new();
        for (role, urls) in groups {
            for url in urls {
                let base = url.trim_end_matches('/').to_string();
                let uri: Uri = base
                    .parse()
                    .map_err(|e| format!("invalid engine URL {base:?}: {e}"))?;
                if uri.scheme_str() != Some("http") || uri.authority().is_none() {
                    return Err(format!(
                        "engine URL {base:?} must be an http:// URL with a host"
                    ));
                }
                if engines.iter().any(|e: &Engine| e.base == base) {
                    return Err(format!("engine {base} is given twice"));
                }
                engines.push(Engine { base, role });
            }
            pools.push(Arc::new(Pool::new(role, urls, dp, SESSION_TTL)));
        }
        Ok(Self {
            client: Upstream::default(),
            pools,
            disaggregated,
            engines,
            handles: args
                .pd_bidirectional_ttl_secs
                .filter(|_| disaggregated)
                .map(|ttl| Arc::new(Handles::new(Duration::from_secs(ttl), MAX_HANDLES))),
            next_request_id: AtomicU64::new(0),
            metrics: Metrics::default(),
        })
    }

    async fn handle(self: Arc<Self>, req: Request<Incoming>) -> Result<Resp, Infallible> {
        let start = Instant::now();
        let path = req.uri().path();
        let route = metrics::route(req.method(), path);
        let response = if let Some(target) = path.strip_prefix("/admin/") {
            let target = format!(
                "/{target}{}",
                req.uri()
                    .query()
                    .map(|q| format!("?{q}"))
                    .unwrap_or_default()
            );
            self.fanout(req, &target).await
        } else {
            match (req.method(), path) {
                (&Method::GET, "/health") => self.health().await,
                (&Method::GET, "/engines") => self.engines(),
                (&Method::GET, "/router/stats") => self.stats(),
                (&Method::POST, "/finish_session") => self.finish_session(req.uri()),
                (&Method::POST, p) if self.disaggregated && pd::PD_PATHS.contains(&p) => {
                    self.pd_turn(req).await
                }
                _ => {
                    let pool = self.pools.last().unwrap();
                    let lease = pool.acquire(session_id(req.headers()));
                    let (parts, body) = req.into_parts();
                    self.forward(parts, ReqBody::Stream(body), lease).await
                }
            }
        };
        if let Some(route) = route {
            self.metrics
                .record(route, response.status(), start.elapsed());
        }
        Ok(response)
    }

    fn metrics_response(&self) -> Resp {
        let mut response = text(
            StatusCode::OK,
            self.metrics.render(&self.pools, self.handles.as_deref()),
        );
        response.headers_mut().insert(
            CONTENT_TYPE,
            HeaderValue::from_static("text/plain; version=0.0.4"),
        );
        response
    }

    fn upstream_request(
        &self,
        lease: &Lease,
        mut parts: hyper::http::request::Parts,
        body: ReqBody,
    ) -> Result<Request<ReqBody>, Resp> {
        let worker = lease.worker();
        let path = parts
            .uri
            .path_and_query()
            .map(|p| p.as_str())
            .unwrap_or("/");
        parts.uri = upstream_uri(&worker.base, path)?;
        strip_hop_headers(&mut parts.headers);
        if let Some(rank) = &worker.dp_rank {
            parts.headers.insert(DP_RANK_HEADER, rank.clone());
        }
        Ok(Request::from_parts(parts, body))
    }

    /// Send the request to the leased worker and stream its response back.
    async fn forward(
        &self,
        parts: hyper::http::request::Parts,
        body: ReqBody,
        lease: Lease,
    ) -> Resp {
        let upstream = match self.upstream_request(&lease, parts, body) {
            Ok(request) => request,
            Err(response) => return response,
        };
        match self.client.request(upstream).await {
            Ok(response) => {
                let (mut parts, body) = response.into_parts();
                strip_hop_headers(&mut parts.headers);
                Response::from_parts(
                    parts,
                    RespBody::Upstream {
                        body: Box::new(body),
                        _lease: lease,
                    },
                )
            }
            Err(e) => {
                if e.is_unreachable() {
                    lease.avoid_worker();
                }
                text(
                    StatusCode::BAD_GATEWAY,
                    format!("upstream {}: {e}", lease.worker().base),
                )
            }
        }
    }

    /// A disaggregated turn: prefill on a prefill worker, then decode on a decode
    /// worker with the KV handle prefill returned. Both stick to the session. With
    /// bidirectional KV transfer, prefill first reads the session's previous turn
    /// from decode; a retried attempt never does, since decode frees those blocks
    /// after one read.
    async fn pd_turn(&self, req: Request<Incoming>) -> Resp {
        let (mut parts, body) = req.into_parts();
        let body = match collect_bounded(body).await {
            Ok(body) => body,
            Err(response) => return response,
        };
        let fields = match pd::parse(&body) {
            Ok(fields) => fields,
            Err(e) => {
                return text(
                    StatusCode::BAD_REQUEST,
                    format!("request body is not a JSON object: {e}"),
                )
            }
        };
        let session = session_id(&parts.headers).map(str::to_owned);
        if pd::runs_whole_on_decode(&fields) {
            let lease = self.pools[1].acquire(session.as_deref());
            return self
                .forward(parts, ReqBody::Full(Full::new(body.clone())), lease)
                .await;
        }
        let path = parts.uri.path().to_owned();
        let streaming = fields.get("stream").is_some_and(|v| v.get() == "true");
        parts.headers.remove(CONTENT_LENGTH);
        let turn = self.bidirectional_turn(&path, session.as_deref(), &fields);
        let mut decode_handle = turn.as_ref().and_then(|turn| {
            let handles = self.handles.as_ref()?;
            handles.take(&turn.session, turn.request_key, &turn.prompt)
        });
        let (prefill_pool, decode_pool) = (&self.pools[0], &self.pools[1]);

        let mut attempt = 0;
        loop {
            let request_id = format!(
                "prl-{:x}",
                self.next_request_id.fetch_add(1, Ordering::Relaxed)
            );
            parts.headers.insert(
                REQUEST_ID_HEADER,
                HeaderValue::from_str(&request_id).unwrap(),
            );
            let prefill_body = match pd::prefill_body(&fields, &path, decode_handle.take().as_ref())
            {
                Ok(body) => Bytes::from(body),
                Err(e) => {
                    return text(
                        StatusCode::BAD_REQUEST,
                        format!("building the prefill request: {e}"),
                    )
                }
            };
            let prefill_lease = prefill_pool.acquire(session.as_deref());
            let prefill = match self.upstream_request(
                &prefill_lease,
                parts.clone(),
                ReqBody::Full(Full::new(prefill_body)),
            ) {
                Ok(request) => request,
                Err(response) => return response,
            };
            let prefill = match self.client.request(prefill).await {
                Ok(response) => response,
                Err(e) => {
                    if e.is_unreachable() {
                        prefill_lease.avoid_worker();
                    }
                    match self.retry_turn(&mut attempt, "prefill", &prefill_lease, e) {
                        Some(response) => return response,
                        None => continue,
                    }
                }
            };
            let (prefill_parts, prefill_response) = prefill.into_parts();
            let prefill_response = match prefill_response.collect().await {
                Ok(body) => body.to_bytes(),
                Err(e) => match self.retry_turn(&mut attempt, "prefill", &prefill_lease, e) {
                    Some(response) => return response,
                    None => continue,
                },
            };
            drop(prefill_lease);
            if !prefill_parts.status.is_success() {
                let mut headers = prefill_parts.headers;
                strip_hop_headers(&mut headers);
                headers.remove(CONTENT_LENGTH);
                let mut response = text(prefill_parts.status, prefill_response);
                *response.headers_mut() = headers;
                return response;
            }
            let prefill = match serde_json::from_slice::<pd::PrefillResponse>(&prefill_response) {
                Ok(response) => response,
                Err(e) => {
                    return text(
                        StatusCode::BAD_GATEWAY,
                        format!("prefill response is not JSON: {e}"),
                    )
                }
            };
            let prefill_rows = match prefill.routed_experts() {
                Ok(rows) => rows,
                Err(e) => return text(StatusCode::BAD_GATEWAY, e),
            };
            let routed_experts_start = prefill_rows.as_ref().map(|rows| rows.end());
            if routed_experts_start.is_some() && streaming {
                return text(
                    StatusCode::BAD_REQUEST,
                    "routed experts under P/D need a non-streaming request: the router joins prefill's and decode's rows",
                );
            }
            let decode_body =
                match pd::decode_body(&fields, prefill.kv_transfer_params, routed_experts_start) {
                    Ok(body) => body,
                    Err(e) => {
                        return text(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("building the decode request: {e}"),
                        )
                    }
                };
            let decode_lease = decode_pool.acquire(session.as_deref());
            let decode = match self.upstream_request(
                &decode_lease,
                parts.clone(),
                ReqBody::Full(Full::new(decode_body.into())),
            ) {
                Ok(request) => request,
                Err(response) => return response,
            };
            let response = match self.client.request(decode).await {
                Ok(response) => response,
                Err(e) => {
                    if e.is_unreachable() {
                        decode_lease.avoid_worker();
                    }
                    match self.retry_turn(&mut attempt, "decode", &decode_lease, e) {
                        Some(response) => return response,
                        None => continue,
                    }
                }
            };
            let (mut response_parts, body) = response.into_parts();
            strip_hop_headers(&mut response_parts.headers);
            let capture = turn.as_ref().filter(|_| !streaming);
            if streaming
                || !response_parts.status.is_success()
                || !(prefill_rows.is_some() || capture.is_some())
            {
                return Response::from_parts(
                    response_parts,
                    RespBody::Upstream {
                        body: Box::new(body),
                        _lease: decode_lease,
                    },
                );
            }
            let body = match body.collect().await {
                Ok(body) => body.to_bytes(),
                Err(e) => match self.retry_turn(&mut attempt, "decode", &decode_lease, e) {
                    Some(response) => return response,
                    None => continue,
                },
            };
            let decoded: pd::DecodeResponse = match serde_json::from_slice(&body) {
                Ok(value) => value,
                Err(e) => {
                    return text(
                        StatusCode::BAD_GATEWAY,
                        format!("decode response is not JSON: {e}"),
                    )
                }
            };
            let merged = match &prefill_rows {
                Some(rows) => match pd::merge_response(rows, &body, &decoded) {
                    Ok(merged) => merged.into(),
                    Err(e) => {
                        return text(
                            StatusCode::BAD_GATEWAY,
                            format!("merging prefill into decode: {e}"),
                        )
                    }
                },
                None => body.clone(),
            };
            if let (Some(turn), Some(handles)) = (capture, self.handles.as_ref()) {
                self.keep_decode_handle(handles, turn, &decoded, &decode_lease.worker().base);
            }
            drop(decode_lease);
            response_parts.headers.remove(CONTENT_LENGTH);
            response_parts
                .headers
                .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
            return Response::from_parts(response_parts, RespBody::full(merged));
        }
    }

    /// After a connection error: `None` to rerun the turn, or the 502 to answer once the retries are used up.
    fn retry_turn(
        &self,
        attempt: &mut u32,
        stage: &str,
        lease: &Lease,
        error: impl std::fmt::Display,
    ) -> Option<Resp> {
        let base = &lease.worker().base;
        if *attempt < PD_TURN_RETRIES {
            eprintln!("{stage} {base} failed, retrying the turn: {error}");
            *attempt += 1;
            None
        } else {
            Some(text(
                StatusCode::BAD_GATEWAY,
                format!("{stage} {base}: {error}"),
            ))
        }
    }

    /// The turn's part in bidirectional KV transfer: a token-in request of a
    /// session. A multimodal turn drops the session's handle and keeps none, since
    /// identical placeholder tokens can stand for different images.
    fn bidirectional_turn(
        &self,
        path: &str,
        session: Option<&str>,
        fields: &pd::Fields,
    ) -> Option<BidirectionalTurn> {
        let handles = self.handles.as_ref()?;
        let session = session?;
        if path != pd::GENERATE_PATH {
            return None;
        }
        let multimodal = ["features", "content_parts"].iter().any(|key| {
            fields
                .get(*key)
                .is_some_and(|v| !matches!(v.get(), "null" | "[]" | "{}" | "\"\""))
        });
        let prompt: Option<Vec<u32>> = fields
            .get("token_ids")
            .and_then(|v| serde_json::from_str(v.get()).ok());
        let (false, Some(prompt)) = (multimodal, prompt) else {
            handles.remove(session);
            return None;
        };
        Some(BidirectionalTurn {
            session: session.to_owned(),
            request_key: handles::request_key(
                fields.get("model").map(|v| v.get()),
                fields.get("cache_salt").map(|v| v.get()),
            ),
            prompt,
        })
    }

    fn keep_decode_handle(
        &self,
        handles: &Handles,
        turn: &BidirectionalTurn,
        decoded: &pd::DecodeResponse,
        decode_url: &str,
    ) {
        let Some(params) = decoded
            .kv_transfer_params
            .and_then(|v| serde_json::from_str(v.get()).ok())
        else {
            return;
        };
        let completion: Option<Vec<u32>> = match &decoded.choices[..] {
            [only] => only
                .token_ids
                .and_then(|ids| serde_json::from_str(ids.get()).ok()),
            _ => None,
        };
        let Some(completion) = completion else { return };
        if !handles.put(
            &turn.session,
            turn.request_key,
            &params,
            decode_url,
            &turn.prompt,
            &completion,
        ) && handles.is_full()
        {
            eprintln!(
                "bidirectional KV: {} sessions hold live handles; not keeping one for session {}",
                handles.len(),
                turn.session
            );
        }
    }

    /// Send the request to every engine process, or to the `x-prl-engines` subset, and answer
    /// `{"results": [{"index", "url", "role", "status", "elapsed_s", "body"}]}` in `/engines`
    /// order. The status is 200 when every engine succeeded, else the first failure's (502
    /// for an unreachable engine, 504 for one slower than `x-prl-timeout-s`); the results
    /// come with it, so a client can retry only the engines that failed. `/pause` pauses
    /// prefill engines before the others: a paused decode engine never pulls the KV that a
    /// prefill engine's pause waits on.
    async fn fanout(&self, req: Request<Incoming>, target: &str) -> Resp {
        let (mut parts, body) = req.into_parts();
        let body = match collect_bounded(body).await {
            Ok(body) => body,
            Err(response) => return response,
        };
        let header = |name: &str| parts.headers.get(name).and_then(|v| v.to_str().ok());
        let selected: Vec<usize> = match header(ENGINES_HEADER) {
            None => (0..self.engines.len()).collect(),
            Some(list) => {
                let mut seen = vec![false; self.engines.len()];
                let mut indices = Vec::new();
                for part in list.split(',') {
                    let Some(i) = part
                        .trim()
                        .parse::<usize>()
                        .ok()
                        .filter(|&i| i < self.engines.len())
                    else {
                        return text(
                            StatusCode::BAD_REQUEST,
                            format!(
                                "{ENGINES_HEADER} must list engine indices below {}",
                                self.engines.len()
                            ),
                        );
                    };
                    if !seen[i] {
                        seen[i] = true;
                        indices.push(i);
                    }
                }
                indices
            }
        };
        let timeout = match header(TIMEOUT_HEADER).map(str::parse::<f64>) {
            None => None,
            Some(Ok(seconds)) if seconds > 0.0 => match Duration::try_from_secs_f64(seconds) {
                Ok(limit) => Some(limit),
                Err(_) => {
                    return text(
                        StatusCode::BAD_REQUEST,
                        format!("{TIMEOUT_HEADER} must be a positive number of seconds"),
                    )
                }
            },
            Some(_) => {
                return text(
                    StatusCode::BAD_REQUEST,
                    format!("{TIMEOUT_HEADER} must be a positive number of seconds"),
                )
            }
        };
        let bodies: Vec<Bytes> = if header(FANOUT_HEADER) == Some("per-engine") {
            match serde_json::from_slice::<Vec<&RawValue>>(&body) {
                Ok(items) if items.len() == self.engines.len() => items
                    .iter()
                    .map(|item| Bytes::copy_from_slice(item.get().as_bytes()))
                    .collect(),
                Ok(items) => {
                    let message = format!(
                        "got {} bodies for {} engines",
                        items.len(),
                        self.engines.len()
                    );
                    return text(StatusCode::BAD_REQUEST, message);
                }
                Err(e) => {
                    return text(
                        StatusCode::BAD_REQUEST,
                        format!("per-engine body is not a JSON array: {e}"),
                    )
                }
            }
        } else {
            vec![body; self.engines.len()]
        };
        strip_hop_headers(&mut parts.headers);
        for name in [
            CONTENT_LENGTH.as_str(),
            FANOUT_HEADER,
            ENGINES_HEADER,
            TIMEOUT_HEADER,
        ] {
            parts.headers.remove(name);
        }
        let is_prefill = |i: &usize| self.engines[*i].role == "prefill";
        let phases: Vec<Vec<usize>> =
            if target.split('?').next() == Some("/pause") && self.disaggregated {
                let (prefill, rest) = selected.into_iter().partition(|i| is_prefill(i));
                vec![prefill, rest]
            } else {
                vec![selected]
            };

        let mut results: Vec<Option<(StatusCode, f64, Bytes, bool)>> =
            vec![None; self.engines.len()];
        let mut failure = None;
        for phase in phases {
            // An engine of a later phase must still run the request, so the client retries it.
            if failure.is_some() {
                for i in phase {
                    let skipped =
                        Bytes::from_static(b"not attempted: an engine of an earlier phase failed");
                    results[i] = Some((StatusCode::SERVICE_UNAVAILABLE, 0.0, skipped, false));
                }
                continue;
            }
            let mut calls = Vec::with_capacity(phase.len());
            for &i in &phase {
                let uri = match upstream_uri(&self.engines[i].base, target) {
                    Ok(uri) => uri,
                    Err(response) => return response,
                };
                let mut request = Request::new(ReqBody::Full(Full::new(bodies[i].clone())));
                *request.method_mut() = parts.method.clone();
                *request.uri_mut() = uri;
                *request.headers_mut() = parts.headers.clone();
                calls.push(async move {
                    let start = Instant::now();
                    let call = async {
                        let response = self
                            .client
                            .request(request)
                            .await
                            .map_err(|e| e.to_string())?;
                        let status = response.status();
                        let is_json = response
                            .headers()
                            .get(CONTENT_TYPE)
                            .is_some_and(|v| v.as_bytes().starts_with(b"application/json"));
                        let body = response
                            .into_body()
                            .collect()
                            .await
                            .map_err(|e| e.to_string())?;
                        Ok::<_, String>((status, body.to_bytes(), is_json))
                    };
                    let outcome = match timeout {
                        Some(limit) => match tokio::time::timeout(limit, call).await {
                            Ok(result) => result.map_err(|e| (StatusCode::BAD_GATEWAY, e)),
                            Err(_) => Err((
                                StatusCode::GATEWAY_TIMEOUT,
                                format!("no answer within {}s", limit.as_secs_f64()),
                            )),
                        },
                        None => call.await.map_err(|e| (StatusCode::BAD_GATEWAY, e)),
                    }
                    .unwrap_or_else(|(status, e)| (status, Bytes::from(e), false));
                    (i, outcome, start.elapsed().as_secs_f64())
                });
            }
            for (i, (status, body, is_json), elapsed) in join_all(calls).await {
                if !status.is_success() && failure.is_none() {
                    failure = Some(status);
                }
                results[i] = Some((status, elapsed, body, is_json));
            }
        }

        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(b"{\"results\":[");
        let mut first = true;
        for (index, (engine, result)) in self.engines.iter().zip(&results).enumerate() {
            let Some((status, elapsed, body, is_json)) = result else {
                continue;
            };
            if !first {
                out.push(b',');
            }
            first = false;
            let body_json = match is_json
                .then(|| serde_json::from_slice::<&RawValue>(body).ok())
                .flatten()
            {
                Some(raw) => raw.get().to_string(),
                None => serde_json::to_string(&String::from_utf8_lossy(body)).unwrap(),
            };
            out.extend_from_slice(
                format!(
                    "{{\"index\":{index},\"url\":{},\"role\":\"{}\",\"status\":{},\"elapsed_s\":{elapsed},\"body\":{body_json}}}",
                    serde_json::to_string(&engine.base).unwrap(),
                    engine.role,
                    status.as_u16(),
                )
                .as_bytes(),
            );
        }
        out.extend_from_slice(b"]}");
        json(failure.unwrap_or(StatusCode::OK), out)
    }

    /// 200 once every engine answers its `/health`.
    async fn health(&self) -> Resp {
        let checks = self.engines.iter().map(|engine| {
            let mut request = Request::new(ReqBody::Full(Full::new(Bytes::new())));
            *request.uri_mut() = format!("{}/health", engine.base).parse().unwrap();
            async move {
                matches!(
                    tokio::time::timeout(Duration::from_secs(5), self.client.request(request)).await,
                    Ok(Ok(response)) if response.status().is_success()
                )
            }
        });
        let healthy = join_all(checks).await.into_iter().filter(|ok| *ok).count();
        if healthy == self.engines.len() {
            text(StatusCode::OK, "")
        } else {
            text(
                StatusCode::SERVICE_UNAVAILABLE,
                format!("{healthy}/{} engines healthy", self.engines.len()),
            )
        }
    }

    fn engines(&self) -> Resp {
        let engines: Vec<serde_json::Value> = self
            .engines
            .iter()
            .map(|engine| serde_json::json!({"url": engine.base, "role": engine.role}))
            .collect();
        json(
            StatusCode::OK,
            serde_json::to_vec(&serde_json::json!({"engines": engines})).unwrap(),
        )
    }

    fn stats(&self) -> Resp {
        let mut workers = Vec::new();
        for pool in &self.pools {
            let pinned = pool.pinned();
            for (worker, sessions) in pool.workers.iter().zip(pinned) {
                workers.push(serde_json::json!({
                    "url": worker.base,
                    "role": pool.role,
                    "dp_rank": worker.dp_rank.as_ref().and_then(|v| v.to_str().ok()),
                    "inflight": worker.inflight.load(Ordering::Relaxed),
                    "sessions": sessions,
                }));
            }
        }
        let mut stats = serde_json::json!({"workers": workers});
        if let Some(handles) = &self.handles {
            stats["bidirectional"] = handles.stats();
        }
        json(StatusCode::OK, serde_json::to_vec(&stats).unwrap())
    }

    fn finish_session(&self, uri: &Uri) -> Resp {
        let Some(session) = query_param(uri, "session_id").filter(|s| !s.is_empty()) else {
            return text(StatusCode::BAD_REQUEST, "missing session_id");
        };
        for pool in &self.pools {
            pool.finish(&session);
        }
        if let Some(handles) = &self.handles {
            handles.finish(&session);
        }
        text(StatusCode::OK, "")
    }
}

async fn collect_bounded(body: Incoming) -> Result<Bytes, Resp> {
    match Limited::new(body, MAX_BUFFERED_BODY_BYTES).collect().await {
        Ok(collected) => Ok(collected.to_bytes()),
        Err(e) if e.is::<LengthLimitError>() => Err(text(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("request body exceeds {MAX_BUFFERED_BODY_BYTES} bytes"),
        )),
        Err(e) => Err(text(
            StatusCode::BAD_REQUEST,
            format!("reading request body: {e}"),
        )),
    }
}

/// Below this many open files, startup warns.
const MIN_OPEN_FILES: u64 = 65_536;

/// The router holds a client and an upstream socket per in-flight request; a 1024 soft limit runs out at ~500.
/// Only the hard limit, which the router cannot raise, caps it. Past it, requests fail with 502.
fn raise_open_file_limit() {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: getrlimit and setrlimit only read and write the struct passed to them.
    unsafe {
        if libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) == 0 && limit.rlim_cur < limit.rlim_max
        {
            limit.rlim_cur = limit.rlim_max;
            libc::setrlimit(libc::RLIMIT_NOFILE, &limit);
        }
    }
    if limit.rlim_cur < MIN_OPEN_FILES {
        eprintln!(
            "warning: the open file limit is {}, which fits about {} requests in flight; raise the hard limit \
             (ulimit -Hn) for more",
            limit.rlim_cur,
            limit.rlim_cur / 2
        );
    }
}

fn main() {
    let args = Args::parse();
    raise_open_file_limit();
    let router = match Router::new(&args) {
        Ok(router) => Arc::new(router),
        Err(e) => {
            eprintln!("prl-router: {e}");
            std::process::exit(2);
        }
    };
    let addr = match resolve(&args.host, args.port) {
        Ok(addr) => addr,
        Err(e) => {
            eprintln!("prl-router: --host {}: {e}", args.host);
            std::process::exit(2);
        }
    };
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .thread_name("prl-router")
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let listener = match listen(addr) {
            Ok(listener) => listener,
            Err(e) => {
                eprintln!("prl-router: binding {addr}: {e}");
                std::process::exit(1);
            }
        };
        eprintln!(
            "prl-router listening on {addr} with {} threads: {}",
            tokio::runtime::Handle::current().metrics().num_workers(),
            router
                .engines
                .iter()
                .map(|e| format!("{}={}", e.role, e.base))
                .collect::<Vec<_>>()
                .join(" ")
        );
        if let Some(port) = args.prometheus_port {
            let addr = SocketAddr::new(addr.ip(), port);
            match listen(addr) {
                Ok(listener) => {
                    eprintln!("prl-router serves Prometheus metrics on {addr}/metrics");
                    tokio::spawn(serve(Arc::clone(&router), listener, true));
                }
                Err(e) => {
                    eprintln!("prl-router: binding {addr}: {e}");
                    std::process::exit(1);
                }
            }
        }
        tokio::spawn(serve(router, listener, false));
        let mut term =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).unwrap();
        tokio::select! {
            _ = term.recv() => {},
            _ = tokio::signal::ctrl_c() => {},
        }
    });
}

/// The address to listen on: `host` is an IP address, also an IPv6 one without brackets, or a hostname.
fn resolve(host: &str, port: u16) -> std::io::Result<SocketAddr> {
    let host = host.trim_start_matches('[').trim_end_matches(']');
    (host, port)
        .to_socket_addrs()?
        .next()
        .ok_or_else(|| std::io::Error::other("no address found"))
}

fn listen(addr: SocketAddr) -> std::io::Result<TcpListener> {
    let socket = if addr.is_ipv4() {
        tokio::net::TcpSocket::new_v4()?
    } else {
        tokio::net::TcpSocket::new_v6()?
    };
    socket.set_reuseaddr(true)?;
    socket.set_nodelay(true)?;
    socket.bind(addr)?;
    socket.listen(4096)
}

/// Accept connections on `listener`: inference and admin requests, or with `metrics_only` the Prometheus endpoint.
async fn serve(router: Arc<Router>, listener: TcpListener, metrics_only: bool) {
    let mut last_error: Option<Instant> = None;
    loop {
        let (stream, _) = match listener.accept().await {
            Ok(accepted) => accepted,
            Err(e) => {
                // Out of files, every retry fails until a connection closes.
                if last_error.is_none_or(|at| at.elapsed() > Duration::from_secs(10)) {
                    eprintln!("accept: {e}");
                    last_error = Some(Instant::now());
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
                continue;
            }
        };
        let _ = stream.set_nodelay(true);
        let router = Arc::clone(&router);
        tokio::spawn(async move {
            let service = service_fn(move |req| {
                let router = Arc::clone(&router);
                async move {
                    if metrics_only {
                        Ok(router.metrics_response())
                    } else {
                        router.handle(req).await
                    }
                }
            });
            let _ = http1::Builder::new()
                .max_buf_size(MAX_BUF_SIZE)
                .serve_connection(TokioIo::new(stream), service)
                .await;
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_query_params() {
        let uri: Uri = "/finish_session?a=1&session_id=abc".parse().unwrap();
        assert_eq!(query_param(&uri, "session_id").as_deref(), Some("abc"));
        assert_eq!(query_param(&uri, "missing"), None);
        let uri: Uri = "/finish_session?session_id=trace%3Aagent+1%2"
            .parse()
            .unwrap();
        assert_eq!(
            query_param(&uri, "session_id").as_deref(),
            Some("trace:agent 1%2")
        );
    }

    #[test]
    fn the_host_can_be_an_address_or_a_name() {
        for (host, expected) in [
            ("0.0.0.0", "0.0.0.0:8000"),
            ("::", "[::]:8000"),
            ("[::1]", "[::1]:8000"),
        ] {
            assert_eq!(resolve(host, 8000).unwrap().to_string(), expected);
        }
        assert!(resolve("localhost", 8000).unwrap().ip().is_loopback());
        assert!(resolve("no-such-host.invalid", 8000).is_err());
    }
}
