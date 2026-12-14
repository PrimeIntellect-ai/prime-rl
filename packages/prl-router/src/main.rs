//! prl-router: the one endpoint the orchestrator talks to. It routes inference
//! requests to vLLM engines with sticky least-loaded placement, runs
//! disaggregated prefill/decode turns, and fans admin requests out to every
//! engine (`/admin/<path>`), so nothing else needs the engines' addresses.

mod body;
mod handles;
mod pd;
mod policy;

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use clap::Parser;
use futures_util::future::join_all;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::header::{HeaderMap, HeaderName, HeaderValue, CONTENT_LENGTH, CONTENT_TYPE};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode, Uri};
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::{TokioExecutor, TokioIo, TokioTimer};
use serde_json::value::RawValue;
use tokio::net::TcpListener;

use body::{ReqBody, RespBody};
use handles::Handles;
use policy::{Lease, Pool};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

const SESSION_HEADER: &str = "x-session-id";
const DP_RANK_HEADER: HeaderName = HeaderName::from_static("x-data-parallel-rank");
const REQUEST_ID_HEADER: HeaderName = HeaderName::from_static("x-request-id");
/// `per-engine`: the body is a JSON array with one request body per engine, in `/engines` order.
const FANOUT_HEADER: &str = "x-prl-fanout";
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
    /// Seconds without a request in flight after which a session is unpinned.
    #[arg(long, default_value_t = 7200)]
    session_ttl_secs: u64,
    /// How often a disaggregated turn reruns after a connection error.
    #[arg(long, default_value_t = 2)]
    pd_turn_retries: u32,
    /// Serving threads (0 = one per core). One thread serves tens of thousands of requests per second.
    #[arg(long, default_value_t = 4)]
    threads: usize,
    /// Bidirectional KV transfer: how long to keep a session's decode KV handle for its next
    /// prefill. Must be shorter than decode's `decoder_kv_blocks_ttl`. Unset disables it.
    #[arg(long)]
    pd_bidirectional_ttl_secs: Option<u64>,
    /// Bidirectional KV transfer: the most sessions with a live handle.
    #[arg(long, default_value_t = 100_000)]
    pd_bidirectional_max_sessions: usize,
}

/// One engine process, as admin requests address it.
#[derive(Clone)]
struct Engine {
    base: String,
    role: &'static str,
}

/// A session turn that can use and keep a decode KV handle.
struct BidirectionalTurn {
    session: String,
    request_key: u64,
    prompt: Vec<i64>,
}

struct Router {
    client: Client<HttpConnector, ReqBody>,
    /// The colocated pool, or the prefill and decode pools.
    pools: Vec<Arc<Pool>>,
    disaggregated: bool,
    engines: Vec<Engine>,
    pd_turn_retries: u32,
    /// Decode KV handles per session, with bidirectional KV transfer.
    handles: Option<Arc<Handles>>,
    /// Index of the runtime thread this router serves on: keeps request ids unique across threads.
    thread: usize,
    next_request_id: AtomicU64,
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

fn query_param<'a>(uri: &'a Uri, name: &str) -> Option<&'a str> {
    uri.query()?
        .split('&')
        .find_map(|pair| pair.strip_prefix(name)?.strip_prefix('='))
}

impl Router {
    fn new(args: &Args) -> Result<Self, String> {
        let ttl = Duration::from_secs(args.session_ttl_secs);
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
                if !engines.iter().any(|e: &Engine| e.base == base) {
                    engines.push(Engine { base, role });
                }
            }
            pools.push(Arc::new(Pool::new(role, urls, dp, ttl)));
        }
        Ok(Self {
            client: upstream_client(),
            pools,
            disaggregated,
            engines,
            pd_turn_retries: args.pd_turn_retries,
            handles: args
                .pd_bidirectional_ttl_secs
                .filter(|_| disaggregated)
                .map(|ttl| {
                    Arc::new(Handles::new(
                        Duration::from_secs(ttl),
                        args.pd_bidirectional_max_sessions,
                    ))
                }),
            thread: 0,
            next_request_id: AtomicU64::new(0),
        })
    }

    /// A router for another runtime thread: the same pools and session state, its own upstream connections.
    fn replica(&self, thread: usize) -> Self {
        Self {
            client: upstream_client(),
            pools: self.pools.clone(),
            disaggregated: self.disaggregated,
            engines: self.engines.clone(),
            pd_turn_retries: self.pd_turn_retries,
            handles: self.handles.clone(),
            thread,
            next_request_id: AtomicU64::new(0),
        }
    }

    async fn handle(self: Arc<Self>, req: Request<Incoming>) -> Result<Resp, Infallible> {
        let path = req.uri().path();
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
                    self.forward(req, lease).await
                }
            }
        };
        Ok(response)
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

    /// Stream the request to the leased worker and its response back.
    async fn forward(&self, req: Request<Incoming>, lease: Lease) -> Resp {
        let (parts, body) = req.into_parts();
        let upstream = match self.upstream_request(&lease, parts, ReqBody::Stream(body)) {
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
                        body,
                        _lease: Some(lease),
                    },
                )
            }
            Err(e) => text(
                StatusCode::BAD_GATEWAY,
                format!("upstream {}: {e}", lease.worker().base),
            ),
        }
    }

    /// A disaggregated turn: prefill on a prefill worker, then decode on a decode
    /// worker with the KV handle prefill returned. Both stick to the session. With
    /// bidirectional KV transfer, prefill first reads the session's previous turn
    /// from decode; a retried attempt never does, since decode frees those blocks
    /// after one read.
    async fn pd_turn(&self, req: Request<Incoming>) -> Resp {
        let (mut parts, body) = req.into_parts();
        let body = match body.collect().await {
            Ok(body) => body.to_bytes(),
            Err(e) => {
                return text(
                    StatusCode::BAD_REQUEST,
                    format!("reading request body: {e}"),
                )
            }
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
        let path = parts.uri.path().to_owned();
        let streaming = fields.get("stream").is_some_and(|v| v.get() == "true");
        parts.headers.remove(CONTENT_LENGTH);
        let request_id = format!(
            "prl-{}-{:x}",
            self.thread,
            self.next_request_id.fetch_add(1, Ordering::Relaxed)
        );
        parts.headers.insert(
            REQUEST_ID_HEADER,
            HeaderValue::from_str(&request_id).unwrap(),
        );
        let session = session_id(&parts.headers).map(str::to_owned);
        let turn = self.bidirectional_turn(&path, session.as_deref(), &fields);
        let mut decode_handle = turn.as_ref().and_then(|turn| {
            let handles = self.handles.as_ref()?;
            handles.take(&turn.session, turn.request_key, &turn.prompt)
        });
        let (prefill_pool, decode_pool) = (&self.pools[0], &self.pools[1]);

        let mut attempt = 0;
        loop {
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
                Err(e) if attempt < self.pd_turn_retries => {
                    eprintln!(
                        "prefill {} failed, retrying the turn: {e}",
                        prefill_lease.worker().base
                    );
                    attempt += 1;
                    continue;
                }
                Err(e) => {
                    return text(
                        StatusCode::BAD_GATEWAY,
                        format!("prefill {}: {e}", prefill_lease.worker().base),
                    )
                }
            };
            let (prefill_parts, prefill_response) = prefill.into_parts();
            let prefill_response = match prefill_response.collect().await {
                Ok(body) => body.to_bytes(),
                Err(e) if attempt < self.pd_turn_retries => {
                    eprintln!(
                        "prefill {} failed, retrying the turn: {e}",
                        prefill_lease.worker().base
                    );
                    attempt += 1;
                    continue;
                }
                Err(e) => {
                    return text(
                        StatusCode::BAD_GATEWAY,
                        format!("prefill {}: {e}", prefill_lease.worker().base),
                    )
                }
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
            let routed_experts_start = match pd::routed_experts_end(&prefill) {
                Ok(start) => start,
                Err(e) => {
                    return text(
                        StatusCode::BAD_GATEWAY,
                        format!("prefill routed_experts: {e}"),
                    )
                }
            };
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
                Err(e) if attempt < self.pd_turn_retries => {
                    eprintln!(
                        "decode {} failed, retrying the turn: {e}",
                        decode_lease.worker().base
                    );
                    attempt += 1;
                    continue;
                }
                Err(e) => {
                    return text(
                        StatusCode::BAD_GATEWAY,
                        format!("decode {}: {e}", decode_lease.worker().base),
                    )
                }
            };
            let (mut response_parts, body) = response.into_parts();
            strip_hop_headers(&mut response_parts.headers);
            let capture = turn.as_ref().filter(|_| !streaming);
            if streaming
                || !response_parts.status.is_success()
                || !(prefill.needs_merge() || capture.is_some())
            {
                return Response::from_parts(
                    response_parts,
                    RespBody::Upstream {
                        body,
                        _lease: Some(decode_lease),
                    },
                );
            }
            let body = match body.collect().await {
                Ok(body) => body.to_bytes(),
                Err(e) => {
                    return text(
                        StatusCode::BAD_GATEWAY,
                        format!("decode {}: {e}", decode_lease.worker().base),
                    )
                }
            };
            let mut decoded: serde_json::Value = match serde_json::from_slice(&body) {
                Ok(value) => value,
                Err(e) => {
                    return text(
                        StatusCode::BAD_GATEWAY,
                        format!("decode response is not JSON: {e}"),
                    )
                }
            };
            if let Err(e) = pd::merge_response(&prefill, &mut decoded) {
                return text(
                    StatusCode::BAD_GATEWAY,
                    format!("merging prefill into decode: {e}"),
                );
            }
            if let (Some(turn), Some(handles)) = (capture, self.handles.as_ref()) {
                self.keep_decode_handle(handles, turn, &decoded, &decode_lease.worker().base);
            }
            drop(decode_lease);
            response_parts.headers.remove(CONTENT_LENGTH);
            response_parts
                .headers
                .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
            return Response::from_parts(
                response_parts,
                RespBody::full(serde_json::to_vec(&decoded).unwrap()),
            );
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
        let prompt: Option<Vec<i64>> = fields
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
        decoded: &serde_json::Value,
        decode_url: &str,
    ) {
        let Some(params) = decoded.get("kv_transfer_params") else {
            return;
        };
        let completion: Option<Vec<i64>> = match decoded.get("choices").and_then(|c| c.as_array()) {
            Some(choices) if choices.len() == 1 => choices[0]
                .get("token_ids")
                .and_then(|ids| serde_json::from_value(ids.clone()).ok()),
            _ => None,
        };
        let Some(completion) = completion else { return };
        if !handles.put(
            &turn.session,
            turn.request_key,
            params,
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

    /// Send the request to every engine process and answer
    /// `{"results": [{"url", "role", "status", "elapsed_s", "body"}]}` in `/engines`
    /// order. The status is 200 when every engine succeeded, else the first
    /// failure's (502 for an unreachable engine). `/pause` pauses prefill engines
    /// before the others: a paused decode engine never pulls the KV that a
    /// prefill engine's pause waits on.
    async fn fanout(&self, req: Request<Incoming>, target: &str) -> Resp {
        let (mut parts, body) = req.into_parts();
        let body = match body.collect().await {
            Ok(body) => body.to_bytes(),
            Err(e) => {
                return text(
                    StatusCode::BAD_REQUEST,
                    format!("reading request body: {e}"),
                )
            }
        };
        let per_engine = parts
            .headers
            .get(FANOUT_HEADER)
            .is_some_and(|v| v == "per-engine");
        let bodies: Vec<Bytes> = if per_engine {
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
        parts.headers.remove(CONTENT_LENGTH);
        parts.headers.remove(FANOUT_HEADER);
        let phases: Vec<Vec<usize>> =
            if target.split('?').next() == Some("/pause") && self.disaggregated {
                let prefill = (0..self.engines.len())
                    .filter(|&i| self.engines[i].role == "prefill")
                    .collect();
                let rest = (0..self.engines.len())
                    .filter(|&i| self.engines[i].role != "prefill")
                    .collect();
                vec![prefill, rest]
            } else {
                vec![(0..self.engines.len()).collect()]
            };

        let uris: Vec<Uri> = match self
            .engines
            .iter()
            .map(|engine| upstream_uri(&engine.base, target))
            .collect()
        {
            Ok(uris) => uris,
            Err(response) => return response,
        };
        let mut results: Vec<Option<(StatusCode, f64, Bytes, bool)>> =
            vec![None; self.engines.len()];
        let mut failure = None;
        for phase in phases {
            let calls = phase.iter().map(|&i| {
                let mut request = Request::new(ReqBody::Full(Full::new(bodies[i].clone())));
                *request.method_mut() = parts.method.clone();
                *request.uri_mut() = uris[i].clone();
                *request.headers_mut() = parts.headers.clone();
                async move {
                    let start = Instant::now();
                    let outcome = match self.client.request(request).await {
                        Ok(response) => {
                            let status = response.status();
                            let is_json = response
                                .headers()
                                .get(CONTENT_TYPE)
                                .is_some_and(|v| v.as_bytes().starts_with(b"application/json"));
                            match response.into_body().collect().await {
                                Ok(body) => (status, body.to_bytes(), is_json),
                                Err(e) => {
                                    (StatusCode::BAD_GATEWAY, Bytes::from(e.to_string()), false)
                                }
                            }
                        }
                        Err(e) => (StatusCode::BAD_GATEWAY, Bytes::from(e.to_string()), false),
                    };
                    (i, outcome, start.elapsed().as_secs_f64())
                }
            });
            for (i, (status, body, is_json), elapsed) in join_all(calls).await {
                if !status.is_success() && failure.is_none() {
                    failure = Some(status);
                }
                results[i] = Some((status, elapsed, body, is_json));
            }
            if failure.is_some() {
                break;
            }
        }

        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(b"{\"results\":[");
        let mut first = true;
        for (engine, result) in self.engines.iter().zip(&results) {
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
                    "{{\"url\":{},\"role\":\"{}\",\"status\":{},\"elapsed_s\":{elapsed},\"body\":{body_json}}}",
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
        json(
            StatusCode::OK,
            serde_json::to_vec(&serde_json::json!({"workers": workers})).unwrap(),
        )
    }

    fn finish_session(&self, uri: &Uri) -> Resp {
        let Some(session) = query_param(uri, "session_id") else {
            return text(StatusCode::BAD_REQUEST, "missing session_id");
        };
        for pool in &self.pools {
            pool.finish(session);
        }
        if let Some(handles) = &self.handles {
            handles.remove(session);
        }
        text(StatusCode::OK, "")
    }
}

/// The router holds a client and an upstream socket per in-flight request; a 1024 soft limit runs out at ~500.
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
}

fn upstream_client() -> Client<HttpConnector, ReqBody> {
    let mut connector = HttpConnector::new();
    connector.set_nodelay(true);
    Client::builder(TokioExecutor::new())
        .pool_idle_timeout(Duration::from_secs(90))
        .pool_max_idle_per_host(usize::MAX)
        .pool_timer(TokioTimer::new())
        .build(connector)
}

/// Thread per core: each thread runs a single-threaded runtime with its own `SO_REUSEPORT` listener and
/// upstream connections, so a request never wakes another thread. The threads share the session state.
fn main() {
    let args = Args::parse();
    raise_open_file_limit();
    let router = match Router::new(&args) {
        Ok(router) => router,
        Err(e) => {
            eprintln!("prl-router: {e}");
            std::process::exit(2);
        }
    };
    let addr: SocketAddr = match format!("{}:{}", args.host, args.port).parse() {
        Ok(addr) => addr,
        Err(e) => {
            eprintln!("prl-router: invalid --host/--port: {e}");
            std::process::exit(2);
        }
    };
    let threads = match args.threads {
        0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
        n => n,
    };
    let (bound, binds) = std::sync::mpsc::channel();
    for thread in 0..threads {
        let router = Arc::new(router.replica(thread));
        let bound = bound.clone();
        std::thread::Builder::new()
            .name(format!("prl-router-{thread}"))
            .spawn(move || {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap();
                runtime.block_on(async move {
                    match listen(addr) {
                        Ok(listener) => {
                            let _ = bound.send(Ok(()));
                            serve(router, listener).await;
                        }
                        Err(e) => {
                            let _ = bound.send(Err(e));
                        }
                    }
                });
            })
            .unwrap();
    }
    for _ in 0..threads {
        if let Err(e) = binds.recv().unwrap() {
            eprintln!("prl-router: binding {addr}: {e}");
            std::process::exit(1);
        }
    }
    eprintln!(
        "prl-router listening on {addr} with {threads} threads: {}",
        router
            .engines
            .iter()
            .map(|e| format!("{}={}", e.role, e.base))
            .collect::<Vec<_>>()
            .join(" ")
    );
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let mut term =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).unwrap();
        tokio::select! {
            _ = term.recv() => {},
            _ = tokio::signal::ctrl_c() => {},
        }
    });
}

fn listen(addr: SocketAddr) -> std::io::Result<TcpListener> {
    let socket = if addr.is_ipv4() {
        tokio::net::TcpSocket::new_v4()?
    } else {
        tokio::net::TcpSocket::new_v6()?
    };
    socket.set_reuseaddr(true)?;
    socket.set_reuseport(true)?;
    socket.set_nodelay(true)?;
    socket.bind(addr)?;
    socket.listen(4096)
}

async fn serve(router: Arc<Router>, listener: TcpListener) {
    loop {
        let (stream, _) = match listener.accept().await {
            Ok(accepted) => accepted,
            Err(e) => {
                eprintln!("accept: {e}");
                tokio::time::sleep(Duration::from_millis(10)).await;
                continue;
            }
        };
        let _ = stream.set_nodelay(true);
        let router = Arc::clone(&router);
        tokio::spawn(async move {
            let service = service_fn(move |req| Arc::clone(&router).handle(req));
            let _ = http1::Builder::new()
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
        assert_eq!(query_param(&uri, "session_id"), Some("abc"));
        assert_eq!(query_param(&uri, "missing"), None);
    }
}
