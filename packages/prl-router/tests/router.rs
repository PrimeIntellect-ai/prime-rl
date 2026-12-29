//! The `prl-router` binary over HTTP, in front of mock engines.

use std::convert::Infallible;
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::header::{HeaderName, HeaderValue, CONTENT_TYPE};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::{TokioExecutor, TokioIo};
use serde_json::{json, Value};
use tokio::net::TcpListener;

/// What a mock engine answers: a status, a JSON body and a delay.
type Answer = (u16, Value, Duration);

struct MockEngine {
    url: String,
    /// Path and JSON body of every request it got.
    requests: Arc<Mutex<Vec<(String, Value)>>>,
}

async fn mock_engine(
    answer: impl Fn(&str, &Value) -> Answer + Send + Sync + 'static,
) -> MockEngine {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let requests = Arc::new(Mutex::new(Vec::new()));
    let (answer, log) = (Arc::new(answer), requests.clone());
    tokio::spawn(async move {
        loop {
            let (stream, _) = listener.accept().await.unwrap();
            let (answer, log) = (answer.clone(), log.clone());
            tokio::spawn(async move {
                let service = service_fn(move |req: Request<Incoming>| {
                    let (answer, log) = (answer.clone(), log.clone());
                    async move {
                        let path = req.uri().path().to_owned();
                        let bytes = req.into_body().collect().await.unwrap().to_bytes();
                        let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
                        let (status, reply, delay) = answer(&path, &body);
                        log.lock().unwrap().push((path, body));
                        tokio::time::sleep(delay).await;
                        let mut response = Response::new(Full::new(Bytes::from(reply.to_string())));
                        *response.status_mut() = StatusCode::from_u16(status).unwrap();
                        response
                            .headers_mut()
                            .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
                        Ok::<_, Infallible>(response)
                    }
                });
                let _ = http1::Builder::new()
                    .serve_connection(TokioIo::new(stream), service)
                    .await;
            });
        }
    });
    MockEngine { url, requests }
}

fn ok(body: Value) -> Answer {
    (200, body, Duration::ZERO)
}

/// A running `prl-router` binary. Killed on drop.
struct RouterProcess {
    url: String,
    metrics_url: String,
    child: Child,
}

impl Drop for RouterProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl std::fmt::Display for RouterProcess {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.url)
    }
}

/// A port that was free a moment ago. Another process can take it before the router binds it,
/// so `start_router` retries on a new port when the router exits.
fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

/// Start the router on loopback with `args` and wait until it has bound both of its ports. Only its own
/// output proves that: another server can hold the port and answer a probe.
async fn start_router(args: &[&str]) -> RouterProcess {
    for _ in 0..5 {
        let (port, metrics_port) = (free_port().to_string(), free_port().to_string());
        let mut child = Command::new(env!("CARGO_BIN_EXE_prl-router"))
            .args(["--host", "127.0.0.1", "--port", &port])
            .env("TOKIO_WORKER_THREADS", "2")
            .env("PRIME_RL_ADMIN_TOKEN", "test-secret")
            .args(["--prometheus-port", &metrics_port])
            .args(args)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stderr = BufReader::new(child.stderr.take().unwrap()).lines();
        let router = RouterProcess {
            url: format!("http://127.0.0.1:{port}"),
            metrics_url: format!("http://127.0.0.1:{metrics_port}/metrics"),
            child,
        };
        // The metrics port is the last one the router binds. Its output ends if it exits.
        if stderr.any(|line| line.unwrap().contains("serves Prometheus metrics")) {
            std::thread::spawn(move || stderr.for_each(drop));
            return router;
        }
    }
    panic!("prl-router did not start");
}

async fn call(
    method: Method,
    url: &str,
    headers: &[(&str, &str)],
    body: Value,
) -> (StatusCode, Value) {
    let client: Client<HttpConnector, Full<Bytes>> =
        Client::builder(TokioExecutor::new()).build_http();
    let mut request = Request::new(Full::new(Bytes::from(body.to_string())));
    *request.method_mut() = method;
    *request.uri_mut() = url.parse().unwrap();
    for (name, value) in headers {
        request.headers_mut().insert(
            HeaderName::from_bytes(name.as_bytes()).unwrap(),
            value.parse().unwrap(),
        );
    }
    let response = client.request(request).await.unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

fn statuses(results: &Value) -> Vec<(u64, u64)> {
    results["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| (r["index"].as_u64().unwrap(), r["status"].as_u64().unwrap()))
        .collect()
}

#[tokio::test]
async fn fanout_reports_each_engine_and_retries_only_the_failed_ones() {
    let healthy = mock_engine(|_, _| ok(json!({"ok": true}))).await;
    let failing = mock_engine(|_, _| (503, json!({"error": "busy"}), Duration::ZERO)).await;
    let slow = mock_engine(|_, _| (200, json!({}), Duration::from_secs(5))).await;
    let router = start_router(&["--worker-urls", &healthy.url, &failing.url, &slow.url]).await;
    let timeout = [("x-prl-timeout-s", "0.3")];

    let (status, results) = call(
        Method::POST,
        &format!("{router}/admin/update_weights"),
        &timeout,
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(statuses(&results), [(0, 200), (1, 503), (2, 504)]);
    assert_eq!(results["results"][0]["body"], json!({"ok": true}));

    let retry = [("x-prl-engines", "1,2"), ("x-prl-timeout-s", "0.3")];
    let (_, results) = call(
        Method::POST,
        &format!("{router}/admin/update_weights"),
        &retry,
        json!({}),
    )
    .await;
    assert_eq!(statuses(&results), [(1, 503), (2, 504)]);
    assert_eq!(healthy.requests.lock().unwrap().len(), 1);
    assert_eq!(failing.requests.lock().unwrap().len(), 2);

    let (status, _) = call(
        Method::POST,
        &format!("{router}/admin/update_weights"),
        &[("x-prl-engines", "3")],
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    let (status, _) = call(
        Method::POST,
        &format!("{router}/admin/update_weights"),
        &[("x-prl-timeout-s", "1e300")],
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn a_failed_prefill_pause_leaves_decode_to_the_retry() {
    let prefill = mock_engine(|_, _| (503, json!({"error": "busy"}), Duration::ZERO)).await;
    let decode = mock_engine(|_, _| ok(json!({}))).await;
    let router =
        start_router(&["--prefill-urls", &prefill.url, "--decode-urls", &decode.url]).await;

    let (status, results) = call(
        Method::POST,
        &format!("{router}/admin/pause"),
        &[],
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(statuses(&results), [(0, 503), (1, 503)]);
    assert!(decode.requests.lock().unwrap().is_empty());
}

fn experts(start: usize, rows: &[[u8; 2]]) -> Value {
    let data: Vec<u8> = rows.iter().flatten().copied().collect();
    json!({"data": STANDARD.encode(data), "shape": [rows.len(), 1, 2], "dtype": "uint8", "start": start})
}

#[tokio::test]
async fn pd_turn_joins_routed_experts_and_skips_prefill_for_prompt_logprobs() {
    let prefill = mock_engine(|_, _| {
        ok(json!({
            "kv_transfer_params": {"remote_engine_id": "p", "remote_block_ids": [1]},
            "choices": [{"routed_experts": experts(0, &[[1, 2], [3, 4]])}],
        }))
    })
    .await;
    let decode = mock_engine(|_, body| {
        let start = body["sampling_params"]["routed_experts_prompt_start"].as_u64().unwrap_or(0);
        ok(json!({
            "choices": [{"token_ids": [7], "routed_experts": experts(start as usize, &[[5, 6]])}],
            "prompt_logprobs": body["sampling_params"]["prompt_logprobs"].as_u64().map(|_| json!([null, {}])),
        }))
    })
    .await;
    let router =
        start_router(&["--prefill-urls", &prefill.url, "--decode-urls", &decode.url]).await;
    let generate = format!("{router}/inference/v1/generate");

    let turn = json!({"model": "m", "token_ids": [1, 2], "sampling_params": {"max_tokens": 4}});
    let (status, response) = call(Method::POST, &generate, &[("x-session-id", "s")], turn).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        response["choices"][0]["routed_experts"],
        experts(0, &[[1, 2], [3, 4], [5, 6]])
    );
    let (_, prefill_body) = prefill.requests.lock().unwrap()[0].clone();
    assert_eq!(prefill_body["sampling_params"]["max_tokens"], 1);
    let (_, decode_body) = decode.requests.lock().unwrap()[0].clone();
    assert_eq!(decode_body["kv_transfer_params"]["remote_engine_id"], "p");
    assert_eq!(
        decode_body["sampling_params"]["routed_experts_prompt_start"],
        2
    );

    let scoring = json!({"model": "m", "token_ids": [1, 2], "sampling_params": {"max_tokens": 1, "prompt_logprobs": 1}});
    let (status, response) = call(Method::POST, &generate, &[], scoring).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(response["prompt_logprobs"], json!([null, {}]));
    assert_eq!(prefill.requests.lock().unwrap().len(), 1);
    let (_, decode_body) = decode.requests.lock().unwrap()[1].clone();
    assert!(decode_body.get("kv_transfer_params").is_none());
}

#[tokio::test]
async fn sessions_stick_and_finish_with_their_sub_agents() {
    let engines = [
        mock_engine(|_, _| ok(json!({}))).await,
        mock_engine(|_, _| ok(json!({}))).await,
    ];
    let router = start_router(&["--worker-urls", &engines[0].url, &engines[1].url]).await;
    let chat = format!("{router}/v1/chat/completions");
    for session in ["a", "a:sub", "a", "a:sub", "a"] {
        call(Method::POST, &chat, &[("x-session-id", session)], json!({})).await;
    }
    let counts: Vec<usize> = engines
        .iter()
        .map(|e| e.requests.lock().unwrap().len())
        .collect();
    assert_eq!(
        counts
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>(),
        [2, 3].into()
    );

    let (status, _) = call(
        Method::POST,
        &format!("{router}/finish_session?session_id=a"),
        &[],
        json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (_, stats) = call(
        Method::GET,
        &format!("{router}/router/stats"),
        &[],
        Value::Null,
    )
    .await;
    let pinned: u64 = stats["workers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| w["sessions"].as_u64().unwrap())
        .sum();
    assert_eq!(pinned, 0);
}

#[tokio::test]
async fn an_unreachable_engine_loses_its_sessions() {
    let live = mock_engine(|_, _| ok(json!({}))).await;
    let dead = format!("http://127.0.0.1:{}", free_port());
    let router = start_router(&["--worker-urls", &dead, &live.url]).await;
    let chat = format!("{router}/v1/chat/completions");
    // Two sessions take one engine each. The one on the dead engine fails once and then moves.
    let mut failures = 0;
    for session in ["a", "b", "a", "b", "a", "b"] {
        let headers = [("x-session-id", session)];
        let (status, _) = call(Method::POST, &chat, &headers, json!({})).await;
        failures += u32::from(status == StatusCode::BAD_GATEWAY);
    }
    assert_eq!(failures, 1);
    assert_eq!(live.requests.lock().unwrap().len(), 5);
}

#[tokio::test]
async fn a_pd_turn_retries_on_an_engine_that_answers() {
    let prefill = mock_engine(|_, _| ok(json!({"kv_transfer_params": {}, "choices": []}))).await;
    let decode = mock_engine(|_, _| ok(json!({"choices": []}))).await;
    // An engine whose host is gone: connections to a full accept queue hang.
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let hung = socket.listen(0).unwrap();
    let address = hung.local_addr().unwrap();
    let _queued = tokio::net::TcpStream::connect(address).await.unwrap();
    let hung_url = format!("http://{address}");

    let router = start_router(&[
        "--prefill-urls",
        &prefill.url,
        "--decode-urls",
        &hung_url,
        &decode.url,
    ])
    .await;
    let chat = format!("{router}/v1/chat/completions");
    let start = std::time::Instant::now();
    for session in ["a", "b"] {
        let headers = [("x-session-id", session)];
        let (status, _) = call(Method::POST, &chat, &headers, json!({})).await;
        assert_eq!(status, StatusCode::OK);
    }
    assert_eq!(decode.requests.lock().unwrap().len(), 2);
    let elapsed = start.elapsed();
    assert!(
        elapsed > Duration::from_secs(4) && elapsed < Duration::from_secs(9),
        "{elapsed:?}"
    );
}

#[derive(Clone, Copy)]
enum Then {
    KeepOpen,
    Close,
    /// Stream one chunk, then wait for the router to close the connection.
    Hang,
    /// Stream one chunk, then close before the last one.
    Break,
}

/// An engine on bare sockets. Counts the connections it accepted and the ones that either side closed.
async fn raw_engine(then: Then) -> (String, Arc<AtomicU64>, Arc<AtomicU64>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (opened, closed) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
    let counts = (opened.clone(), closed.clone());
    tokio::spawn(async move {
        loop {
            let (mut stream, _) = listener.accept().await.unwrap();
            counts.0.fetch_add(1, Ordering::SeqCst);
            let closed = counts.1.clone();
            tokio::spawn(async move {
                let mut request = Vec::new();
                while stream.read_buf(&mut request).await.is_ok_and(|n| n > 0) {
                    // The end of every request that `completion` sends.
                    if !request.ends_with(b"\r\n\r\n{}") {
                        continue;
                    }
                    request.clear();
                    let chunked =
                        "HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n3\r\none\r\n";
                    let reply = match then {
                        Then::KeepOpen => format!("{chunked}3\r\ntwo\r\n0\r\n\r\n"),
                        Then::Close => "HTTP/1.1 200 OK\r\ncontent-length: 6\r\n\r\nonetwo".into(),
                        Then::Hang | Then::Break => chunked.into(),
                    };
                    stream.write_all(reply.as_bytes()).await.unwrap();
                    if matches!(then, Then::Close | Then::Break) {
                        break;
                    }
                }
                drop(stream);
                closed.fetch_add(1, Ordering::SeqCst);
            });
        }
    });
    (url, opened, closed)
}

async fn wait_for_closed(closed: &AtomicU64, count: u64) {
    for _ in 0..500 {
        if closed.load(Ordering::SeqCst) == count {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the engine did not see {count} closed connections");
}

async fn completion(router: &str) -> Response<Incoming> {
    let client: Client<HttpConnector, Full<Bytes>> =
        Client::builder(TokioExecutor::new()).build_http();
    let mut request = Request::new(Full::new(Bytes::from("{}")));
    *request.method_mut() = Method::POST;
    *request.uri_mut() = format!("{router}/v1/completions").parse().unwrap();
    client.request(request).await.unwrap()
}

#[tokio::test]
async fn engine_connections_are_reused_until_they_idle_or_close() {
    let (url, opened, closed) = raw_engine(Then::KeepOpen).await;
    let router = start_router(&["--worker-urls", &url]).await;
    for _ in 0..5 {
        let body = completion(&router.url).await.into_body().collect().await;
        assert_eq!(body.unwrap().to_bytes(), "onetwo");
    }
    assert_eq!(opened.load(Ordering::SeqCst), 1);
    assert_eq!(closed.load(Ordering::SeqCst), 0);
    tokio::time::sleep(Duration::from_millis(4500)).await;
    assert_eq!(closed.load(Ordering::SeqCst), 1);

    // The engine closes each connection after its answer: no request may fail on a dead one.
    let (url, opened, closed) = raw_engine(Then::Close).await;
    let router = start_router(&["--worker-urls", &url]).await;
    for answered in 1..=5 {
        let response = completion(&router.url).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(body, "onetwo");
        // A request that the router sends before the engine closes would fail.
        wait_for_closed(&closed, answered).await;
    }
    assert_eq!(opened.load(Ordering::SeqCst), 5);
}

#[tokio::test]
async fn a_client_that_leaves_mid_stream_aborts_the_engine_request() {
    let (url, _, closed) = raw_engine(Then::Hang).await;
    let router = start_router(&["--worker-urls", &url]).await;
    let mut body = completion(&router.url).await.into_body();
    let first = body.frame().await.unwrap().unwrap().into_data().unwrap();
    assert_eq!(first, "one");
    assert_eq!(closed.load(Ordering::SeqCst), 0);
    drop(body);
    wait_for_closed(&closed, 1).await;
}

#[tokio::test]
async fn a_stream_the_engine_breaks_off_fails_for_the_client() {
    let (url, _, _) = raw_engine(Then::Break).await;
    let router = start_router(&["--worker-urls", &url]).await;
    let mut body = completion(&router.url).await.into_body();
    let first = body.frame().await.unwrap().unwrap().into_data().unwrap();
    assert_eq!(first, "one");
    assert!(body.frame().await.unwrap().is_err());
}

#[tokio::test]
async fn metrics_count_inference_requests_errors_and_load_per_worker() {
    let healthy = mock_engine(|_, _| ok(json!({"ok": true}))).await;
    let failing = mock_engine(|_, _| (500, json!({}), Duration::ZERO)).await;
    let router = start_router(&["--worker-urls", &healthy.url, &failing.url]).await;
    let url = &router.url;

    // Without a session, ties go round-robin: one request to each engine.
    for _ in 0..2 {
        call(
            Method::POST,
            &format!("{url}/v1/chat/completions"),
            &[],
            json!({}),
        )
        .await;
    }
    call(Method::POST, &format!("{url}/admin/pause"), &[], json!({})).await;
    call(
        Method::POST,
        &format!("{url}/finish_session?session_id=s"),
        &[],
        json!({}),
    )
    .await;

    let client: Client<HttpConnector, Full<Bytes>> =
        Client::builder(TokioExecutor::new()).build_http();
    let response = client
        .get(router.metrics_url.parse().unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    for line in [
        r#"prl_router_requests_total{route="/v1/chat/completions"} 2"#.to_owned(),
        r#"prl_router_requests_total{route="other"} 0"#.to_owned(),
        r#"prl_router_request_errors_total{route="/v1/chat/completions",status="500"} 1"#
            .to_owned(),
        r#"prl_router_generate_duration_seconds_count{route="/v1/chat/completions"} 2"#.to_owned(),
        r#"prl_router_generate_duration_seconds_bucket{route="/v1/chat/completions",le="+Inf"} 2"#
            .to_owned(),
        format!(
            r#"prl_router_processed_requests_total{{worker="{}",role="worker"}} 1"#,
            healthy.url
        ),
        format!(
            r#"prl_router_processed_requests_total{{worker="{}",role="worker"}} 1"#,
            failing.url
        ),
        format!(
            r#"prl_router_running_requests{{worker="{}",role="worker"}} 0"#,
            healthy.url
        ),
        "prl_router_active_workers 2".to_owned(),
    ] {
        assert!(
            text.lines().any(|l| l == line),
            "missing {line:?} in:\n{text}"
        );
    }
    assert!(!text.contains("bidirectional"));
}

#[tokio::test]
async fn elastic_admission_waits_for_install_and_rejects_a_stale_target() {
    let engine = mock_engine(|path, body| match path {
        "/elastic/status" => ok(json!({"id":"worker-a", "version":null, "paused":false})),
        "/elastic/install" if body["version_uid"] == "failed" => (500, json!({}), Duration::ZERO),
        _ => ok(json!({})),
    })
    .await;
    let router = start_router(&["--elastic", "--worker-urls", &engine.url]).await;
    let url = format!("{router}/admin/elastic");
    let auth = [("x-prime-admin-token", "test-secret")];
    let target = json!({"version_uid":"failed","weight_version":2,"init":{}});
    assert_eq!(
        call(Method::POST, &url, &[], target.clone()).await.0,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        call(Method::POST, &url, &auth, target.clone()).await.0,
        StatusCode::ACCEPTED
    );
    tokio::time::timeout(Duration::from_secs(5), async {
        while !engine
            .requests
            .lock()
            .unwrap()
            .iter()
            .any(|(path, _)| path == "/elastic/install")
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(
        call(Method::GET, &format!("{router}/engines"), &[], Value::Null)
            .await
            .1["engines"],
        json!([])
    );
    let replacement = json!({"version_uid":"replacement","weight_version":3,"init":{}});
    tokio::time::timeout(Duration::from_secs(5), async {
        while call(Method::POST, &url, &auth, replacement.clone()).await.1["installed"] != true {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(
        call(Method::POST, &url, &auth, target).await.0,
        StatusCode::CONFLICT
    );
    assert_eq!(
        call(Method::GET, &format!("{router}/engines"), &[], Value::Null)
            .await
            .1["engines"],
        json!([{"url":"worker-a","role":"worker"}])
    );
    let requests = engine.requests.lock().unwrap();
    let resumed: Vec<_> = requests
        .iter()
        .filter(|(path, _)| path == "/elastic/resume")
        .map(|(_, body)| &body["version_uid"])
        .collect();
    assert_eq!(resumed, [&json!("replacement")]);
}

#[tokio::test]
async fn elastic_join_uses_a_peer_at_the_same_version_after_router_restart() {
    let donor = mock_engine(|path, _| match path {
        "/elastic/status" => ok(json!({"id":"donor", "version":"v7", "paused":false})),
        _ => ok(json!({})),
    })
    .await;
    let joining = mock_engine(|path, _| match path {
        "/elastic/status" => ok(json!({"id":"new", "version":null, "paused":false})),
        _ => ok(json!({})),
    })
    .await;
    let router = start_router(&["--elastic", "--worker-urls", &donor.url, &joining.url]).await;
    for (version, peer) in [(7, true), (8, false)] {
        let target =
            json!({"version_uid":format!("v{version}"), "weight_version":version, "init":{}});
        tokio::time::timeout(Duration::from_secs(5), async {
            while call(
                Method::POST,
                &format!("{router}/admin/elastic"),
                &[("x-prime-admin-token", "test-secret")],
                target.clone(),
            )
            .await
            .1["installed"]
                != true
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        let requests = joining.requests.lock().unwrap();
        let (_, body) = requests
            .iter()
            .rev()
            .find(|(path, _)| path == "/elastic/install")
            .unwrap();
        assert_eq!(body["peer"], peer);
        assert_eq!(body["role"], "worker");
        assert_eq!(body["weight_version"], version);
    }
}
