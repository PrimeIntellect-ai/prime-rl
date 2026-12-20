//! Prometheus metrics. They keep the names and meaning of vllm-router's, so dashboards and
//! alerts built on vllm-router read prl-router unchanged.

use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use hyper::{Method, StatusCode};
use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use crate::handles::Handles;
use crate::policy::Pool;

/// Route labels. Every other inference path counts as `other`, so a client cannot add series.
const ROUTES: [&str; 8] = [
    "/v1/chat/completions",
    "/v1/completions",
    "/inference/v1/generate",
    "/v1/responses",
    "/v1/messages",
    "/v1/embeddings",
    "/v1/models",
    "other",
];

/// Upper bounds in seconds. A turn waits from milliseconds (a cache hit) to many minutes (a long rollout).
const BUCKETS: [f64; 16] = [
    0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1800.0,
    3600.0,
];

#[derive(Default)]
struct Histogram {
    /// Observations per bucket, not cumulative; the last slot is above the largest bound.
    buckets: [AtomicU64; BUCKETS.len() + 1],
    sum_micros: AtomicU64,
}

impl Histogram {
    fn observe(&self, elapsed: Duration) {
        let secs = elapsed.as_secs_f64();
        let slot = BUCKETS
            .iter()
            .position(|&le| secs <= le)
            .unwrap_or(BUCKETS.len());
        self.buckets[slot].fetch_add(1, Ordering::Relaxed);
        self.sum_micros
            .fetch_add(elapsed.as_micros() as u64, Ordering::Relaxed);
    }
}

#[derive(Default)]
pub struct Metrics {
    requests: [AtomicU64; ROUTES.len()],
    durations: [Histogram; ROUTES.len()],
    /// Failed requests by route and status. Failures are rare, so a lock costs nothing.
    errors: Mutex<FxHashMap<(usize, u16), u64>>,
}

/// The route label of an inference request, or `None` for the router's own endpoints.
pub fn route(method: &Method, path: &str) -> Option<usize> {
    let own = path.starts_with("/admin/")
        || matches!(
            (method, path),
            (&Method::GET, "/health" | "/engines" | "/router/stats")
                | (&Method::POST, "/finish_session")
        );
    (!own).then(|| {
        ROUTES[..ROUTES.len() - 1]
            .iter()
            .position(|&r| r == path)
            .unwrap_or(ROUTES.len() - 1)
    })
}

impl Metrics {
    /// Count a finished request. The duration ends when the response head is ready: for a
    /// stream that is its first byte, as with vllm-router.
    pub fn record(&self, route: usize, status: StatusCode, elapsed: Duration) {
        self.requests[route].fetch_add(1, Ordering::Relaxed);
        self.durations[route].observe(elapsed);
        if status.is_client_error() || status.is_server_error() {
            *self
                .errors
                .lock()
                .entry((route, status.as_u16()))
                .or_default() += 1;
        }
    }

    pub fn render(&self, pools: &[std::sync::Arc<Pool>], handles: Option<&Handles>) -> String {
        let mut out = String::new();
        let load = |n: &AtomicU64| n.load(Ordering::Relaxed);

        out.push_str("# HELP vllm_router_requests_total Inference requests by route.\n");
        out.push_str("# TYPE vllm_router_requests_total counter\n");
        for (route, n) in ROUTES.iter().zip(&self.requests) {
            let _ = writeln!(
                out,
                "vllm_router_requests_total{{route=\"{route}\"}} {}",
                load(n)
            );
        }

        out.push_str("# HELP vllm_router_request_errors_total Inference requests answered with a 4xx or 5xx status.\n");
        out.push_str("# TYPE vllm_router_request_errors_total counter\n");
        let mut errors: Vec<_> = self.errors.lock().iter().map(|(&k, &n)| (k, n)).collect();
        errors.sort_unstable();
        for ((route, status), n) in errors {
            let _ = writeln!(
                out,
                "vllm_router_request_errors_total{{route=\"{}\",status=\"{status}\"}} {n}",
                ROUTES[route]
            );
        }

        out.push_str("# HELP vllm_router_generate_duration_seconds Time until the response head of an inference request.\n");
        out.push_str("# TYPE vllm_router_generate_duration_seconds histogram\n");
        for (route, histogram) in ROUTES.iter().zip(&self.durations) {
            let mut cumulative = 0;
            for (i, n) in histogram.buckets.iter().enumerate() {
                cumulative += load(n);
                let le = BUCKETS.get(i).map_or("+Inf".to_owned(), |b| b.to_string());
                let _ = writeln!(
                    out,
                    "vllm_router_generate_duration_seconds_bucket{{route=\"{route}\",le=\"{le}\"}} {cumulative}"
                );
            }
            let _ = writeln!(
                out,
                "vllm_router_generate_duration_seconds_sum{{route=\"{route}\"}} {}",
                load(&histogram.sum_micros) as f64 / 1e6
            );
            let _ = writeln!(
                out,
                "vllm_router_generate_duration_seconds_count{{route=\"{route}\"}} {cumulative}"
            );
        }

        let workers: Vec<_> = pools
            .iter()
            .flat_map(|pool| pool.workers.iter().map(move |w| (pool.role, w)))
            .collect();
        let labels = |role: &str, w: &crate::policy::Worker| match &w.dp_rank {
            Some(rank) => format!(
                "worker=\"{}\",role=\"{role}\",dp_rank=\"{}\"",
                w.base,
                rank.to_str().unwrap_or_default()
            ),
            None => format!("worker=\"{}\",role=\"{role}\"", w.base),
        };
        out.push_str("# HELP vllm_router_running_requests Requests in flight per worker.\n");
        out.push_str("# TYPE vllm_router_running_requests gauge\n");
        for (role, w) in &workers {
            let _ = writeln!(
                out,
                "vllm_router_running_requests{{{}}} {}",
                labels(role, w),
                w.inflight.load(Ordering::Relaxed)
            );
        }
        out.push_str("# HELP vllm_router_processed_requests_total Requests routed per worker.\n");
        out.push_str("# TYPE vllm_router_processed_requests_total counter\n");
        for (role, w) in &workers {
            let _ = writeln!(
                out,
                "vllm_router_processed_requests_total{{{}}} {}",
                labels(role, w),
                load(&w.processed)
            );
        }
        out.push_str("# HELP vllm_router_active_workers Workers the router routes to.\n");
        out.push_str("# TYPE vllm_router_active_workers gauge\n");
        let _ = writeln!(out, "vllm_router_active_workers {}", workers.len());

        if let Some(handles) = handles {
            out.push_str("# HELP vllm_router_pd_bidirectional_turns_total P/D turns by the source of the session's previous KV.\n");
            out.push_str("# TYPE vllm_router_pd_bidirectional_turns_total counter\n");
            for (source, n) in handles.turns() {
                let _ = writeln!(
                    out,
                    "vllm_router_pd_bidirectional_turns_total{{source=\"{source}\"}} {n}"
                );
            }
        }
        out
    }
}
