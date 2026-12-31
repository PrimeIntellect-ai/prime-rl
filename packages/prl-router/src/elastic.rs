//! The router is the sole owner of engine membership. One reconciler serializes
//! policy barriers and joins. Requests acquire a snapshot on each HTTP turn.
use super::*;
use parking_lot::RwLock;
use serde::Deserialize;
use serde_json::{json as value, Value};
use std::collections::BTreeMap;

const TOKEN: &str = "x-prime-admin-token";

#[derive(Clone, Deserialize)]
struct Target {
    version_uid: String,
    weight_version: u64,
    init: Value,
}

#[derive(Default)]
struct State {
    target: Option<Target>,
    switching: bool,
    serving: Option<Arc<Router>>,
}

pub(super) struct Live {
    state: RwLock<State>,
    token: Option<HeaderValue>,
    client: Upstream,
    wake: tokio::sync::Notify,
}

#[derive(Clone)]
struct Member {
    role: &'static str,
    base: String,
    id: String,
    current: bool,
    peer: bool,
    group: (std::net::IpAddr, &'static str),
    ports: usize,
}

impl Live {
    pub fn start(args: &Args, initial: Arc<Router>) -> Arc<Self> {
        let live = Arc::new(Self {
            state: RwLock::new(State {
                target: None,
                switching: false,
                serving: (!args.elastic).then_some(initial),
            }),
            token: args.elastic.then(|| {
                std::env::var("PRIME_RL_ADMIN_TOKEN")
                    .ok()
                    .filter(|s| !s.is_empty())
                    .and_then(|s| s.parse().ok())
                    .expect("elastic routing requires PRIME_RL_ADMIN_TOKEN")
            }),
            client: Upstream::default(),
            wake: Default::default(),
        });
        if args.elastic {
            tokio::spawn(live.clone().run(args.clone()));
        }
        live
    }

    pub async fn handle(
        &self,
        req: Request<Incoming>,
        metrics_only: bool,
    ) -> Result<Resp, Infallible> {
        let path = req.uri().path();
        if let Some(token) = &self.token {
            if !metrics_only && path == "/admin/elastic" {
                if req.method() != Method::POST || req.headers().get(TOKEN) != Some(token) {
                    return Ok(text(StatusCode::UNAUTHORIZED, "admin token required"));
                }
                let body = match collect_bounded(req.into_body()).await {
                    Ok(b) => b,
                    Err(e) => return Ok(e),
                };
                let Ok(target) = serde_json::from_slice::<Target>(&body) else {
                    return Ok(text(StatusCode::BAD_REQUEST, "invalid policy"));
                };
                return Ok(self.offer(target));
            }
        }
        let mut current = self.state.read().serving.clone();
        // Let in-flight rollouts survive the global pause, including on a keep-alive socket.
        if !metrics_only
            && req.method() == Method::POST
            && !path.starts_with("/admin/")
            && path != "/finish_session"
        {
            for _ in 0..1200 {
                if current.is_some() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
                current = self.state.read().serving.clone();
            }
        }
        match current {
            Some(router) if metrics_only => Ok(router.metrics_response()),
            Some(router) => router.handle(req).await,
            None if path == "/admin/metrics" && !self.state.read().switching => {
                Ok(json(StatusCode::OK, br#"{"results":[]}"#.to_vec()))
            }
            None if path == "/engines" => Ok(json(StatusCode::OK, br#"{"engines":[]}"#.to_vec())),
            None => Ok(text(StatusCode::SERVICE_UNAVAILABLE, "no admitted engines")),
        }
    }

    fn offer(&self, target: Target) -> Resp {
        let mut state = self.state.write();
        if target.version_uid.is_empty() || !target.init.is_object() {
            return text(StatusCode::BAD_REQUEST, "invalid policy");
        }
        if let Some(old) = &state.target {
            if old.weight_version > target.weight_version {
                return text(StatusCode::CONFLICT, "stale policy");
            }
            if old.version_uid == target.version_uid {
                return json(
                    StatusCode::OK,
                    serde_json::to_vec(&value!({"installed":state.serving.is_some()})).unwrap(),
                );
            }
        }
        state.switching = state.serving.is_some();
        state.serving = None;
        state.target = Some(target);
        self.wake.notify_one();
        json(StatusCode::ACCEPTED, br#"{"installed":false}"#.to_vec())
    }

    async fn rpc(&self, base: &str, action: &str, body: Option<Value>) -> Option<Value> {
        let limit = match action {
            "status" => 3,
            "install" => 720,
            _ => 60,
        };
        let call = async {
            let request = Request::builder()
                .method(if body.is_some() {
                    Method::POST
                } else {
                    Method::GET
                })
                .uri(format!("{base}/elastic/{action}"))
                .header(TOKEN, self.token.as_ref()?)
                .header(CONTENT_TYPE, "application/json")
                .body(ReqBody::Full(Full::new(Bytes::from(
                    body.map(|b| b.to_string()).unwrap_or_default(),
                ))))
                .ok()?;
            let response = self.client.request(request).await.ok()?;
            if !response.status().is_success() {
                return None;
            }
            let bytes = response.into_body().collect().await.ok()?.to_bytes();
            serde_json::from_slice(&bytes).ok()
        };
        let result = tokio::time::timeout(Duration::from_secs(limit), call)
            .await
            .ok()
            .flatten();
        if result.is_none() {
            eprintln!("elastic {action} failed on {base}");
        }
        result
    }

    async fn discover(&self, args: &Args, target: &Target) -> Vec<Member> {
        let mut urls = BTreeMap::new();
        for (role, services) in [
            ("worker", &args.worker_urls),
            ("prefill", &args.prefill_urls),
            ("decode", &args.decode_urls),
        ] {
            for service in services {
                let uri = service.parse::<Uri>().unwrap();
                let host = uri.host().unwrap().trim_matches(['[', ']']);
                let port = uri.port_u16().unwrap_or(80);
                let ports = services
                    .iter()
                    .filter(|url| url.parse::<Uri>().unwrap().host() == uri.host())
                    .count();
                if let Ok(Ok(addresses)) = tokio::time::timeout(
                    Duration::from_secs(3),
                    tokio::net::lookup_host((host, port)),
                )
                .await
                {
                    for addr in addresses {
                        urls.insert((role, format!("http://{addr}")), (addr.ip(), ports));
                    }
                };
            }
        }
        join_all(
            urls.into_iter()
                .map(|((role, base), (ip, ports))| async move {
                    let status = self.rpc(&base, "status", None).await?;
                    Some(Member {
                        role,
                        base,
                        group: (ip, role),
                        ports,
                        id: status["id"].as_str()?.to_owned(),
                        peer: false,
                        current: status["version"] == target.version_uid
                            && status["paused"] == false,
                    })
                }),
        )
        .await
        .into_iter()
        .flatten()
        .collect()
    }

    // Each rank server in a DP group must take part in the same update.
    fn complete_groups(mut members: Vec<Member>) -> Vec<Member> {
        let mut counts = BTreeMap::new();
        for member in &members {
            *counts.entry(member.group).or_insert(0usize) += 1;
        }
        members.retain(|m| counts[&m.group] == m.ports);
        members
    }

    async fn phase(&self, members: Vec<Member>, target: &Target, action: &str) -> Vec<Member> {
        let results = join_all(members.into_iter().map(|member| async move {
            if !member.current {
                let body = value!({
                    "version_uid": target.version_uid,
                    "weight_version": target.weight_version,
                    "init": target.init,
                    "id": member.id,
                    "peer": member.peer,
                    "role": member.role,
                });
                self.rpc(&member.base, action, Some(body)).await?;
            }
            Some(member)
        }))
        .await;
        Self::complete_groups(results.into_iter().flatten().collect())
    }

    async fn run(self: Arc<Self>, args: Args) {
        let mut previous: Option<Arc<Router>> = None;
        loop {
            tokio::select! {_=self.wake.notified()=>{},_=tokio::time::sleep(Duration::from_secs(2))=>{}}
            let Some(target) = self.state.read().target.clone() else {
                continue;
            };
            let mut members = Self::complete_groups(self.discover(&args, &target).await);
            // On router restart, a live group can already be serving the target.
            // Its trainer publication may have been retired long ago.
            let serving = self.state.read().serving.is_some();
            let donors: std::collections::BTreeSet<_> = members
                .iter()
                .filter(|m| m.current)
                .map(|m| m.role)
                .collect();
            for member in &mut members {
                member.peer = serving || donors.contains(member.role);
            }
            let (prefill, rest) = members.into_iter().partition(|m| m.role == "prefill");
            let mut paused = self.phase(prefill, &target, "pause").await;
            paused.extend(self.phase(rest, &target, "pause").await);
            // Abandon obsolete joins. The worker serializes retries and drains
            // donor leases before allowing the next mutation.
            let installed = tokio::select! {
                biased;
                _ = self.wake.notified() => continue,
                installed = self.phase(paused, &target, "install") => installed,
            };
            if self
                .state
                .read()
                .target
                .as_ref()
                .is_none_or(|t| t.version_uid != target.version_uid)
            {
                continue;
            }
            let ready = self.phase(installed, &target, "resume").await;
            let mut state = self.state.write();
            if state
                .target
                .as_ref()
                .is_none_or(|t| t.version_uid != target.version_uid)
            {
                continue;
            }
            state.switching = false;
            if previous.is_none() && ready.is_empty() {
                continue;
            }
            let same = previous.as_ref().is_some_and(|r| {
                r.engines.len() == ready.len()
                    && r.engines
                        .iter()
                        .zip(&ready)
                        .all(|(e, m)| e.base == m.base && e.id == m.id)
            });
            if !same {
                let urls = |role: &str| {
                    ready
                        .iter()
                        .filter(|m| m.role == role)
                        .map(|m| m.base.clone())
                        .collect()
                };
                let snapshot = Args {
                    worker_urls: urls("worker"),
                    prefill_urls: urls("prefill"),
                    decode_urls: urls("decode"),
                    ..args.clone()
                };
                previous = Router::new(&snapshot).ok().map(|mut router| {
                    if let Some(old) = &previous {
                        for (new, old) in router.pools.iter().zip(&old.pools) {
                            new.inherit(old);
                        }
                    }
                    for (e, m) in router.engines.iter_mut().zip(&ready) {
                        e.id.clone_from(&m.id);
                    }
                    Arc::new(router)
                });
                eprintln!(
                    "elastic v{} ready workers={} prefill={} decode={}",
                    target.weight_version,
                    snapshot.worker_urls.len(),
                    snapshot.prefill_urls.len(),
                    snapshot.decode_urls.len()
                );
            }
            state.serving = previous.clone();
        }
    }
}
