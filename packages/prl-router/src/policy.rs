//! Sticky least-loaded routing over one pool of workers.
//!
//! A session (the `x-session-id` header) is pinned to the worker that had the
//! fewest pinned sessions when it first arrived, so every turn of a rollout
//! reuses that worker's prefix cache. Ties go to the highest rendezvous hash of
//! the session and the worker. A request without a session goes to the worker
//! with the fewest requests in flight, ties round-robin, and pins nothing. A
//! worker that could not be reached gets no requests for `UNREACHABLE_FOR`, and
//! its sessions move to other workers with their next request. A
//! session is unpinned by `/finish_session` or after `ttl` without a request in
//! flight. Finishing a session also finishes its sub-sessions (`<session>:<agent>`),
//! which sub-agents of a recursive harness route by.

use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use hyper::header::HeaderValue;
use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHasher};

use crate::subs::Subs;

const SWEEP_INTERVAL: Duration = Duration::from_secs(60);
const UNREACHABLE_FOR: Duration = Duration::from_secs(30);

pub struct Worker {
    /// `http://host:port` of the engine process.
    pub base: String,
    pub dp_rank: Option<HeaderValue>,
    /// Requests routed to this worker that have not finished.
    pub inflight: AtomicU32,
    /// Requests routed to this worker.
    pub processed: AtomicU64,
}

struct Session {
    worker: u32,
    last: Instant,
    inflight: u32,
}

struct State {
    sessions: FxHashMap<Box<str>, Session>,
    /// Pinned sessions per worker: the load that placement balances.
    pinned: Vec<u32>,
    /// Per worker, until when it gets no requests because it could not be reached.
    avoided_until: Vec<Option<Instant>>,
    /// The pinned sessions' sub-sessions, by the session they extend: finishing a session scans nothing.
    subs: Subs,
    cursor: usize,
    last_sweep: Instant,
}

impl State {
    /// The workers that requests may go to: all of them when none can be reached.
    fn available(&self, now: Instant) -> Vec<usize> {
        let all = 0..self.avoided_until.len();
        let reachable: Vec<usize> = all
            .clone()
            .filter(|&w| self.avoided_until[w].is_none_or(|until| now >= until))
            .collect();
        if reachable.is_empty() {
            all.collect()
        } else {
            reachable
        }
    }
}

pub struct Pool {
    pub role: &'static str,
    pub workers: Vec<Worker>,
    state: Mutex<State>,
    ttl: Duration,
}

impl Pool {
    /// One worker per URL and data-parallel rank behind it.
    pub fn new(role: &'static str, urls: &[String], dp_size: u32, ttl: Duration) -> Self {
        let mut workers = Vec::new();
        for url in urls {
            for rank in 0..dp_size {
                workers.push(Worker {
                    base: url.trim_end_matches('/').to_string(),
                    dp_rank: (dp_size > 1).then(|| HeaderValue::from(rank)),
                    inflight: AtomicU32::new(0),
                    processed: AtomicU64::new(0),
                });
            }
        }
        let pinned = vec![0; workers.len()];
        let avoided_until = vec![None; workers.len()];
        Self {
            role,
            workers,
            state: Mutex::new(State {
                sessions: FxHashMap::default(),
                pinned,
                avoided_until,
                subs: Subs::default(),
                cursor: 0,
                last_sweep: Instant::now(),
            }),
            ttl,
        }
    }

    /// Pick a worker and hold it until the returned lease drops.
    pub fn acquire(self: &Arc<Self>, session: Option<&str>) -> Lease {
        let now = Instant::now();
        let mut state = self.state.lock();
        if now.saturating_duration_since(state.last_sweep) >= SWEEP_INTERVAL {
            self.sweep(&mut state, now);
        }
        let available = state.available(now);
        let worker = match session {
            None => {
                // One snapshot: leases drop outside the lock, so the counts can change between reads.
                let loads: Vec<u32> = self
                    .workers
                    .iter()
                    .map(|w| w.inflight.load(Ordering::Relaxed))
                    .collect();
                let least = available.iter().map(|&i| loads[i]).min().unwrap();
                let tied: Vec<usize> = available
                    .into_iter()
                    .filter(|&i| loads[i] == least)
                    .collect();
                let pick = tied[state.cursor % tied.len()];
                state.cursor = state.cursor.wrapping_add(1);
                pick
            }
            Some(id) => {
                let pinned = state.sessions.get(id).map(|entry| entry.worker as usize);
                if let Some(worker) = pinned.filter(|w| available.contains(w)) {
                    let entry = state.sessions.get_mut(id).unwrap();
                    entry.inflight += 1;
                    entry.last = now;
                    worker
                } else {
                    if let Some(unreachable) = pinned {
                        state.pinned[unreachable] -= 1;
                    }
                    let least = available.iter().map(|&w| state.pinned[w]).min().unwrap();
                    let worker = available
                        .into_iter()
                        .filter(|&w| state.pinned[w] == least)
                        .max_by_key(|&w| rendezvous(id, w))
                        .unwrap();
                    state.pinned[worker] += 1;
                    state.subs.add(id);
                    state.sessions.insert(
                        id.into(),
                        Session {
                            worker: worker as u32,
                            last: now,
                            inflight: 1,
                        },
                    );
                    worker
                }
            }
        };
        drop(state);
        let picked = &self.workers[worker];
        picked.inflight.fetch_add(1, Ordering::Relaxed);
        picked.processed.fetch_add(1, Ordering::Relaxed);
        Lease {
            pool: Arc::clone(self),
            worker,
            session: session.map(Box::from),
        }
    }

    pub fn finish(&self, session: &str) {
        let mut state = self.state.lock();
        let State {
            sessions,
            pinned,
            subs,
            ..
        } = &mut *state;
        if let Some(entry) = sessions.remove(session) {
            pinned[entry.worker as usize] -= 1;
            subs.remove(session);
        }
        for sub in subs.take(session) {
            if let Some(entry) = sessions.remove(&sub) {
                pinned[entry.worker as usize] -= 1;
            }
        }
    }

    /// Send no requests to the engine of `worker`, with all its data-parallel ranks, for a while.
    pub fn avoid(&self, worker: usize) {
        let until = Some(Instant::now() + UNREACHABLE_FOR);
        let mut state = self.state.lock();
        for (i, other) in self.workers.iter().enumerate() {
            if other.base == self.workers[worker].base {
                state.avoided_until[i] = until;
            }
        }
    }

    pub fn pinned(&self) -> Vec<u32> {
        self.state.lock().pinned.clone()
    }

    fn release(&self, worker: usize, session: Option<&str>) {
        self.workers[worker]
            .inflight
            .fetch_sub(1, Ordering::Relaxed);
        let Some(id) = session else { return };
        let mut state = self.state.lock();
        if let Some(entry) = state.sessions.get_mut(id) {
            if entry.worker as usize == worker {
                entry.inflight = entry.inflight.saturating_sub(1);
                entry.last = Instant::now();
            }
        }
    }

    fn sweep(&self, state: &mut State, now: Instant) {
        let State {
            sessions,
            pinned,
            subs,
            ..
        } = state;
        sessions.retain(|id, entry| {
            let keep = entry.inflight > 0 || now.saturating_duration_since(entry.last) < self.ttl;
            if !keep {
                pinned[entry.worker as usize] -= 1;
                subs.remove(id);
            }
            keep
        });
        state.last_sweep = now;
    }
}

fn rendezvous(session: &str, worker: usize) -> u64 {
    let mut hasher = FxHasher::default();
    session.hash(&mut hasher);
    worker.hash(&mut hasher);
    hasher.finish()
}

/// A request's hold on a worker: counts toward its in-flight requests and keeps
/// the session from expiring until dropped.
pub struct Lease {
    pool: Arc<Pool>,
    pub worker: usize,
    session: Option<Box<str>>,
}

impl Lease {
    pub fn worker(&self) -> &Worker {
        &self.pool.workers[self.worker]
    }

    /// Route around this worker's engine for a while: nothing answers at its address.
    pub fn avoid_worker(&self) {
        self.pool.avoid(self.worker);
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.pool.release(self.worker, self.session.as_deref());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool(n: usize) -> Arc<Pool> {
        let urls: Vec<String> = (0..n).map(|i| format!("http://w{i}:8000")).collect();
        Arc::new(Pool::new("worker", &urls, 1, Duration::from_secs(3600)))
    }

    #[test]
    fn sessions_stick_and_spread() {
        let pool = pool(4);
        let first: Vec<usize> = (0..8)
            .map(|i| pool.acquire(Some(&format!("s{i}"))).worker)
            .collect();
        assert_eq!(pool.pinned(), vec![2, 2, 2, 2]);
        for (i, worker) in first.iter().enumerate() {
            assert_eq!(pool.acquire(Some(&format!("s{i}"))).worker, *worker);
        }
        pool.finish("s0");
        assert_eq!(pool.pinned().iter().sum::<u32>(), 7);
        assert_eq!(pool.acquire(Some("new")).worker, first[0]);
    }

    #[test]
    fn stateless_requests_go_to_the_fewest_in_flight() {
        let pool = pool(3);
        let busy = pool.acquire(Some("s"));
        let a = pool.acquire(None);
        let b = pool.acquire(None);
        assert_eq!(
            [busy.worker, a.worker, b.worker]
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            3
        );
        drop(a);
        let c = pool.acquire(None);
        assert!(c.worker != busy.worker && c.worker != b.worker);
    }

    #[test]
    fn finishing_a_session_finishes_its_sub_sessions() {
        let pool = pool(2);
        for id in ["t", "t:a", "t:b", "tt", "u:a"] {
            drop(pool.acquire(Some(id)));
        }
        pool.finish("t");
        assert_eq!(pool.pinned().iter().sum::<u32>(), 2);
        pool.finish("u");
        assert_eq!(pool.pinned().iter().sum::<u32>(), 1);
        assert!(pool.state.lock().subs.is_empty());
    }

    #[test]
    fn finishing_a_sub_session_finishes_its_own_sub_sessions_only() {
        let pool = pool(2);
        let pinned = || pool.pinned().iter().sum::<u32>();
        for id in ["t", "t:a", "t:a:b", "t:c", "u", "u:a:b"] {
            drop(pool.acquire(Some(id)));
        }
        pool.finish("t:a");
        assert_eq!(pinned(), 4, "t:a and t:a:b");
        pool.finish("t");
        assert_eq!(pinned(), 2, "t and t:c");
        pool.finish("u:a");
        assert_eq!(pinned(), 1, "u:a:b, under a session that was never pinned");
        pool.finish("u");
        assert_eq!(pinned(), 0);
        assert!(pool.state.lock().subs.is_empty());
    }

    #[test]
    fn an_expired_sub_session_is_not_finished_again() {
        let pool = Arc::new(Pool::new(
            "worker",
            &["http://w:1".into(), "http://v:1".into()],
            1,
            Duration::ZERO,
        ));
        let pinned = || pool.pinned().iter().sum::<u32>();
        let _parent = pool.acquire(Some("t"));
        let _busy = pool.acquire(Some("t:busy"));
        drop(pool.acquire(Some("t:idle")));
        let now = Instant::now() + Duration::from_millis(1);
        pool.sweep(&mut pool.state.lock(), now);
        assert_eq!(pinned(), 2, "t:idle expired");
        pool.finish("t");
        assert_eq!(pinned(), 0);
        assert!(pool.state.lock().subs.is_empty());
    }

    #[test]
    fn sessions_leave_an_unreachable_engine() {
        let urls = ["http://dead:1".into(), "http://live:1".into()];
        let pool = Arc::new(Pool::new("worker", &urls, 2, Duration::from_secs(3600)));
        let held: Vec<Lease> = ["a", "b", "c:x", "d:x"]
            .map(|id| pool.acquire(Some(id)))
            .into();
        assert_eq!(pool.pinned(), vec![1, 1, 1, 1]);
        held.iter().find(|l| l.worker == 0).unwrap().avoid_worker();

        for id in ["a", "b", "c:x", "d:x", "new"] {
            assert!(pool.acquire(Some(id)).worker >= 2);
            assert!(pool.acquire(None).worker >= 2);
        }
        assert_eq!(pool.pinned()[..2], [0, 0]);
        // The leases on the dead engine do not count against the sessions' new workers.
        drop(held);
        assert!(pool.state.lock().sessions.values().all(|s| s.inflight == 0));

        // With nothing reachable, requests still go out, so that one finds an engine that came back.
        pool.avoid(2);
        pool.acquire(Some("a"));
        pool.state.lock().avoided_until = vec![Some(Instant::now()); 4];
        assert!(pool.acquire(Some("later")).worker < 2);

        // Sub-sessions that moved off the dead engine still finish with their parent.
        let before: u32 = pool.pinned().iter().sum();
        pool.finish("c");
        pool.finish("d");
        assert_eq!(pool.pinned().iter().sum::<u32>(), before - 2);
        assert!(pool.state.lock().subs.is_empty());
    }

    #[test]
    fn idle_sessions_expire_but_inflight_ones_do_not() {
        let pool = Arc::new(Pool::new(
            "worker",
            &["http://w:1".into(), "http://v:1".into()],
            1,
            Duration::ZERO,
        ));
        let held = pool.acquire(Some("busy"));
        drop(pool.acquire(Some("idle")));
        let now = Instant::now() + Duration::from_millis(1);
        pool.sweep(&mut pool.state.lock(), now);
        assert_eq!(pool.pinned().iter().sum::<u32>(), 1);
        assert_eq!(
            pool.workers[held.worker].inflight.load(Ordering::Relaxed),
            1
        );
    }
}
