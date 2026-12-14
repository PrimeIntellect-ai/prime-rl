//! Sticky least-loaded routing over one pool of workers.
//!
//! A session (the `x-session-id` header) is pinned to the worker that had the
//! fewest pinned sessions when it first arrived, so every turn of a rollout
//! reuses that worker's prefix cache. Ties go to the highest rendezvous hash of
//! the session and the worker. A request without a session goes to the least
//! loaded worker, ties round-robin, and pins nothing. A session is unpinned by
//! `/finish_session` or after `ttl` without a request in flight.

use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use hyper::header::HeaderValue;
use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHasher};

const SWEEP_INTERVAL: Duration = Duration::from_secs(60);

pub struct Worker {
    /// `http://host:port` of the engine process.
    pub base: String,
    pub dp_rank: Option<HeaderValue>,
    /// Requests routed to this worker that have not finished.
    pub inflight: AtomicU32,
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
    cursor: usize,
    last_sweep: Instant,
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
                });
            }
        }
        let pinned = vec![0; workers.len()];
        Self {
            role,
            workers,
            state: Mutex::new(State {
                sessions: FxHashMap::default(),
                pinned,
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
        if now.duration_since(state.last_sweep) >= SWEEP_INTERVAL {
            self.sweep(&mut state, now);
        }
        let worker = match session {
            None => {
                let least = *state.pinned.iter().min().unwrap();
                let tied = state.pinned.iter().filter(|&&n| n == least).count();
                let pick = state.cursor % tied;
                state.cursor = state.cursor.wrapping_add(1);
                state
                    .pinned
                    .iter()
                    .enumerate()
                    .filter(|(_, &n)| n == least)
                    .nth(pick)
                    .unwrap()
                    .0
            }
            Some(id) => {
                if let Some(entry) = state.sessions.get_mut(id) {
                    entry.inflight += 1;
                    entry.last = now;
                    entry.worker as usize
                } else {
                    let least = *state.pinned.iter().min().unwrap();
                    let worker = (0..state.pinned.len())
                        .filter(|&w| state.pinned[w] == least)
                        .max_by_key(|&w| rendezvous(id, w))
                        .unwrap();
                    state.pinned[worker] += 1;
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
        self.workers[worker]
            .inflight
            .fetch_add(1, Ordering::Relaxed);
        Lease {
            pool: Arc::clone(self),
            worker,
            session: session.map(Box::from),
        }
    }

    pub fn finish(&self, session: &str) {
        let mut state = self.state.lock();
        if let Some(entry) = state.sessions.remove(session) {
            state.pinned[entry.worker as usize] -= 1;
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
            sessions, pinned, ..
        } = state;
        sessions.retain(|_, entry| {
            let keep = entry.inflight > 0 || now.duration_since(entry.last) < self.ttl;
            if !keep {
                pinned[entry.worker as usize] -= 1;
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
    fn stateless_requests_round_robin_over_least_loaded() {
        let pool = pool(3);
        let pinned = pool.acquire(Some("s")).worker;
        let picks: Vec<usize> = (0..4).map(|_| pool.acquire(None).worker).collect();
        assert!(!picks.contains(&pinned));
        assert_ne!(picks[0], picks[1]);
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
