//! Bidirectional KV transfer (vLLM NIXL `bidirectional_kv_xfer`): decode keeps a
//! finished turn's blocks and returns a handle to them in `kv_transfer_params`.
//! The router keeps the handle per session and gives it to the session's next
//! prefill, which reads the old KV from decode and computes only the new tokens.
//!
//! Prefill trusts the handle for the first `remote_num_tokens` positions of its
//! prompt without checking which tokens produced that KV. A handle is therefore
//! used only when the new prompt starts with exactly the covered tokens, under
//! the same model and cache salt. Decode frees the blocks after one read, so a
//! handle is removed when a turn starts and is never given out twice.

use std::hash::Hasher;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHasher};
use serde_json::{json, Value};

use crate::subs::Subs;

struct Handle {
    params: Value,
    covered: usize,
    fingerprint: u64,
    request_key: u64,
    stored_at: Instant,
}

pub struct Handles {
    ttl: Duration,
    max_sessions: usize,
    table: Mutex<Table>,
    counts: Counts,
}

#[derive(Default)]
struct Table {
    entries: FxHashMap<String, Handle>,
    /// The sub-agent sessions among `entries`, by the session they extend: finishing a session scans nothing.
    subs: Subs,
}

impl Table {
    fn remove(&mut self, session: &str) -> Option<Handle> {
        let handle = self.entries.remove(session)?;
        self.subs.remove(session);
        Some(handle)
    }
}

/// What happened to each token-in turn's lookup and each kept handle, for `/router/stats`.
#[derive(Default)]
struct Counts {
    used: AtomicU64,
    none: AtomicU64,
    expired: AtomicU64,
    mismatch: AtomicU64,
    kept: AtomicU64,
    not_kept: AtomicU64,
}

fn fingerprint(tokens: impl Iterator<Item = u32>, len: usize) -> u64 {
    let mut h = FxHasher::default();
    h.write_usize(len);
    for token in tokens {
        h.write_u32(token);
    }
    h.finish()
}

/// The inputs besides the token ids that change the KV of the same tokens: the
/// served model (a LoRA adapter) and the prefix-cache salt. Absent and null are the same.
pub fn request_key(model: Option<&str>, cache_salt: Option<&str>) -> u64 {
    let mut h = FxHasher::default();
    for field in [model, cache_salt] {
        match field.filter(|v| *v != "null") {
            Some(v) => {
                h.write_u8(1);
                h.write(v.as_bytes());
                h.write_u8(0xff);
            }
            None => h.write_u8(0),
        }
    }
    h.finish()
}

fn is_loopback_or_unset(host: &str) -> bool {
    matches!(host, "" | "localhost" | "0.0.0.0" | "::" | "::1" | "[::1]")
        || host.starts_with("127.")
}

/// The host of `http://host:port[/...]`, without IPv6 brackets.
fn url_host(url: &str) -> Option<&str> {
    let rest = url.split_once("://").map_or(url, |(_, rest)| rest);
    let authority = rest.split('/').next()?;
    if let Some(v6) = authority.strip_prefix('[') {
        return v6.split(']').next();
    }
    authority.split(':').next().filter(|h| !h.is_empty())
}

fn has_blocks(blocks: &Value) -> bool {
    blocks.as_array().is_some_and(|items| {
        items.iter().any(|item| match item {
            Value::Array(group) => !group.is_empty(),
            Value::Number(_) => true,
            _ => false,
        })
    })
}

impl Handles {
    /// `ttl` must stay below decode's `decoder_kv_blocks_ttl`, after which decode
    /// releases the blocks and a read would see reused memory.
    pub fn new(ttl: Duration, max_sessions: usize) -> Self {
        Self {
            ttl,
            max_sessions: max_sessions.max(1),
            table: Mutex::new(Table::default()),
            counts: Counts::default(),
        }
    }

    pub fn stats(&self) -> Value {
        let c = &self.counts;
        let turns: serde_json::Map<String, Value> = self
            .turns()
            .into_iter()
            .map(|(source, n)| (source.to_owned(), n.into()))
            .collect();
        json!({
            "live": self.len(),
            "turns": turns,
            "kept": c.kept.load(Ordering::Relaxed),
            "not_kept": c.not_kept.load(Ordering::Relaxed),
        })
    }

    /// Turns by where their prefill got the session's previous KV: `decode_blocks` read it back
    /// from decode, the others found no handle, an expired one, or one their prompt does not extend.
    pub fn turns(&self) -> [(&'static str, u64); 4] {
        let c = &self.counts;
        let get = |n: &AtomicU64| n.load(Ordering::Relaxed);
        [
            ("decode_blocks", get(&c.used)),
            ("none", get(&c.none)),
            ("expired", get(&c.expired)),
            ("prefix_mismatch", get(&c.mismatch)),
        ]
    }

    /// Remove the session's handle and return its prefill `kv_transfer_params` if it is
    /// live, was captured under `request_key`, and `prompt` extends exactly the tokens it covers.
    pub fn take(&self, session: &str, request_key: u64, prompt: &[u32]) -> Option<Value> {
        self.take_at(session, request_key, prompt, Instant::now())
    }

    fn take_at(
        &self,
        session: &str,
        request_key: u64,
        prompt: &[u32],
        now: Instant,
    ) -> Option<Value> {
        let Some(handle) = self.table.lock().remove(session) else {
            self.counts.none.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let counter = if now.saturating_duration_since(handle.stored_at) > self.ttl {
            &self.counts.expired
        } else if handle.request_key != request_key
            || prompt.len() <= handle.covered
            || fingerprint(prompt[..handle.covered].iter().copied(), handle.covered)
                != handle.fingerprint
        {
            &self.counts.mismatch
        } else {
            &self.counts.used
        };
        counter.fetch_add(1, Ordering::Relaxed);
        std::ptr::eq(counter, &self.counts.used).then(|| {
            let mut params = handle.params;
            params["do_remote_decode"] = json!(true);
            params["do_remote_prefill"] = json!(false);
            params
        })
    }

    pub fn remove(&self, session: &str) {
        self.table.lock().remove(session);
    }

    /// Drop the handles of a finished session and of its sub-agent sessions (`<session>:<agent>`).
    pub fn finish(&self, session: &str) {
        let mut table = self.table.lock();
        table.remove(session);
        for sub in table.subs.take(session) {
            table.entries.remove(&*sub);
        }
    }

    pub fn len(&self) -> usize {
        self.table.lock().entries.len()
    }

    pub fn is_full(&self) -> bool {
        self.len() >= self.max_sessions
    }

    /// Keep the handle in decode's `kv_transfer_params` for the session's next turn.
    /// It covers `remote_num_tokens` of the turn's prompt and completion. A loopback
    /// `remote_host` is replaced by the host the router reached decode on. Returns
    /// false when there is no usable handle or the cache is full of live handles.
    pub fn put(
        &self,
        session: &str,
        request_key: u64,
        params: &Value,
        decode_url: &str,
        prompt: &[u32],
        completion: &[u32],
    ) -> bool {
        let kept = self.put_at(
            session,
            request_key,
            params,
            decode_url,
            prompt,
            completion,
            Instant::now(),
        );
        let counter = if kept {
            &self.counts.kept
        } else {
            &self.counts.not_kept
        };
        counter.fetch_add(1, Ordering::Relaxed);
        kept
    }

    #[allow(clippy::too_many_arguments)]
    fn put_at(
        &self,
        session: &str,
        request_key: u64,
        params: &Value,
        decode_url: &str,
        prompt: &[u32],
        completion: &[u32],
        now: Instant,
    ) -> bool {
        let Some(obj) = params.as_object() else {
            return false;
        };
        if !obj
            .get("do_remote_decode")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || !obj.get("remote_block_ids").is_some_and(has_blocks)
            || ["remote_engine_id", "remote_request_id", "remote_port"]
                .iter()
                .any(|key| obj.get(*key).is_none_or(Value::is_null))
        {
            return false;
        }
        let Some(covered) = obj
            .get("remote_num_tokens")
            .and_then(Value::as_u64)
            .map(|n| n as usize)
        else {
            return false;
        };
        if covered == 0 || covered > prompt.len() + completion.len() {
            return false;
        }
        let tokens = prompt.iter().chain(completion).copied().take(covered);
        let mut params = params.clone();
        let reported = obj.get("remote_host").and_then(Value::as_str).unwrap_or("");
        if is_loopback_or_unset(reported) {
            let Some(host) = url_host(decode_url) else {
                return false;
            };
            params["remote_host"] = json!(host);
        }
        let handle = Handle {
            params,
            covered,
            fingerprint: fingerprint(tokens, covered),
            request_key,
            stored_at: now,
        };
        let mut table = self.table.lock();
        let Table { entries, subs } = &mut *table;
        if entries.len() >= self.max_sessions && !entries.contains_key(session) {
            let ttl = self.ttl;
            entries.retain(|id, h| {
                let live = now.saturating_duration_since(h.stored_at) <= ttl;
                if !live {
                    subs.remove(id);
                }
                live
            });
            if entries.len() >= self.max_sessions {
                return false;
            }
        }
        entries.insert(session.to_owned(), handle);
        subs.add(session);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(host: &str, covered: u64) -> Value {
        json!({
            "do_remote_prefill": false,
            "do_remote_decode": true,
            "remote_block_ids": [[1, 2, 3], [], [7]],
            "remote_engine_id": "engine-d0",
            "remote_request_id": "req-1",
            "remote_host": host,
            "remote_port": 5600,
            "remote_num_tokens": covered,
        })
    }

    const KEY: u64 = 7;

    fn cached(handles: &Handles, session: &str) -> bool {
        handles.put(
            session,
            KEY,
            &params("10.0.0.2", 5),
            "http://d:1",
            &[1, 2, 3],
            &[4, 5, 6],
        )
    }

    #[test]
    fn a_handle_is_used_once() {
        let handles = Handles::new(Duration::from_secs(450), 16);
        assert!(cached(&handles, "s"));
        let prefill = handles.take("s", KEY, &[1, 2, 3, 4, 5, 9]).unwrap();
        assert_eq!(prefill["do_remote_decode"], true);
        assert_eq!(prefill["do_remote_prefill"], false);
        assert_eq!(prefill["remote_block_ids"], json!([[1, 2, 3], [], [7]]));
        assert!(handles.take("s", KEY, &[1, 2, 3, 4, 5, 9]).is_none());
    }

    #[test]
    fn a_handle_needs_the_exact_prefix_model_and_salt() {
        let handles = Handles::new(Duration::from_secs(450), 16);
        for (key, prompt) in [
            (KEY, &[1, 2, 9, 4, 5, 6][..]),
            (KEY, &[1, 2, 3, 4, 5]),
            (KEY, &[1, 2, 3]),
            (KEY + 1, &[1, 2, 3, 4, 5, 6]),
        ] {
            assert!(cached(&handles, "s"));
            assert!(handles.take("s", key, prompt).is_none(), "{key} {prompt:?}");
            assert_eq!(handles.len(), 0, "a rejected handle is dropped too");
        }
    }

    #[test]
    fn stats_count_each_lookup_by_outcome() {
        let handles = Handles::new(Duration::from_secs(10), 16);
        assert!(cached(&handles, "s"));
        assert!(handles.take("s", KEY, &[1, 2, 3, 4, 5, 9]).is_some());
        assert!(handles.take("s", KEY, &[1, 2, 3, 4, 5, 9]).is_none());
        assert!(cached(&handles, "s"));
        assert!(handles.take("s", KEY + 1, &[1, 2, 3, 4, 5, 9]).is_none());
        let t0 = Instant::now();
        assert!(handles.put_at(
            "s",
            KEY,
            &params("h", 5),
            "http://d:1",
            &[1, 2, 3],
            &[4, 5],
            t0
        ));
        assert!(handles
            .take_at("s", KEY, &[1, 2, 3, 4, 5, 6], t0 + Duration::from_secs(11))
            .is_none());
        assert_eq!(
            handles.stats(),
            json!({
                "live": 0,
                "turns": {"decode_blocks": 1, "none": 1, "expired": 1, "prefix_mismatch": 1},
                "kept": 2,
                "not_kept": 0,
            })
        );
    }

    #[test]
    fn finishing_a_session_drops_its_sub_agent_handles() {
        let handles = Handles::new(Duration::from_secs(10), 16);
        for session in ["t", "t:a", "t:b", "tx:a", "u"] {
            assert!(cached(&handles, session));
        }
        handles.finish("t");
        let mut left: Vec<String> = handles.table.lock().entries.keys().cloned().collect();
        left.sort();
        assert_eq!(left, ["tx:a", "u"]);
    }

    #[test]
    fn a_used_or_expired_sub_agent_handle_is_not_finished_again() {
        let handles = Handles::new(Duration::from_secs(10), 3);
        let t0 = Instant::now();
        let put = |s: &str, t: u64| {
            handles.put_at(
                s,
                KEY,
                &params("h", 2),
                "http://d:1",
                &[1, 2],
                &[],
                t0 + Duration::from_secs(t),
            )
        };
        assert!(put("t:old", 0));
        assert!(put("t:used", 5));
        assert!(put("t:a:b", 5));
        assert!(put("u", 11), "the expired handle of t:old makes room");
        assert!(handles.take("t:used", KEY, &[1, 2, 3]).is_some());
        handles.remove("t:never");
        handles.finish("t:a");
        assert_eq!(handles.len(), 1);
        handles.finish("t");
        handles.finish("u");
        assert_eq!(handles.len(), 0);
        assert!(handles.table.lock().subs.is_empty());
    }

    #[test]
    fn request_key_covers_model_and_cache_salt() {
        let base = request_key(Some("\"m\""), Some("\"v1\""));
        assert_ne!(base, request_key(Some("\"m\""), Some("\"v2\"")));
        assert_ne!(base, request_key(Some("\"lora\""), Some("\"v1\"")));
        assert_eq!(
            request_key(None, None),
            request_key(Some("null"), Some("null"))
        );
        assert_ne!(
            request_key(Some("\"x\""), None),
            request_key(None, Some("\"x\""))
        );
    }

    #[test]
    fn expired_handles_are_dropped() {
        let handles = Handles::new(Duration::from_secs(10), 16);
        let t0 = Instant::now();
        assert!(handles.put_at(
            "s",
            KEY,
            &params("h", 5),
            "http://d:1",
            &[1, 2, 3],
            &[4, 5],
            t0
        ));
        assert!(handles
            .take_at("s", KEY, &[1, 2, 3, 4, 5, 6], t0 + Duration::from_secs(11))
            .is_none());
    }

    #[test]
    fn a_full_cache_evicts_expired_handles_then_refuses() {
        let handles = Handles::new(Duration::from_secs(10), 2);
        let t0 = Instant::now();
        let put = |s: &str, t: u64| {
            handles.put_at(
                s,
                KEY,
                &params("h", 2),
                "http://d:1",
                &[1, 2],
                &[],
                t0 + Duration::from_secs(t),
            )
        };
        assert!(put("a", 0));
        assert!(put("b", 5));
        assert!(put("c", 11), "the expired handle of a makes room");
        assert!(!put("d", 12), "live handles are not evicted");
        assert!(put("b", 12), "a session may replace its own handle");
    }

    #[test]
    fn only_retained_blocks_make_a_handle() {
        let handles = Handles::new(Duration::from_secs(10), 16);
        let put = |p: &Value| handles.put("s", KEY, p, "http://d:1", &[1, 2, 3], &[4, 5, 6]);
        let mut p = params("h", 5);
        p["do_remote_decode"] = json!(false);
        assert!(!put(&p));
        let mut p = params("h", 5);
        p["remote_block_ids"] = json!([[], []]);
        assert!(!put(&p));
        let mut p = params("h", 5);
        p["remote_engine_id"] = Value::Null;
        assert!(!put(&p));
        assert!(!put(&params("h", 0)));
        assert!(!put(&params("h", 7)), "more tokens than the router saw");
        let mut p = params("h", 5);
        p["remote_block_ids"] = json!([4, 5]);
        assert!(put(&p));
    }

    #[test]
    fn a_loopback_host_becomes_decode_host() {
        let host = |reported: &str, url: &str| {
            let handles = Handles::new(Duration::from_secs(10), 16);
            assert!(handles.put("s", KEY, &params(reported, 2), url, &[1, 2], &[3]));
            handles.take("s", KEY, &[1, 2, 3]).unwrap()["remote_host"].clone()
        };
        assert_eq!(host("localhost", "http://decode-3:8102"), "decode-3");
        assert_eq!(host("127.0.0.1", "http://10.1.2.3:8100"), "10.1.2.3");
        assert_eq!(host("", "http://[fd00::5]:8100"), "fd00::5");
        assert_eq!(host("192.168.7.9", "http://decode-3:8102"), "192.168.7.9");
    }
}
