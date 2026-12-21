//! The sub-sessions of each session, so that finishing a session finds them without scanning every session.
//!
//! A sub-agent of a recursive harness routes by `<session>:<agent>`, and its own sub-agents by
//! `<session>:<agent>:<agent>`. A session's sub-sessions are the ids that extend it by a `:` and more: `t:a` and
//! `t:a:b` are sub-sessions of `t`, `t:a:b` is one of `t:a`, and `tt` is none of `t`. Each sub-session is kept under
//! every session it extends, so a table adds and removes one entry per `:` in an id and nothing for an id without one.

use rustc_hash::{FxHashMap, FxHashSet};

#[derive(Default)]
pub struct Subs {
    under: FxHashMap<Box<str>, FxHashSet<Box<str>>>,
}

/// The sessions `id` is a sub-session of: its prefixes that end before a `:`.
fn parents(id: &str) -> impl Iterator<Item = &str> {
    id.match_indices(':').map(|(at, _)| &id[..at])
}

impl Subs {
    /// Note `id`, a session its table now holds. Noting an id twice is the same as once.
    pub fn add(&mut self, id: &str) {
        for parent in parents(id) {
            match self.under.get_mut(parent) {
                Some(subs) => {
                    if !subs.contains(id) {
                        subs.insert(id.into());
                    }
                }
                None => {
                    self.under
                        .insert(parent.into(), FxHashSet::from_iter([id.into()]));
                }
            }
        }
    }

    /// Forget `id`, a session its table no longer holds.
    pub fn remove(&mut self, id: &str) {
        for parent in parents(id) {
            self.forget(parent, id);
        }
    }

    /// Forget and return the sub-sessions of `session`.
    pub fn take(&mut self, session: &str) -> Vec<Box<str>> {
        let Some(subs) = self.under.remove(session) else {
            return Vec::new();
        };
        for id in &subs {
            for parent in parents(id) {
                if parent != session {
                    self.forget(parent, id);
                }
            }
        }
        subs.into_iter().collect()
    }

    fn forget(&mut self, parent: &str, id: &str) {
        if let Some(subs) = self.under.get_mut(parent) {
            subs.remove(id);
            if subs.is_empty() {
                self.under.remove(parent);
            }
        }
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.under.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn taken(subs: &mut Subs, session: &str) -> Vec<String> {
        let mut ids: Vec<String> = subs.take(session).into_iter().map(String::from).collect();
        ids.sort();
        ids
    }

    #[test]
    fn a_sessions_sub_sessions_are_the_ids_that_extend_it_by_a_colon() {
        let mut subs = Subs::default();
        for id in ["t", "t:a", "t:a:b", "t:c", "tt", "tt:a", "u:a"] {
            subs.add(id);
        }
        assert_eq!(taken(&mut subs, "t"), ["t:a", "t:a:b", "t:c"]);
        assert_eq!(
            taken(&mut subs, "t:a"),
            [""; 0],
            "taken with the session above it"
        );
        assert_eq!(taken(&mut subs, "tt"), ["tt:a"]);
        assert_eq!(taken(&mut subs, "u"), ["u:a"]);
        assert!(subs.is_empty());
    }

    #[test]
    fn a_removed_sub_session_is_no_longer_found() {
        let mut subs = Subs::default();
        for id in ["t:a", "t:a:b", "t:a", "plain"] {
            subs.add(id);
        }
        subs.remove("t:a:b");
        subs.remove("plain");
        subs.remove("never:added");
        assert_eq!(taken(&mut subs, "t:a"), [""; 0]);
        assert_eq!(taken(&mut subs, "t"), ["t:a"]);
        assert!(subs.is_empty());
    }

    /// The scan the index replaces: every id that extends `session` by a `:` and more.
    fn scanned(ids: &[String], session: &str) -> Vec<String> {
        let mut found: Vec<String> = ids
            .iter()
            .filter(|id| {
                id.strip_prefix(session)
                    .is_some_and(|rest| rest.starts_with(':'))
            })
            .cloned()
            .collect();
        found.sort();
        found.dedup();
        found
    }

    #[test]
    fn taking_finds_what_a_scan_of_every_id_finds() {
        // Ids over a small alphabet, so that prefixes, empty segments and repeated ids all occur.
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for _ in 0..200 {
            let mut ids: Vec<String> = (0..next(40))
                .map(|_| {
                    (0..1 + next(6))
                        .map(|_| [":", "a", "b", "ab"][next(4) as usize])
                        .collect()
                })
                .collect();
            let mut subs = Subs::default();
            for id in &ids {
                subs.add(id);
            }
            for _ in 0..next(10) {
                if ids.is_empty() {
                    break;
                }
                let gone = ids.swap_remove(next(ids.len() as u64) as usize);
                ids.retain(|id| *id != gone);
                subs.remove(&gone);
            }
            while let Some(session) = ids.first().cloned() {
                assert_eq!(
                    taken(&mut subs, &session),
                    scanned(&ids, &session),
                    "{session:?} of {ids:?}"
                );
                ids.retain(|id| {
                    *id != session
                        && !id
                            .strip_prefix(session.as_str())
                            .is_some_and(|rest| rest.starts_with(':'))
                });
                subs.remove(&session);
            }
            assert!(subs.is_empty());
        }
    }
}
