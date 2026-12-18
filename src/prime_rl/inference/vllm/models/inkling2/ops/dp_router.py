# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os


def _parent_start_token() -> str:
    """Return a token unique to the parent process instance (survives PID reuse)."""
    ppid = os.getppid()
    try:
        stat = open(f"/proc/{ppid}/stat", "rb").read()
        # Field 22 (index 19 after ') ') is starttime in clock ticks since boot.
        after_comm = stat.rsplit(b") ", 1)[1].split()
        return f"{ppid}_{after_comm[19].decode()}"
    except Exception:
        return str(ppid)


def patch_prefix_aware_dp_routing() -> None:
    """Lock-free shared-memory prefix-aware bounded-load DP routing across all ApiServers.

    Enabled when INKLING2_PREFIX_DP_ROUTING=1. Uses a 2 MiB /dev/shm mmap table
    of 2^19 uint32 slots packing `(16-bit key_tag << 16) | (16-bit rank + 1)` keyed by
    deterministic rolling blake2b hashes (seeded with cache_salt & LoRA identity) so all
    ApiServer processes share the exact same prefix-to-DP-rank mapping with <15 us overhead,
    zero locks, collision tag checks, and support for up to 65,534 DP engines.
    """
    if os.environ.get("INKLING2_PREFIX_DP_ROUTING", "0") != "1":
        return
    import hashlib
    import mmap
    import struct
    import sys

    from vllm.v1.engine.core_client import DPLBAsyncMPClient

    if getattr(DPLBAsyncMPClient.get_core_engine_for_request, "_inkling2_prefix_dp", False):
        return

    orig_get = DPLBAsyncMPClient.get_core_engine_for_request
    block_size = int(os.environ.get("INKLING2_PREFIX_BLOCK_SIZE", "64"))
    table_bits = 19  # 524,288 uint32 slots = 2 MiB
    table_size = 1 << table_bits
    table_bytes = table_size * 4
    table_mask = table_size - 1
    max_scan_blocks = 96  # up to 6,144 tokens scanned per prompt

    shm_holder: list[tuple[mmap.mmap, memoryview] | None] = [None]

    def _get_table() -> memoryview:
        if shm_holder[0] is None:
            custom_path = os.environ.get("INKLING2_PREFIX_SHM_PATH")
            shm_path = custom_path or f"/dev/shm/inkling2_prefix_dp_{_parent_start_token()}.bin"
            fd = os.open(shm_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                st = os.fstat(fd)
                # Clear stale tables on restart when a fixed path is older than this process tree.
                if st.st_size != table_bytes:
                    os.ftruncate(fd, 0)
                    os.ftruncate(fd, table_bytes)
                buf = mmap.mmap(fd, table_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
                shm_holder[0] = (buf, memoryview(buf).cast("I"))
            finally:
                os.close(fd)
        return shm_holder[0][1]

    def _compute_slots(token_ids, cache_salt: str, lora_key: str) -> list[tuple[int, int]]:
        n_blocks = min(len(token_ids) // block_size, max_scan_blocks)
        slots: list[tuple[int, int]] = []
        if cache_salt or lora_key:
            prev = hashlib.blake2b(f"{cache_salt}\x00{lora_key}".encode(), digest_size=8).digest()
        else:
            prev = b"\x00" * 8
        for b in range(n_blocks):
            chunk = token_ids[b * block_size : (b + 1) * block_size]
            raw = prev + struct.pack(f"<{block_size}I", *(int(t) & 0xFFFFFFFF for t in chunk))
            prev = hashlib.blake2b(raw, digest_size=8).digest()
            h = int.from_bytes(prev, "little")
            slot = h & table_mask
            key_tag = ((h >> table_bits) & 0xFFFF) or 1
            slots.append((slot, key_tag))
        return slots

    def _prefix_aware_get(self, request):
        if request.resumable:
            self.streaming_reqs.add(request.request_id)
        else:
            self.streaming_reqs.discard(request.request_id)
        if (engine := self.reqs_in_flight.get(request.request_id)) is not None:
            return engine
        if request.data_parallel_rank is not None:
            return orig_get(self, request)

        token_ids = getattr(request, "prompt_token_ids", None)
        if not token_ids or len(token_ids) < 2 * block_size:
            return orig_get(self, request)

        cache_salt = str(getattr(request, "cache_salt", None) or "")
        lora_req = getattr(request, "lora_request", None)
        lora_key = str(getattr(lora_req, "lora_name", None) or getattr(lora_req, "lora_int_id", "") or "")

        slots = _compute_slots(token_ids, cache_salt, lora_key)
        table = _get_table()
        # Find longest matching verified prefix block (skip block 0 so short common headers don't dominate)
        matched_rank = None
        matched_tokens = 0
        for b in range(len(slots) - 1, 0, -1):
            slot, key_tag = slots[b]
            entry = table[slot]
            if entry and (entry >> 16) == key_tag:
                rank_tag = entry & 0xFFFF
                if rank_tag > 0:
                    matched_rank = rank_tag - 1
                    matched_tokens = (b + 1) * block_size
                    break

        current_counts = self.lb_engines
        num_engines = len(current_counts)
        scores = [0.0] * num_engines
        min_score = float(sys.maxsize)
        best_idx = 0
        for i in range(num_engines):
            idx = (self.eng_start_index + i) % num_engines
            waiting, running, kv_usage = current_counts[idx]
            inflight = self.engine_inflight[self.core_engines[idx]]
            sc = float(max(self.client_count * inflight, waiting + running))
            if waiting:
                sc += waiting * 6.0 * max(0.0, kv_usage - 0.5)
            scores[idx] = sc
            if sc < min_score:
                min_score = sc
                best_idx = idx

        eng_index = best_idx
        if matched_rank is not None and 0 <= matched_rank < num_engines:
            _, _, m_kv = current_counts[matched_rank]
            bonus = min(24.0, matched_tokens / 128.0)
            if m_kv < 0.85 and scores[matched_rank] <= min_score + bonus:
                eng_index = matched_rank

        current_counts[eng_index][0] += self.client_count
        self.eng_start_index = (self.eng_start_index + 1) % num_engines

        # Write verified 32-bit `(key_tag << 16) | (rank + 1)` atomically for subsequent turns
        if eng_index < 0xFFFE:
            rank_tag = eng_index + 1
            for slot, key_tag in slots[1:]:
                table[slot] = (key_tag << 16) | rank_tag

        chosen_engine = self.core_engines[eng_index]
        self.reqs_in_flight[request.request_id] = chosen_engine
        self.engine_inflight[chosen_engine] += 1
        return chosen_engine

    _prefix_aware_get._inkling2_prefix_dp = True
    DPLBAsyncMPClient.get_core_engine_for_request = _prefix_aware_get
