// Bound decompressed scratch space, including when many workers have a
// matching line. A cancelled search needn't inflate any remaining blocks.
async function visitLogBytes(blocks, current, visit, unpacked) {
  for (let i = 0; i < blocks.length; i += 8) {
    const group = blocks.slice(i, i + 8);
    const data = await Promise.all(group.map(block => unpacked?.get(block) ?? block.read()));
    if (!current()) return;
    group.forEach((block, j) => visit(block, data[j]));
  }
}

// A false positive only costs a scan. Each five-character window of an
// ASCII literal must occur in a matching line. Fold A-Z and a-z together
// with a six-bit code, keeping only the last five codes in the hash.
function logGrams(text, bits, test = false) {
  let hash = 0;
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    hash = ((hash & 0xffffff) << 6) | (code & 31) | ((code >> 1) & 32);
    if (i < 4) continue;
    const slot = Math.imul(hash, 0x9e3779b1) >>> 17;
    if (test) {
      if (!(bits[slot >>> 5] & (1 << slot))) return false;
    } else bits[slot >>> 5] |= 1 << slot;
  }
  return true;
}

function possibleLogTerms(query) {
  // Only skip blocks missing a required ASCII literal. Keep the grammar
  // narrow so optional terms and invalid patterns use the real matcher.
  if (/^[a-z0-9_:/=,@#% -]{5,}(?:\|[a-z0-9_:/=,@#% -]{5,})*$/i.test(query)) return query.split("|");
  const simple = /^\^?(?:\\s\*)?([a-z0-9_:/=,@#% -]{5,})(?:\[(?:[0-9]+|0-9)\])?\$?$/i.exec(query);
  return simple ? [simple[1]] : null;
}

// One worker per cancellable search, one reply at a time. Abort or a
// failed post must also stop a worker stuck inside a costly regular expression.
async function searchWorker(selector, signal, run) {
  const worker = new Worker($(selector).dataset.worker);
  let reject;
  const abort = () => reject?.(signal.reason);
  signal.addEventListener("abort", abort);
  try {
    return await run((data, transfer) => new Promise((resolve, fail) => {
      if (signal.aborted) return fail(signal.reason);
      reject = fail;
      worker.onerror = worker.onmessageerror = event => {
        event.preventDefault();
        fail(new Error(event.message));
      };
      worker.onmessage = ({data}) => data.error ? fail(new Error(data.error)) : resolve(data);
      worker.postMessage(data, transfer);
    }));
  } catch (error) {
    if (!signal.aborted) throw error;
    return null;
  } finally {
    signal.removeEventListener("abort", abort);
    worker.terminate();
  }
}

// Share a bounded work queue across all visible panes. Workers never own
// a second copy of history.
function scanLogQueue(blocks, query, signal, unpacked) {
  return searchWorker("#log-panes", signal, async send => {
    while (blocks.length && !signal.aborted) {
      const batch = blocks.splice(-6);
      const pages = batch.map(block => ({
        bytes: block.bytes, skip: block.skip, length: block.length, packed: block.packed,
        capture: !!block.packed && unpacked.size < 256 && !unpacked.has(block),
      }));
      const {results, samples} = await send({query, pages});
      if (signal.aborted) return;
      batch.forEach((block, i) => {
        block.search = {query, hits: results[i]};
        // Avoid inflating a page twice for sparse matches. Keep at most
        // 256 blocks of 2048 characters each, only for the current render.
        if (samples?.[i] && unpacked.size < 256) unpacked.set(block, new Map(samples[i]));
      });
    }
  });
}

async function searchLogBlocks(panes, query, signal, unpacked = new Map()) {
  const filter = makeFilter(query);
  const terms = possibleLogTerms(query);
  const blocks = new Set();
  for (const pane of panes) {
    for (const id of paneSelectedIds(pane)) {
      const buffer = state.logs.buffers.get(id);
      if (!buffer) continue;
      for (const block of buffer.blocks) {
        if (block.search?.query === query) continue;
        if (block.grams && terms && !terms.some(term => logGrams(term, block.grams, true)))
          block.search = { query, hits: new Uint32Array(0) };
        else blocks.add(block);
      }
    }
  }
  if (signal.aborted || !blocks.size) return;
  const queue = [...blocks];
  if (typeof Worker !== "undefined" && (queue.length > 1 || queue[0].size >= 65536)) {
    // A failed worker must stop its sibling before local filtering.
    // Otherwise a late result can overwrite a newer query's hits.
    const workers = new AbortController();
    const cancel = () => workers.abort();
    signal.addEventListener("abort", cancel);
    try {
      const count = queue.length > 8 && navigator.hardwareConcurrency >= 2 ? 2 : 1;
      await Promise.all(Array.from({ length: count }, () => scanLogQueue(queue, query, workers.signal, unpacked)));
      return;
    } catch (err) {
      if (signal.aborted) return;
      console.warn("worker unavailable, filtering locally", err);
    } finally {
      signal.removeEventListener("abort", cancel);
      cancel();
    }
  }
  await visitLogBytes([...blocks], () => !signal.aborted, (block, bytes) => block.searchRows(query, filter, bytes));
}

async function readLogRows(rows, current, unpacked) {
  const groups = new Map();
  for (const row of rows) appendToGroup(groups, row.block, row);
  await visitLogBytes([...groups.keys()], current, (block, bytes) => {
    for (const row of groups.get(block))
      row.raw = bytes instanceof Map ? bytes.get(row.i) : block.raw(row.i, bytes);
  }, unpacked);
}

// Retain the source bytes once. Only decode rows on screen or needed by
// a search. Blocks are independent so "load older" doesn't copy history.
const LOG_PREFIX = /^(?:\d{4}-\d{2}-\d{2} )?(\d\d):(\d\d):(\d\d)\b(?:\s+(DEBUG|INFO|SUCCESS|WARNING|ERROR|CRITICAL)\b)?/;
const LOG_LIMIT = 20000;
const LOG_VISIBLE = 3000;
const NO_LOG_HITS = { count: 0 };

class LogBlock {
  allocate(bytes, length) {
    this.bytes = bytes;
    this.size = bytes.length;
    this.skip = 0;
    this.length = length;
    this.start = new Uint32Array(length);
    this.time = new Uint32Array(length);
    this.level = new Uint8Array(length);
    this.header = new Int32Array(length);
    if (bytes.length >= 65536) this.grams = new Uint32Array(1024);
  }

  constructor(bytes, logs, prior = null) {
    let n = 0;
    for (let start = 0; start < bytes.length; ) {
      const end = bytes.indexOf(10, start);
      if (end !== start) n++;
      start = end < 0 ? bytes.length : end + 1;
    }
    this.allocate(bytes, n);
    const carried = prior ? prior.length - Number(prior.bytes.at(-1) !== 10) : 0;
    // One sequence base per contiguous read. Only tiny coalesced appends
    // interspersed with other files need individual sequence numbers.
    this.base = logs.gseq - carried;
    logs.gseq += n - carried;
    if (carried && (prior.ids || prior.base !== this.base)) {
      this.ids = Float64Array.from({ length: carried }, (_, i) => prior.id(i));
    }
    // Re-index only the overlap when an unfinished giant plain line grows.
    // Even with a split UTF-8 scalar at each end, 96 bytes contain
    // at least 22 whole characters. The router marker needs 14 and
    // the five-character search index needs four from the old suffix.
    const single = n === 1 && this.grams && !bytes.includes(27);
    if (single && prior?.openLine) {
      const end = bytes.indexOf(10, prior.size);
      const tail = logDecoder.decode(bytes.subarray(prior.size - 96, end < 0 ? bytes.length : end));
      this.grams.set(prior.grams);
      logGrams(tail, this.grams);
      this.header[0] = prior.header[0] | (tail.includes("vllm_router_rs") ? 8 : 0);
      this.openLine = end < 0;
      this.previousLine = prior.id(0);
      this.previousSize = prior.size;
      return;
    }
    const read = plainLogReader(bytes);
    let i = 0;
    for (let start = 0; start < bytes.length; ) {
      const end = bytes.indexOf(10, start);
      if (end !== start) {
        this.start[i] = start;
        const plain = read();
        if (this.grams) logGrams(plain, this.grams);
        // A timestamp uses at most 19 characters. A non-space before 96
        // fixes any following level by 128. Exclude unresolved tee labels.
        if (single && !start && end < 0 && plain.length >= 128 && plain[0] !== "[" && /\S/.test(plain.slice(20, 96)))
          this.openLine = true;
        const match = LOG_PREFIX.exec(plain);
        const second = match ? +match[1] * 3600 + +match[2] * 60 + +match[3] : -1;
        // Three rank bits (4 means inherit), one router bit, signed seconds.
        this.header[i] = (second << 4) | (plain.includes("vllm_router_rs") ? 8 : 0) | (LEVEL_RANK[match?.[4]] ?? 4);
        i++;
      }
      start = end < 0 ? bytes.length : end + 1;
    }
  }

  static join(items, bytes, wide) {
    const merged = Object.create(LogBlock.prototype);
    const count = items.reduce((n, block) => n + block.length, 0);
    merged.allocate(bytes, count);
    merged.base = 0;
    merged.ids = wide ? new Float64Array(count) : new Uint32Array(count);
    let row = 0, offset = 0;
    for (const block of items) {
      merged.header.set(block.header, row);
      for (let j = 0; j < block.length; j++, row++) {
        merged.ids[row] = block.id(j);
        merged.start[row] = block.start[j] + offset;
      }
      offset += block.size;
    }
    // Headers are already parsed. Keeping line breaks and tee prefixes in
    // this coarse membership test can only add candidates for the exact scan.
    if (merged.grams) logGrams(logDecoder.decode(bytes).replace(ANSI_RE, ""), merged.grams);
    return merged;
  }

  id(i) { return this.ids?.[i] ?? this.base + i; }

  async read() {
    if (this.bytes) return this.bytes;
    return (await transformLog(this.packed)).subarray(this.skip);
  }

  raw(i, bytes = this.bytes) {
    const end = bytes.indexOf(10, this.start[i]);
    return logDecoder.decode(bytes.subarray(this.start[i], end < 0 ? bytes.length : end)).replace(TEE_RE, "");
  }

  searchRows(query, filter, bytes) {
    this.search = { query, hits: logMatches(bytes, this.length, filter) };
  }

  retime(state) {
    if (this.before === state) return this.after;
    this.before = state;
    let { day, second, rank } = state;
    this.ordered = true;
    for (let i = 0; i < this.length; i++) {
      const s = this.header[i] >> 4;
      if (s >= 0) {
        if (s < second - 43200) day += 86400;
        second = s;
      }
      if ((this.header[i] & 7) !== 4) rank = this.header[i] & 7;
      this.time[i] = day + Math.max(0, second);
      this.level[i] = rank;
      if (i && (this.time[i] < this.time[i - 1] ||
                (this.time[i] === this.time[i - 1] && this.ids && this.id(i) < this.id(i - 1)))) this.ordered = false;
    }
    this.cache = null;
    // Prepending history can change the first timestamp or inherited level.
    // Once the outgoing state matches, later blocks can keep their cached times.
    const prior = this.after;
    if (prior?.day === day && prior.second === second && prior.rank === rank) return prior;
    return this.after = { day, second, rank };
  }

  matches(query, filter, min, router, sort) {
    // null denotes the full block in file order.
    const ordered = !sort || this.ordered;
    const all = !min && router < 0 && ordered;
    if (!filter && all) return null;
    const cache = this.cache;
    if (cache && cache.query === query && cache.min === min && cache.router === router && cache.sort === sort)
      return cache;
    if (filter && this.search?.query !== query) this.searchRows(query, filter, this.bytes);
    const hits = filter ? this.search.hits : null;
    this.cache = null;
    if (hits && !hits.length) return NO_LOG_HITS;
    if (!hits && all) return null;
    // No pane can draw more than LOG_VISIBLE rows from one block. Count
    // every match but keep only the newest indices when already ordered.
    const indices = [];
    let count = 0;
    for (let i = this.length - 1; i >= 0; i--) {
      if (hits) {
        const word = hits[i >>> 5];
        // The remaining rows in this word are all misses.
        if (!word) { i -= i & 31; continue; }
        if (!(word & (1 << i))) continue;
      }
      if (this.level[i] < min || (router >= 0 && ((this.header[i] >> 3) & 1) !== router)) continue;
      if (!ordered || count < LOG_VISIBLE) indices.push(i);
      count++;
    }
    if (ordered) indices.reverse();
    else indices.sort((a, b) => this.time[a] - this.time[b] || this.id(a) - this.id(b) || a - b);
    const Index = this.length <= 65536 ? Uint16Array : Uint32Array;
    const shown = indices.length > LOG_VISIBLE ? indices.slice(-LOG_VISIBLE) : indices;
    const completeTail = ordered && count > LOG_VISIBLE && count === this.length;
    return this.cache = { query, min, router, sort, count, indices: completeTail ? null : Index.from(shown) };
  }
}

const LOG_COALESCE_BYTES = 1536;
const INITIAL_LOG_TIME = { day: 0, second: -1, rank: 4 };

class LogBuffer {
  constructor(file) {
    this.file = file;
    this.blocks = [];
    this.length = 0;
    this.initial = INITIAL_LOG_TIME;
  }

  apply(logs, meta, bytes, packed = null) {
    const older = meta.op === "older";
    if (meta.op !== "append") {
      this.initial = INITIAL_LOG_TIME;
      this.headStart = meta.start;
      if (older && this.left) {
        const first = this.blocks.shift();
        this.length -= first.length;
        bytes = concatBytes([bytes, first.bytes], bytes.length + first.size);
      }
      this.left = meta.left;
    }
    this.version = meta.version;
    this.anchor = meta.anchor;
    if (!older) this.end = meta.end;
    if (!bytes.length) return;
    let prev;
    const last = this.blocks.at(-1);
    if (!older && last && !last.packed && (last.bytes.at(-1) !== 10 || last.bytes.length + bytes.length < LOG_COALESCE_BYTES)) {
      // Replace the unfinished line, even across a split UTF-8 codepoint.
      // Coalesce tiny appends while preserving their global tie order.
      prev = this.blocks.pop();
      this.length -= prev.length;
      bytes = concatBytes([prev.bytes, bytes], prev.size + bytes.length);
    }
    // Keep the unfinished suffix separate. A streak of reads that each
    // end mid-line must not copy and rescan the entire file on each poll.
    // A split first block stays intact for the next "load older" join.
    const splitHead = this.left && !this.blocks.length;
    if (!older && !splitHead && bytes.length >= LOG_COALESCE_BYTES && bytes.at(-1) !== 10) {
      const cut = bytes.lastIndexOf(10) + 1;
      if (cut >= LOG_COALESCE_BYTES) {
        const head = new LogBlock(bytes.slice(0, cut), logs, prev);
        head.retime(this.blocks.at(-1)?.after ?? this.initial);
        this.blocks.push(head);
        this.length += head.length;
        bytes = bytes.slice(cut);
        prev = null;
      }
    }
    const block = new LogBlock(bytes, logs, prev);
    if (packed && bytes.length === meta.end - meta.start) {
      block.packed = packed;
      block.bytes = null;
    }
    this.length += block.length;
    if (older) {
      this.blocks.unshift(block);
      let state = this.initial;
      for (const item of this.blocks) {
        if (item.before === state) break;
        state = item.retime(state);
      }
    } else {
      block.retime(this.blocks.at(-1)?.after ?? this.initial);
      this.blocks.push(block);
      if (meta.op === "append" && this.length > LOG_LIMIT) this.trim();
    }
  }

  trim() {
    while (this.length > LOG_LIMIT) {
      const block = this.blocks[0];
      const drop = Math.min(block.length, this.length - LOG_LIMIT);
      this.length -= drop;
      this.left = false;
      if (drop === block.length) {
        this.initial = block.after;
        this.headStart += block.size;
        this.blocks.shift();
        continue;
      }
      // Keep the actual byte boundary, so older pages remain contiguous.
      const offset = block.start[drop];
      this.headStart += offset;
      let second = this.initial.second;
      for (let i = drop - 1; i >= 0; i--) {
        if ((block.header[i] >> 4) >= 0) { second = block.header[i] >> 4; break; }
      }
      this.initial = { day: block.time[drop - 1] - Math.max(0, second), second, rank: block.level[drop - 1] };
      if (block.bytes) block.bytes = block.bytes.slice(offset);
      else block.skip += offset;
      block.size -= offset;
      block.search = null;
      block.base += drop;
      if (block.ids) block.ids = block.ids.slice(drop);
      for (const key of ["start", "time", "level", "header"]) block[key] = block[key].slice(drop);
      for (let i = 0; i < block.start.length; i++) block.start[i] -= offset;
      block.length -= drop;
      block.cache = null;
    }
  }
}

// Small appends arrive uncompressed. Coalesce sealed lines periodically
// so an hours-long follow session doesn't retain one buffer per poll.
const LOG_SEAL_BYTES = 128 * 1024;

async function packLogTail(logs, buffer) {
  const { blocks } = buffer;
  let end = blocks.length;
  if (blocks[end - 1]?.bytes?.at(-1) !== 10) end--;
  let start = end, size = 0;
  while (start > Number(buffer.left)) {
    const item = blocks[start - 1];
    // One read can yield nearly 2 MB of complete lines plus a partial
    // tail. Reuse that block directly instead of copying it into a merge.
    const limit = size ? LOG_SEAL_BYTES * 2 : 2 * 1024 * 1024;
    if (!item.bytes || item.sealed || size + item.size > limit) break;
    size += item.size;
    start--;
  }
  if (size < LOG_SEAL_BYTES) return;
  const items = blocks.slice(start, end);
  const single = items.length === 1 ? items[0] : null;
  const bytes = single?.bytes ?? concatBytes(items.map(item => item.bytes), size);
  const packed = await transformLog(bytes, CompressionStream);
  if (state.logs !== logs || logs.render) return;
  // Polls are serialized. A filter or attempt switch during compression
  // keeps its existing blocks until the next poll.
  const merged = single ?? LogBlock.join(items, bytes, logs.gseq > 0xffffffff);
  merged.sealed = true;
  merged.retime(blocks[start - 1]?.after ?? buffer.initial);
  if (packed.length < bytes.length) {
    merged.packed = packed;
    merged.bytes = null;
  }
  blocks.splice(start, items.length, merged);
}

async function packLogTails(logs) {
  if (typeof CompressionStream !== "function") return;
  const todo = [...logs.buffers.values()];
  for (let i = 0; i < todo.length && logs === state.logs; i += 6) {
    await Promise.all(todo.slice(i, i + 6).map(buffer => packLogTail(logs, buffer)));
  }
}

// Merge from the *end* of each block. Counts include every matching
// record, but at most 3000 records enter the DOM, as in the original pane.
function selectLogRows(panes, sort, query, min) {
  const filter = makeFilter(query);
  const cursors = sort ? new TimelineHeap((a, b) =>
    b.block.time[b.i] - a.block.time[a.i] || b.block.id(b.i) - a.block.id(a.i)) : [];
  let count = 0;
  for (const pane of panes) {
    const selected = state.logs.paneFile[pane.comp];
    const router = pane.comp !== "infer" ? -1 :
      selected === "__router__" ? 1 : /(^|\/)inference\.log$/.test(selected ?? "") ? 0 : -1;
    for (const id of paneSelectedIds(pane)) {
      const buffer = state.logs.buffers.get(id);
      if (!buffer) continue;
      for (const block of buffer.blocks) {
        const match = block.matches(query, filter, min, router, sort);
        const n = match?.count ?? block.length;
        if (!n) continue;
        count += n;
        const indices = match?.indices;
        const pos = (indices?.length ?? n) - 1;
        cursors.push({ block, indices, pos, i: indices?.[pos] ?? pos, component: buffer.file.component });
      }
    }
  }
  const shown = new Array(Math.min(LOG_VISIBLE, count));
  for (let j = shown.length - 1; j >= 0; j--) {
    const cursor = cursors.pop();
    const { block, i, component } = cursor;
    shown[j] = { block, i, component, id: block.id(i) };
    if (--cursor.pos >= 0) {
      cursor.i = cursor.indices?.[cursor.pos] ?? cursor.pos;
      cursors.push(cursor);
    }
  }
  return { shown, count };
}

function resetLogs(attempt, latestAttempt = null) {
  const { view, level, components, request } = state.logs;
  request?.abort();
  state.logs.render?.abort();
  state.logs = {
    view, level, components, latestAttempt, attempt, loaded: false, listed: false,
    attempts: [], files: [], paneFile: {}, maximized: null, buffers: new Map(), gseq: 0,
    request: new AbortController(),
  };
  $("#log-panes").replaceChildren();
}

function pauseLogReads() {
  const logs = state.logs;
  if (!logs.task && !logs.render) return;
  logs.request.abort();
  logs.request = new AbortController();
  logs.render?.abort();
  logs.needsFull = true;
  logs.loaded = false;
}

function decodeLogPage(data, cursors) {
  let at = data.indexOf(10);
  // Large catalogs and older servers return a normal JSON listing.
  if (at < 0 && !cursors) return { listing: JSON.parse(logDecoder.decode(data)) };
  const { count, chunks, listing, ids } = JSON.parse(logDecoder.decode(data.subarray(0, at++)));
  if (!count && cursors) throw new Error("empty log page");
  const bodies = chunks.map(meta => {
    const size = meta.packed ?? meta.end - meta.start;
    const body = data.slice(at, at + size);
    at += size;
    return { id: ids ? ids[meta.index] : cursors[meta.index].id, meta, body };
  });
  return { count, bodies, listing, ids };
}

async function fetchLogPages(logs, older, follow) {
  const {signal} = logs.request;
  const selected = older ?
    logs.resumeOlder ?? [...logs.buffers].filter(([, b]) => b.headStart).map(([id]) => id) : follow ?? [...allSelectedIds()];
  const more = [];
  if (older) logs.resumeOlder = null;
  let committed = 0;
  const changed = new Set();
  const first = !logs.buffers.size;
  const pack = typeof DecompressionStream === "function";
  const path = `api/runs/${encodeURIComponent(activeRun())}/logs?older=${older}&pack=${pack}`;
  // Fetch one page ahead. The next page concerns different files, so it
  // does not need the results of indexing the current one.
  const page = async pos => {
    try {
      const cursors = selected.slice(pos, pos + 256).map(id => {
        const b = logs.buffers.get(id);
        return b ? { id, head: b.headStart, end: b.end, version: b.version, anchor: b.anchor } : { id };
      });
      const data = new Uint8Array(await readViewBody(path, signal, "arrayBuffer", postJSON(cursors)));
      return decodeLogPage(data, cursors);
    } catch (error) {
      return { error }; // a prefetched page might not be awaited
    }
  };
  try {
    const initial = logs.initialPage;
    logs.initialPage = null;
    let pending = first && !older && initial?.ids.every((id, i) => id === selected[i]) ?
      initial : selected.length && page(0);
    for (let pos = 0; pos < selected.length;) {
      const { count, bodies, error } = await pending;
      if (logs !== state.logs || signal.aborted) return;
      if (error) throw error;
      // The first paint can reuse the bytes just inflated for indexing.
      // Keep only compressed blocks after rendering.
      const preview = first && !pos ? new Map() : null;
      const pageStart = pos;
      pos += count;
      if (pos < selected.length) pending = page(pos);
      const raw = await Promise.all(bodies.map(({ meta, body }) => meta.packed ? transformLog(body) : body));
      let start = performance.now();
      for (const [i, { id, meta, body }] of bodies.entries()) {
        if (performance.now() - start > 9) {
          await yieldToBrowser();
          start = performance.now();
        }
        if (logs !== state.logs || signal.aborted) return;
        if (logs.render) {
          logs.render.abort();
          logs.needsFull = true;
        }
        const buffer = meta.op === "tail" ? new LogBuffer(logs.byId.get(id)) : logs.buffers.get(id);
        if (raw[i].length !== meta.end - meta.start) throw new Error("truncated log page");
        buffer.apply(logs, meta, raw[i], meta.packed ? body : null);
        logs.buffers.set(id, buffer);
        const block = preview && buffer.blocks.at(-1);
        if (block?.packed === body) preview.set(block, raw[i]);
        if (meta.more && meta.op === "append" && meta.end > meta.start) more.push(id);
        changed.add(id);
        committed = pageStart + meta.index + 1;
      }
      committed = pos;
      if (preview && changed.size) {
        await renderLogGroup(changed, preview);
        changed.clear();
      }
    }
  } finally {
    // Older pages advance each file independently. On return only resume
    // the files interrupted before their buffers were updated.
    if (older && signal.aborted && committed < selected.length) logs.resumeOlder = selected.slice(committed);
    if (logs === state.logs && !signal.aborted && (changed.size || logs.needsFull)) await renderLogGroup(changed);
  }
  return more;
}

// Serialize load-older, component switches and live polls for a given
// attempt. A new run or attempt aborts both the listing and the reads.
function pollLogs(older = false) {
  const logs = state.logs;
  const {signal} = logs.request;
  const current = () => logs === state.logs && !signal.aborted;
  const run = async () => {
    if (!current()) {
      if (older && logs === state.logs) logs.queuedOlder = (logs.queuedOlder ?? 0) + 1;
      return;
    }
    if (!logs.listed) await loadLogfiles();
    if (current() && logs.resumeOlder) await fetchLogPages(logs, true);
    const more = current() ? await fetchLogPages(logs, older) : null;
    while (current() && logs.queuedOlder) {
      logs.queuedOlder--;
      await fetchLogPages(logs, true);
    }
    if (current() && !older) await packLogTails(logs);
    // On return from a background tab, follow partial appends from the
    // last committed cursor. Paint each batch and yield to queued work.
    // Two chunks fit in a response. Bound even a continuously growing log.
    for (let i = 0; i < 3 && more?.length && current() && state.live && !document.hidden; i++) {
      await new Promise(resolve => setTimeout(resolve, 0));
      if (!current() || logs.task !== task || logs.render || document.hidden || !state.live || state.tab !== "logs") break;
      const selected = allSelectedIds();
      const ids = more.splice(0, 2).filter(id => selected.has(id));
      if (!ids.length) continue;
      const next = await fetchLogPages(logs, false, ids);
      if (!current()) return;
      more.push(...next);
      await packLogTails(logs);
    }
  };
  const task = logs.task = (logs.task ?? Promise.resolve()).then(run).catch(err => {
    if (!current()) return;
    console.warn("could not load logs", err);
    toastMsg("could not load logs · refresh to retry");
  }).finally(() => {
    if (logs.task === task) logs.task = null;
  });
  return task;
}

function loadOlder() {
  return pollLogs(true);
}

// Group log rows for layout containment. Keep the text in the document
// for native search, selection and copying, including offscreen blocks.
const LOG_GROUP = 32;

// A single unbroken line can be several MiB. Keep it selectable without
// making the browser shape every glyph just to show the last few lines.
const LOG_TEXT_LIMIT = 32768;

function fillLogText(stream, large, rewind = false, openBytes = null) {
  if (!large.length) return;
  const width = stream.clientWidth;
  const cols = Math.max(20, Math.floor((width - 140) / 7));
  const slots = stream.querySelectorAll("[data-log-text]");
  for (const slot of stream.querySelectorAll(".log-text-tail")) slot.classList.remove("log-text-tail");
  for (let i = slots.length - 1, n = 0; i >= 0 && n < LOG_TEXT_LIMIT; i--) {
    slots[i].classList.add("log-text-tail");
    n += large[slots[i].dataset.logText].length;
  }
  for (const slot of slots) {
    const raw = large[slot.dataset.logText];
    slot.removeAttribute("data-log-text");
    const fragment = document.createDocumentFragment();
    let block, used = 0, lastStart = 0, previousStart = 0, tailStart = 0;
    // Carry ANSI state across sections, including styles spanning a cut.
    ansiToHtml(raw, (text, cls) => {
      for (let from = 0; from < text.length;) {
        if (!block || used >= LOG_TEXT_LIMIT) {
          tailStart = previousStart;
          previousStart = lastStart;
          lastStart = from;
          block = document.createElement("span");
          block.className = "log-text-section";
          block.style.containIntrinsicBlockSize = "auto " + Math.ceil(LOG_TEXT_LIMIT / cols) + "lh";
          fragment.append(block);
          used = 0;
        }
        const limit = from + LOG_TEXT_LIMIT - used;
        const to = limit <= text.length && raw.length > LOG_TEXT_LIMIT ? textWrapAt(text, from, limit) : text.length;
        // Match the HTML parser's handling of carriage returns and NUL.
        const value = text.slice(from, to).replaceAll("\r", "\n").replaceAll("\0", "");
        // Dimming applies opacity to each run and must keep separate boxes.
        if (cls && block.lastChild?.className === cls && !cls.includes("a-dim")) {
          // Keep the original text runs, including their glyph advances.
          appendTextRuns(block.lastChild, value);
        } else if (cls) {
          const span = document.createElement("span");
          span.className = cls;
          appendTextRuns(span, value);
          block.append(span);
        } else appendTextRuns(block, value);
        used = to < text.length ? LOG_TEXT_LIMIT : used + to - from;
        from = to;
      }
    });
    if (block) block.style.containIntrinsicBlockSize = "auto " + Math.ceil(used / cols) + "lh";
    if (rewind) for (let i = 0; i < 3; i++) slot.lastElementChild.remove();
    slot.append(fragment);
    // Keep an exact raw cursor for the next append. An incomplete final
    // UTF-8 scalar decodes to one replacement, possibly from fewer bytes.
    if (slot === slots[slots.length - 1] && slot.childElementCount > 3 && !raw.includes("\x1b")) {
      const suffix = raw.slice(tailStart);
      slot.tailWidth = width;
      slot.tailBytes = logSuffixBytes(suffix, openBytes);
    }
  }
}

function logSuffixBytes(suffix, bytes) {
  const invalid = suffix.indexOf("\ufffd");
  if (invalid < 0) return new TextEncoder().encode(suffix).length;
  if (!bytes || invalid !== suffix.length - 1) return 0;
  // Prefer the longest matching suffix. This also handles a literal
  // replacement (EF BF BD), whose final byte alone decodes the same way.
  for (let n = Math.min(3, bytes.length); n > 0; n--) {
    if (logDecoder.decode(bytes.subarray(-n)) === "\ufffd")
      return new TextEncoder().encode(suffix.slice(0, -1)).length + n;
  }
  return 0;
}

function logRows(lines, badge, large) {
  return lines.map(({raw, component}) => {
    // A short line in a split pane can be its own text container. Merged
    // panes use a separate block to align wrapped text after the badge.
    const label = badge ? `<span class="lgb lgb-badge">${esc(compName(component))}</span>` : "";
    let body;
    if (raw.length < 1536) {
      body = ansiToHtml(raw);
      if (badge) body = `<span class="ltext">${body}</span>`;
    } else {
      body = `<span class="ltext" data-log-text="${large.push(raw) - 1}"></span>`;
    }
    return `<div class="ll">${label}${body}</div>`;
  }).join("");
}

function trimLogBlocks(stream, count, head) {
  while (count > 0) {
    const block = head ? stream.firstElementChild : stream.lastElementChild;
    const n = block.childElementCount;
    if (n <= count) {
      block.remove();
      count -= n;
    } else {
      for (let i = 0; i < count; i++)
        (head ? block.firstElementChild : block.lastElementChild).remove();
      block.style.setProperty("--rows", n - count);
      break;
    }
  }
}

function logPinned(stream) {
  return stream.scrollTop + stream.clientHeight >= stream.scrollHeight - 40;
}

async function paintLogRows(stream, shown, badge, current, unpacked) {
  const prev = stream.shown || [];
  const first = shown.length ? prev.indexOf(shown[0].id) : -1;
  let keep = 0;
  if (first >= 0) {
    while (keep < shown.length && prev[first + keep] === shown[keep].id) keep++;
  }
  if (keep === prev.length && keep === shown.length) return;
  // The last plain line grew in place. Reflow only the final three
  // sections so natural breaks see the same lookahead as a full paint.
  const line = shown.at(-1)?.block;
  if (keep === shown.length - 1 && prev.length === shown.length && line.previousLine === prev.at(-1) && line.bytes) {
    const slot = stream.lastElementChild?.lastElementChild?.querySelector(".ltext");
    if (slot?.tailBytes && slot.tailWidth === stream.clientWidth) {
      if (!current()) return;
      const pinned = logPinned(stream);
      // Re-arm scroll anchoring even when an append leaves the
      // current height unchanged. Copying later can lay out hidden text.
      if (pinned) stream.scrollTop = 0;
      const end = line.bytes.indexOf(10, line.previousSize);
      const bytes = line.bytes.subarray(line.previousSize - slot.tailBytes, end < 0 ? line.bytes.length : end);
      const raw = logDecoder.decode(bytes);
      slot.dataset.logText = "0";
      fillLogText(stream, [raw], true, line.openLine ? line.bytes : null);
      stream.shown[keep] = shown[keep].id;
      if (pinned) stream.scrollTop = stream.scrollHeight;
      return;
    }
  }
  await readLogRows(shown.slice(keep), current, unpacked);
  if (!current()) return;
  const pinned = !prev.length || logPinned(stream);
  const large = [];
  if (keep) {
    trimLogBlocks(stream, first, true);
    trimLogBlocks(stream, prev.length - first - keep, false);
    const last = stream.lastElementChild;
    const n = last.childElementCount;
    if (n < LOG_GROUP && keep < shown.length) {
      const extra = shown.slice(keep, keep + LOG_GROUP - n);
      last.insertAdjacentHTML("beforeend", logRows(extra, badge, large));
      last.style.setProperty("--rows", n + extra.length);
      keep += extra.length;
    }
  } else stream.replaceChildren();
  let html = "";
  for (let i = keep; i < shown.length; i += LOG_GROUP) {
    const rows = shown.slice(i, i + LOG_GROUP);
    html += `<div class="log-block" style="--rows:${rows.length}">${logRows(rows, badge, large)}</div>`;
  }
  if (html) stream.insertAdjacentHTML("beforeend", html);
  fillLogText(stream, large, false, line?.openLine ? line.bytes : null);
  stream.shown = shown.map(row => row.id);
  if (pinned) stream.scrollTop = stream.scrollHeight;
}
