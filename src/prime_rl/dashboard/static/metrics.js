function postJSON(body, signal) {
  return {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body), signal,
  };
}

// BYOB readers transfer the previous buffer to the next read. Use them
// for decoded or copied chunks, never for an array of retained views.
// Older browsers and synthetic streams need a default reader.
function readChunks(body, bufferSize) {
  let reader;
  if (body && bufferSize) {
    try { reader = body.getReader({mode: "byob"}); }
    catch { /* Not a byte stream. */ }
  }
  if (reader) return {reader, buffer: new Uint8Array(bufferSize)};
  return {reader: body?.getReader()};
}

function concatBytes(parts, length) {
  if (parts.length === 1 && parts[0].buffer.byteLength === length) return parts[0];
  const bytes = new Uint8Array(length);
  let at = 0;
  for (const part of parts) {
    bytes.set(part, at);
    at += part.byteLength;
  }
  return bytes;
}

function yieldToBrowser() {
  return globalThis.scheduler?.yield?.() ?? new Promise(resolve => setTimeout(resolve, 0));
}

// Find the first index at or after a threshold in an ordered range.
function lowerBound(hi, before, lo = 0) {
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (before(mid)) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

// One lookup per item. Return its position for consumers that also
// compare the new order against a previous group.
function appendToGroup(groups, key, item) {
  let group = groups.get(key);
  if (!group) groups.set(key, group = []);
  return group.push(item) - 1;
}

/* Thousands of key families can mean hundreds of thousands of DOM nodes.
   Keep the ordered section tree as data. Only the headers and rows in or
   near the viewport have elements. Native details still handles toggling. */
// renderMetricsBody supplies keys in lexical order, including filtered sets.
function metricSections(keys, nested) {
  const sections = [], roots = new Map(), path = [];
  const noChildren = []; // Shared until a group acquires its first child.
  for (const key of keys) {
    let parent = null;
    const end = key.lastIndexOf("/");
    for (let start = 0, depth = 0; ; depth++) {
      const slash = nested ? key.indexOf("/", start) : end;
      // A slash-terminated prefix occurs in one block of sorted keys.
      // Index bare names and flat groups interrupted within that block
      // (e.g. a/x, a/y/z, a/z). Other groups cannot recur once left.
      const name = slash >= 0 ? key.slice(0, slash) : key;
      let group = path[depth];
      if (group?.name !== name) {
        if (!nested && group && key.charAt(group.name.length) === "/" && key.startsWith(group.name))
          roots.set(group.name, group);
        group = parent ? null : roots.get(name);
      }
      if (!group) {
        group = {
          name, start, count: 0,
          keys: slash === end ? key : [], children: noChildren,
          top: 0, left: 0, open: false, cols: 0, rows: 0, bottom: 0,
        };
        if (!parent) {
          sections.push(group);
          if (end < 0) roots.set(name, group);
        } else if (parent.children === noChildren) parent.children = [group];
        else parent.children.push(group);
      } else if (slash === end) {
        if (typeof group.keys === "string") group.keys = [group.keys, key];
        else group.keys.push(key);
      }
      path[depth] = group;
      group.count++;
      if (slash === end) break;
      parent = group;
      start = slash + 1;
    }
  }
  if (!nested) sections.sort((a, b) => a.name.localeCompare(b.name));
  return sections;
}

function metricKeyIndex(keys, prefix) {
  return lowerBound(keys.length, i => keys[i] < prefix);
}

function metricTitle(key, name) {
  return key.startsWith(name + "/") ? key.slice(name.length + 1) : key;
}

class MetricGrid {
  constructor(body, keys) {
    const m = state.metrics;
    this.body = body;
    this.roots = metricSections(keys, m.allLayout !== "flat");
    this.content = document.createElement("div");
    this.content.className = "metric-grid";
    body.append(this.content);
    this.shown = new Set();
    this.collapsed = activeFilter ? new Set() : m.collapsedSections;
    this.margin = keys.length <= 256 ? Infinity : 750;
    this.resize = new ResizeObserver(() => this.layout());
    this.resize.observe(body);
    this.layout();
  }

  destroy() {
    clearTimeout(this.scrollTimer);
    this.resize.disconnect();
    this.content.remove();
  }

  toggle(open, group) {
    const visit = item => {
      if (open) this.collapsed.delete(item.name);
      else this.collapsed.add(item.name);
      if (!group) for (const child of item.children) visit(child);
    };
    if (group) visit(group);
    else for (const root of this.roots) visit(root);
    if (!activeFilter) savePrefs();
    this.layout(true);
  }

  // Flat sections stay in locale order. Merge new offscreen families
  // without rebuilding every section or remounting unchanged plots.
  addFlatKeys(rows) {
    if (!rows.length || !this.content.clientWidth || this.content.contains(document.activeElement)) return false;
    const additions = metricSections(rows.map(([, key]) => key).sort(), false);
    const changes = [];
    for (const group of additions) {
      const name = group.name;
      const lo = lowerBound(this.roots.length, i => this.roots[i].name.localeCompare(name) < 0);
      const old = this.roots[lo];
      const replace = old?.name === name;
      if (replace) {
        if (this.roots[lo + 1]?.name.localeCompare(name) === 0 ||
            (this.shown.has(old) && state.metrics.paneOrder[paneOrderKey(name)])) return false;
        group.keys = [].concat(old.keys, group.keys).sort();
        group.count = group.keys.length;
      } else if (old?.name.localeCompare(name) === 0) return false; // stable collation tie
      changes.push([lo, replace ? 1 : 0, group]);
    }
    // Apply from right to left so the original indices stay valid.
    for (let i = changes.length - 1; i >= 0; i--) {
      const [index, replace, group] = changes[i];
      const old = this.roots[index];
      if (replace && this.shown.has(old)) {
        // Keep the measured cards. A key can change even if the visible
        // range keeps the same start and end indices.
        old.keys = group.keys;
        old.count = group.count;
        old.div.querySelector("summary .muted").textContent = old.count;
        old.grid.__from = -1;
      } else this.roots.splice(...changes[i]);
    }
    this.layout(true, changes[0][0]);
    return true;
  }

  layout(force = false, from = 0) {
    // The summary, vertical gap and indentation match .metric-grid in CSS.
    const width = this.content.clientWidth;
    if (!width) return;
    const m = state.metrics;
    const stride = chartHeight() + 40 + 12;
    if (this.width !== width || this.paneMin !== m.paneMin || this.stride !== stride) from = 0;
    else if (!force) return this.paint();
    this.width = width;
    this.paneMin = m.paneMin;
    this.stride = stride;
    // Flat sections are already in display order. Reuse their array
    // and leave positions before an insertion intact.
    const flat = m.allLayout === "flat";
    this.visible = flat ? this.roots : [];
    let top = from ? this.roots[from - 1].bottom : 0;
    const visit = (section, left) => {
      section.top = top;
      section.left = left;
      section.open = !this.collapsed.size || !this.collapsed.has(section.name);
      section.cols = Math.max(1, Math.floor((width - left + 12) / (m.paneMin + 12)));
      const size = typeof section.keys === "string" ? 1 : section.keys.length;
      section.rows = section.open ? Math.ceil(size / section.cols) : 0;
      top += 42 + this.stride * section.rows;
      section.bottom = top;
      if (flat) return;
      this.visible.push(section);
      if (section.open) for (const child of section.children) visit(child, left + 14);
    };
    for (let i = from; i < this.roots.length; i++) visit(this.roots[i], 0);
    this.content.style.height = top + "px";
    // Large catalogs can exceed the browser's maximum CSS box height.
    // Scale only the excess range, keeping each visible row full-sized.
    this.excess = Math.max(0, top - this.content.clientHeight);
    this.content.style.overflow = this.excess ? "clip" : "";
    this.paint();
  }

  // While scrolling quickly, fetch a few more columns in that direction
  // from existing cards. Keep room in a single 64-column request.
  lookAhead(points, cards) {
    const m = state.metrics;
    this.nextColumns = null;
    if (!this.ahead || this.largeHistory || !cards.size || points.size > 56 || dragCard ||
        !m.reader?.complete || !m.reader.snapshot || m.reader.page?.retry ||
        m.reader.seriesFailed || m.maxStep > 4096 || state.compare.runs.length) return;
    const rows = [...this.content.querySelectorAll(".chart-card")];
    if (this.ahead < 0) rows.reverse();
    let start = rows.length;
    while (start && !cards.has(rows[start - 1])) start--;
    if (!start) return;
    this.nextColumns = [];
    for (let i = start; i < Math.min(start + 8, rows.length); i++) {
      const column = m.byKey.get(rows[i].__metric);
      if (column && !Array.isArray(column)) {
        this.nextColumns.push(column);
        if (m.reader.active.has(column)) points.add(column.points);
      }
    }
  }

  stopLookAhead() {
    clearTimeout(this.scrollTimer);
    this.ahead = 0;
    if (this.nextColumns?.length) requestChartData();
    this.nextColumns = null;
  }

  paint() {
    const { scrollTop, clientHeight } = this.body;
    // Ignore jumps and isolated events. Release the extra columns
    // when scrolling stops or reverses.
    const delta = scrollTop - this.lastTop;
    this.lastTop = scrollTop;
    if (delta && this.margin !== Infinity && state.metrics.nearCards &&
        !this.largeHistory && state.metrics.maxStep <= 4096) {
      const now = performance.now(), elapsed = now - this.lastScroll;
      const dir = Math.sign(delta), distance = Math.abs(delta);
      const fast = elapsed < 100 && distance >= 1.8 * elapsed;
      if (dir === this.direction && distance <= 400 && (this.ahead || fast)) {
        this.ahead = dir;
        clearTimeout(this.scrollTimer);
        this.scrollTimer = setTimeout(() => this.stopLookAhead(), 180);
      } else if (this.ahead) this.stopLookAhead();
      this.lastScroll = now;
      this.direction = dir;
    }
    const shift = this.excess ? Math.round(scrollTop * this.excess / Math.max(1, this.body.scrollHeight - clientHeight)) : 0;
    // Extend only the lightweight cards on the leading edge.
    const top = scrollTop + shift - (this.ahead < 0 ? 930 : this.margin);
    const bottom = scrollTop + shift + clientHeight + (this.ahead > 0 ? 930 : this.margin);
    const lo = lowerBound(this.visible.length, i => this.visible[i].bottom < top);
    const shown = new Set();
    const removed = new Set();
    for (let i = lo; i < this.visible.length && this.visible[i].top < bottom; i++)
      shown.add(this.visible[i]);
    const forget = card => {
      lazyObserver.unobserve(card);
      state.metrics.nearObserver?.unobserve(card);
      if (state.metrics.nearCards?.delete(card)) requestChartData();
      if (card.__entry) {
        unmountChart(card.__entry);
        removed.add(card.__entry);
        card.__entry = null;
      }
    };
    for (const s of this.shown) {
      if (shown.has(s)) continue;
      if (dragCard && s.div.contains(dragCard)) {
        shown.add(s);
        continue;
      }
      for (const card of s.grid.children) forget(card);
      s.div.remove();
      s.div = s.grid = null;
    }
    let next = this.content.firstElementChild;
    for (const s of shown) {
      if (!s.div) {
        const { div, grid } = addSection(this.content, s.name, s.count, s.name.slice(s.start));
        s.div = div;
        s.grid = grid;
        div.__group = s;
        div.style.left = s.left + "px";
        // Leave single-key sections as strings until their first paint.
        if (typeof s.keys === "string") s.keys = [s.keys];
        if (!s.sorted) {
          const order = state.metrics.paneOrder[paneOrderKey(s.name)];
          if (order) {
            const rank = new Map(order.map((t, i) => [t, i]));
            const pos = key => rank.get(metricTitle(key, s.name)) ?? Infinity;
            s.keys.sort((a, b) => pos(a) - pos(b));
          }
          s.sorted = true;
        }
        // Keep native keyboard order when scrolling back up.
        while (next && next.__group.top < s.top) next = next.nextElementSibling;
        if (next && next !== div) this.content.insertBefore(div, next);
      }
      const first = Math.max(0, Math.floor((top - s.top - 42) / this.stride));
      // A single section may itself be taller than the CSS limit.
      const skip = Math.min(shift, first * this.stride);
      const padding = first * this.stride - skip;
      s.div.style.top = (s.top - shift + skip) + "px";
      if (s.div.open !== s.open) s.div.open = s.open;
      if (dragCard && s.div.contains(dragCard)) continue;
      const last = Math.min(s.rows, Math.ceil((bottom - s.top) / this.stride));
      const from = first * s.cols, to = Math.min(s.keys.length, last * s.cols);
      if (s.grid.__from === from && s.grid.__to === to && s.grid.__top === padding) continue;
      s.grid.__from = from;
      s.grid.__to = to;
      s.grid.__top = padding;
      s.grid.style.paddingTop = s.grid.__top + "px";
      const old = new Map([...s.grid.children].map(c => [c.__metric, c]));
      let prev = null;
      for (let i = from; i < to; i++) {
        const key = s.keys[i];
        const card = old.get(key) ?? addMetricCard(s.grid, key);
        old.delete(key);
        if (card.previousElementSibling !== prev)
          s.grid.insertBefore(card, prev ? prev.nextElementSibling : s.grid.firstElementChild);
        prev = card;
      }
      for (const card of old.values()) {
        forget(card);
        card.remove();
      }
    }
    if (removed.size) {
      state.metrics.charts = state.metrics.charts.filter(c => !removed.has(c));
      requestChartData();
    }
    // A busy browser can deliver the first intersection after several
    // frames. Keep the previous points until we know the visible keys.
    // Collapsing every section removes all observer targets.
    const m = state.metrics;
    if (!this.shown.size || m.waitCharts) {
      m.waitCharts = !!this.content.querySelector(".chart-card");
      if (!m.waitCharts) requestChartData();
    }
    this.shown = shown;
  }
}

/* The catalog contains every numeric key. Only mounted plots and overview
   tiles hold points. Initial frames are in file order. Additional frames
   either append new samples or fill in earlier history. */

const NO_POINTS = new Float64Array(0);

// Full blocks alone can be reused verbatim when extending a line. Both
// auto-ranging and drawing inspect any partial boundary blocks directly.
const METRIC_BLOCK = 128;
const extremaCache = new WeakMap();
function carryExtrema(prev, values, prepend = false) {
  const cached = extremaCache.get(prev);
  if (!cached) return;
  extremaCache.set(values, prepend
    ? { pairs: cached.pairs, origin: cached.origin + values.length - prev.length }
    : cached);
}

function metricExtrema(values) {
  if (values.length < 32 * 1024) return null;
  // Keep complete blocks aligned with the original samples when history
  // arrives from the right edge of the file first.
  const cached = extremaCache.get(values);
  const prev = cached?.pairs;
  const origin = (cached?.origin ?? 0) % METRIC_BLOCK;
  const size = Math.floor((values.length - origin) / METRIC_BLOCK) * 2;
  const skip = cached ? (cached.origin - origin) / METRIC_BLOCK * 2 : 0;
  if (prev?.length === size) return cached;
  const pairs = !skip && prev && prev.buffer.byteLength / 8 >= size
    ? new Float64Array(prev.buffer, 0, size)
    : new Float64Array(size + (size >> 2)).subarray(0, size);
  if (prev && prev.buffer !== pairs.buffer) pairs.set(prev, skip);
  // Separate the indexed reads so mixing gapped comparisons into a
  // chart does not force the dense numeric scan to box every value.
  const dense = values instanceof Float64Array;
  for (let k = 0; k < size;) {
    if (prev && k === skip) {
      k += prev.length;
      continue;
    }
    let lo = Infinity, hi = -Infinity;
    const first = origin + (k / 2) * METRIC_BLOCK;
    if (dense) {
      for (let i = first; i < first + METRIC_BLOCK; i++) {
        const y = values[i];
        if (y < lo) lo = y;
        if (y > hi) hi = y;
      }
    } else {
      for (let i = first; i < first + METRIC_BLOCK; i++) {
        const y = values[i];
        if (y == null) continue;
        if (y < lo) lo = y;
        if (y > hi) hi = y;
      }
    }
    pairs[k] = lo;
    pairs[k + 1] = hi;
    k += 2;
  }
  const result = { pairs, origin };
  extremaCache.set(values, result);
  return result;
}

function growPoints(src, add, prepend, reuse = true, remaining = null, room = 0) {
  if (!src.length) return add;
  const length = src.length + add.length;
  const offset = src.byteOffset / 8 - (prepend ? add.length : 0);
  let values;
  if (reuse && offset >= 0 && offset + length <= src.buffer.byteLength / 8) {
    values = new Float64Array(src.buffer, offset * 8, length);
  } else {
    // Estimate older points from the fraction of the file left to read.
    // Cap overestimates on sparse logs and leave room for live appends.
    let spare = Math.max(16, length >> 2);
    if (prepend && remaining != null && length >= 32 * 1024) {
      const estimate = Math.ceil(length * remaining) + (length >> 7);
      const limit = Math.min(length + (length >> 1), Math.max(spare, 1 << 20));
      spare = room || Math.max(16, Math.min(estimate, limit));
    }
    const start = prepend ? spare : 0;
    const tail = prepend ? Math.min(2048, length >> 6) : 0;
    values = new Float64Array(length + spare + tail).subarray(start, start + length);
    values.set(src, prepend ? add.length : 0);
  }
  values.set(add, prepend ? 0 : src.length);
  return values;
}

// Columns often log the very same steps. A batch can share an axis
// when both its prior view and all incoming steps agree. Only the most
// recently extended view may use the spare space in a shared buffer.
const axisOwners = new WeakMap();

// An extension writes only outside the previous view. Verify each new
// range once so comparisons can reuse it across plots and redraws.
const integerAxes = new WeakMap();
function markIntegerAxis(axis, src, add) {
  if (src.length && !integerAxes.has(src)) return;
  const first = add[0], last = add[add.length - 1];
  if (!Number.isSafeInteger(first) || !Number.isSafeInteger(last)) return;
  if (last - first === add.length - 1) {
    for (let i = 1; i < add.length; i++) if (add[i] !== first + i) return;
  } else {
    for (let i = 1; i < add.length; i++) if (!Number.isInteger(add[i])) return;
  }
  // Axes are sorted and unique. A true value marks a gapless range.
  integerAxes.set(axis, axis[axis.length - 1] - axis[0] === axis.length - 1);
}

function growAxis(src, add, prepend, axes, remaining, room = 0) {
  if (src.length + add.length < 1024) return growPoints(src, add, prepend);
  const candidate = axes?.get(src);
  if (candidate?.length === src.length + add.length && axisOwners.get(candidate.buffer) === candidate) {
    const offset = prepend ? 0 : src.length;
    let i = 0;
    while (i < add.length && candidate[offset + i] === add[i]) i++;
    if (i === add.length) return candidate;
  }
  const owner = axisOwners.get(src.buffer);
  const axis = growPoints(src, add, prepend, !owner || owner === src, remaining, room);
  markIntegerAxis(axis, src, add);
  axisOwners.set(axis.buffer, axis);
  axes?.set(src, axis);
  return axis;
}

/* Keep each visible series in chart order. Both ends can grow without
   re-sorting history. A correction in the middle uses the same last-write
   rule as a row arriving at the tail, including duplicates in one frame. */
class MetricPoints {
  constructor(slot) {
    this.slot = slot;
    this.revision = 0;
    this.clear();
  }

  get size() { return this.x.length; }

  clear() {
    this.revision++;
    this.x = this.y = NO_POINTS;
  }

  read(view, pos, count, older, axes, decode) {
    // The initial frame becomes the series itself. Further frames are
    // always copied, so every column can share a response's decode buffer.
    const remaining = decode?.remaining;
    let x, y;
    if (decode && this.size && count >= 1024) {
      if (decode.scratch.length < 2 * count) decode.scratch = new Float64Array(2 * count);
      x = decode.scratch.subarray(0, count);
      y = decode.scratch.subarray(count, 2 * count);
    } else {
      x = new Float64Array(count);
      y = new Float64Array(count);
    }
    let n = 0, sorted = true;
    for (let i = 0; i < count; i++, pos += 16) {
      const t = view.getFloat64(pos, true) || 0; // Map canonicalizes -0
      if (n && x[n - 1] === t) n--;
      else if (n && x[n - 1] > t) sorted = false;
      x[n] = t;
      y[n++] = view.getFloat64(pos + 8, true);
    }
    if (!sorted) {
      const latest = new Map();
      for (let i = 0; i < n; i++) latest.set(x[i], y[i]);
      n = latest.size;
      x = Float64Array.from(latest.keys()).sort();
      for (let i = 0; i < n; i++) y[i] = latest.get(x[i]);
    }
    if (n !== count) {
      x = x.slice(0, n);
      y = y.slice(0, n);
    }
    if (!this.size || x[0] > this.x[this.size - 1] || x[n - 1] < this.x[0]) {
      const prepend = this.size > 0 && x[0] < this.x[0];
      if (prepend) this.revision++;
      // A dense tail often ends at the real last step. Reserve back to
      // step zero only when that estimate agrees with the file position.
      // This is a capacity hint. Sparse or irregular steps grow as usual.
      const length = this.size + n;
      let room = 0;
      if (prepend && length >= 32 * 1024 && x[0] > 0 && x[0] <= decode?.maxSpare &&
          Number.isSafeInteger(x[0]) && this.x[this.size - 1] - x[0] === length - 1 &&
          Math.abs(remaining * length - x[0]) <= x[0] / 8) room = x[0];
      this.x = growAxis(this.x, x, prepend, axes, remaining, room);
      const prev = this.y;
      this.y = growPoints(prev, y, prepend, true, remaining, room);
      carryExtrema(prev, this.y, prepend);
    } else {
      this.merge(x, y, older, axes, decode);
    }
  }

  merge(xs, ys, older, axes, decode) {
    this.revision++;
    const a = this.x, b = this.y;
    // A repeated step or a rewritten suffix often shares all its steps
    // with the current range. Preserve the shared axis in that case.
    // Keep this search local. Capturing these arrays in a predicate
    // slows the full-range correction loop in Firefox.
    let lo = 0, hi = a.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (a[mid] < xs[0]) lo = mid + 1;
      else hi = mid;
    }
    const overlap = Math.min(xs.length, a.length - lo);
    let matched = 0;
    while (matched < overlap && a[lo + matched] === xs[matched]) matched++;
    if (matched && matched === overlap) {
      const commit = !!decode?.commit;
      if (matched < xs.length) {
        this.x = growAxis(a, xs.subarray(matched), false, axes, decode?.remaining);
        this.y = growPoints(b, ys.subarray(matched), false, older || commit);
        if (older) carryExtrema(b, this.y);
      } else if (!older) this.y = commit ? b.subarray() : b.slice();
      if (!older) {
        // Keep old hover values intact between pages. A final correction
        // can use the same private buffer if all plots redraw immediately.
        this.y.set(ys.subarray(0, matched), lo);
        if (this.y.buffer === b.buffer) decode.patched = true;
        const cached = extremaCache.get(b);
        if (cached) {
          // Keep only complete blocks before the first changed value.
          const { origin, pairs } = cached;
          const end = Math.floor((lo - origin) / METRIC_BLOCK) * 2;
          if (end >= pairs.length) extremaCache.set(this.y, cached);
          else if (end > 0) extremaCache.set(this.y, { origin, pairs: pairs.slice(0, end) });
        }
      }
      return;
    }
    const x = new Float64Array(a.length + xs.length);
    const y = new Float64Array(x.length);
    // A correction near the tail can copy the entire settled prefix.
    x.set(a.subarray(0, lo));
    y.set(b.subarray(0, lo));
    let i = lo, j = 0, n = lo;
    while (i < a.length && j < xs.length) {
      if (a[i] < xs[j]) {
        x[n] = a[i]; y[n++] = b[i++];
      } else if (a[i] > xs[j]) {
        x[n] = xs[j]; y[n++] = ys[j++];
      } else {
        x[n] = a[i]; y[n++] = older ? b[i] : ys[j];
        i++; j++;
      }
    }
    x.set(a.subarray(i), n);
    y.set(b.subarray(i), n);
    x.set(xs.subarray(j), n);
    y.set(ys.subarray(j), n);
    n += a.length - i + xs.length - j;
    this.x = x.subarray(0, n);
    this.y = y.subarray(0, n);
  }
}

function mergeSteps(a, b) {
  if (!a.length || a === b) return b;
  if (!b.length) return a;
  // An infrequently logged series often uses a subset of the full grid.
  if (a.length < b.length) [a, b] = [b, a];
  if (a[0] <= b[0] && a[a.length - 1] >= b[b.length - 1] && integerAxes.get(a) && integerAxes.has(b))
    return a;
  // A first page often covers just the newest steps. Everything
  // before a matching start lies strictly before the shorter axis.
  const start = a.length - b.length;
  let i = a[start] === b[0] ? start : 0, j = 0;
  while (i < a.length && j < b.length && a[i] <= b[j]) {
    if (a[i] === b[j]) j++;
    i++;
  }
  if (j === b.length) return a;
  const out = new Float64Array(a.length + b.length - j);
  out.set(a.subarray(0, i));
  let n = i;
  while (i < a.length && j < b.length) {
    if (a[i] < b[j]) out[n++] = a[i++];
    else {
      if (a[i] === b[j]) i++;
      out[n++] = b[j++];
    }
  }
  out.set(a.subarray(i), n);
  out.set(b.subarray(j), n);
  return out.subarray(0, n + a.length - i + b.length - j);
}

// Every column must append strictly after the old union before any
// aligned prefix can be reused. A late row can shift other runs' values.
function extendSteps(series, previous) {
  const { columns, steps, borrowed } = previous;
  const end = steps[steps.length - 1];
  let tail = NO_POINTS;
  for (const p of series) {
    const old = columns.get(p);
    if (!old || p.revision !== old.revision) return null;
    if (p.size === old.size) continue;
    if (p.x[old.size] <= end) return null;
    tail = mergeSteps(tail, p.x.subarray(old.size));
  }
  if (!tail.length) return steps;
  for (const p of series) if (p.size === steps.length + tail.length) return p.x;
  return growPoints(steps, tail, false, !borrowed);
}

// On a mostly filled step grid, leaving gaps empty lets the engine
// store numbers directly. A null-filled array is smaller for very
// sparse grids. Keep the same representation across live appends.
const gappedNumbers = new WeakSet();
function alignPoints(steps, points, trim, previous) {
  if (steps.length === points.size) return points.y;
  if (previous) {
    if (previous.size === points.size) return previous.raw;
    if (Array.isArray(previous.raw)) {
      const values = previous.raw;
      const holes = gappedNumbers.has(values);
      for (let j = previous.size; j < points.size; j++) {
        if (steps[values.length] < points.x[j]) {
          let k = values.length;
          while (steps[k] < points.x[j]) k++;
          if (holes) values.length = k;
          else while (values.length < k) values.push(null);
        }
        values.push(points.y[j]);
      }
      return values;
    }
  }
  // With spanGaps, an absent suffix draws and hovers exactly like nulls.
  // The other run often ended earlier on the same step grid.
  let length = steps.length;
  if (trim) {
    if (!points.size) return NO_POINTS;
    const end = points.x[points.size - 1];
    if (steps[points.size - 1] === end) return points.y;
    length = lowerBound(length, i => steps[i] < end, points.size) + 1;
  }
  const holes = length >= 32 * 1024 && points.size * 4 >= length;
  const values = holes ? new Array(length) : new Array(length).fill(null);
  if (holes) gappedNumbers.add(values);
  const start = length - points.size;
  // The sorted union contains every point. If the first point leaves
  // exactly enough slots for all of them, they fill the entire suffix.
  // Writing from zero avoids costly sparse insertion in Firefox.
  if (holes && start >= 4096 && steps[start] === points.x[0]) {
    const y = points.y;
    for (let i = 0; i < y.length; i++) values[i] = y[y.length - 1 - i];
    return values.reverse();
  }
  // On a dense integer axis each step gives its own exact index,
  // even if this run logged at a different cadence.
  if (integerAxes.get(steps) && integerAxes.has(points.x)) {
    const x = points.x, y = points.y;
    if (holes && x[0] - steps[0] >= 4096 && steps[length - 1] === x[x.length - 1]) {
      const end = steps[length - 1];
      for (let j = x.length - 1; j >= 0; j--) values[end - x[j]] = y[j];
      return values.reverse();
    }
    const base = steps[0];
    for (let j = 0; j < x.length; j++) values[x[j] - base] = y[j];
    return values;
  }
  for (let i = steps[start] === points.x[0] ? start : 0, j = 0; i < length; i++) {
    if (points.x[j] === steps[i]) values[i] = points.y[j++];
  }
  return values;
}

const metricLittleEndian = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;
function undoMetricDeltas(frames) {
  // Restore the exact 32-bit words, including headers, before interpreting
  // any floating-point values. Both paths wrap sums at 2**32.
  if (metricLittleEndian && !(frames.byteOffset % 4) && !(frames.byteLength % 4)) {
    const words = new Int32Array(frames.buffer, frames.byteOffset, frames.byteLength / 4);
    for (let i = 4; i < words.length; i++) words[i] = (words[i] + words[i - 4]) | 0;
  } else {
    for (let i = 16; i < frames.byteLength; i += 4)
      frames.setUint32(i, frames.getUint32(i, true) + frames.getUint32(i - 16, true), true);
  }
}

// Let input and paint through, but bound the wait for background priority.
async function yieldForMetrics(source) {
  if (globalThis.scheduler?.postTask && globalThis.AbortSignal?.timeout && (!source || AbortSignal.any)) {
    const budget = AbortSignal.timeout(48);
    const signal = source ? AbortSignal.any([source, budget]) : budget;
    try {
      await scheduler.postTask(() => {}, { priority: "background", signal });
    } catch (error) {
      if (error !== budget.reason || source?.aborted) throw error;
    }
  } else await new Promise(resolve => setTimeout(resolve, 0));
}

// One network response can carry several independent pages. A short
// read must leave the caller's cursor at the last complete page.
async function* metricBatches(res, request) {
  // A first page can take many seconds on a slow link. Read it in
  // pieces too, so its idle timer observes progress. Older servers
  // omit its decoded byte count.
  const single = !res.headers.has("X-Metrics-Pages");
  const size = single ? Number(res.headers.get("X-Metrics-Bytes")) : 0;
  let {reader, buffer} = single && (!size || !res.body?.getReader) ? {} :
    readChunks(res.body, size > 0 ? Math.min(size, 128 << 10) : 128 << 10);
  let chunk = new Uint8Array();
  const take = async (dst, n) => {
    for (let i = 0; i < n;) {
      if (!chunk.length) {
        // A priority change may shorten the deadline while this read
        // is pending. Observe progress even on a very slow connection.
        const {value, done} = await reader.read(buffer);
        if (done) throw new Error("incomplete metric page");
        if (buffer) buffer = new Uint8Array(value.buffer);
        request?.progress();
        chunk = value;
      }
      const used = Math.min(n - i, chunk.length);
      dst.set(chunk.subarray(0, used), i);
      chunk = chunk.subarray(used);
      i += used;
    }
    return new DataView(dst.buffer, 0, n);
  };
  try {
    if (single) {
      let frame;
      if (reader) {
        if (size < 0 || size > (4 << 20) || size % 8) throw new Error("invalid metric page length");
        frame = await take(new Uint8Array(size), size);
        if (chunk.length || !(await reader.read(buffer)).done) throw new Error("unexpected metric page length");
      } else frame = new DataView(await res.arrayBuffer());
      request?.stop();
      const start = performance.now();
      yield [Number(res.headers.get("X-Metrics-Offset")), frame];
      // A dense first page can spend most of a frame decoding. Let input
      // run before laying out every chart, as between streamed pages.
      if (performance.now() - start >= 8) await new Promise(resolve => setTimeout(resolve, 0));
      return;
    }
    // The reader consumes each frame before advancing this generator. Reuse
    // the largest page in the current response, including for shorter tails.
    const prefix = new Uint8Array(12);
    let page;
    while (true) {
      const header = await take(prefix, 12);
      const n = header.getUint32(0, true);
      const cursor = Number(header.getBigUint64(4, true));
      if (!n && !cursor) {
        if (!page) throw new Error("empty metric response");
        return;
      }
      if (n > (4 << 20) || n % 8) throw new Error("invalid metric page length");
      // Adjacent pages often differ by a few samples. Leave a little
      // spare space without crossing the page limit.
      if (!page || page.length < n) page = new Uint8Array(Math.min(4 << 20, n + (n >> 6)));
      // Waiting on the browser isn't network inactivity.
      const frame = await take(page, n);
      request?.stop();
      yield [cursor, frame];
      const source = request?.controller.signal;
      await yieldForMetrics(source);
      if (!source?.aborted) request?.progress();
    }
  } finally {
    await reader?.cancel().catch(() => {});
  }
}

// Only allocate chart arrays for keys used by a plot or headline tile.
// The catalog keeps producers in first-seen order, usually one per key.
class MetricColumn {
  constructor(slot, key, producer) {
    this.slot = slot;
    this.key = key;
    this.producer = producer;
    this.offset = 0;
  }

  get points() { return this._points ??= new MetricPoints(this.slot); }
}

// Catalogs, traces and run discovery each get a deadline, even when live
// polling is paused. Let a retry wait longer on a slow disk or connection.
class ReadDeadline {
  constructor(retry, controller = new AbortController()) {
    this.controller = controller;
    this.retry = retry;
    this.progress();
  }

  stop() {
    clearTimeout(this.timer);
    this.timer = null;
  }

  progress(ms = this.widened ? 1800 : this.retry ? 120000 : 30000) {
    // A stream can arrive in thousands of pieces. Renew its deadline
    // without cancelling and registering a timer for every chunk.
    const deadline = performance.now() + ms;
    const later = deadline >= this.deadline;
    this.deadline = deadline;
    if (this.timer != null && later) return;
    clearTimeout(this.timer);
    const check = () => {
      const remaining = this.deadline - performance.now();
      if (remaining > 0) {
        this.timer = setTimeout(check, Math.ceil(remaining));
        return;
      }
      this.expired = true;
      this.controller.abort();
    };
    this.timer = setTimeout(check, ms);
  }

  // A retry gets a longer deadline unless new columns are waiting
  // behind it. Keep a shared page if it is still making progress.
  prioritize(newColumns = false) {
    // A tab change can promote a page before the new columns are
    // known. Progress in between may have restored the long deadline.
    const widened = newColumns && !this.widened;
    this.widened ||= newColumns;
    if (this.timer != null && (widened || (!this.retry && !this.urgent))) {
      this.urgent = true;
      this.progress(1800);
    }
  }
}

function metricCatalog() {
  return {
    offset: 0, byKey: new Map(), sortedKeys: null, matches: new Map(),
    timeKeys: new Set(), windowKeys: new Set(), timeZero: null, maxStep: null,
  };
}

class MetricReader {
  constructor(name, store) {
    this.base = "api/runs/" + encodeURIComponent(name) + "/metrics";
    this.store = store;
    this.controller = new AbortController();
    this.active = new Set();
    this.reset();
  }

  destroy({ chartsDisposed = false } = {}) {
    this.controller.abort();
    this.catalog?.controller.abort();
    if (chartsDisposed && typeof ArrayBuffer.prototype.transfer === "function") {
      // A run switch has already destroyed every chart using these arrays.
      // Shared axes can appear more than once. Never detach NO_POINTS.
      for (const c of this.active) {
        const { x, y } = c.points;
        if (x.buffer.byteLength >= 512 * 1024) x.buffer.transfer(0);
        if (y.buffer.byteLength >= 512 * 1024) y.buffer.transfer(0);
      }
    }
    this.releasePage();
  }

  releasePage() {
    this.page?.controller.abort();
    // Singleton markers in old plots can still reference these points.
    for (const c of this.active) {
      c.points.clear();
      c.offset = 0;
    }
    this.active.clear();
    this.seriesFailed = false;
  }

  reset(generation = null) {
    this.releasePage();
    this.preview = null;
    this.generation = generation;
    this.columns = [];
    this.complete = true;
    this.training = 0;
    const m = this.store;
    if (m === state.metrics) m.renderedKeys = -1;
    Object.assign(m, metricCatalog());
  }

  pause() {
    this.releasePage();
    if (this.advancing) {
      this.catalog?.controller.abort();
      this.complete = false;
      this.controller.abort();
    }
  }

  // Don't put speculative indexing ahead of first paints across runs.
  // Regular polls, explicit refreshes and repairs still check all readers.
  deferBackfill() {
    if (!this.generation || this.failed || this.controller.signal.aborted) return false;
    if (this.complete) return true;
    if (state.compare.runs.length > 1 && this.page?.batch.some(c => !c.offset)) {
      this.backfillPending = true;
      return true;
    }
    return false;
  }

  resumeBackfill() {
    if (!this.backfillPending) return;
    this.backfillPending = false;
    if (!this.controller.signal.aborted && rowsChartHere()) queueMetricsRefresh(true);
  }

  advance() {
    if (!this.advancing && this.controller.signal.aborted) this.controller = new AbortController();
    return this.advancing ??= this.advanceOnce();
  }

  async advanceOnce() {
    try {
      const changed = await this.readCatalog();
      this.failed = false;
      return changed;
    } catch (error) {
      if (this.controller.signal.aborted) return false;
      this.failed = true;
      throw error;
    } finally {
      this.advancing = null;
    }
  }

  async readCatalog() {
    const m = this.store;
    const qs = new URLSearchParams({ after: m.offset, ahead: true });
    if (m !== state.metrics && !this.source) qs.set("compare", "true");
    if (this.generation) qs.set("generation", this.generation);
    else {
      qs.set("compact", "true");
      qs.set("prefixes", "true");
    }
    // A catalog may arrive every few hundred milliseconds during inference
    // backfill. Ask for the visible inference slots on that same round trip.
    const after = m.offset;
    let visible;
    if (this.generation && after && !this.complete && !this.training && this.active.size <= 64) {
      visible = [...this.active].filter(c => c.producer === "infer").map(c => c.slot);
      if (visible.length) qs.set("visible", visible.join(","));
    }
    const read = async (initial, retry = false) => {
      if (this.controller.signal.aborted) return null;
      const request = this.catalog = new ReadDeadline(retry, initial?.controller);
      try {
        if (initial?.catalog) return await initial.catalog;
        if (retry) qs.delete("visible"); // Retry a damaged frame as an ordinary catalog.
        const res = await checkedFetch(this.base + "/catalog?" + qs, {signal: request.controller.signal});
        const size = res.headers.get("X-Metrics-Preview");
        if (size == null) return await res.json();
        const body = new Uint8Array(await res.arrayBuffer());
        const n = Number(size), split = body.length - n;
        if (!Number.isInteger(n) || n < 0 || n > (16 << 10) || n % 8 || split <= 0)
          throw new Error("invalid metrics preview length");
        const data = JSON.parse(new TextDecoder().decode(body.subarray(0, split)));
        data.preview = body.slice(split);
        return data;
      } finally {
        request.stop();
        this.catalog = null;
      }
    };
    const initial = m.initial;
    m.initial = null;
    const data = (initial && await read(initial)) || await read().catch(async error => {
      if (this.controller.signal.aborted || !rowsChartHere()) throw error;
      await new Promise(resolve => setTimeout(resolve, 250));
      if (this.controller.signal.aborted || !rowsChartHere()) throw error;
      try {
        return await read(null, true);
      } catch (retry) {
        if (this.source && error.status === 404 && retry.status === 404) retry.missingPeer = true;
        throw retry;
      }
    });
    if (this.controller.signal.aborted) return false;
    if (data.run_ref) {
      this.base = "api/runs/" + encodeURIComponent(data.run_ref) + "/metrics";
      this.source = data.run_ref;
    }
    if (data.missing) {
      const changed = !!this.generation;
      if (changed) this.reset();
      return changed;
    }
    const reset = data.generation !== this.generation;
    if (reset) this.reset(data.generation);
    else if (m.offset !== data.offset) {
      const updated = data.producers && new Set(data.producers);
      for (const c of this.active) {
        if (!updated || updated.has(c.producer)) c.unchangedFrom = null;
        else if (c.offset === m.offset) c.offset = data.offset;
        else c.unchangedFrom ??= m.offset;
      }
    }
    if (!reset && visible?.length && data.preview instanceof Uint8Array)
      this.preview = { visible, after, end: data.offset, data: data.preview };
    m.offset = data.offset;
    m.maxStep = data.max_step;
    m.timeZero = data.time_zero;
    this.complete = data.complete;
    if (reset || data.snapshot) this.snapshot = !!data.snapshot;
    this.size = data.size;
    this.training = data.training_remaining;
    const priorSize = m.byKey.size;
    // Keep the sorted prefix when a live Metrics view discovers new keys.
    // Other views can still defer sorting until a pattern needs it.
    const inGrid = m === state.metrics && state.tab === "metrics";
    const sorted = inGrid ? m.sortedKeys : null;
    // The compact snapshot stores each column at its exact slot. Walk
    // the delta-coded permutation to recover the original producer order.
    const [keys, producers, axes, order, cuts] = data.columns ?? [];
    if (cuts) {
      for (let i = 1; i < keys.length; i++) {
        if (cuts[i]) keys[i] = keys[i - 1].slice(0, cuts[i]) + keys[i];
      }
    }
    const count = keys?.length ?? data.series.length;
    // Insert small live deltas directly into the existing sorted list.
    const insert = sorted && count <= 64;
    let slot = 0;
    for (let i = 0; i < count; i++) {
      const row = data.series[i];
      slot = keys ? (order.length ? slot + order[i] : i) : row[0];
      const key = keys ? keys[slot] : row[1];
      const producer = keys ? producers[slot] : row[2];
      const axis = keys ? axes[slot] : row[3];
      if (!this.columns[slot]) {
        const column = new MetricColumn(slot, key, producer);
        this.columns[slot] = column;
        const group = m.byKey.get(key);
        // Nearly every key has just one producer, even in very wide catalogs.
        if (!group) {
          m.byKey.set(key, column);
          if (insert) sorted.splice(metricKeyIndex(sorted, key), 0, key);
          else sorted?.push(key);
        } else if (Array.isArray(group)) group.push(column);
        else m.byKey.set(key, [group, column]);
      }
      if (axis & 1) m.timeKeys.add(key);
      if (axis & 2) m.windowKeys.add(key);
    }
    if (priorSize !== m.byKey.size) {
      if (!insert) m.sortedKeys = sorted?.sort() ?? null;
      m.matches.clear();
    }
    const reordered = new Set();
    if (data.order.length) {
      const prior = m.byKey;
      m.byKey = new Map();
      for (const slot of data.order) {
        const column = this.columns[slot], key = column.key;
        const group = prior.get(key);
        if (!Array.isArray(group)) m.byKey.set(key, group);
        else {
          const i = appendToGroup(m.byKey, key, column);
          if (group[i] !== column) reordered.add(key);
        }
      }
    }
    if (reset) return true;
    if (!data.series.length && !reordered.size) return false;
    // A new, unrelated family need not destroy settled plots. The
    // regular demand pass still appends data for their visible keys.
    if (inGrid && activeFilter && canKeepMetricGrid(this)) {
      const visible = key => activeFilter.test(key);
      if (data.series.some(([, key]) => visible(key)) || [...reordered].some(visible)) return true;
      m.renderedKeys = m.byKey.size;
      return false;
    }
    if (inGrid && !activeFilter &&
        m.allLayout === "flat" && priorSize > 1024 && m.renderedKeys === priorSize &&
        sorted && count <= 1024 && !reordered.size && m.byKey.size === priorSize + count &&
        canKeepMetricGrid(this) && m.grid.addFlatKeys(data.series)) {
      m.matched = m.renderedKeys = m.byKey.size;
      return false;
    }
    const view = state.metrics.overviewKeys;
    if (!view || state.tab !== "overview") return true;
    const changedKeys = data.series.map(row => row[1]);
    for (const key of reordered) changedKeys.push(key);
    if (changedKeys.some(key => view.explicit.has(key))) return true;
    if (!view.patterns.size) return false;
    // Resolve only the namespaces touched by this delta.
    if (changedKeys.length > 1) changedKeys.sort();
    for (const [pattern, entry] of view.patterns) {
      if (scanMetricKeys(changedKeys, pattern, entry)) return true;
    }
    return false;
  }

  demand(points, retain) {
    if (!this.generation) return;
    for (const column of this.active) {
      if (retain || points.has(column.points)) continue;
      column.points.clear();
      column.offset = 0;
      this.active.delete(column);
    }
    for (const series of points) {
      const column = this.columns[series.slot];
      if (!column || column._points !== series || this.active.has(column)) continue;
      column.unchangedFrom = null;
      this.active.add(column);
      if (this.page) this.page.prioritize(!this.page.batch.includes(column));
    }
    // A scrolled-away plot must not hold the next viewport behind its
    // download. Keep a shared request while any of its columns are visible.
    if (this.page && !this.page.batch.some(c => this.active.has(c))) this.page.controller.abort();
    if (this.page?.widened && ![...this.active].some(c => !c.offset && !this.page.batch.includes(c))) {
      this.page.widened = this.page.urgent = false;
      if (this.page.timer != null) this.page.progress();
    }
    if (!this.reading) this.load();
  }

  async load(retry = true) {
    this.reading = true;
    try {
      while (this.active.size && rowsChartHere()) {
        const generation = this.generation;
        const end = this.store.offset;
        const stale = [...this.active].filter(c => c.offset < end);
        if (!stale.length) {
          if (this.seriesFailed) {
            this.seriesFailed = false;
            metricProgress();
          }
          return;
        }
        // Draw new columns before paging through existing history.
        let after = stale.some(c => !c.offset) ? 0 : stale[0].offset;
        const batch = stale.filter(c => c.offset === after).slice(0, 64);
        // Add nearby slots only to a first page the viewport already
        // needs. Never start a request just to read ahead.
        const nearby = this.store.grid?.nextColumns;
        if (nearby && !after && retry && this.complete && this.snapshot) {
          for (const column of nearby) {
            if (this.active.size >= 64) break;
            if (this.active.has(column) || this.columns[column.slot] !== column) continue;
            column.unchangedFrom = null;
            this.active.add(column);
            batch.push(column);
          }
        }
        const qs = new URLSearchParams({ generation, after, end, delta: true });
        if (after && stale.length <= 64 &&
            typeof ReadableStream !== "undefined" && DataView.prototype.getBigUint64) {
          qs.set("stream", "true");
          // After a tab or filter change, visible columns may have
          // different cursors. Give each group a shorter turn.
          qs.set("pages", batch.length === stale.length ? "18" : "4");
        }
        const page = this.page = new ReadDeadline(!retry);
        const { controller } = page;
        page.batch = batch;
        const slots = batch.map(c => c.slot);
        let res;
        // A scrolled viewport, slow previous request or interrupted read can
        // change the batch. Consume only an exact range and slot set.
        const cached = this.preview;
        this.preview = null;
        if (cached && after === cached.after && end === cached.end &&
            slots.length === cached.visible.length && slots.every(s => cached.visible.includes(s))) {
          res = new Response(cached.data, {
            headers: { "X-Metrics-Offset": String(end), "X-Metrics-Encoding": "delta32" }
          });
        }
        if (!after && this.complete && this.snapshot) {
          // One immutable URL per column set and exact source cursor.
          const range = new URLSearchParams({generation, end, slots: slots.slice().sort((a, b) => a - b).join(",")});
          res = await fetch(this.base + "/series?" + range, {signal: controller.signal});
          if ([400, 404, 405, 414, 422, 431].includes(res.status)) {
            this.snapshot = false;
            res = null;
          }
        }
        res ??= await fetch(this.base + "/series?" + qs, postJSON(slots, controller.signal));
        if (controller.signal.aborted || generation !== this.generation) {
          page.stop();
          continue;
        }
        page.progress();
        if (res.status === 409) {
          // Re-read a stale catalog. A persistent conflict must not keep
          // tearing down the same view and starting over without a delay.
          if (performance.now() < this.repairAfter) {
            retry = false;
            throw new Error("metrics catalog is stale");
          }
          this.repairAfter = performance.now() + POLL_MS;
          this.reset();
          queueMetricsRefresh();
          return;
        }
        if (!res.ok) throw new Error("metrics series: " + res.status);
        const touched = new Set();
        // Limit speculative reservations to one million steps per
        // column and four million across the requested series.
        const maxSpare = Math.min(1 << 20, (4 << 20) / this.active.size);
        const decode = { remaining: null, scratch: NO_POINTS, maxSpare };
        let tiles = false;
        let paintedAt = performance.now();
        const flush = async () => {
          if (touched.size && generation === this.generation && rowsChartHere()) {
            const paint = updateCharts(touched, controller.signal, decode.patched);
            if (tiles && state.tab === "overview") updateTrainHead();
            if (paint) await paint;
            touched.clear();
            tiles = false;
          }
        };
        try {
          for await (const [cursor, frames] of metricBatches(res, page)) {
            if (controller.signal.aborted || generation !== this.generation) break;
            if (!(cursor > after && cursor <= end)) throw new Error("invalid metrics cursor");
            // Sparse steps can still hide long histories. Don't decode
            // speculative columns on large or multi-page responses.
            const { grid, nearCards } = this.store;
            if (grid && nearCards && !grid.largeHistory && (cursor < end || frames.byteLength > (512 << 10))) {
              grid.largeHistory = true;
              if (nearby?.length || grid.nextColumns?.length) requestPanelPoints(nearCards);
            }
            const axes = new Map();
            // A final page can update displayed y values in place unless
            // any plot is still waiting for a staged first paint.
            decode.commit = after > 0 && cursor === end &&
              !state.metrics.charts.some(e => e.u && e.u.data[0].length < FIRST_PAINT_POINTS);
            decode.remaining = this.size >= cursor ? (this.size - cursor) / cursor : null;
            if (res.headers.get("X-Metrics-Encoding") === "delta32") undoMetricDeltas(frames);
            for (let i = 0; i < frames.byteLength;) {
              const column = this.columns[frames.getUint32(i, true)];
              const flags = frames.getUint32(i + 4, true);
              const count = flags & 0x7fffffff;
              i += 8;
              if (this.active.has(column) && column.offset === after) {
                touched.add(column.key);
                tiles ||= state.metrics.tiles.has(column.points);
                column.points.read(frames, i, count, !!(flags & 0x80000000), axes, decode);
              }
              i += count * 16;
            }
            for (const column of batch) {
              if (!this.active.has(column) || column.offset !== after) continue;
              // The catalog can get ahead of a slow page. Once that
              // page reaches an unchanged producer's suffix, skip it.
              column.offset = column.unchangedFrom != null && cursor >= column.unchangedFrom ? this.store.offset : cursor;
              // Rotate partial pages so every visible batch makes progress.
              if (batch.length < stale.length) {
                this.active.delete(column);
                this.active.add(column);
              }
            }
            if (cursor === end) this.repairAfter = 0;
            // Queued charts can finish drawing long after flush returns.
            // Give the stream one interval after that draw, but at most
            // two intervals per reader even if other charts keep drawing.
            const now = performance.now();
            const last = Math.max(paintedAt, state.metrics.stagedAt || 0);
            const due = cursor < end && (now - last >= 180 || now - paintedAt >= 360);
            if (decode.patched || due) {
              await flush();
              paintedAt = performance.now();
              if (due && batch.length < stale.length) break;
            }
            after = cursor;
            // Give brand-new columns their first points immediately.
            if ([...this.active].some(c => !c.offset)) break;
          }
        } finally {
          page.stop();
          // Paint completed pages even if a later page was interrupted.
          await flush();
          this.resumeBackfill();
        }
      }
    } catch (err) {
      if (this.controller.signal.aborted) return;
      if (this.page?.controller.signal.aborted && !this.page.expired) {
        if (this.active.size && rowsChartHere()) requestChartData();
        return;
      }
      if (retry && this.page && rowsChartHere()) {
        // A paused run may have no more polls. Resume once from the last
        // committed cursor, unless the user or a newer request moved on.
        const { batch } = this.page;
        setTimeout(() => {
          if (!this.reading && rowsChartHere() && batch.some(c => this.active.has(c))) this.load(false);
        }, 250);
        return;
      }
      // New columns can arrive while a previous viewport is retrying.
      // That retry has never requested them. A paused view won't poll.
      if (this.page?.retry && this.page.widened && rowsChartHere()) {
        requestChartData();
        return;
      }
      this.seriesFailed = true;
      console.warn("could not load metrics", err);
      if (rowsChartHere()) $(chartView().status).textContent = "could not load metrics";
    } finally {
      this.page?.stop();
      this.page = null;
      this.reading = false;
      this.resumeBackfill();
    }
  }
}

let metricFrame = 0;
function requestChartData() {
  if (!metricFrame) metricFrame = requestAnimationFrame(syncChartData);
}

function syncChartData() {
  cancelAnimationFrame(metricFrame);
  metricFrame = 0;
  const m = state.metrics;
  if (m.rebuildComparison) {
    renderMetricsBody();
    metricProgress();
    return;
  }
  if (m.waitCharts) return;
  // A filter without matches may receive no intersections. Let the
  // remount below finish even when the set of nearby cards is empty.
  if (!m.remounting && m.nearCards && rowsChartHere()) return requestPanelPoints(m.nearCards);
  const points = new Set();
  if (rowsChartHere()) {
    if (state.tab === "overview") for (const p of m.tiles) points.add(p);
    for (const chart of m.charts) if (chart.u) for (const s of chart.series) points.add(s.points);
  }
  // IntersectionObserver runs after the frame. During a remount keep
  // previous columns for one frame so visible plots can reuse them.
  for (const {store} of compareStores()) store.reader?.demand(points, m.remounting);
  if (m.remounting) {
    m.remounting = false;
    requestChartData();
  }
}

function queueMetricsRefresh(pendingOnly = false) {
  const m = state.metrics;
  if (pendingOnly && m.refreshTimer != null) return;
  clearTimeout(m.refreshTimer);
  m.refreshTimer = setTimeout(() => {
    m.refreshTimer = null;
    if (m === state.metrics && isChartTab()) fetchMetrics(pendingOnly);
  }, 0);
}

function metricProgress() {
  if (!rowsChartHere()) return;
  const m = state.metrics;
  const readers = compareStores().map(s => s.store.reader);
  const reader = readers.find(r => r && !r.advancing && !r.complete && !r.failed);
  const status = $(chartView().status);
  if (readers.some(r => r?.controller.signal.aborted && !r.advancing)) {
    // A rapid return can join an abort from the previous tab.
    queueMetricsRefresh();
  } else if (reader?.training) {
    status.textContent = "loading training history · " + Math.floor(100 * (1 - reader.training / reader.size)) + "%";
    queueMetricsRefresh(true);
  } else if (reader) {
    const percent = Math.floor(100 * reader.store.offset / reader.size);
    status.textContent = "loading history · " + percent + "%";
    queueMetricsRefresh(true);
  } else if (readers.some(r => r?.failed || (r?.seriesFailed && r.active.size))) {
    status.textContent = m.reader?.failed || (m.reader?.seriesFailed && m.reader.active.size)
      ? "could not load metrics" : "could not load comparison";
  } else if (state.tab === "metrics" && m.searches.metrics.trim()) {
    status.textContent = m.matched + " / " + m.byKey.size + " keys";
  } else {
    status.textContent = "";
  }
}
