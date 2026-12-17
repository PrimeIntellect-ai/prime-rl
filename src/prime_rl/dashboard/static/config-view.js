// The syntax of an offscreen row costs many more nodes than its text.
// Keep searchable text blocks and expand only visible blocks into markup.
// A single wide value can dominate paint and scrolling. Keep the runs
// inline so native Find and selection can span them.
function configText(text) {
  const runs = text.length > 8192 && textRuns(text);
  if (runs) return runs.map(part => "<span>" + esc(part) + "</span>").join("");
  if (text.length < 65536 || /[^ -~]/.test(text)) return esc(text);
  let html = "";
  for (let i = 0; i < text.length;) {
    const limit = i + 16384;
    const end = limit + 512 < text.length ? limit : text.length;
    html += `<span class="cfg-run">${esc(text.slice(i, end))}</span>`;
    i = end;
  }
  return html;
}

function configHit(text, from, start, end) {
  return configText(text.slice(from, start)) + `<mark class="hit">${configText(text.slice(start, end))}</mark>`;
}

function configMark(text, pattern, groups, record) {
  if (!pattern || !text) return configText(text);
  let from = 0, html = "";
  // A single value can contain hundreds of thousands of matches. Keep
  // the first mark for scrollIntoView, then page the rest as inline text.
  const offsets = groups && text.length >= 64 && !text.includes("\x00") ? [] : null;
  const groupSize = text.length < 16384 ? 128 : 256;
  const flush = end => {
    const id = groups.push(Uint32Array.from(offsets)) - 1;
    html += `<span data-cfg-hits="${id}">${esc(text.slice(from, end))}</span>`;
    offsets.length = 0;
    from = end;
  };
  configMatches(text, pattern, (start, end) => {
    if (record) record(start, end);
    if (offsets && from) {
      offsets.push(start - from, end - from);
      if (offsets.length === 2 * groupSize) flush(end);
    } else {
      html += configHit(text, from, start, end);
      from = end;
    }
  });
  if (offsets?.length) flush(from + offsets.at(-1));
  return html + configText(text.slice(from));
}

const TOML_KINDS = ["j-num", "j-str", "j-lit", "hit"];

// CSS highlights color existing text without rebuilding a long wrapped
// row on each scroll. Retain ranges only for visible syntax groups.
function paintTomlColors(span, visible) {
  if (!visible) {
    for (const [layer, range] of span.colors) layer.delete(range);
    span.colors = null;
    return;
  }
  const offsets = span.group.colors;
  const node = span.firstChild;
  const layers = state.config.layers ??= new Map();
  span.colors = [];
  for (let i = 0; i < offsets.length; i += 3) {
    const name = "config-" + TOML_KINDS[offsets[i + 2]];
    if (!layers.has(name)) {
      const layer = new Highlight();
      if (name === "config-hit") layer.priority = 1;
      CSS.highlights.set(name, layer);
      layers.set(name, layer);
    }
    const layer = layers.get(name);
    const range = new StaticRange({
      startContainer: node, startOffset: offsets[i], endContainer: node, endOffset: offsets[i + 1],
    });
    layer.add(range);
    span.colors.push([layer, range]);
  }
}

// Use the measured offsets, never re-run an anchored regex on a fragment.
// Keep both endpoints of a drag or Find selection intact across scrolling.
function paintConfigHits(span, visible, pending, range) {
  pending.delete(span);
  if (!span.isConnected || span.rich === visible) return;
  if (span.group.colors) {
    span.rich = visible;
    return paintTomlColors(span, visible);
  }
  if (range && !range.collapsed && range.intersectsNode(span)) {
    pending.set(span, visible);
    return;
  }
  span.rich = visible;
  const text = span.textContent;
  if (!visible) {
    span.textContent = text;
    return;
  }
  const offsets = span.group;
  let from = 0, html = "";
  for (let i = 0; i < offsets.length; i += 2) {
    const start = offsets[i], end = offsets[i + 1];
    html += configHit(text, from, start, end);
    from = end;
  }
  span.innerHTML = html + configText(text.slice(from));
}

function observeConfigHits(block, groups) {
  if (!groups.length) return;
  const config = state.config;
  if (!config.marks) {
    const pending = config.pendingMarks = new Map();
    config.marks = new IntersectionObserver(entries => {
      if (config !== state.config || config.pendingMarks !== pending) return;
      const selection = getSelection();
      const range = selection.rangeCount ? selection.getRangeAt(0) : null;
      for (const {target, isIntersecting} of entries) paintConfigHits(target, isIntersecting, pending, range);
    }, {root: $("#config-view"), rootMargin: "80px 280px"});
  }
  for (const span of block.querySelectorAll("[data-cfg-hits]")) {
    span.rich = false;
    span.group = groups[span.dataset.cfgHits];
    config.marks.observe(span);
  }
}

function disposeConfigPages(config) {
  config.pages?.dispose();
  config.pages = null;
  config.marks?.disconnect();
  config.marks = config.pendingMarks = null;
  if (config.layers) {
    for (const name of config.layers.keys()) CSS.highlights.delete(name);
    config.layers = null;
  }
}

// A single TOML row can have more tokens than an entire ordinary config.
// Keep native marks for all hits until the usual deferral threshold, then
// keep the first matching group as a scroll target.
function tomlGroups(line, groups, render, deferHits) {
  const offsets = [];
  let html = "", chunk = "", from = 0, end = 0, first = true, hit = false;
  const record = (a, b) => {
    offsets.push(end - from + a, end - from + b, TOML_KINDS.length - 1);
    hit = true;
  };
  const flush = () => {
    if (offsets.length < 3 * 24 || (hit && first)) html += chunk;
    else {
      const id = groups.push({colors: Uint16Array.from(offsets)}) - 1;
      html += `<span data-cfg-hits="${id}">${esc(line.slice(from, end))}</span>`;
    }
    if (hit) first = false;
    hit = false;
    from = end;
    chunk = "";
    offsets.length = 0;
  };
  configTomlParts(line, (part, cls) => {
    const kind = TOML_KINDS.indexOf(cls);
    // A long part can have its own deferred hits. Never nest groups.
    const short = part.length < 64 && (!cls || kind >= 0);
    const markup = render(part, cls, short && deferHits && record);
    if (!short || (!deferHits && markup.includes("<mark "))) {
      flush();
      html += markup;
      end += part.length;
      from = end;
      return;
    }
    const start = end - from;
    if (cls) offsets.push(start, start + part.length, kind);
    chunk += markup;
    end += part.length;
    if (offsets.length >= 3 * 128 || end - from >= 8192) flush();
  });
  flush();
  return html;
}

function configHtml(doc, pattern, from, to, folded = null, groups = null) {
  const deferred = doc.hits >= 8192 && typeof IntersectionObserver !== "undefined" ? groups : null;
  let html = "";
  const render = (part, cls, record) => {
    const inner = configMark(part, pattern, deferred, record);
    if (!cls) return inner;
    if (cls === "j-ellip") return `<span class="j-ellip">${inner}`;
    return `<span class="${cls}">${inner}</span>`;
  };
  const emit = (part, cls) => { html += render(part, cls); };
  for (let row = from; row < to; row++) {
    if (doc.ends?.[row]) {
      // Small documents retain native nested details. A paged summary
      // instead controls a range, which may span many text blocks.
      const open = folded?.has(row) ? "" : " open";
      const id = folded ? ` data-config-row="${row}"` : "";
      html += `<details class="j-fold"${open}${id}><summary class="j-line">`;
      configParts(doc, row, emit);
      html += "</span></summary>";
      if (folded) html += "</details>";
    } else {
      html += doc.ends ? '<div class="j-line">' : '<div class="t-line">';
      if (!doc.ends && doc.starts[row + 1] - doc.starts[row] - 1 >= 65536 && groups &&
          typeof IntersectionObserver !== "undefined" && globalThis.CSS?.highlights &&
          globalThis.Highlight && globalThis.StaticRange) {
        const line = doc.text.slice(doc.starts[row], doc.starts[row + 1] - 1);
        if (/[\r\x00]/.test(line)) configTomlParts(line, emit);
        else html += tomlGroups(line, groups, render, deferred !== null);
      } else configParts(doc, row, emit);
      html += "</div>";
      if (!folded && doc.ends) {
        const line = doc.text.slice(doc.starts[row], doc.starts[row + 1] - 1).trimStart();
        if (line[0] === "}" || line[0] === "]") html += "</details>";
      }
    }
  }
  return html;
}

const CONFIG_ROWS = 96;

class ConfigPages {
  constructor(view, doc, pattern) {
    this.view = view;
    this.doc = doc;
    this.pattern = pattern;
    this.closed = new Set();
    this.blocks = [];
    // Avoid the browser's maximum scroll height. Keep distant text
    // searchable, with a shorter line height. Expand it before it enters
    // the viewport. One outer block holds many individually painted pages.
    this.compact = doc.n > 600000;
    this.group = doc.n > 50000 ? CONFIG_ROWS * 16 : CONFIG_ROWS;
    if (this.compact) {
      view.style.setProperty("--cfg-step", `${11000000 / doc.n}px`);
      view.style.overflowAnchor = "none";
    }
    this.observer = new IntersectionObserver(entries => this.intersect(entries), {root: view, rootMargin: "850px 0px"});
    const fragment = document.createDocumentFragment();
    const focus = Math.max(0, doc.first);
    for (let from = 0; from < doc.n; from += this.group) {
      const block = this.block(from, Math.min(from + this.group, doc.n), this.group > CONFIG_ROWS);
      this.blocks.push(block);
      this.paint(block, focus >= from && focus < block.to, focus);
      fragment.append(block);
    }
    view.replaceChildren(fragment);
  }

  block(from, to, outer) {
    const block = document.createElement("div");
    block.className = this.doc.ends ? "cfg-block cfg-json" : "cfg-block";
    block.from = from;
    block.to = to;
    block.outer = outer;
    block.ranges = [[from, to]];
    if (outer && this.compact) block.classList.add("cfg-compact");
    this.observer.observe(block);
    return block;
  }

  intersect(entries) {
    if (this.disposed || !this.view.clientHeight) return;
    const resize = [];
    const {scrollTop, scrollHeight, clientHeight} = this.view;
    const end = scrollTop > 0 && scrollHeight - clientHeight - scrollTop < 1;
    const selection = window.getSelection();
    const center = this.view.getBoundingClientRect().top + clientHeight / 2;
    for (const {target, isIntersecting, boundingClientRect: rect} of entries) {
      if (target.hidden || !target.isConnected || target.rich === isIntersecting) continue;
      // Do not invalidate a drag selection, native find or keyboard focus.
      if (!selection.isCollapsed && selection.containsNode(target, true)) continue;
      if (!isIntersecting && target.contains(document.activeElement)) continue;
      const portion = rect.height ? Math.max(0, Math.min(1, (center - rect.top) / rect.height)) : 0;
      this.paint(target, isIntersecting, target.from + Math.floor(portion * (target.to - target.from - 1)));
      if (this.compact && target.outer && portion) resize.push([target, portion, rect.height]);
    }
    if (resize.length) {
      // Preserve the character under the viewport edge as earlier blocks
      // shrink and the destination block returns to its real height.
      let delta = 0;
      for (const [block, fraction, height] of resize) {
        delta += fraction * (block.getBoundingClientRect().height - height);
      }
      // The browser may have clamped scrollTop while we replaced the
      // first block. Always apply the delta to the original position.
      this.view.scrollTop = end ? this.view.scrollHeight : scrollTop === 0 ? 0 : scrollTop + delta;
    }
  }

  paint(block, rich, focus) {
    const groups = [];
    if (block.rich && state.config.marks) {
      for (const span of block.querySelectorAll("[data-cfg-hits]")) {
        state.config.marks.unobserve(span);
        state.config.pendingMarks.delete(span);
        if (span.colors) paintTomlColors(span, false);
      }
    }
    if (block.outer && block.rich) {
      for (const child of block.children) this.observer.unobserve(child);
    }
    block.rich = rich;
    block.classList.toggle("cfg-plain", !rich);
    const {text, starts} = this.doc;
    const children = rich && block.outer ? document.createDocumentFragment() : null;
    let body = "", count = 0;
    for (const [from, to] of block.ranges) {
      if (children) {
        for (let start = from; start < to; start += CONFIG_ROWS) {
          const child = this.block(start, Math.min(start + CONFIG_ROWS, to), false);
          this.paint(child, focus >= start && focus < child.to);
          children.append(child);
        }
      } else if (rich) {
        body += configHtml(this.doc, this.pattern, from, to, this.closed, groups);
      } else {
        if (count) body += "\n";
        if ((!this.doc.indent && !this.closed.size) || (block.outer && this.compact)) body += text.slice(starts[from], starts[to] - 1);
        else body += this.expanded([[from, to]]).body;
      }
      count += to - from;
    }
    block.style.setProperty("--cfg-rows", count);
    if (children) block.replaceChildren(children);
    else if (rich) {
      block.innerHTML = body;
      observeConfigHits(block, groups);
    } else if (!this.doc.ends && !this.compact && body.length > 8192) {
      // Compact copy and reveal use offsets in a single text node.
      block.replaceChildren();
      appendTextRuns(block, body);
    } else block.textContent = body;
  }

  expanded(ranges, start, end) {
    const {text, starts, indent} = this.doc;
    const lines = [], padding = [];
    let offset = 0, a = start, b = end;
    for (const [from, to] of ranges) {
      for (let i = from; i < to; i++) {
        const spaces = indent?.[i] || 0;
        if (offset <= start) a += spaces;
        if (offset < end) b += spaces;
        let line = (padding[spaces] ??= " ".repeat(spaces)) + text.slice(starts[i], starts[i + 1] - 1);
        offset += starts[i + 1] - starts[i];
        if (this.closed.has(i)) {
          // A collapsed summary replaces the hidden children and closing row.
          let summary = "";
          configParts(this.doc, i, part => { summary += part; });
          if (offset - 1 <= start) a += summary.length - line.length;
          if (offset - 1 <= end) b += summary.length - line.length;
          line = summary;
        }
        lines.push(line);
      }
    }
    return {body: lines.join("\n"), a, b};
  }

  copy(event) {
    if (!this.doc.indent || event.defaultPrevented || !event.clipboardData) return;
    const selection = window.getSelection();
    if (selection?.rangeCount !== 1 || selection.isCollapsed) return;
    const range = selection.getRangeAt(0);
    if (!this.view.contains(range.commonAncestorContainer) || !this.view.clientHeight) return;
    const blocks = this.blocks.filter(b => !b.hidden && range.intersectsNode(b));
    if (!blocks.some(b => b.classList.contains("cfg-compact") && !b.rich)) return;
    // Compact offscreen JSON stores one separator and the indentation
    // count per line. Expand only selected blocks, without laying them out.
    const {anchorNode, anchorOffset, focusNode, focusOffset} = selection;
    const chunks = [];
    try {
      for (const block of blocks) {
        if (block.classList.contains("cfg-compact") && !block.rich) {
          const start = range.startContainer === block.firstChild ? range.startOffset : undefined;
          const end = range.endContainer === block.firstChild ? range.endOffset : undefined;
          const {body, a, b} = this.expanded(block.ranges, start, end);
          chunks.push(body.slice(a, b));
        } else {
          // Preserve native summary, syntax and partial selection semantics.
          const piece = document.createRange();
          piece.selectNodeContents(block);
          if (block.contains(range.startContainer)) piece.setStart(range.startContainer, range.startOffset);
          if (block.contains(range.endContainer)) piece.setEnd(range.endContainer, range.endOffset);
          selection.removeAllRanges();
          selection.addRange(piece);
          chunks.push(selection.toString());
        }
      }
    } finally {
      selection.setBaseAndExtent(anchorNode, anchorOffset, focusNode, focusOffset);
    }
    event.clipboardData.setData("text/plain", chunks.join("\n"));
    event.preventDefault();
  }

  release() {
    const block = this.selected;
    if (!block || !block.isConnected || block.rich) return;
    this.selected = null;
    if (block.outer && this.compact) block.classList.add("cfg-compact");
    // Observe again to restore normal containment even if the user
    // moved to a different match without leaving the same text block.
    this.paint(block, true);
    this.observer.unobserve(block);
    this.observer.observe(block);
  }

  fold(row, focused) {
    if (this.closed.has(row)) this.closed.delete(row);
    else this.closed.add(row);
    // Preserve folds under a folded ancestor. Only touched blocks change.
    const hidden = [];
    for (const start of [...this.closed].sort((a, b) => a - b)) {
      if (!hidden.length || start >= hidden.at(-1)[1]) hidden.push([start + 1, this.doc.ends[start] + 1]);
    }
    let skip = 0;
    for (const block of this.blocks) {
      while (skip < hidden.length && hidden[skip][1] <= block.from) skip++;
      if (block.to <= row || block.from > this.doc.ends[row]) continue;
      const ranges = [];
      let from = block.from;
      for (let j = skip; j < hidden.length && hidden[j][0] < block.to; j++) {
        const [start, end] = hidden[j];
        if (from < start) ranges.push([from, start]);
        from = end;
      }
      if (from < block.to) ranges.push([from, block.to]);
      block.hidden = ranges.length === 0;
      if (block.hidden) continue;
      const trigger = block.from <= row && row < block.to;
      const changed = block.ranges.length !== ranges.length ||
        ranges.some(([a, b], i) => a !== block.ranges[i][0] || b !== block.ranges[i][1]);
      if (trigger || changed) {
        block.ranges = ranges;
        this.paint(block, trigger || block.rich, row);
        if (trigger && focused) block.querySelector(`[data-config-row="${row}"] summary`)?.focus({preventScroll:true});
      }
    }
  }

  dispose() {
    this.disposed = true;
    this.observer.disconnect();
    this.view.style.removeProperty("--cfg-step");
    this.view.style.removeProperty("overflow-anchor");
  }
}

document.addEventListener("copy", event => state.config.pages?.copy(event));

document.addEventListener("selectionchange", () => {
  const {pages, pendingMarks} = state.config;
  if (!pages && !pendingMarks && !state.config.text && !state.config.base) return;
  const selected = window.getSelection();
  const range = selected?.rangeCount ? selected.getRangeAt(0) : null;
  if (pendingMarks?.size) {
    for (const [span, visible] of [...pendingMarks]) paintConfigHits(span, visible, pendingMarks, range);
  }
  if (pages?.selected && (selected?.isCollapsed || !pages.selected.contains(selected?.focusNode))) pages.release();
  if (!range || range.collapsed) return;
  if (selected.focusNode !== selected.anchorNode &&
      !selected.focusNode.parentElement?.closest(".j-line, .t-line, .cfg-plain")?.contains(selected.anchorNode)) return;
  const view = $("#config-view"), node = selected.focusNode;
  if (!view.contains(node) || !view.clientHeight) return;
  const block = pages && node.parentElement?.closest(".cfg-plain");
  const clip = view.getBoundingClientRect();
  let rect = range.getBoundingClientRect();
  if (block?.classList.contains("cfg-compact") || rect.bottom < clip.top || rect.top > clip.bottom) {
    if (block && node === block.firstChild && pages.compact && block.outer) {
      // A selected text node must survive expansion. Promote its line
      // height first, then let the observer restore syntax on deselection.
      block.classList.remove("cfg-compact");
      if (pages.doc.indent && block.textContent.length && pages.selected !== block) {
        const {body, a, b} = pages.expanded(block.ranges, range.startOffset, range.endOffset);
        block.textContent = body;
        range.setStart(block.firstChild, a);
        range.setEnd(block.firstChild, b);
        selected.removeAllRanges();
        selected.addRange(range);
      }
      rect = range.getBoundingClientRect();
    }
    if (pages) pages.selected = block;
    view.scrollTop += rect.top - clip.top - view.clientHeight / 2;
  }
  if (rect.right < clip.left || rect.left > clip.right) view.scrollLeft += rect.left - clip.left - 12;
});

function indexConfigAsync(text, base, query, signal) {
  return searchWorker("#config-view", signal, async send => {
    if (!base) return (await send({text, query})).doc;
    // Keep the original index readable while searching. Transfer scratch
    // arrays directly instead of serializing them a second time.
    const snapshot = {...base};
    const transfer = [];
    for (const key of ["starts", "ends", "counts", "indent"]) {
      if (!snapshot[key]) continue;
      snapshot[key] = snapshot[key].slice();
      transfer.push(snapshot[key].buffer);
    }
    return (await send({base: snapshot, query}, transfer)).doc;
  });
}

function stopConfigView(config) {
  config.base = null;
  config.search?.abort();
  disposeConfigPages(config);
}

async function applyConfigSearch() {
  const config = state.config;
  if (config.text == null && !config.base) return;
  const view = $("#config-view");
  const query = $("#config-search").value.trim();
  const hits = $("#config-hits");
  config.search?.abort();
  const {signal} = config.search = new AbortController();
  const base = config.base?.ends ? config.base : null;
  const size = config.base?.text.length ?? config.text.length;
  const large = size > 256 * 1024 || (query && !/^[\w \-^$"]+$/.test(query) && size > 8192);
  hits.textContent = query && large ? "searching…" : "";
  let doc;
  try {
    if (config.base && !query) doc = config.base;
    else {
      if (large && typeof Worker !== "undefined") {
        try {
          doc = await indexConfigAsync(config.text, base, query, signal);
        } catch (error) {
          if (signal.aborted) return;
          console.warn("worker unavailable, filtering locally", error);
        }
      }
      if (doc === undefined) doc = base ? selectedConfig(base, query) : prepareConfig(config.text, query);
    }
  } catch (err) {
    if (signal.aborted) return;
    disposeConfigPages(config);
    configError(err, "document");
    return;
  }
  if (signal.aborted) return;
  disposeConfigPages(config);
  if (!doc) {
    view.innerHTML = emptyState("no hits", "nothing in this config matches the filter");
    hits.textContent = "no hits";
    return;
  }
  if (!query && doc.n > 420) {
    config.base = doc;
    config.text = doc.ends ? null : doc.text;
  }
  const pattern = configPattern(query);
  if (doc.n <= 420 || typeof IntersectionObserver === "undefined") {
    const groups = [];
    view.innerHTML = configHtml(doc, pattern, 0, doc.n, null, groups);
    observeConfigHits(view, groups);
  } else {
    config.pages = new ConfigPages(view, doc, pattern);
  }
  if (query) {
    hits.textContent = doc.hits ? `${doc.hits} hit${doc.hits === 1 ? "" : "s"}` : "no hits";
    view.querySelector("mark.hit")?.scrollIntoView({block:"center"});
  }
}
