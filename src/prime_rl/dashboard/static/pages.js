// Shared paging for live and finished transcripts and terminal replay.

// A branch button has a monospace label. Measure one per digit count
// and retain the exact scrollbar width without mounting every button.
let branchBar = null;

function branchButton(id, active, style = "") {
  const title = id === -1 ? ' title="all branches concatenated top to bottom"' : "";
  const label = id === -1 ? "all" : `branch ${id}`;
  return `<button data-branch="${id}" class="${id === active ? "active" : ""}"${title}${style}>${label}</button>`;
}

function paintBranchBar() {
  if (!branchBar) return;
  const { tabs, row, offsets, count, active } = branchBar;
  const left = row.getBoundingClientRect().left - tabs.getBoundingClientRect().left;
  const right = left + row.clientWidth;
  if (branchBar.left <= left && branchBar.right >= right) return;
  const focused = tabs.contains(document.activeElement) ? document.activeElement.dataset.branch : null;
  const lo = lowerBound(count, i => offsets[i + 1] < left - 1200);
  let html = "", end = lo;
  for (; end <= count && offsets[end] <= right + 1200; end++) {
    const pos = ` style="left:${offsets[end]}px;width:${offsets[end + 1] - offsets[end]}px"`;
    html += branchButton(end === count ? -1 : end, active, pos);
  }
  tabs.innerHTML = html;
  branchBar.left = lo ? offsets[lo] + 500 : -Infinity;
  branchBar.right = end <= count ? offsets[end] - 500 : Infinity;
  if (focused) tabs.querySelector(`[data-branch="${focused}"]`)?.focus({ preventScroll: true });
}

function selectBranchTab(active) {
  const { tabs, row, offsets, count } = branchBar;
  branchBar.active = active;
  if (active != null) {
    const i = active === -1 ? count : active;
    const left = tabs.getBoundingClientRect().left - row.getBoundingClientRect().left;
    if (left + offsets[i] < 0 || left + offsets[i + 1] > row.clientWidth)
      row.scrollLeft += left + offsets[i] - 14;
  }
  paintBranchBar();
  for (const button of tabs.children) {
    button.classList.toggle("active", +button.dataset.branch === active);
  }
}

function showBranchTabs(tabs, count, active) {
  const row = $("#tm-tabs-row");
  if (branchBar?.count === count && !row.hidden && !tabs.hidden) {
    selectBranchTab(active);
    return;
  }
  const scroll = count > 96 && !tabs.hidden && !row.hidden ? row.scrollLeft : 0;
  branchBar = null;
  tabs.classList.remove("paged");
  tabs.style.width = "";
  if (tabs.hidden || row.hidden) return tabs.replaceChildren();
  if (count <= 96) {
    tabs.innerHTML = Array.from({ length: count }, (_, i) => branchButton(i, active)).join("") +
      (count > 1 ? branchButton(-1, active) : "");
    return;
  }
  const probes = [0, 1];
  for (let n = 10; n < count; n *= 10) probes.push(n);
  probes.push(-1);
  tabs.innerHTML = probes.map(i => branchButton(i, active)).join("");
  const widths = [...tabs.children].map(button => button.getBoundingClientRect().width);
  const offsets = new Float64Array(count + 2);
  let digits = 1, next = 10;
  for (let i = 0; i < count; i++) {
    if (i === next) { digits++; next *= 10; }
    offsets[i + 1] = offsets[i] + widths[i ? digits : 0];
  }
  offsets[count + 1] = offsets[count] + widths.at(-1);
  tabs.classList.add("paged");
  tabs.style.width = offsets[count + 1] + 2 + "px";
  branchBar = { tabs, row, count, active, offsets };
  row.scrollLeft = scroll;
  selectBranchTab(active);
}

function messageBatch(path, indices, signal) {
  return readViewBody(path, signal, "json", postJSON(indices));
}

async function liveMessageBatch(path, indices, signal) {
  try {
    return await messageBatch(path, indices, signal);
  } catch (err) {
    if (err.status !== 413 || indices.length < 2 || signal.aborted) throw err;
    // A full temporary directory reduces the server's page budget. Retry
    // sequentially and publish neither half until both versions match.
    const mid = Math.ceil(indices.length / 2);
    const left = await liveMessageBatch(path, indices.slice(0, mid), signal);
    return Object.assign(left, await liveMessageBatch(path, indices.slice(mid), signal));
  }
}

function episodeBodies(line, trace, version, indices, signal) {
  const url = `/api/runs/${encodeURIComponent(state.run)}/episodes/${line}/messages`;
  return messageBatch(`${url}?${new URLSearchParams({ version, trace, framed: true })}`, indices, signal);
}

function detachMessagePage(view, page) {
  if (!view.mounted.has(page)) return;
  for (const d of page.querySelectorAll("details[data-node]")) view.folds.set(d.dataset.node, d.open);
  if (!tokenView) return;
  for (const host of page.querySelectorAll("[data-observed]")) {
    tokenView.observer.unobserve(host);
    tokenView.near.delete(host);
    tokenView.held.delete(host);
  }
}

function showTranscriptTarget(container, hl) {
  const first = hl && !hl.scrolled && container.querySelector(".hl-entry");
  if (!first && pendingTimelineNode == null && pendingTimelineCall == null) return;
  const episode = currentEpisode;
  requestAnimationFrame(() => {
    if (episode !== currentEpisode || traceView !== "transcript") return;
    if (first?.isConnected && !hl.scrolled) {
      hl.scrolled = true;
      for (let el = first; el; el = el.parentElement) if (el.tagName === "DETAILS") el.open = true;
      // New page heights can interrupt a smooth scroll before it arrives.
      const mark = first.querySelector("mark.hl-quote");
      (mark || first).scrollIntoView({ block: mark ? "center" : "start", behavior: messagePages ? "instant" : "smooth" });
    }
    if (pendingTimelineNode == null && pendingTimelineCall == null) return;
    const entry = pendingTimelineCall == null
      ? $(`#tm-messages [data-node="${pendingTimelineNode}"]`)
      : $(`#tm-messages [data-call-index="${pendingTimelineCall}"]`);
    // A deferred page will try again once its body has arrived.
    if (!entry && messagePages?.jump) return;
    const details = entry?.closest("details");
    if (details) {
      for (let el = details; el; el = el.parentElement) if (el.tagName === "DETAILS") el.open = true;
      clearSemanticTranscriptOrigin();
      details.classList.add("semantic-origin");
      semanticTranscriptOrigin = details;
    }
    entry?.scrollIntoView({ block: "center" });
    pendingTimelineNode = null;
    pendingTimelineCall = null;
  });
}

// Keep searchable text nodes while the browser defers line layout outside
// the viewport. Break at newlines, with a bound for unbroken tool payloads.
const ENTRY_TEXT_LIMIT = 65536;
const REPLAY_TEXT_LIMIT = 10240;
// Browsers clamp long scrolls and eventually the entire scroll range.
// Share the placeholder allowance across pages, leaving room for a
// mounted page's text, including linked tool results and reasoning.
const TRANSCRIPT_RESERVE = 10000000;

function entryText(text, blocks, ranges = [], limit = ENTRY_TEXT_LIMIT) {
  if (!blocks) return esc(text);
  if (text.length < limit) return textRuns(text)?.map(esc).join("<!---->") ?? esc(text);
  const index = blocks.push({ text, ranges }) - 1;
  return '<span data-entry-text="' + index + '"></span>';
}

// Browser Find can span inline text but stops at a separate layout
// context. Keep common words and compact JSON fields in one section.
let textSegmenter;
function textWrapAt(text, from, limit) {
  const start = Math.max(from, limit - 2048);
  const tail = text.slice(start, limit);
  const gap = Math.max(tail.lastIndexOf(" "), tail.lastIndexOf("\t"));
  const split = gap >= 0 ? gap : Math.max(tail.lastIndexOf(","), tail.lastIndexOf(";"), tail.lastIndexOf("|"));
  let end = split < 0 ? limit : start + split + 1;
  if (text[end - 1] === "\r" && text[end] === "\n") return end + 1;
  if (text.charCodeAt(end) >= 128 && typeof globalThis.Intl?.Segmenter === "function") {
    textSegmenter ??= new Intl.Segmenter();
    const lo = Math.max(from, end - 256);
    const part = textSegmenter.segment(text.slice(lo, end + 256)).containing(end - lo);
    end = lo + part.index;
    // A short ANSI run can start inside the last few available columns.
    if (end === from) end += part.segment.length;
  }
  return (text.charCodeAt(end) & 0xfc00) === 0xdc00 ? end + 1 : end;
}

// Mixed scripts in long wrapped runs can allocate huge shaping buffers.
// Inline text siblings preserve native Find and selection across cuts.
function textRuns(text) {
  if (text.length <= 8192 || !/[^\x00-\xff]/.test(text) || typeof globalThis.Intl?.Segmenter !== "function") return null;
  const runs = [];
  for (let from = 0; from < text.length;) {
    // Avoid an extra Find boundary just before a small trailing field.
    const limit = from + 4096;
    const to = limit + 512 < text.length ? textWrapAt(text, from, limit) : text.length;
    runs.push(text.slice(from, to));
    from = to;
  }
  return runs;
}

function appendTextRuns(parent, text) {
  const runs = textRuns(text);
  if (!runs) return parent.append(text);
  for (const run of runs) parent.append(run);
}

function textBlockEnd(text, from, size = ENTRY_TEXT_LIMIT) {
  const part = text.slice(from, from + size);
  if (part.length <= 8192) return text.length;
  const line = part.indexOf("\n", 8191);
  if (line >= 0) return from + line + 1;
  if (from + part.length === text.length) return text.length;
  const earlier = part.lastIndexOf("\n");
  if (earlier >= 0) return from + earlier + 1;
  if (text.length - from - part.length <= 512) return text.length;
  return textWrapAt(text, from, from + part.length);
}

function fillEntryText(root, blocks, follow = currentLive) {
  if (!blocks.length) return;
  const cols = Math.max(20, Math.floor(($("#tm-messages").clientWidth - 100) / 7.2));
  const slots = root.querySelectorAll("[data-entry-text]");
  const length = blocks.reduce((n, block) => n + block.text.length, 0);
  const allowance = messagePages?.pages.length > 1 ? 4000000 : 14000000;
  for (const slot of slots) {
    const { text, ranges } = blocks[slot.dataset.entryText];
    const fragment = document.createDocumentFragment();
    // Match HTML newline normalization when inserting text directly.
    const plain = (a, b) => text.slice(a, b).replace(/\r\n?/g, "\n").replaceAll("\0", "");
    const size = slot.parentElement?.hasAttribute("data-revealing") ? REPLAY_TEXT_LIMIT : ENTRY_TEXT_LIMIT;
    let r = 0;
    for (let from = 0; from < text.length;) {
      let to = textBlockEnd(text, from, size);
      const block = document.createElement("span");
      block.className = "entry-text-section";
      let pos = from;
      while (r < ranges.length && ranges[r][0] < to) {
        const [start, end, tip] = ranges[r];
        // Keep ordinary highlights whole, but even a full-body quote
        // must not force the entire transcript through layout at once.
        if (end > to && end - start < ENTRY_TEXT_LIMIT) to = end;
        const mark = document.createElement("mark");
        mark.className = "hl-quote";
        if (tip) mark.dataset.tip = tip;
        appendTextRuns(mark, plain(Math.max(from, start), Math.min(end, to)));
        if (start > pos) appendTextRuns(block, plain(pos, start));
        block.append(mark);
        pos = end;
        if (pos > to) break;
        r++;
      }
      if (pos < to) appendTextRuns(block, plain(pos, to));
      const part = text.slice(from, to);
      const lines = Math.max(Math.ceil(part.length / cols), part.split("\n").length - 1);
      // Leave room below the browser's maximum scroll height for other entries.
      const budget = allowance * part.length / length;
      block.style.containIntrinsicBlockSize = lines * 18 > budget ? budget + "px" : "auto " + lines + "lh";
      fragment.append(block);
      from = to;
    }
    // Live and replay pin to the measured tail. Include the preceding block
    // when the final fragment is too short to fill a viewport.
    if (follow && slot === slots[slots.length - 1]) {
      const last = fragment.lastChild;
      last.style.contentVisibility = "visible";
      if (last.previousSibling) last.previousSibling.style.contentVisibility = "visible";
    }
    slot.replaceWith(fragment);
  }
}

// A live conversation starts at the newest turn. Keep a small region of
// messages around the reader mounted. A page we have visited keeps its
// measured height, so removing it doesn't shift the current turn.
const MESSAGE_PAGE = 12;
const MESSAGE_PAGE_BYTES = 96 * 1024;
let messagePages = null;

function releaseMessagePages() {
  if (messagePages) {
    messagePages.controller.abort();
    messagePages.ahead?.controller.abort();
    messagePages.observer.disconnect();
    messagePages.held.clear();
  }
  messagePages = null;
}

// The live snapshot contains enough metadata for every branch and keeps a
// small tail inline. Load earlier message bodies (including linked results)
// only for displayed pages and discard them as pages leave the window.
function wantedBodies(view) {
  const wanted = new Set();
  for (const ids of view.needs.values()) for (const i of ids) wanted.add(i);
  for (const i of view.bodies.keys()) if (!wanted.has(i) && !view.ahead?.ids.has(i)) view.bodies.delete(i);
  return [...wanted].filter((i) => !view.bodies.has(i));
}

async function loadMessageBodies(view) {
  if (view.loading || !view.tag) return;
  view.loading = true;
  // Coalesce all pages entering the window on this frame.
  await Promise.resolve();
  try {
    while (view === messagePages) {
      const indices = wantedBodies(view).slice(0, 128);
      if (!indices.length) {
        // One linked turn can need several batches. A stale later batch
        // must not repeatedly restart a successful first one.
        view.resynced = false;
        return;
      }
      const bodies = view.live
        ? await liveMessageBatch(
            `/api/runs/${encodeURIComponent(activeRun())}/live/${encodeURIComponent(view.live)}/messages?version=${encodeURIComponent(view.tag)}`,
            indices, view.controller.signal,
          )
        : await episodeBodies(view.line, view.trace, view.tag, indices, view.controller.signal);
      if (view !== messagePages) return;
      for (const i of indices) {
        if (!bodies[i]) throw new Error("missing message");
        view.bodies.set(i, bodies[i]);
      }
      const restore = messageAnchor(view, view.mounted.keys());
      for (const [page, ids] of view.needs)
        if (ids.length && ids.every((i) => view.bodies.has(i))) paintMessagePage(view, page);
      restore();
    }
  } catch (err) {
    if (view !== messagePages) return;
    if (err.status === 409 && !view.resynced) {
      // Rebuild a stale index once without falling back to an unbounded
      // download. The failed page request can then use the new tag.
      view.resynced = true;
      if (view.live) await openLiveTrace(view.live, { refresh: true, resync: true });
      else {
        const page = [...view.mounted].find(([, html]) => html === null)?.[0];
        const messageRetry = {
          episode: currentEpisode.id, trace: currentEpisode.traces[view.trace]?.id,
          branch: view.branch, node: page && view.path[+page.dataset.start],
        };
        await openEpisode(view.line, { trace: view.trace, branch: view.branch, messageRetry });
      }
      if (view === messagePages) queueMicrotask(() => loadMessageBodies(view));
    } else {
      for (const [page, html] of view.mounted) if (html === null)
        page.innerHTML = '<button class="chip" data-retry-live>retry loading messages</button>';
    }
  } finally {
    view.loading = false;
  }
}

function messageAnchor(view, pages) {
  const { container } = view;
  if (container.scrollHeight - container.clientHeight - container.scrollTop < 40)
    return () => { container.scrollTop = container.scrollHeight; };
  const bounds = container.getBoundingClientRect();
  let anchor, top = Infinity, ready = false;
  const tail = view.tail?.firstChild && view.tail;
  for (const page of tail ? [tail, ...pages] : pages) {
    const box = page.getBoundingClientRect();
    if (box.bottom <= bounds.top || box.top >= bounds.bottom) continue;
    // A loading placeholder just above a jump target may shrink by
    // thousands of pixels. Anchor the visible text if we have any.
    const painted = page === tail || !!view.mounted?.get(page);
    if (page === view.jump || (ready === painted ? box.top < top : painted)) {
      anchor = page;
      top = box.top;
      ready = painted;
      // The page above a pending jump may overlap the viewport by a
      // fraction of a pixel. Don't let its real height hide the target.
      if (page === view.jump) break;
    }
  }
  return () => { if (anchor) container.scrollTop += anchor.getBoundingClientRect().top - top; };
}

function paintMessagePage(view, page) {
  const start = +page.dataset.start;
  const end = Math.min(view.length, start + page.messageCount);
  const previous = view.mounted.get(page);
  // A nonfinal replay page contains only completed events and no
  // pending tool indicators. Seeking can make it the tail again.
  const settled = view.replaying && end < view.length ? replay.showThinking : null;
  if (settled != null && previous?.settled === settled) return;
  if (previous && view.replaying) previous.settled = null;
  // Replay entries use path positions, not node IDs. Materialize those
  // positions only for a displayed page, even when seeking to the end.
  const path = view.replaying ? Array.from({ length: end - start }, (_, i) => start + i)
    : view.path.slice(start, end);
  if (view.tag) {
    const ids = view.required(path);
    view.needs.set(page, ids);
    if (ids.some((i) => !view.bodies.has(i))) {
      if (!view.mounted.has(page)) {
        page.innerHTML = '<div class="chart-empty">loading messages…</div>';
        view.mounted.set(page, null);
      }
      loadMessageBodies(view);
      return;
    }
  }
  const blocks = [];
  const html = path.map((i) => view.entry(i, blocks)).join("");
  const mutable = view.live || view.replaying;
  if (previous?.html === html) {
    // Live and replay text can advance even when placeholder markup is stable.
    if (!mutable || (previous.blocks.length === blocks.length &&
        blocks.every(({ text }, i) => text === previous.blocks[i].text))) {
      if (view.replaying) previous.settled = settled;
      return;
    }
  }
  detachMessagePage(view, page);
  page.style.height = "";
  page.innerHTML = html;
  fillEntryText(page, blocks, view.live || (view.replaying && replay?.followOutput));
  if (view.foldAll != null) {
    for (const d of page.querySelectorAll("details"))
      if (+d.closest("[data-node]")?.dataset.node < view.foldUntil) d.open = view.foldAll;
  }
  for (const d of page.querySelectorAll("details[data-node]"))
    if (view.folds.has(d.dataset.node)) d.open = view.folds.get(d.dataset.node);
  view.mounted.set(page, { html, blocks: mutable ? blocks : null, settled });
  if (!view.live) {
    if (view.signal) observeTokenHosts(view.container, currentEpisode, view.signal, view.scales);
    if (view.jump === page) {
      view.jump = null;
      showTranscriptTarget(view.container, view.hl);
    }
  }
}

function holdsMessagePage(page) {
  const selection = getSelection();
  return page.contains(document.activeElement) || (selection && !selection.isCollapsed &&
    (page.contains(selection.anchorNode) || page.contains(selection.focusNode)));
}

// An offscreen page may be skipped while focused or selected. Moving
// focus alone does not cause a new IntersectionObserver notification.
function revisitMessagePages() {
  for (const view of [messagePages, tokenView]) {
    if (!view?.held.size) continue;
    for (const page of view.held) {
      if (holdsMessagePage(page)) continue;
      view.held.delete(page);
      view.observer.unobserve(page);
      if (page.isConnected) view.observer.observe(page);
    }
  }
}

document.addEventListener("selectionchange", revisitMessagePages);
document.addEventListener("focusout", revisitMessagePages);

// Finished transcripts may have thousands of offscreen placeholders.
// Keep one measured spacer for a run of them until it nears the viewport.
function messageSpacer(view, start, count = 1, size = view.size, height = view.height) {
  const page = document.createElement("div");
  page.className = "live-page";
  page.dataset.start = start;
  page.messageCount = count * size;
  if (count > 1) {
    page.pageCount = count;
    page.pageHeight = height;
  }
  page.style.height = count * Math.min(view.pageLimit, height) + "px";
  view.observer.observe(page);
  return page;
}

function expandMessageGroup(view, group) {
  if (group.firstChild) return;
  const parts = document.createDocumentFragment();
  const start = Number(group.dataset.start);
  // A live stream can start using smaller pages after this group.
  const size = group.messageCount / group.pageCount;
  for (let i = 0; i < group.pageCount; i++) {
    const height = group.heights?.[i] ?? group.pageHeight;
    parts.append(messageSpacer(view, start + i * size, 1, size, height));
  }
  group.style.height = "";
  group.append(parts);
}

function collapseMessageGroup(view, group) {
  if (group.near || !group.firstChild || view.jump?.parentElement === group) return;
  const pages = [...group.children];
  // A focused page or one containing the selection may remain mounted.
  if (pages.some(page => view.mounted.has(page))) return;
  group.heights = pages.map(page => parseFloat(page.style.height));
  group.style.height = group.heights.reduce((a, b) => a + b, 0) + "px";
  for (const page of pages) view.observer.unobserve(page);
  group.replaceChildren();
}

function shiftMessagePages(view, hits) {
  const { container, mounted } = view;
  const bounds = container.getBoundingClientRect();
  const keep = [], retire = [], groups = new Set();
  const limit = view.pageLimit;
  let shrinks = false;
  for (const hit of hits) {
    const page = hit.target;
    view.held.delete(page);
    if (!page.isConnected || page.pageCount === 0) continue;
    if (page.pageCount) {
      page.near = hit.isIntersecting;
      if (!page.near) groups.add(page);
      else if (!page.firstChild) {
        expandMessageGroup(view, page);
        // A scrollbar jump may land outside every expanded group. Paint
        // the intersecting pages now instead of leaving a frame blank.
        let top = hit.boundingClientRect.top;
        if (hit.rootBounds) for (const child of page.children) {
          const bottom = top + parseFloat(child.style.height);
          if (bottom >= hit.rootBounds.top && top <= hit.rootBounds.bottom) keep.push(child);
          top = bottom;
        }
      }
      continue;
    }
    if (hit.isIntersecting) {
      if (!mounted.has(page)) keep.push(page);
      continue;
    }
    if (!mounted.has(page)) continue;
    if (holdsMessagePage(page)) {
      view.held.add(page);
      continue;
    }
    const box = page.getBoundingClientRect();
    if (box.bottom < bounds.top || box.top > bounds.bottom) {
      shrinks ||= box.height > limit;
      retire.push([page, Math.min(limit, box.height)]);
    }
  }
  const restore = (keep.length || shrinks) && messageAnchor(view, [...mounted.keys(), ...keep]);
  for (const [page, height] of retire) {
    detachMessagePage(view, page);
    page.style.height = height + "px";
    page.replaceChildren();
    mounted.delete(page);
    view.needs.delete(page);
    if (page.parentElement?.pageCount) groups.add(page.parentElement);
  }
  if (view.tag && retire.length) wantedBodies(view);
  for (const page of keep) paintMessagePage(view, page);
  for (const group of groups) collapseMessageGroup(view, group);
  if (restore) restore();
}

// A dozen ordinary messages fit in a page. For large results keep the
// estimated text per page small, and reserve space close to its wrapped height.
function transcriptPageSize(nodes, path, width, live = false) {
  let bytes = 0, recent = 0;
  for (let i = 0; i < path.length; i++) {
    const node = nodes[path[i]];
    const n = node.messageBytes ?? node.message?.content?.length ?? 0;
    bytes += n;
    if (live && i >= path.length - MESSAGE_PAGE) recent += n;
  }
  const average = Math.max(bytes / Math.max(1, path.length), recent / MESSAGE_PAGE);
  const size = Math.max(1, Math.min(MESSAGE_PAGE, Math.floor(MESSAGE_PAGE_BYTES / Math.max(1, average))));
  const chars = Math.max(20, (width - 120) / 7.2);
  const height = size * Math.max(108, 54 + Math.round(average / chars) * 18);
  return { size, height };
}

function renderMessagePages(container, path, entry, required, head, tail, options = {}) {
  const following = !options.replaying && container.scrollHeight - container.clientHeight - container.scrollTop < 40;
  let view = messagePages;
  if (!view) {
    // A completed snapshot refresh replaces the view. Carry the one-retry
    // guard across that replacement and resume only on the same branch.
    const retry = currentEpisode._messageRetry;
    if (retry) delete currentEpisode._messageRetry;
    if (retry?.episode && retry.trace && retry.episode === currentEpisode.id &&
        retry.trace === currentEpisode.traces[currentTraceIdx]?.id && retry.branch === currentBranchIdx &&
        options.target < 0) options.target = path.indexOf(retry.node);
    view = messagePages = {
      resynced: !!retry,
      container, branch: currentBranchIdx, pages: [], mounted: new Map(), folds: new Map(), held: new Set(),
      size: MESSAGE_PAGE, height: MESSAGE_PAGE * 108, slots: 0,
      live: currentLive, trace: currentTraceIdx, line: currentLine, ...options,
      needs: new Map(), bodies: new Map(), controller: new AbortController(),
      head: document.createElement("div"), tail: document.createElement("div"),
      observer: new IntersectionObserver((hits) => {
        if (messagePages === view) shiftMessagePages(view, hits);
      }, { root: container, rootMargin: "1100px 0px" }),
    };
    container.replaceChildren(view.head, view.tail);
  }
  view.tag = currentEpisode.bodyTag;
  const previous = view.length || 0;
  const length = view.length = options.visible ?? path.length;
  view.path = path;
  view.entry = entry;
  view.required = required;
  if (head !== view.headHtml) view.head.innerHTML = head;
  if (tail !== view.tailHtml) view.tail.innerHTML = tail;
  // Only mutable snapshots update in place. A completed transcript
  // need not retain a second copy of all tool definitions and calls.
  if (view.live || view.replaying) {
    view.headHtml = head;
    view.tailHtml = tail;
  }
  while (view.pages.length) {
    const page = view.pages.at(-1);
    if (+page.dataset.start < length) {
      if (!page.pageCount) break;
      // A shortened pending response can move the tail back into
      // a group. Keep its measured pages, discarding only the suffix.
      expandMessageGroup(view, page);
      view.observer.unobserve(page);
      // Keep the wrapper in place until empty. Moving a focused or
      // selected child out of the DOM would clear the selection.
      page.pageCount = 0;
      view.pages.pop();
      view.pages.push(...page.children);
      continue;
    }
    view.pages.pop();
    view.slots -= page.pageCount || 1;
    for (const part of page.pageCount ? [page, ...page.children] : [page]) {
      view.observer.unobserve(part);
      view.mounted.delete(part);
      view.needs.delete(part);
      view.held.delete(part);
    }
    const wrapper = page.parentElement;
    page.remove();
    if (wrapper?.pageCount === 0 && !wrapper.firstChild) wrapper.remove();
  }
  const last = view.pages.at(-1);
  if (view.live && options.size < view.size) {
    // A large result burst can arrive after thousands of small turns.
    // Keep all earlier page heights, anchors and disclosure state intact.
    if (last) last.messageCount = Math.min(last.messageCount, previous - Number(last.dataset.start));
    view.size = options.size;
    view.height = options.height;
  }
  let start = last ? Number(last.dataset.start) + last.messageCount : 0;
  const paintTail = !last || (following && start < length);
  const count = view.slots + Math.max(0, Math.ceil((length - start) / view.size));
  if (!view.capacity || count > view.capacity) {
    // Rebalance infrequently as a live stream grows. Keep the reader on
    // the same visible message if earlier placeholders have to shrink.
    view.capacity = Math.max(count, 2 * (view.capacity || 1));
    view.pageLimit = TRANSCRIPT_RESERVE / view.capacity;
    let restore;
    const clamp = (page, limit) => {
      if (parseFloat(page.style.height) > limit) {
        restore ??= messageAnchor(view, view.mounted.keys());
        page.style.height = limit + "px";
      }
    };
    for (const page of view.pages) {
      if (page.pageCount && page.firstChild) {
        for (const child of page.children) clamp(child, view.pageLimit);
      } else if (page.heights) {
        clamp(page, page.heights.reduce((sum, h) => sum + Math.min(h, view.pageLimit), 0));
      } else clamp(page, (page.pageCount || 1) * view.pageLimit);
    }
    restore?.();
  }
  // Group full pages only in a growing trace or replay. The last page must
  // remain independently paintable as new messages arrive.
  const mutable = view.live || view.replaying;
  const groupSize = count > 256 ? Math.min(128, Math.ceil(Math.sqrt(count))) : 1;
  // Coalesce older empty placeholders too when a long-running live
  // stream grows only one page per poll. Leave the active tail alone.
  if (mutable && start < length && view.pages.length > 256) {
    const older = view.pages.slice(-64, -32);
    if (older.every(p => !p.pageCount && p.messageCount === view.size &&
        p.parentElement === container && !view.mounted.has(p))) {
      const group = messageSpacer(view, +older[0].dataset.start, older.length);
      older[0].before(group);
      group.append(...older);
      collapseMessageGroup(view, group);
      view.pages.splice(-64, older.length, group);
    }
  }
  while (start < length) {
    const remaining = Math.ceil((length - start) / view.size);
    const n = Math.max(1, Math.min(groupSize, remaining - (mutable ? 1 : 0)));
    const page = messageSpacer(view, start, n);
    view.slots += n;
    start += page.messageCount;
    view.tail.before(page);
    view.pages.push(page);
  }
  // Reconcile only pages in view. Stable markup leaves selection, focus
  // and disclosure state alone. A new turn usually changes one page.
  for (const page of view.mounted.keys()) paintMessagePage(view, page);
  if (!mutable) {
    const slot = Math.floor(Math.max(0, options.target) / view.size);
    let page = view.pages[Math.floor(slot / groupSize)];
    if (page?.pageCount) {
      expandMessageGroup(view, page);
      page = page.children[slot % groupSize];
    }
    if (page) {
      if (options.target >= 0) {
        view.jump = page;
        page.scrollIntoView({ block: "start" });
      }
      paintMessagePage(view, page);
    }
  } else if (view.replaying ? replay.followOutput : paintTail) {
    const page = view.pages.at(-1);
    if (page && !view.mounted.has(page)) paintMessagePage(view, page);
  }
  if (view.tag) wantedBodies(view);
}

function foldTranscript(open) {
  if (messagePages) {
    messagePages.foldAll = open;
    messagePages.foldUntil = (currentEpisode?.traces?.[currentTraceIdx]?.nodes?.length || 0)
      + (currentEpisode?.traces?.[currentTraceIdx]?.pending?.length || 0);
    messagePages.folds.clear();
  }
  for (const d of document.querySelectorAll("#tm-messages details")) d.open = open;
}
