// A min-heap for ready events and for the two orders needed by lane layout.
class TimelineHeap {
  constructor(compare = (a, b) => a - b) {
    this.compare = compare;
    this.items = [];
  }
  get first() { return this.items[0]; }
  get length() { return this.items.length; }
  push(value) {
    const items = this.items;
    let index = items.length;
    while (index) {
      const parent = (index - 1) >> 1;
      if (this.compare(items[parent], value) <= 0) break;
      items[index] = items[parent];
      index = parent;
    }
    items[index] = value;
  }
  pop() {
    const items = this.items;
    const first = items[0], last = items.pop();
    if (items.length) {
      let index = 0;
      while (index * 2 + 1 < items.length) {
        let child = index * 2 + 1;
        if (child + 1 < items.length && this.compare(items[child + 1], items[child]) < 0) child++;
        if (this.compare(last, items[child]) <= 0) break;
        items[index] = items[child];
        index = child;
      }
      items[index] = last;
    }
    return first;
  }
}

// A cut in chronological order with no backward edge across it remains
// one-way as the graph gains forward links. A search for an event never
// needs to go past the next such cut. Keep full DFS for duplicate keys,
// where event order is ambiguous.
function connectAgentEvents(agents, events, eventByKey, outgoing, addLink) {
  let links, bounds, forwards, visited, generation = 0, addedThrough = 0;
  function indexCuts() {
    const n = events.length;
    for (let i = 0; i < n; i++) events[i].order = i;
    links = new Array(n);
    bounds = new Uint32Array(n);
    forwards = new Uint32Array(n);
    visited = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
      forwards[i] = i ? forwards[i - 1] : 0;
      const targets = [];
      links[i] = targets;
      for (const key of outgoing.get(events[i].key)) {
        const j = eventByKey.get(key).order;
        targets.push(j);
        if (j < i) bounds[j] = i;
        else if (j > forwards[i]) forwards[i] = j;
      }
    }
    if (eventByKey.size !== n) {
      bounds.fill(n);
      forwards.fill(n);
      return;
    }
    // A backward link from i to j rules out every cut in [j, i).
    // Merge overlapping intervals to find the first safe cut for each target.
    let first = 0, end = 0;
    for (let i = 0; i < n; i++) {
      end = Math.max(end, bounds[i]);
      if (i < end) continue;
      bounds.fill(i, first, i + 1);
      first = i + 1;
    }
  }
  function reaches(source, target) {
    const limit = bounds[target];
    // Likewise we can ignore earlier events if neither an original
    // edge nor an added link crosses the cut just before the target.
    const first = target > addedThrough && forwards[target - 1] < target ? target : 0;
    if (source > limit || source < first) return false;
    const pending = [source];
    visited[source] = ++generation;
    while (pending.length) {
      for (const next of links[pending.pop()]) {
        if (next === target) return true;
        if (next <= limit && next >= first && visited[next] !== generation) {
          visited[next] = generation;
          pending.push(next);
        }
      }
    }
    return false;
  }
  for (const agent of agents) {
    for (let i = 1; i < agent.events.length; i++) {
      const a = agent.events[i - 1].key, b = agent.events[i].key;
      if (a === b || outgoing.get(a).has(b) || outgoing.get(b).has(a)) continue;
      if (!links) indexCuts();
      const from = eventByKey.get(a).order, to = eventByKey.get(b).order;
      if (!reaches(from, to) && !reaches(to, from)) {
        addedThrough = Math.max(addedThrough, to);
        links[from].push(to);
        addLink(a, b);
      }
    }
  }
}

function placeAgents(agents) {
  // The earliest, shallowest agent owns the center. Sweep in start order
  // and release columns only after their last occupied row. The minimum
  // free slot gives the same left/right preference as a scan from zero.
  agents[0].offset = 0;
  const active = new TimelineHeap((a, b) => a.lastRow - b.lastRow);
  const free = new TimelineHeap();
  let next = 0;
  const ordered = agents.slice(1).sort((a, b) => a.firstRow - b.firstRow || a.depth - b.depth);
  for (const agent of ordered) {
    while (active.length && active.first.lastRow < agent.firstRow) free.push(active.pop().slot);
    const slot = free.length ? free.pop() : next++;
    agent.offset = slot % 2 === 0 ? -(slot / 2 + 1) : (slot + 1) / 2;
    active.push({ lastRow: agent.lastRow, slot });
  }
  return Math.ceil(next / 2);
}

// Only one graph occupies the drawer. A late resize notification from a
// previous episode must never repaint the new one.
let stopTimelineWindow = null;
let physicalTrees = null;

function releaseTimelineWindow() {
  stopTimelineWindow?.();
  stopTimelineWindow = null;
  physicalTrees = null;
}

function watchTimeline(target, paint) {
  const observer = new ResizeObserver(() => {
    if (stopTimelineWindow === stop) paint();
  });
  const stop = () => {
    observer.disconnect();
    target.removeEventListener("scroll", paint);
  };
  stopTimelineWindow = stop;
  target.addEventListener("scroll", paint, { passive: true });
  observer.observe(target);
  paint();
}

// Incremental prompt charge and turn numbers follow call order. The
// current context and cost summation use stable wall-clock order.
function summarizeCalls(calls, previous, label) {
  let { input = null, last = 0, output = null, latest = null, max = null,
    cost = null, correction = 0 } = previous || {};
  calls.sort((a, b) => a.call_index - b.call_index);
  const lastIndex = calls.at(-1)?.call_index;
  for (let i = 0; i < calls.length; i++) {
    const span = calls[i];
    if (label) calls[i] = { ...span, label: `turn ${i + 1}` };
    if (span.input_tokens == null) continue;
    const prompt = span.input_tokens + (span.cached_tokens || 0);
    input = (input ?? 0) + Math.max(0, prompt - last);
    last = prompt + (span.output_tokens || 0);
  }
  calls.sort((a, b) => (a.started_at ?? Infinity) - (b.started_at ?? Infinity));
  for (const span of calls) {
    if (typeof span.output_tokens === "number") output = (output ?? 0) + span.output_tokens;
    if (span.input_tokens != null) {
      latest = span.input_tokens + (span.cached_tokens || 0);
      max = Math.max(max ?? -Infinity, latest);
    }
    if (typeof span.cost === "number") {
      // Match the compensated sum used by Python for floating point costs.
      const a = cost ?? 0, b = span.cost;
      cost = a + b;
      correction += Math.abs(a) >= Math.abs(b) ? (a - cost) + b : (b - cost) + a;
    }
  }
  return { input, last, output, latest, max, cost, correction, lastIndex };
}

// Keep at most one common prefix per trace. Its marks and cumulative
// usage can be reused when the suffix follows in both time and call order.
function branchCalls(tree, node, dense = false) {
  const seen = new Set(), calls = [];
  for (let i = node; i >= 0 && !seen.has(i); i = tree.parents[i]) {
    seen.add(i);
    const spans = tree.byNode.get(i);
    if (!spans) continue;
    if (dense && spans[0].shared) {
      // The inner walk consumes the entire prefix, including shared nodes.
      if (tree.prefix?.node !== i) {
        const shared = branchCalls(tree, i).calls;
        const usage = shared.length > DENSE_CALLS ? summarizeCalls(shared) : null;
        tree.prefix = { node: i, calls: shared, usage, lastTime: shared.at(-1)?.started_at ?? Infinity };
      }
      const prefix = tree.prefix;
      if (prefix.usage && calls.every(span => span.call_index > prefix.usage.lastIndex &&
          (span.started_at ?? Infinity) >= prefix.lastTime)) return { calls, prefix };
      for (const span of prefix.calls) calls.push(span);
      break;
    }
    for (const span of spans) calls.push(span);
  }
  return { calls };
}

// A physical call can belong to many branches. Expand only mounted lanes.
function physicalBranch(lane, timeline, dense = false) {
  if (lane.leaf == null) return lane;
  const { leaf, ...result } = lane;
  const source = timeline.trees[lane.trace_index];
  physicalTrees ??= new WeakMap();
  let tree = physicalTrees.get(source);
  if (!tree) {
    tree = { parents: source.parents, byNode: new Map() };
    physicalTrees.set(source, tree);
    for (const span of source.calls) appendToGroup(tree.byNode, span.node_index, span);
  }
  const { calls, prefix } = branchCalls(tree, leaf, dense);
  const count = calls.length + (prefix?.calls.length || 0);
  const { input, output, latest, max, cost, correction } =
    summarizeCalls(calls, prefix?.usage, !dense || count <= DENSE_CALLS);
  result.usage = {
    model_calls: count, input_tokens: input, output_tokens: output,
    latest_context_tokens: latest, max_context_tokens: max,
    total_tokens: input != null && output != null ? input + output : null,
    cost: cost == null ? null : cost + correction,
  };
  if (prefix) result.prefix = prefix;
  result.spans = prefix ? lane.spans.concat(prefix.calls, calls) : lane.spans.concat(calls);
  return result;
}

// At high density thousands of calls overlap in a strip six pixels high.
// Draw those marks together. One real button follows the pointer or the
// keyboard, carrying the same tooltip and jump target as a sparse call.
const DENSE_CALLS = 192;
const activityStrips = new WeakMap();

function spanGeometry(span, start, total) {
  const partial = span.started_at == null || span.ended_at == null;
  const left = span.started_at == null ? 0 : Math.max(0, Math.min(100, ((span.started_at - start) / total) * 100));
  const width = partial ? 0.35 : Math.max(0.35, Math.min(100 - left, ((span.ended_at - span.started_at) / total) * 100));
  return { partial, left, width };
}

function activityButton(strip, index) {
  const { lane, start, total } = strip;
  let span = lane.spans[index];
  if (!span.label) {
    let turn = index === strip.first ? lane.prefix?.firstTurn : null;
    if (turn == null) {
      turn = 1;
      for (const other of lane.spans) if (other.call_index < span.call_index) turn++;
      if (index === strip.first && lane.prefix) lane.prefix.firstTurn = turn;
    }
    span = { ...span, label: `turn ${turn}` };
  }
  return timelineSpanHtml(lane, span, start, total);
}

function timelineMarks(lane, start, total, strips) {
  const spans = lane.spans || [];
  if (!strips || spans.length <= DENSE_CALLS || spans[spans.length - DENSE_CALLS - 1].track !== "activity")
    return spans.map(span => timelineSpanHtml(lane, span, start, total)).join("");
  const first = spans.findIndex(span => span.track === "activity");
  const strip = { lane, start, total, first, index: first };
  strips.push(strip);
  return spans.slice(0, first).map(span => timelineSpanHtml(lane, span, start, total)).join("") +
    '<canvas class="tl-calls" aria-hidden="true"></canvas>' + activityButton(strip, first);
}

function drawActivities(canvas, strip, width, offset, scale, style) {
  strip.width = width;
  strip.scale = scale;
  strip.offset = offset;
  const { lane, first, start, total } = strip;
  const color = style.getPropertyValue("--grey-4");
  const accent = style.getPropertyValue("--accent");
  const untimed = style.getPropertyValue("--grey-6");
  const bounds = strip.bounds = new Float32Array(lane.spans.length * 2);
  canvas.width = Math.round(width * scale + offset);
  canvas.height = Math.ceil(6 * scale);
  const ctx = canvas.getContext("2d");
  const prefix = lane.prefix, image = prefix?.image;
  const split = first + (prefix?.calls.length || 0);
  const cached = image && image.start === start && image.total === total &&
    image.width === width && image.scale === scale && image.offset === offset;
  if (cached) {
    ctx.drawImage(image.canvas, 0, 0);
    bounds.set(image.bounds, first * 2);
  }
  ctx.fillStyle = color;
  for (let i = cached ? split : first; i < lane.spans.length; i++) {
    const span = lane.spans[i];
    const g = spanGeometry(span, start, total);
    const running = span.status === "running";
    const left = Math.floor(Math.round(g.left * 1000) * width * 64 / 100000) / 64;
    const size = Math.max(g.partial && running ? 5 : 3, Math.floor(Math.round(g.width * 1000) * width * 64 / 100000) / 64);
    bounds[i * 2] = left;
    bounds[i * 2 + 1] = left + size;
    const x = Math.round(left * scale + offset), end = Math.round((left + size) * scale + offset);
    ctx.globalAlpha = span.shared ? 0.28 : 1;
    ctx.fillRect(x, 0, end - x, canvas.height);
    if (g.partial) {
      ctx.fillStyle = untimed;
      ctx.fillRect(x, 0, scale, canvas.height);
      ctx.fillRect(x + 2 * scale, 0, scale, canvas.height);
      ctx.fillStyle = color;
    }
    if (running) {
      ctx.fillStyle = accent;
      ctx.fillRect(end - 2 * scale, 0, 2 * scale, canvas.height);
      ctx.fillStyle = color;
    }
    if (!cached && i + 1 === split) {
      const copy = canvas.cloneNode(false);
      copy.getContext("2d").drawImage(canvas, 0, 0);
      prefix.image = { canvas: copy, bounds: bounds.slice(first * 2, split * 2), width, scale, offset, start, total };
    }
  }
}

function selectActivity(canvas, strip, index) {
  if (strip.index !== index) {
    const previous = canvas.nextElementSibling;
    const focused = document.activeElement === previous;
    previous.outerHTML = activityButton(strip, index);
    strip.index = index;
    if (focused) {
      strip.selecting = true;
      canvas.nextElementSibling.focus({ preventScroll: true });
      strip.selecting = false;
    }
  }
  return canvas.nextElementSibling;
}

function pointedActivity(canvas, event) {
  const strip = activityStrips.get(canvas);
  const x = event.clientX - canvas.getBoundingClientRect().left;
  // A button is hit if it intersects the pointer's CSS pixel. Later
  // buttons paint on top, even for ties and untimed calls.
  for (let i = strip.lane.spans.length - 1; i >= strip.first; i--) {
    if (strip.bounds[2 * i] < x + 1 && x < strip.bounds[2 * i + 1]) return i;
  }
  return -1;
}

function inspectActivity(event) {
  const canvas = event.target, strip = activityStrips.get(canvas);
  const index = pointedActivity(canvas, event);
  const changed = index !== strip.index || timelineTip.hidden || !canvas.classList.contains("pointed");
  canvas.classList.toggle("pointed", index >= 0);
  if (index < 0) timelineTip.hidden = true;
  else if (changed) showTimelineTip(selectActivity(canvas, strip, index), event);
}

function mountActivityStrips(container, strips) {
  let index = 0;
  for (const canvas of container.querySelectorAll(".tl-calls")) {
    const strip = strips[index++];
    activityStrips.set(canvas, strip);
    canvas.addEventListener("mouseover", inspectActivity);
    canvas.addEventListener("mousemove", inspectActivity);
    canvas.addEventListener("mouseout", () => {
      canvas.classList.remove("pointed");
      timelineTip.hidden = true;
    });
    canvas.addEventListener("click", event => {
      const call = pointedActivity(canvas, event);
      if (call < 0) return;
      event.stopPropagation();
      selectActivity(canvas, strip, call).click();
    });
    // Enter from the first call on Tab and the last on Shift-Tab, even
    // if pointer movement left the button in the middle of the strip.
    canvas.parentElement.addEventListener("focusin", event => {
      if (event.target !== canvas.nextElementSibling || strip.selecting || !event.relatedTarget) return;
      const reverse = canvas.compareDocumentPosition(event.relatedTarget) & Node.DOCUMENT_POSITION_FOLLOWING;
      selectActivity(canvas, strip, reverse ? strip.lane.spans.length - 1 : strip.first);
    });
    canvas.parentElement.addEventListener("keydown", event => {
      if (event.target !== canvas.nextElementSibling || event.key !== "Tab" || event.ctrlKey || event.metaKey || event.altKey) return;
      const next = strip.index + (event.shiftKey ? -1 : 1);
      if (next < strip.first || next >= strip.lane.spans.length) return;
      event.preventDefault();
      timelineTip.hidden = true;
      selectActivity(canvas, strip, next).scrollIntoView({ block: "nearest", inline: "nearest" });
    });
  }
}

function resizeActivityStrips(target) {
  const canvases = target.querySelectorAll(".tl-calls");
  if (!canvases.length) return;
  const scale = window.devicePixelRatio || 1;
  const { width, left } = canvases[0].getBoundingClientRect();
  const offset = left * scale - Math.round(left * scale);
  if (!width) return;
  const style = getComputedStyle(target);
  for (const canvas of canvases) {
    const strip = activityStrips.get(canvas);
    if (strip.width !== width || strip.scale !== scale || strip.offset !== offset) drawActivities(canvas, strip, width, offset, scale, style);
  }
}

function mountTimelineLanes(target, lanes, render) {
  const body = target.querySelector(".tl-window");
  const height = 66; // matches .tl-lane
  const block = 8;
  body.style.height = lanes.length * height + "px";
  const mounted = new Map();
  watchTimeline(target, () => {
    const y = target.getBoundingClientRect().top - body.getBoundingClientRect().top;
    const lo = Math.max(0, Math.floor(y / height / block) - 1) * block;
    const hi = Math.min(lanes.length, (Math.ceil((y + target.clientHeight) / height / block) + 1) * block);
    for (const [index, chunk] of mounted) {
      if (index >= lo && index < hi) continue;
      mounted.delete(index);
      chunk.remove();
    }
    let next = null;
    for (let i = (Math.ceil(hi / block) - 1) * block; i >= lo; i -= block) {
      let chunk = mounted.get(i);
      if (!chunk) {
        chunk = document.createElement("div");
        chunk.style.top = i * height + "px";
        const strips = [];
        chunk.innerHTML = lanes.slice(i, i + block).map(lane => render(lane, strips)).join("");
        if (strips.length) mountActivityStrips(chunk, strips);
        body.insertBefore(chunk, next);
        mounted.set(i, chunk);
      }
      next = chunk;
    }
    resizeActivityStrips(target);
  });
}

// Link geometry is global. Draw only paths whose bounds reach the padded
// viewport, in the same paint order as the full graph. SVG coordinates
// are unchanged, so crossings and dash phases survive viewport changes.
function semanticLinks(area, width, height, markers, lifelines, edges) {
  const { left: x, top: y, right, bottom } = area || {};
  let html = `<svg class="sg-edge-layer" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" aria-hidden="true"><defs>${markers}</defs>`;
  for (const { path, first, last, color } of lifelines) {
    if (area && (first.x < x - 2 || first.x > right + 2 || first.y > bottom + 16 || last.y < y - 16)) continue;
    html += `<path class="sg-lifeline" d="${path}" style="--lane-color:${color}"></path>`;
  }
  for (const { path, source, destination, kind } of edges) {
    // Include the control points, rounded returns, arrowhead and stroke.
    if (area && (Math.max(source.x, destination.x) < x - 160 || Math.min(source.x, destination.x) > right + 160 ||
        Math.max(source.y, destination.y) < y - 32 || Math.min(source.y, destination.y) > bottom + 32)) continue;
    // Group opacity composites the whole element, including its marker,
    // which is costly for links spanning thousands of columns. If the tip
    // is far outside the viewport, only the stroke can be visible.
    const through = area && edges.length > 256 &&
      (destination.x < x - 2048 || destination.x > right + 2048 ||
       destination.y < y - 2048 || destination.y > bottom + 2048);
    html += `<path class="sg-edge ${kind}${through ? " through" : ""}" d="${path}" marker-end="url(#sg-arrow-${kind})"></path>`;
  }
  return html + "</svg>";
}

function mountSemanticWindow(target, render) {
  const shell = target.querySelector(".sg-shell");
  const layer = shell.querySelector(".sg-controls");
  let area;
  watchTimeline(target, () => {
    const view = target.getBoundingClientRect();
    const graph = shell.getBoundingClientRect();
    const x = view.left - graph.left, y = view.top - graph.top;
    const right = x + target.clientWidth, bottom = y + target.clientHeight;
    if (area && x >= area.left + 340 && right <= area.right - 340 &&
        y >= area.top + 150 && bottom <= area.bottom - 150) return;
    area = {
      left: x - 1020, right: right + 1020, top: y - 480, bottom: bottom + 480,
      contains({ x, y }, margin = 124) {
        return x + margin >= this.left && x - margin <= this.right &&
          y + 80 >= this.top && y - 80 <= this.bottom;
      },
    };
    const focused = layer.contains(document.activeElement) ? document.activeElement : null;
    layer.innerHTML = render(area);
    if (focused) {
      for (const key of ["data-sg-key", "data-sg-scope", "data-sg-collapse-run"]) {
        if (!focused.hasAttribute(key)) continue;
        const value = CSS.escape(focused.getAttribute(key));
        layer.querySelector(`[${key}="${value}"]`)?.focus({ preventScroll: true });
      }
    }
  });
}
