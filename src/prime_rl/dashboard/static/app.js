/* prime-rl dashboard frontend: metrics, configs, merged logs, traces, and cited reports.
   This package is fully AI-generated and maintained by agents - it is not meant to be read or edited by humans. Change it by asking an agent, and verify through the browser smoke tests. */

const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const checkedFetch = async (path, options) => {
  const meta = state.meta;
  const res = await fetch(path.replace(/^\//, ""), options);
  if (res.status === 304 && options?.headers?.["If-None-Match"] === res.headers.get("etag")) return res;
  if (!res.ok) {
    if (meta?.run_ref) path = path.replace("/" + meta.run_ref + "/", "/" + encodeURIComponent(meta.name) + "/");
    throw Object.assign(new Error(`${path}: ${res.status} ${await res.text()}`), {status: res.status});
  }
  return res;
};
const api = async (path, options) => (await checkedFetch(path, options)).json();

/* accent-first line palette, then the prime-context chart palette */
const PALETTE = ["#b6ff3c", "#b7a6fa", "#78f8a5", "#fcdaa4", "#4a9eff", "#ff6b4a", "#bcbcbc"];
const SINGLE_SERIES = "#b6ff3c";
const POLL_MS = 5000;
// A private browser or a stale preference must not prevent loading a run.
function readPrefs() {
  try {
    const p = JSON.parse(localStorage.getItem("prl-dash") || "{}");
    if (!p || typeof p !== "object" || Array.isArray(p)) return {};
    for (const key of ["collapsedSections", "logComponents"])
      if (!Array.isArray(p[key])) delete p[key];
    for (const key of ["overviewSearch", "metricsSearch", "configSearch", "logSearch", "tokenSignal"])
      if (typeof p[key] !== "string") delete p[key];
    for (const [key, min, max] of [["smooth", 1, 50], ["paneMin", 220, 900], ["paneH", 90, 420]])
      if (!Number.isInteger(p[key]) || p[key] < min || p[key] > max) delete p[key];
    if (!p.paneOrder || typeof p.paneOrder !== "object" || Array.isArray(p.paneOrder) ||
        !Object.values(p.paneOrder).every(Array.isArray)) delete p.paneOrder;
    if (!["stream", "step"].includes(p.traceMode)) delete p.traceMode;
    if (!["flat", "nested"].includes(p.allLayout)) delete p.allLayout;
    if (!["messages", "rendered"].includes(p.traceViewMode)) delete p.traceViewMode;
    if (!["merge", "split"].includes(p.logView)) delete p.logView;
    return p;
  } catch {
    return {};
  }
}
const prefs = readPrefs();

const SORT_OPTIONS = new Set([
  "arrival:desc", "arrival:asc", "group:asc",
  "duration:desc", "duration:asc", "reward:desc", "reward:asc", "output_tokens:desc",
]);
// the stream reads newest first; a cohort reads by group, so its members sit together
const DEFAULT_SORTS = { stream: "arrival:desc", step: "group:asc" };

const state = {
  runs: [],
  run: null,
  meta: null,
  tab: "overview",
  live: true,
  metrics: {
    ...metricCatalog(),
    loaded: false, charts: [], renderedKeys: -1,
    collapsedSections: new Set(prefs.collapsedSections ?? []),
    searches: { overview: prefs.overviewSearch ?? "", metrics: prefs.metricsSearch ?? "" },
    smooth: prefs.smooth ?? 1, paneMin: prefs.paneMin ?? 300, paneH: prefs.paneH ?? 170,
    allLayout: prefs.allLayout ?? "flat",
    paneOrder: prefs.paneOrder ?? {},
  },
  compare: { runs: [], data: new Map() },
  config: runConfig("toml"),
  logs: {
    loaded: false, attempt: "latest", attempts: [], files: [], paneFile: {},
    components: prefs.logComponents ? new Set(prefs.logComponents) : null,
    view: prefs.logView ?? "merge", level: "DEBUG", maximized: null, buffers: new Map(), gseq: 0,
  },
  /* one filter over every view of a run: the overview narrows its sections and
     distributions to it, the traces table and the trace viewer list what matches it.
     Each pair reads "both on means no filter; exactly one narrows to it" (the last
     one on stays on) */
  filter: {
    env: "",
    envs: [],
    kinds: { train: true, eval: true },
    status: { live: prefs.filterStatus?.live ?? true, done: prefs.filterStatus?.done ?? true },
    outcome: { ok: prefs.filterOutcome?.ok ?? true, error: prefs.filterOutcome?.error ?? true },
  },
  traces: {
    loaded: false, steps: rolloutSteps(), step: null,
    mode: prefs.traceMode ?? "stream",
    bin: null,
    episodes: [],
    live: [],
    landing: new Map(),
    total: 0,
    paging: false,
    sorts: {
      stream: SORT_OPTIONS.has(prefs.traceSortStream) ? prefs.traceSortStream : DEFAULT_SORTS.stream,
      step: SORT_OPTIONS.has(prefs.traceSortStep) ? prefs.traceSortStep : DEFAULT_SORTS.step,
    },
    viewMode: prefs.tokenSignal === "rendered" ? "rendered" : (prefs.traceViewMode ?? "messages"),
  },
  report: runReport(),
  follow: prefs.follow ?? true,
};

function fmtNum(v) {
  if (v == null || Number.isNaN(v)) return "n/a";
  if (v === 0) return "0";
  const abs = Math.abs(v);
  if (abs >= 1e6 || abs < 1e-3) return v.toExponential(2);
  if (abs >= 100) return v.toFixed(1);
  if (Number.isInteger(v)) return String(v);
  return v.toPrecision(4).replace(/(\.\d*?)0+$/, "$1").replace(/\.$/, "");
}
const fmtReward = (v) => (v == null || Number.isNaN(v) ? "n/a" : v.toFixed(3));
/* compact human counts that never overflow: 1.1K, 2.2M, 3.3B */
function fmtCompact(n) {
  if (n == null || Number.isNaN(n)) return "n/a";
  const abs = Math.abs(n);
  if (abs < 1e3) return String(n);
  if (abs < 1e6) return `${(n / 1e3).toFixed(1)}K`;
  if (abs < 1e9) return `${(n / 1e6).toFixed(1)}M`;
  return `${(n / 1e9).toFixed(1)}B`;
}
function fmtCost(v) {
  if (v == null || Number.isNaN(v)) return "n/a";
  return `$${v >= 1 ? v.toFixed(2) : v.toFixed(4)}`;
}

const escRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
function debounce(fn, ms = 200) {
  let t = 0;
  return () => {
    clearTimeout(t);
    t = setTimeout(fn, ms);
  };
}

const rewardClass = (v) => (v == null ? "" : v > 0 ? "r-pos" : v < 0 ? "r-neg" : "r-zero");

function preview(text, n) {
  for (let size = n * 2; ; size *= 2) {
    const head = text.slice(0, size).replace(/\s+/g, " ");
    if (head.length >= n || size >= text.length) return esc(head.slice(0, n));
  }
}

const setActive = (sel, attr, value) =>
  document.querySelectorAll(`${sel} button`).forEach((b) => b.classList.toggle("active", b.dataset[attr] === value));

const emptyState = (title, detail = "") =>
  `<div class="empty-box"><div class="empty-title">${esc(title)}</div>` +
  (detail ? `<div class="empty-detail">${esc(detail)}</div>` : "") +
  `</div>`;

/* ------------------------------------------------------------------- runs */

function runOptions(names) {
  return names.map(name => {
    const label = esc(name);
    return `<option value="${label}">${label}</option>`;
  }).join("");
}

// A launch normally inserts one run, and a touch moves one existing
// run to the front. Neither should rebuild thousands of native options.
function patchRunOptions(select, names) {
  const prev = state.runs;
  if (!prev.length || !names.length || select.length !== prev.length) return false;
  let first = 0, right = prev.length, end = names.length;
  while (first < Math.min(right, end) && prev[first].name === names[first]) first++;
  while (right > first && end > first && prev[right - 1].name === names[end - 1]) { right--; end--; }
  if (end - first + right - first <= 64) {
    for (let i = first; i < right; i++) select.remove(first);
    for (let i = first; i < end; i++) select.add(new Option(names[i], names[i]), i);
    return true;
  }
  if (right !== end) return false;
  if (names[first] === prev[end - 1].name) {
    for (let i = first + 1; i < end; i++) if (names[i] !== prev[i - 1].name) return false;
    select.insertBefore(select.options[end - 1], select.options[first]);
    return true;
  }
  if (names[end - 1] === prev[first].name) {
    for (let i = first; i < end - 1; i++) if (names[i] !== prev[i + 1].name) return false;
    select.insertBefore(select.options[first], select.options[end] ?? null);
    return true;
  }
  return false;
}

function replaceOptions(select, options) {
  // Firefox otherwise selects the next option after each removal, so a
  // full replacement can take quadratic time. Restore normal selection
  // through the new options' selected attributes.
  select.selectedIndex = -1;
  if (typeof options === "string") select.innerHTML = options;
  else select.replaceChildren(options);
}

async function fillRunOptions(select, names, request) {
  if (patchRunOptions(select, names)) return;
  if (!names.length) {
    replaceOptions(select, "<option>no runs found</option>");
    return;
  }
  if (names.length <= 3000) {
    replaceOptions(select, runOptions(names));
    return;
  }
  const range = document.createRange();
  range.selectNodeContents(select);
  const fragment = document.createDocumentFragment();
  for (let i = 0; i < names.length; i += 1200) {
    if (i) {
      await yieldToBrowser();
      if (request !== pickerRequest) return;
    }
    fragment.appendChild(range.createContextualFragment(runOptions(names.slice(i, i + 1200))));
  }
  replaceOptions(select, fragment);
}

// Bound stalled startup and trace requests, including a speculative fetch
// that may have started before this script loaded. A normal HTTP failure
// keeps its usual handling. A deadline gets one slower second attempt.
async function readView(path, signal, early = null, load = null) {
  // The step bar and episode list race at startup. Only the exact
  // request, including its sort and filters, can take the opening page.
  const page = window.earlyPage;
  if (page && !signal?.aborted && !early && page.path === path.replace(/^\//, "")) {
    delete window.earlyPage;
    if (!page.controller.signal.aborted) early = page;
  }
  // A newly registered project can rename an existing run, or reuse
  // its former name. Pin subresources before the first read and any
  // retries. Keep the public name for bookmarks and early-fetch matching.
  if (state.meta?.run_ref && state.run) {
    const root = path.startsWith("/") ? "/api/runs/" : "api/runs/";
    const prefix = root + encodeURIComponent(state.run) + "/";
    if (path.startsWith(prefix)) path = root + state.meta.run_ref + path.slice(prefix.length - 1);
  }
  for (const retry of [false, true]) {
    if (signal?.aborted) throw new DOMException("Cancelled", "AbortError");
    const request = new ReadDeadline(retry, early?.controller);
    const cancel = () => request.controller.abort();
    signal?.addEventListener("abort", cancel, {once: true});
    try {
      const data = load ? await load(request, early, path) : early ? await early.data :
        await api(path, {signal: request.controller.signal});
      if (signal?.aborted) throw new DOMException("Cancelled", "AbortError");
      if (!early || data != null) return data;
    } catch (err) {
      if (!request.expired || signal?.aborted) throw err;
      if (retry) throw new Error("request timed out");
    } finally {
      request.stop();
      signal?.removeEventListener("abort", cancel);
    }
    early = null;
  }
}

// Large documents and log pages may take longer than a deadline overall.
// Only restart a stalled transfer, keeping its original URL and cursor body.
function readViewBody(path, signal, format, options, fetchBody = checkedFetch) {
  return readView(path, signal, null, async (request, initial, pinned) => {
    const res = initial ? await initial.data : await fetchBody(pinned, {...options, signal: request.controller.signal});
    if (initial && !res?.ok) return null;
    // Older servers return a JSON document even with plain=true.
    const report = format === "report";
    const json = format === "json" || (report && res.headers.get("content-type")?.includes("application/json"));
    // A report's leading BOM belongs to the original document.
    const decoder = format === "arrayBuffer" ? null : new TextDecoder("utf-8", {ignoreBOM: report && !json});
    let { reader, buffer } = readChunks(res.body, decoder ? 65536 : 0);
    if (!reader) {
      if (report && !json) return decoder.decode(await res.arrayBuffer());
      return json ? res.json() : res[format]();
    }
    const parts = [];
    let length = 0;
    request.progress();
    while (true) {
      const {value, done} = await reader.read(buffer);
      if (done) break;
      request.progress();
      parts.push(decoder ? decoder.decode(value, {stream:true}) : value);
      length += value.byteLength;
      if (buffer) buffer = new Uint8Array(value.buffer);
    }
    if (!decoder) return concatBytes(parts, length).buffer;
    parts.push(decoder.decode());
    const text = parts.join("");
    return json ? JSON.parse(text) : text;
  });
}

function activeRun(name = state.run) {
  return name === state.run ? state.meta?.run_ref ?? name : name;
}

function sameNames(left = [], right = []) {
  return left.length === right.length && left.every((name, i) => name === right[i]);
}

let pickerRequest = 0;
async function loadRuns() {
  const request = ++pickerRequest;
  const owner = state.meta;
  const ref = owner?.run_ref ? "&ref=" + encodeURIComponent(owner.run_ref) : "";
  const selected = state.run ?? new URLSearchParams(location.hash.slice(1)).get("run") ?? "";
  const config = !state.run && state.tab === "config" ? "&config=true" : "";
  const url = `api/picker?selected=${encodeURIComponent(selected)}&version=${state.pickerVersion ?? ""}${config}${ref}`;
  const early = window.earlyPicker;
  delete window.earlyPicker;
  if (early && url !== early.url) early.controller.abort();
  let data;
  try {
    const peers = [];
    for (const {reader} of state.compare.data.values()) if (reader.source) peers.push(reader.source);
    // Resolve comparison labels in the same snapshot as the primary,
    // even when two catalogs straddle a scan that swaps public aliases.
    data = peers.length ? await readViewBody(url, null, "json", postJSON(peers))
      : await readView(url, null, url === early?.url ? early : null);
  } catch (error) {
    early?.metrics?.controller.abort();
    throw error;
  }
  if (early?.metrics) {
    if (request === pickerRequest && data.current?.name === early.metrics.run && state.tab === early.metrics.tab)
      state.initialMetrics = early.metrics;
    else early.metrics.controller.abort();
  }
  if (request !== pickerRequest) return;
  state.outputDir = data.output_dir;
  const sel = $("#run-select");
  if (data.names) {
    await fillRunOptions(sel, data.names, request);
    if (request !== pickerRequest) return;
    state.pickerVersion = data.version;
    state.runs = data.names.map(name => ({ name }));
    sel.disabled = !state.runs.length;
  }
  let changed = false;
  if (owner === state.meta) {
    state.pickerHeader = data.current;
    state.pickerConfig = data.config;
    if (owner?.run_ref) {
      const missing = data.current?.run_ref !== owner.run_ref;
      changed = !!owner.unavailable !== missing;
      owner.unavailable = missing;
      if (!missing && state.run !== data.current.name) {
        if (pendingHighlight?.run === state.run) pendingHighlight.run = data.current.name;
        if (reportOrigin?.run === state.run) reportOrigin.run = data.current.name;
        state.run = data.current.name;
        changed = true;
        updateHash(0, true);
      }
    }
  }
  const movedPeer = data.peers && relabelComparisons(data.peers);
  if (data.names || changed || movedPeer) {
    if (state.meta?.unavailable) sel.selectedIndex = -1;
    else if (state.run) sel.value = state.run;
    const wrap = sel.closest(".dd-wrap");
    if (wrap && !wrap.querySelector(".dd-menu").hidden) rebuildSelectMenu(wrap);
    syncDressedSelects();
    if (state.run) renderCompareMenu();
  }
  if (changed && owner.unavailable) {
    owner.loadingStep?.abort();
    renderOverview();
  }
  if (owner === state.meta && owner && !owner.unavailable && data.current?.name === state.run) {
    const previous = { ...state.meta };
    const renamed = previous.name !== data.current.name;
    Object.assign(state.meta, data.current);
    if (state.meta.type !== previous.type) {
      // Config publication can identify an already displayed run as an
      // eval. Change the controls and data source without closing a trace.
      const m = state.metrics;
      if (previous.type === "eval") {
        clearTimeout(m.evalTimer);
        m.evalRequest.abort();
        m.evalCount = 0;
        m.evalCost = m.evalSeries = m.evalByEnv = m.evalEtag = m.evalGeneration = null;
        m.evalDistributions = null;
        m.evalLoading = m.evalFailed = false;
      }
      applyRunTypeControls();
      syncFilterControls();
      if (state.tab === "traces" && state.traces.loaded) refreshTraces(true);
      if (state.tab === "overview" && m.loaded) {
        renderMetricsBody();
        fetchMetrics();
      } else if (state.meta.type === "eval") fetchEvalSeries();
    } else syncHeaderViews(previous, renamed || movedPeer);
    renderOverview();
    refreshHeaderStep();
  }
}

// Plans and configured environments may arrive without another metrics
// page. Refresh the affected panels while preserving unrelated charts.
function syncHeaderViews(previous, relabel) {
  const {meta, metrics, filter} = state;
  const plans = m => Object.keys(m.eval_expected || m.eval_plan || {});
  const scopes = !sameNames(previous.train_envs, meta.train_envs) || !sameNames(previous.eval_envs, meta.eval_envs);
  const namesChanged = scopes || !sameNames(plans(previous), plans(meta));
  const selected = filter.env;
  if (namesChanged) syncRunEnvs();
  if (!metrics.loaded) return;
  if (relabel && state.compare.runs.length && rowsChartHere()) return renderMetricsBody();
  if (state.tab !== "overview") return;
  if (selected !== filter.env) return renderMetricsBody();
  if (meta.type === "eval") {
    if (namesChanged && !sameNames(visibleEvalEnvs(previous), visibleEvalEnvs())) return renderMetricsBody();
    const changed = env => evalExpected(env, previous) !== evalExpected(env);
    if (filter.env ? changed(filter.env) : filter.envs.some(changed)) updateEvalLive(state.traces.live, previous);
  } else if (scopes) renderMetricsBody();
  else if (previous.max_steps !== meta.max_steps) {
    const head = $("#overview-body .ov-head");
    if (head?.firstElementChild) head.firstElementChild.outerHTML = trainProgressHtml();
    if (head?.summary) head.summary.total = meta.max_steps;
  }
}

// A run's metrics normally carry the step. Only touch the cohort index
// when we need its fallback, independently of the active tab's first paint.
function refreshHeaderStep() {
  const meta = state.meta;
  if (!meta) return;
  if (meta.type === "eval" || !meta.has_traces) return setHeaderStep(null);
  if (state.metrics.maxStep != null || state.tab === "traces" || meta.loadingStep) return;
  const controller = meta.loadingStep = new AbortController();
  readView(`/api/runs/${encodeURIComponent(state.run)}/rollouts?latest=true`, controller.signal)
    .then(data => { if (meta === state.meta && !controller.signal.aborted) setHeaderStep(data.last_step); })
    .catch(err => { if (!controller.signal.aborted) console.warn("could not read rollout progress", err); })
    .finally(() => { if (meta.loadingStep === controller) meta.loadingStep = null; });
}

function setHeaderStep(step) {
  // A full trace refresh supersedes any earlier fallback header request.
  state.meta.loadingStep?.abort();
  state.meta.loadingStep = null;
  if (state.meta.last_step === step) return;
  state.meta.last_step = step;
  if (state.metrics.maxStep == null) {
    renderOverview();
    if (state.tab === "overview") updateTrainHead();
  }
}

// Leave the native select intact. Mount the dressed list only while it
// is open. Containment skips offscreen layout, keeping every label in the
// document for native find and every checkbox reachable from the keyboard.
function fillRunMenu(menu, rows) {
  const top = menu.childElementCount ? menu.scrollTop : menu.lastTop;
  const group = 48;
  if (rows.length < 240) {
    menu.innerHTML = rows.join("");
    if (top) menu.scrollTop = top;
    return;
  }
  let html = "";
  for (let i = 0; i < rows.length; i += group) {
    const items = rows.slice(i, i + group);
    html += `<div class="run-group" style="--rows:${items.length}">${items.join("")}</div>`;
  }
  menu.innerHTML = html;
  const head = menu.firstElementChild;
  menu.style.setProperty("--run-row", head.getBoundingClientRect().height / group + "px");
  if (top) menu.scrollTop = top;
}

// Some browsers select an offscreen result of native find without
// scrolling its inner menu. Reveal single-row matches only.
document.addEventListener("selectionchange", () => {
  const selected = getSelection();
  if (!selected || selected.isCollapsed || selected.focusNode !== selected.anchorNode) return;
  const row = selected.focusNode?.parentElement?.closest(".dd-opt, .file-item");
  const menu = row?.closest(".dd-menu");
  if (!menu || menu.hidden || !groupedMenu(menu)) return;
  const bounds = row.getBoundingClientRect(), clip = menu.getBoundingClientRect();
  if (bounds.bottom < clip.top || bounds.top > clip.bottom) row.scrollIntoView({ block: "nearest", inline: "nearest" });
});

function groupedMenu(menu) {
  return menu.id === "compare-menu" || menu.parentElement?.querySelector(
    ":scope > :is(#run-select, #report-select, #config-attempt-select, .flt-env)"
  );
}

function closeDropdown(menu) {
  if (menu.hidden) return;
  if (groupedMenu(menu)) {
    menu.lastTop = menu.scrollTop;
    menu.replaceChildren();
    menu.list = null;
  }
  menu.hidden = true;
  if (currentEpisode?._annotationsPending && menu.parentElement?.querySelector("#token-signal")) retrySignalCoverage();
}

function renderCompareMenu() {
  const menu = $("#compare-menu");
  const btn = $("#compare-btn");
  const n = state.compare.runs.length;
  btn.textContent = n ? `compare (${n})` : "compare";
  btn.classList.toggle("active", n > 0);
  if (menu.hidden || (menu.list === state.runs && menu.run === state.run)) return;
  const selected = new Set(state.compare.runs);
  const rows = [];
  for (const { name } of state.runs) {
    if (name === state.run) continue;
    const label = esc(name);
    rows.push(`<label class="file-item"><input type="checkbox" data-compare="${label}"${selected.has(name) ? " checked" : ""}><span>${label}</span></label>`);
  }
  if (!rows.length) rows.push(`<div class="muted" style="padding:6px 8px">no other runs</div>`);
  fillRunMenu(menu, rows);
  menu.list = state.runs;
  menu.run = state.run;
}

async function toggleCompare(name, on) {
  const compare = state.compare;
  const runs = compare.runs;
  if (on && !runs.includes(name)) runs.push(name);
  if (!on) {
    state.compare.runs = runs.filter((r) => r !== name);
    state.compare.data.get(name)?.reader?.destroy();
    state.compare.data.delete(name);
  }
  renderCompareMenu();
  const added = fetchCompares(name);
  if (on) return added;
  if (rowsChartHere()) {
    renderMetricsBody();
    metricProgress();
  }
}

/* eval runs have no steps: the step bar, mode toggles and smoothing make no
   sense there, and the overview is the episode pane */
function applyRunTypeControls() {
  const isEval = state.meta?.type === "eval";
  $("#overview-search").hidden = isEval;
  $("#overview-smooth").closest(".ctl").hidden = isEval;
  $("#step-bar").hidden = isEval;
  // an eval run has no steps to switch between, so it is stream-only
  $("#trace-mode").hidden = isEval;
  $("#tm-mode-row").hidden = isEval;
  $("#tm-step-prev").hidden = isEval;
  $("#tm-step-next").hidden = isEval;
  if (isEval) state.traces.mode = "stream";
}

let runSelection = 0, pendingSelection = null;
async function selectRun(name, deferTab = false) {
  if (!name) return;
  state.traces.linkProbe?.abort();
  const request = ++runSelection;
  const listed = state.pickerHeader?.name === name ? state.pickerHeader : null;
  pendingSelection?.abort();
  let meta = listed;
  if (!meta?.type) {
    const controller = pendingSelection = new AbortController();
    try {
      meta = await readView(`/api/runs/${encodeURIComponent(name)}?progress=false&compact=true`, controller.signal);
    } catch (error) {
      if (request !== runSelection) return;
      if (state.run) {
        if (state.meta?.unavailable) $("#run-select").selectedIndex = -1;
        else $("#run-select").value = state.run;
        syncDressedSelects();
      }
      throw error;
    } finally {
      if (pendingSelection === controller) pendingSelection = null;
    }
    if (request !== runSelection) return;
  }
  // A picker poll started on the previous selection may have stale names.
  pickerRequest++;
  cancelTraceReads();
  if (!$("#trace-modal").hidden) closeDrawer();
  disposeCharts();
  clearTimeout(state.metrics.refreshTimer);
  clearTimeout(state.metrics.evalTimer);
  state.metrics.evalRequest?.abort();
  for (const { store } of compareStores()) store.reader?.destroy({ chartsDisposed: true });
  if (state.run && (name !== state.run || meta.run_ref !== state.meta?.run_ref)) {
    // A slow first page must not leave the last run's rows clickable.
    $("#episode-table tbody").replaceChildren();
    $("#tm-list").replaceChildren();
    $("#tm-count").textContent = "";
    $("#trace-status").textContent = "";
  }
  state.run = name;
  state.compare = { runs: [], data: new Map() };
  $("#run-select").value = name;
  syncDressedSelects();
  state.meta?.loadingStep?.abort();
  state.meta = { ...meta, name };
  // Carry preferences alone across runs. An in-flight eval promise belongs
  // to its original stream, just like its data and generation.
  const { collapsedSections, searches, smooth, paneMin, paneH, allLayout, paneOrder } = state.metrics;
  state.metrics = {
    collapsedSections, searches, smooth, paneMin, paneH, allLayout, paneOrder,
    ...metricCatalog(),
    loaded: false, fetching: false, charts: [], renderedKeys: -1,
    reader: null, tiles: new Set(), refreshTimer: null, overviewKeys: null,
    evalEtag: null, evalCount: 0, evalCost: null, evalSeries: null, allStrips: new Set(), evalRequest: new AbortController(),
  };
  // the env filter is per run: a name from the last run means nothing in this one
  state.filter = { ...state.filter, env: "", envs: [] };
  cancelConfig();
  state.config = runConfig(state.config.fmt, listed && state.pickerConfig);
  state.pickerConfig = state.pickerHeader = null;
  if (state.initialMetrics) {
    const { controller, catalog, run, tab } = state.initialMetrics;
    // A rotation can change the run type between the two responses.
    // Discard a mismatched page and retry the canonical endpoint.
    if (deferTab || name !== run || state.tab !== tab) controller.abort();
    else if (rowsChartHere()) state.metrics.initial = {
      controller, catalog: catalog.then(data => data?.count != null ? null : data),
    };
    else state.metrics.initialEval = {
      controller, data: catalog.then(data => data?.count != null ? data : null),
    };
    state.initialMetrics = null;
  }
  $("#config-view").replaceChildren();
  $("#config-command-text").textContent = "";
  $("#config-hits").textContent = "";
  resetLogs("latest");
  const {mode, sorts, viewMode} = state.traces;
  state.traces = {
    mode, sorts, viewMode,
    loaded: false, fetching: false, paging: false, liveInflight: false, livePartial: false,
    steps: rolloutSteps(), step: null, stepEtag: null, episodes: [], envs: [], etag: null,
    key: null, total: 0, bin: null, hist: null,
    live: [], liveEtag: null, liveAt: 0, liveCursor: "", liveSlots: new Map(), landing: new Map(),
  };
  cancelReport(state.report);
  $("#report-body").replaceChildren();
  state.report = runReport(state.report.wanted);
  applyRunTypeControls();
  syncFilterControls();
  renderOverview();
  renderCompareMenu();
  updateHash();
  if (state.meta?.type === "eval" && (deferTab || state.tab !== "overview")) fetchEvalSeries();
  if (!deferTab) await activateTab(state.tab, true);
  if (request === runSelection) refreshHeaderStep();
}

/* durations and counts read the way verifiers' format_time / format_count write
   them, so the same run is described the same everywhere */
function fmtDuration(secs) {
  if (secs == null || !isFinite(secs) || secs < 0) return "n/a";
  if (secs < 1) return `${secs.toFixed(1)}s`;
  if (secs < 60) return `${Math.round(secs)}s`;
  if (secs < 3600) return `${Math.floor(secs / 60)}m ${Math.floor(secs % 60)}s`;
  if (secs < 86400) return `${Math.floor(secs / 3600)}h ${Math.floor((secs % 3600) / 60)}m`;
  return `${Math.floor(secs / 86400)}d ${Math.floor((secs % 86400) / 3600)}h`;
}

function fmtAgo(ts) {
  if (!ts) return "n/a";
  const secs = Date.now() / 1000 - ts;
  if (secs < 90) return "just now";
  if (secs < 3600) return `${Math.round(secs / 60)} min ago`;
  if (secs < 86400) return `${Math.round(secs / 3600)} h ago`;
  const days = Math.floor(secs / 86400);
  return `${days} day${days === 1 ? "" : "s"} ago`;
}

function currentStep() {
  return state.metrics.maxStep ?? state.meta?.last_step ?? null;
}

function runStatus(step) {
  const meta = state.meta;
  if (meta.unavailable) return "unavailable";
  if (meta.finished) return "completed";
  if (meta.updated && Date.now() / 1000 - meta.updated < 180) return "running";
  if (step != null && meta.max_steps && step >= meta.max_steps) return "completed";
  return "stopped";
}

/* unbounded env lists: show the first two, fold the rest into "+N" (full list
   in the tooltip) */
function envListField(envs, empty = "n/a") {
  if (!envs?.length) return `<span class="val">${empty}</span>`;
  const display = envs.length > 2 ? `${envs.slice(0, 2).join(", ")} +${envs.length - 2}` : envs.join(", ");
  return `<span class="val" title="${esc(envs.join(", "))}">${esc(display)}</span>`;
}

function platformHref(value) {
  if (typeof value !== "string") return null;
  try {
    const url = new URL(value);
    if (url.protocol === "https:" || url.protocol === "http:") return url.href;
  } catch { /* incomplete monitor file */ }
  return null;
}

/* the top bar's link to the run on the Prime platform, from what the prime monitor left
   in monitors/prime/run.json: one link for a training run or a single uploaded
   evaluation, a menu when several epochs uploaded, a disabled button while none has */
function renderPlatformLink(meta) {
  const wrap = $("#platform-wrap"), link = $("#platform-link"), button = $("#platform-btn"), menu = $("#platform-menu");
  const platform = meta?.platform;
  wrap.hidden = !meta;
  if (!meta) return;
  const raw = !platform ? [] : platform.kind === "train"
    ? [["training run", platform.url]]
    : Object.entries(platform.evaluations || {}).map(([env, e]) => [env, e?.url]);
  const targets = raw.map(([env, value]) => [env, platformHref(value)]).filter(([, url]) => url);
  // An unchanged refresh should leave focused menu links alone.
  const key = platform ? JSON.stringify(targets) : null;
  if (wrap.platformKey === key) return;
  wrap.platformKey = key;
  const single = targets.length <= 1;
  link.hidden = !single;
  button.hidden = single;
  if (single) {
    const url = targets[0]?.[1];
    link.classList.toggle("disabled", !url);
    link.title = url ? "" : platform
      ? "the evaluation uploads when its epoch finishes"
      : "the prime monitor was off for this run (enable it with --monitors.prime)";
    if (url) link.href = url;
    else link.removeAttribute("href");
  } else {
    menu.innerHTML = targets.map(([env, url]) => `<a class="dd-opt" href="${esc(url)}" target="_blank" rel="noopener">${esc(env)}</a>`).join("");
  }
}

function renderOverview() {
  const el = $("#run-overview");
  const meta = state.meta;
  renderPlatformLink(meta);
  if (!meta) {
    el.hidden = true;
    return;
  }
  el.hidden = false;
  const step = currentStep();
  const status = runStatus(step);
  const durationEnd = status === "running" ? Date.now() / 1000 : meta.updated;
  const duration = meta.started && durationEnd ? fmtDuration(durationEnd - meta.started) : "n/a";
  const field = ([label, value]) => `<div class="ov-field"><span class="lbl">${label}</span>${value}</div>`;
  // rollout dirs can run one step past max_steps (the final ship drains late
  // arrivals), so the headline caps at the configured horizon
  const shownStep = step != null && meta.max_steps ? Math.min(step, meta.max_steps) : step;
  const stepText = `${shownStep != null ? shownStep.toLocaleString() : "–"}/${meta.max_steps ? meta.max_steps.toLocaleString() : "∞"}`;
  const left = [
    ["status", `<span class="badge st-${status}">${status}</span>`],
    ["type", `<span class="val">${esc((meta.type ?? "n/a").toUpperCase())}</span>`],
    meta.type === "eval"
      ? ["episodes", `<span class="val">${state.metrics.evalCount.toLocaleString()}</span>`]
      : ["step", `<span class="val">${stepText}</span>`],
    ["model", `<span class="val" title="${esc(meta.model ?? "")}">${esc(meta.model ?? "n/a")}</span>`],
    ...(meta.type === "eval"
      ? [["env", `<span class="val" title="${esc(meta.env ?? "")}">${esc(meta.env ?? "n/a")}</span>`]]
      : [
          meta.type === "sft"
            ? ["dataset", `<span class="val" title="${esc(meta.dataset ?? "")}">${esc(meta.dataset ?? "n/a")}</span>`]
            : ["train envs", envListField(meta.train_envs)],
          // an empty eval env list is a known "none", not missing data
          ["eval envs", envListField(meta.eval_envs, "–")],
        ]),
  ];
  const right = [
    ...(meta.type === "eval" && state.metrics.evalCost != null
      ? [["cost", `<span class="val">${fmtCost(state.metrics.evalCost)}</span>`]]
      : []),
    ["duration", `<span class="val">${duration}</span>`],
    ["created", `<span class="val">${fmtAgo(meta.created)}</span>`],
  ];
  const html =
    `<div class="ov-top">` +
    left.map(field).join("") +
    `<div class="spacer"></div>` +
    right.map(field).join("") +
    `</div>`;
  if (el.headerHtml !== html) el.innerHTML = el.headerHtml = html;
}

let renderedHash = location.hash;
let hashRetry;
let initializing = true;

function updateHash(retry = 0, replace = false) {
  const parts = [`run=${encodeURIComponent(state.run || "")}`, `tab=${state.tab}`];
  if (state.tab === "report" && state.report.file) parts.push(`report=${encodeURIComponent(state.report.file)}`);
  const trace = currentLive || currentEpisode?.traces?.[currentTraceIdx]?.id;
  if (trace) parts.push(`trace=${encodeURIComponent(trace)}`);
  const hash = `#${parts.join("&")}`;
  clearTimeout(hashRetry);
  // Restoring the view on page load must not add navigation history.
  try {
    if (hash !== location.hash) {
      if (initializing || replace) history.replaceState(null, "", hash);
      else location.hash = hash;
    }
  } catch (error) {
    if (error.name !== "SecurityError") throw error;
  }
  // Rapid navigation can hit the browser's history rate limit. A prior
  // hashchange still in the queue must not reload the page in that case.
  renderedHash = location.hash;
  if (hash !== renderedHash && retry < 4) {
    hashRetry = setTimeout(() => {
      if (location.hash === renderedHash) updateHash(retry + 1, replace);
    }, 1000 * (1 << retry));
  }
}

async function activateTab(tab, force = false, deferTraces = false) {
  if (tab === state.tab && !force) return;
  if (tab !== state.tab) {
    state.traces.linkProbe?.abort();
    if (isChartTab(tab) && rowsChartHere() && state.meta?.type !== "eval") {
      for (const { store } of compareStores()) {
        store.reader?.catalog?.prioritize();
        store.reader?.page?.prioritize();
      }
    }
    // A background header read can still be in flight on the first visit.
    const evalChange = state.meta?.type === "eval" && (tab === "overview" || state.tab === "overview");
    if (evalChange && state.metrics.evalPending) state.metrics.evalRequest.abort();
    if (state.tab === "traces" || evalChange) cancelTraceReads();
    if (state.tab === "config" && (state.config.request || state.config.document)) {
      state.config.loaded = false;
      cancelConfig();
    }
    if (state.tab === "logs") pauseLogReads();
    if (state.tab === "report" && (state.report.request || state.report.listing)) {
      state.report.loaded = false; // Retry on return, even while paused.
      // Leave a completed document and its citation checks intact when
      // only a listing refresh was pending.
      if (state.report.request) cancelReport(state.report);
      else state.report.listing.abort();
    }
  }
  state.tab = tab;
  if (!isChartTab(tab)) disposeCharts();
  // The run header still needs the episode count while Overview is hidden.
  const m = state.metrics;
  if (state.meta?.type === "eval" && tab !== "overview" && m.evalRequest.signal.aborted &&
      (!m.evalSeries || m.evalLoading)) fetchEvalSeries();
  setActive("#tabs", "tab", tab);
  document.querySelectorAll("main > section").forEach((s) => (s.hidden = s.id !== `tab-${tab}`));
  if (!state.run) return; // the picker will open the chosen tab after discovery
  updateHash();
  if (isChartTab(tab)) {
    if (!rowsChartHere() && m.evalLiveRetry) refreshEvalLive();
    if (!m.loaded) await initMetrics();
    else {
      renderMetricsBody();
      const retryEval = !rowsChartHere() && (m.evalRequest.signal.aborted || m.evalFailed || m.evalLoading || !m.evalSeries);
      if (state.live || retryEval || compareStores().some(({ store }) => !store.reader?.complete || store.reader.failed))
        await fetchMetrics();
    }
  }
  if (tab === "config" && !state.config.loaded) await initConfig();
  if (tab === "logs" && !state.logs.loaded) await initLogs();
  if (tab === "traces" && !deferTraces) {
    if (!state.traces.loaded) await initTraces();
    else if (state.live || state.traces.retryReads || state.traces.key !== traceKey()) await refreshTraces(); // a filter set elsewhere
  }
  if (tab === "report") {
    if (!state.report.loaded) await initReport();
    else if (state.live) await refreshReport();
  }
}

/* ---------------------------------------------------------------- metrics */

/* the overview and metrics tabs read one metric store and share one chart
   registry: the open tab owns the charts, so switching re-renders into its body.
   The overview is the curated view (for an eval run, the episode pane); metrics
   is every key in the file, sectioned by family */
const CHART_VIEWS = {
  overview: { body: "#overview-body", status: "#overview-status", search: "#overview-search", mode: "overview" },
  metrics: { body: "#metrics-body", status: "#metrics-status", search: "#metrics-search", mode: "all" },
};

function isChartTab(tab = state.tab) {
  return tab in CHART_VIEWS;
}

function chartBodies() {
  return Object.values(CHART_VIEWS).map((view) => $(view.body));
}

function chartView() {
  return CHART_VIEWS[state.tab] ?? CHART_VIEWS.overview;
}

function metricsMode() {
  return chartView().mode;
}

/* the eval overview is built from the episode series, not the metric rows */
function rowsChartHere() {
  return isChartTab() && !(state.tab === "overview" && state.meta?.type === "eval");
}

const COMMON_METRICS = ["effective/num_turns/mean", "effective/num_total_tokens/mean", "effective/num_branches/mean"];
const COMMON_REGEXES = ["effective/[^/]+/is_truncated/mean", "all/[^/]+/is_timeout/mean", "all/[^/]+/has_error/mean"];
const STABILITY_METRICS = ["optim/grad_norm", "entropy/all/mean", "mismatch_kl/all/mean", "kl_ent_ratio/mean"];
const PERFORMANCE_METRICS = ["perf/mfu", "time/step", "time/wait_for_batch", "time/wait_for_policy"];
const SFT_TRAIN_METRICS = ["loss/mean", "loss/perplexity", "val/loss", "val/perplexity", "progress/epoch"];
// pretraining's validation logs val/<set>/<metric>@<seq_len>: a panel draws one line per set
const PRETRAIN_VAL_REGEXES = ["val/[^/]+/loss@[^/]+", "val/[^/]+/bpb@[^/]+"];
// max_vio only exists on MoE models: a regex panel stays away on dense ones
const SFT_STABILITY_PANELS = [{ metric: "optim/grad_norm" }, { metric: "optim/lr" }, { metric: "loss/nan_count" }, { regex: "max_vio/(mean|max)" }];
const SFT_PERFORMANCE_METRICS = ["perf/mfu", "perf/throughput", "perf/peak_memory", "time/forward_backward"];

// Multi-series inference panels (overview.py INFERENCE_PANELS): fleet aggregate
// paired with the cross-engine tail that flags a single sick engine.
const INFERENCE_PANELS = [
  ["inference/agg/kv_cache_usage_perc/mean", "inference/agg/kv_cache_usage_perc/min", "inference/agg/kv_cache_usage_perc/max"],
  ["inference/agg/num_preemptions_total:rate/sum", "inference/agg/num_preemptions_total:rate/max"],
  ["inference/agg/num_requests_running/mean", "inference/agg/num_requests_running/min", "inference/agg/num_requests_running/max"],
  ["inference/agg/num_requests_waiting/mean", "inference/agg/num_requests_waiting/min", "inference/agg/num_requests_waiting/max"],
  ["inference/agg/prefix_cache_hit_rate/pooled", "inference/agg/prefix_cache_hit_rate/min"],
  ["inference/agg/generation_tokens_total:rate/sum"],
  ["inference/agg/prompt_tokens_total:rate/sum"],
  ["dispatcher/inflight/train", "dispatcher/inflight/eval", "concurrency/max_inflight"],
];

/* Index one bounded block per request. Chart reads are independent so a
   filter, scroll or tab switch never waits for the rest of the file. */
async function fetchMetrics(pendingOnly = false) {
  const m = state.metrics;
  if (!isChartTab()) return;
  const evalOverview = !rowsChartHere();
  if (!evalOverview) {
    fetchCompares(undefined, pendingOnly);
    if (pendingOnly && m.renderedKeys >= 0 && !m.pendingCatalog && m.reader?.deferBackfill()) return;
  }
  if (m.fetching) return;
  m.fetching = true;
  try {
    if (evalOverview) {
      await fetchEvalSeries();
      if (state.metrics === m && m.renderedKeys === -1 && !rowsChartHere()) renderMetricsBody();
      return;
    }
    m.reader ??= new MetricReader(activeRun(), m);
    const step = currentStep();
    const changed = await m.reader.advance();
    if (m !== state.metrics || !rowsChartHere()) return;
    if (step !== currentStep()) renderOverview();
    m.pendingCatalog ||= changed;
    // Group bursts of discoveries while the priority pass fills the same
    // visible plots. Always paint the initial catalog and final batch.
    if (m.renderedKeys < 0 || (m.pendingCatalog && (!m.reader.training || performance.now() - m.paintedAt > 550))) renderMetricsBody();
    else {
      if (step !== currentStep() && state.tab === "overview") updateTrainHead();
      requestChartData();
    }
    metricProgress();
  } catch (err) {
    console.warn("metrics refresh failed", err);
    if (m === state.metrics && isChartTab()) $(chartView().status).textContent = "could not load metrics";
  } finally {
    m.fetching = false;
    if (m === state.metrics && isChartTab() &&
        (evalOverview === rowsChartHere() || (!rowsChartHere() && m.evalRequest.signal.aborted))) queueMetricsRefresh();
  }
}

/* an eval run's overview reads the episode series: the running distributions
   over the episodes so far */
function fetchEvalSeries() {
  const m = state.metrics;
  // Selecting a run and opening its first tab can request the same prefix.
  const resume = m.evalRequest.signal.aborted;
  if (!m.evalPending || resume) {
    clearTimeout(m.evalTimer);
    if (resume) m.evalRequest = new AbortController();
    if (resume || !m.evalLoading || performance.now() - m.evalLiveAt > 2000) {
      m.evalLiveAt = performance.now();
      refreshEvalLive();
    }
    const { signal } = m.evalRequest;
    m.evalPending = readEvalSeries(m, signal).finally(() => {
      if (m.evalRequest.signal === signal) m.evalPending = null;
    });
  }
  return m.evalPending;
}

async function readEvalSeries(m, signal) {
  const qs = new URLSearchParams({ after: m.evalCount || 0, progressive: true, overview: true });
  if (m.evalGeneration) qs.set("generation", m.evalGeneration);
  if (m.evalEtag) qs.set("etag", m.evalEtag);
  let data;
  try {
    const initial = m.initialEval;
    m.initialEval = null;
    data = await readView(`/api/runs/${encodeURIComponent(state.run)}/episodes/series?${qs}`, signal, initial);
    // An early page can arrive before startup has yielded to user input.
    if (initial && !signal.aborted) await new Promise(resolve => setTimeout(resolve, 0));
  } catch (err) {
    if (!signal.aborted && m === state.metrics && state.meta?.has_traces) {
      console.warn("episode series refresh failed", err);
      if (state.tab === "overview") {
        $("#overview-status").textContent = "could not load episode metrics";
        if (!m.evalFailed || m.evalLoading) {
          m.evalTimer = setTimeout(() => {
            if (m === state.metrics && state.tab === "overview" && m.evalFailed) fetchEvalSeries();
          }, m.evalFailed ? POLL_MS : 300);
        }
        m.evalFailed = true;
      }
    }
    return 0;
  }
  if (signal.aborted || state.metrics !== m) return 0;
  const recovered = m.evalFailed;
  m.evalFailed = false;
  if (data.unchanged) {
    if (recovered && state.tab === "overview") renderMetricsBody();
    return 0;
  }
  // Environments are indexed once on arrival. Retain the index alone
  // and share adjacent task IDs across rollouts of the same task.
  const { env: environments, group } = data.series;
  delete data.series.env;
  if (group) {
    for (let j = 1; j < group.length; j++) {
      if (group[j] === group[j - 1]) group[j] = group[j - 1];
    }
  }
  const priorEnvs = m.evalByEnv?.size;
  if (!data.after) {
    m.evalSeries = data.series;
    m.evalByEnv = new Map();
    m.evalCost = null;
  } else {
    // Avoid the argument-count limit on long histories. Align a new series
    // with all previous episodes before attaching its first values.
    for (const [key, values] of Object.entries(data.series)) {
      const dst = m.evalSeries[key] ??= new Array(data.after).fill(null);
      dst.length = data.after;
      for (const value of values) dst.push(value);
    }
  }
  if (data.distributions && !m.evalDistributions && data.after) {
    // The run may have crossed the threshold for loading charts separately.
    for (const key of Object.keys(m.evalSeries)) {
      if (key.startsWith("metrics/") || key.startsWith("rewards/")) delete m.evalSeries[key];
    }
  }
  m.evalDistributions = data.distributions;
  for (let i = data.after; i < data.count; i++) {
    const cost = m.evalSeries.cost?.[i];
    if (cost != null) m.evalCost = (m.evalCost ?? 0) + cost;
    const env = environments?.[i - data.after];
    if (!env) continue;
    appendToGroup(m.evalByEnv, env, i);
  }
  m.phaseNames = null;
  m.evalCount = data.count;
  m.evalGeneration = data.generation;
  m.evalLoading = data.complete === false;
  m.evalEtag = m.evalLoading ? null : data.etag;
  if (!data.after || m.evalByEnv.size !== priorEnvs) syncRunEnvs();
  renderOverview();
  if (m.loaded && state.tab === "overview" && (!data.after || !m.evalLoading || performance.now() - m.evalPaintAt > 1200)) {
    m.evalPaintAt = performance.now();
    renderMetricsBody();
  }
  if (m.evalLoading) {
    m.evalTimer = setTimeout(() => {
      if (m === state.metrics && m.evalLoading) fetchEvalSeries();
    }, data.count === data.after ? POLL_MS : state.tab === "overview" ? 15 : 125);
  }
  return data.count;
}

/* ------------------------------------------------------------ eval metrics */
/* an eval run's metrics view is per env: a block bar with one cell per expected
   episode, then the distributions of everything the episodes carry (scores, env
   metrics, usage, timing) as swarms with their summary stats */

function evalEnvs(meta = state.meta || {}) {
  const streamed = state.metrics.evalByEnv?.keys() || [];
  return [...new Set([...(meta.eval_envs || []), ...Object.keys(meta.eval_expected || meta.eval_plan || {}), ...streamed])];
}

/* the episodes of one env, as indices into the series */
function evalIndices(env) {
  return state.metrics.evalByEnv?.get(env) || [];
}

function evalExpected(env, meta = state.meta) {
  const count = meta?.eval_expected?.[env];
  if (typeof count === "number") return count;
  const plan = meta?.eval_plan?.[env];
  if (plan) return Object.values(plan).reduce((a, b) => a + b, 0);
  return meta?.eval_totals?.[env] ?? null; // no plan yet: what the config promises
}

const EP_CELL_CAP = 400;

/* a block bar: one cell per unit up to the cap (each landed or live cell carries its
   own marks and attributes), past it a cell stands for a share of the units */
function blockBarHtml(done, live, total) {
  const n = Math.max(total ?? 0, done.length + live.length);
  if (n <= EP_CELL_CAP)
    return (
      done.map((c) => `<span class="ep-cell done ${c.cls ?? ""}" ${c.attrs ?? ""}></span>`).join("") +
      live.map((c) => `<span class="ep-cell live" ${c.attrs ?? ""}></span>`).join("") +
      `<span class="ep-cell"></span>`.repeat(Math.max(0, n - done.length - live.length)) || `<span class="ep-cell"></span>`
    );
  const doneCells = Math.round((done.length / n) * EP_CELL_CAP);
  const liveCells = Math.round((live.length / n) * EP_CELL_CAP);
  return (
    `<span class="ep-cell done"></span>`.repeat(doneCells) +
    `<span class="ep-cell live"></span>`.repeat(liveCells) +
    `<span class="ep-cell"></span>`.repeat(Math.max(0, EP_CELL_CAP - doneCells - liveCells))
  );
}

/* the bar with its count beside it: done / total and the share, or done / ∞ without
   a horizon, where the cells keep their size and wrap so the bar grows instead of
   reading as full. A name above it heads the block */
function progressHtml(cells, done, total, { name = "" } = {}) {
  const label = total ? `${done.toLocaleString()}/${total.toLocaleString()} (${Math.round(Math.min(100, (done / total) * 100))}%)` : `${done.toLocaleString()}/∞`;
  return (
    `<div class="eval-progress">${name ? `<div class="ep-head"><span class="name">${name}</span></div>` : ""}` +
    `<div class="ep-row"><div class="ep-blocks${total ? "" : " open"}">${cells}</div><span class="ep-pct">${label}</span></div></div>`
  );
}

/* landed episodes in arrival order (click opens one), the live ones (click follows
   one), then what is still to come */
function evalProgressCells(idx, live, total) {
  const series = state.metrics.evalSeries || {};
  if (Math.max(total ?? 0, idx.length + live.length) > EP_CELL_CAP) return blockBarHtml(idx, live, total);
  const done = idx.map((i) => {
    const mark = outcomeClass(series, i);
    const reward = series.reward?.[i];
    const note = mark === "err" ? " · error" : mark === "timeout" ? " · timeout" : "";
    return { cls: mark, attrs: `data-line="${series.line?.[i]}" title="#${series.line?.[i]} · reward ${reward != null ? fmtReward(reward) : "n/a"}${note}"` };
  });
  const running = live.map((r) => ({ attrs: `${r.trace ? `data-live="${esc(r.trace)}"` : ""} title="${esc(r.stage)} · ${esc(r.task ?? "")}"` }));
  return blockBarHtml(done, running, total);
}

function quantile(sorted, q) {
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

// One temporary sort buffer per environment or visible column batch.
// Return only scalar statistics and counts, never a view of that buffer.
function distStats(values, indices, scratch, counts) {
  if (!values) return null;
  if (!scratch.buffer || scratch.buffer.length < indices.length) scratch.buffer = new Float64Array(indices.length);
  const buffer = scratch.buffer;
  let n = 0;
  for (const i of indices) if (Number.isFinite(values[i])) buffer[n++] = values[i];
  const sorted = sortNumbers(buffer.subarray(0, n));
  if (counts) {
    // The first few sorted runs tell us whether to draw a chip, dots or
    // a swarm. They also give exact dot counts without a second map pass.
    for (let i = 0; i < n && counts.size <= DOTPLOT_MAX_VALUES;) {
      const start = i++;
      while (i < n && sorted[i] === sorted[start]) i++;
      counts.set(sorted[start], i - start);
    }
  }
  return sortedStats(sorted);
}

// Summary values often consist of small discrete counts (turns, tokens,
// binary rewards). Fill sorted runs to keep identical quantiles and exactly
// the same floating-point accumulation order as a full numeric sort.
function sortNumbers(values) {
  if (values.length < 8192) return values.sort();
  if (!Number.isInteger(values[0])) {
    // A fixed phase duration is another common constant.
    let i = 1;
    while (i < values.length && Object.is(values[i], values[0])) i++;
    return i === values.length ? values : values.sort();
  }
  const counts = new Uint32Array(Math.min(values.length, 65536));
  let max = 0;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (!Number.isInteger(v) || v < 0 || v >= counts.length || Object.is(v, -0)) return values.sort();
    counts[v]++;
    if (v > max) max = v;
  }
  let at = 0;
  for (let v = 0; v <= max; v++) {
    if (!counts[v]) continue;
    values.fill(v, at, at + counts[v]);
    at += counts[v];
  }
  return values;
}

function sortedStats(sorted) {
  if (!sorted.length) return null;
  let sum = 0;
  for (let i = 0; i < sorted.length; i++) sum += sorted[i];
  return {
    n: sorted.length,
    min: sorted[0],
    p10: quantile(sorted, 0.1),
    p25: quantile(sorted, 0.25),
    median: quantile(sorted, 0.5),
    mean: sum / sorted.length,
    p75: quantile(sorted, 0.75),
    p90: quantile(sorted, 0.9),
    max: sorted[sorted.length - 1],
  };
}

/* one swarm per card: the values as dots (each an episode, or a task), a faint
   boxplot behind them, and the summary in a tooltip — hover a dot for its episode,
   click it to open that trace; hover the background for the distribution */
const swarmRegistry = new Map();
const SWARM_MAX_POINTS = 1500;

// Stable radix sort of finite float64 values. Flip the sign bit for
// nonnegative keys and complement negative keys to put the bit patterns
// in numeric order. Equal values keep arrival order for hover and clicks.
function rankedRows(ids, value) {
  const n = ids.length;
  const compare = (a, b) => value(a) - value(b);
  if (n < 8192) return ids.sort(compare);
  const keys = new Float64Array(n);
  const words = new Uint16Array(keys.buffer);
  const signWord = new Uint8Array(new Uint16Array([1]).buffer)[0] ? 3 : 0;
  let order = new Uint32Array(n), swap = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    const y = value(ids[i]);
    if (!Number.isFinite(y)) return ids.sort(compare);
    keys[i] = y || 0;
    if (y < 0) {
      for (let w = 0; w < 4; w++) words[4 * i + w] ^= 0xffff;
    } else words[4 * i + signWord] ^= 0x8000;
    order[i] = i;
  }
  const counts = new Uint32Array(65536);
  for (let pass = 0; pass < 4; pass++) {
    const w = signWord ? pass : 3 - pass;
    counts.fill(0);
    for (let i = 0; i < n; i++) counts[words[4 * i + w]]++;
    if (counts[words[w]] === n) continue;
    let at = 0;
    for (let k = 0; k < counts.length; k++) {
      const count = counts[k];
      counts[k] = at;
      at += count;
    }
    for (let i = 0; i < n; i++) {
      const j = order[i];
      swap[counts[words[4 * j + w]]++] = j;
    }
    [order, swap] = [swap, order];
  }
  for (let i = 0; i < n; i++) swap[i] = ids[order[i]];
  return swap;
}

const DOTPLOT_MAX_VALUES = 8;

/* a distribution renders by its shape: one value is a chip, up to eight distinct
   values a counted dot plot, anything wider a beeswarm */
function episodeEntry(key, label, series, values, indices, fmt, scratch = { buffer: null }) {
  const counts = new Map();
  const stats = distStats(values, indices, scratch, counts);
  if (!stats) return null;
  const distinct = [...counts.keys()];
  const shape = counts.size === 1 ? "constant" : counts.size <= DOTPLOT_MAX_VALUES ? "dots" : "swarm";
  return {
    key, label, fmt, stats, shape, distinct, counts, headline: fmt(stats.mean),
    // Coordinates and clicks address a rank in stable value order. Only
    // a mounted card needs the permutation, never a copy of every point.
    point(rank) {
      if (!this.order) {
        const rows = values.length <= 65536 ? new Uint16Array(stats.n) : new Uint32Array(stats.n);
        if (shape === "dots") {
          // A dot plot has at most eight runs. Fill each in arrival
          // order so tied values still identify the right episode.
          const next = [0];
          for (let j = 1; j < distinct.length; j++) next.push(next[j - 1] + counts.get(distinct[j - 1]));
          for (const i of indices) {
            const j = distinct.indexOf(values[i]);
            if (j >= 0) rows[next[j]++] = i;
          }
          this.order = rows;
        } else {
          let n = 0;
          for (const i of indices) if (Number.isFinite(values[i])) rows[n++] = i;
          this.order = rankedRows(rows, i => values[i]);
        }
      }
      const i = this.order[rank];
      return { v: values[i], line: series.line?.[i], reward: series.reward?.[i], err: series.ok?.[i] === false, timeout: series.timeout?.[i] === true };
    },
  };
}

function constChipHtml(entry) {
  return (
    `<span class="const-chip" title="${esc(entry.label)} is ${esc(entry.fmt(entry.stats.min))} on every one of ${fmtCompact(entry.stats.n)} episodes">` +
    `<span class="k">${esc(entry.label)}</span>${entry.fmt(entry.stats.min)}</span>`
  );
}

/* one column group per distinct value, dots stacked from the axis and wrapping into
   neighbouring columns when a stack outgrows the height, with the count and share
   of each value above its block */
function dotPlotSvg(entry, W, H) {
  const { counts, distinct } = entry;
  const plotH = H - SWARM_AXIS_H - 16; // room for the count labels above
  const slotW = W / distinct.length;
  const biggest = Math.max(...counts.values());
  // the largest radius at which the biggest block fits its slot, else sample
  let r = 3.5;
  for (const cand of [3.5, 3, 2.5, 2, 1.5]) {
    r = cand;
    const perCol = Math.floor(plotH / (2 * cand + 1));
    const cols = Math.floor((slotW - 8) / (2 * cand + 1));
    if (perCol * cols >= biggest) break;
  }
  const perCol = Math.max(1, Math.floor(plotH / (2 * r + 1)));
  const cols = Math.max(1, Math.floor((slotW - 8) / (2 * r + 1)));
  const capacity = perCol * cols;
  const top = 16;
  let start = 0;
  const parts = distinct.map((v, k) => {
    const count = counts.get(v);
    const step = Math.max(1, count / capacity);
    const shown = [];
    for (let j = 0; j < count; j += step) {
      const rank = start + Math.floor(j);
      shown.push([entry.point(rank), rank]);
    }
    start += count;
    const used = Math.ceil(shown.length / perCol);
    const x0 = k * slotW + slotW / 2 - (used * (2 * r + 1)) / 2 + r;
    const dots = shown
      .map(([p, i], j) => {
        const col = Math.floor(j / perCol), rowN = j % perCol;
        const cx = x0 + col * (2 * r + 1);
        const cy = top + plotH - r - rowN * (2 * r + 1);
        return `<circle data-i="${i}" class="${markClass(p)}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}"></circle>`;
      })
      .join("");
    const n = counts.get(v);
    const blockTop = top + plotH - Math.min(shown.length, perCol) * (2 * r + 1);
    const label = `<text class="dp-count" style="text-anchor:middle" x="${(k * slotW + slotW / 2).toFixed(1)}" y="${(blockTop - 4).toFixed(1)}">${fmtCompact(n)} · ${Math.round((n / entry.stats.n) * 100)}%</text>`;
    const tick = `<text class="hax" style="text-anchor:middle" x="${(k * slotW + slotW / 2).toFixed(1)}" y="${H - 4}">${esc(entry.fmt(v))}</text>`;
    return dots + label + tick;
  });
  const axisY = top + plotH + 0.5;
  return (
    `<svg class="swarm dotplot" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><rect class="sw-bg" width="${W}" height="${H}"></rect>` +
    `<line class="sw-axis" x1="0" x2="${W}" y1="${axisY}" y2="${axisY}"></line><g class="sw-pts">${parts.join("")}</g></svg>`
  );
}

function swarmCardHtml(entry) {
  return (
    `<div class="chart-card swarm-card" data-key="${esc(entry.key)}"><div class="chart-head"><div class="chart-title" title="${esc(entry.key.slice(entry.key.indexOf("|") + 1))}">${esc(entry.label)}</div>` +
    `<div class="chart-last">${entry.headline}</div></div><div class="swarm-host"></div>` +
    `<div class="rz rz-e" data-rz="x"></div><div class="rz rz-s" data-rz="y"></div><div class="rz rz-se" data-rz="xy" title="drag to resize all panes"></div></div>`
  );
}

/* tick values at a round step so that the labels, set in the mono axis font, fit
   the width without colliding: 1, 2 or 5 × a power of ten for numbers, the clock's
   steps (seconds, quarter minutes, hours) for durations */
const TIME_STEPS = [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400, 21600, 43200, 86400];

function niceTicks(min, max, width, fmt, time = false) {
  if (max <= min) return [min];
  const CHAR_W = 6, GAP = 18;
  const labelW = Math.max(fmt(min).length, fmt(max).length) * CHAR_W + GAP;
  const count = Math.max(2, Math.floor(width / labelW));
  const raw = (max - min) / count;
  let step;
  if (time) step = TIME_STEPS.find((c) => c >= raw) ?? 86400 * Math.ceil(raw / 86400);
  else {
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    step = [1, 2, 5, 10].map((m) => m * mag).find((c) => c >= raw);
  }
  const ticks = [];
  let last = null;
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) {
    // The proposed spacing can be smaller than the distance to the next
    // representable float, e.g. nearby nanosecond timestamps on a wide plot.
    if (v + step === v) return ticks.length ? ticks : [min];
    const value = Math.abs(v) < step * 1e-9 ? 0 : v;
    const label = fmt(value);
    if (label === last) continue; // the formatter rounds two ticks together
    last = label;
    ticks.push(value);
  }
  return ticks;
}

const SWARM_AXIS_H = 18;

/* a tick reads shorter than a value: round counts lose their ".0", durations their
   empty trailing units (5m 0s → 5m) */
function tickLabel(v, fmt) {
  if (v === 0) return "0";
  return fmt(v).replace(/\.0(?=[KMB]$)/, "").replace(/ 0s$/, "").replace(/ 0m$/, "");
}

function swarmSvg(entry, W, H) {
  const { stats } = entry;
  const pad = 10;
  const plotH = H - SWARM_AXIS_H;
  const span = stats.max - stats.min || 1;
  const x = (v) => pad + ((v - stats.min) / span) * (W - 2 * pad);
  const step = Math.max(1, stats.n / SWARM_MAX_POINTS);
  const shown = [];
  for (let k = 0; k < stats.n; k += step) shown.push(Math.floor(k));
  const r = Math.max(1.5, Math.min(plotH / 28, shown.length > 600 ? 2 : shown.length > 200 ? 2.5 : 3.5));
  const mid = plotH / 2;
  // dots stack in columns one diameter wide, alternating above and below the midline,
  // so placement is one pass whatever the values look like
  const d = 2 * r + 1;
  const stacks = new Map();
  const circles = shown.map((i) => {
    const point = entry.point(i);
    const px = x(point.v);
    const column = Math.round(px / d);
    const k = stacks.get(column) || 0;
    stacks.set(column, k + 1);
    const offset = Math.ceil(k / 2) * d * (k % 2 ? -1 : 1);
    const y = Math.max(r, Math.min(plotH - r, mid + offset));
    return `<circle data-i="${i}" class="${markClass(point)}" cx="${px.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}"></circle>`;
  });
  // the x axis: a baseline under the plot, round-valued ticks with grid lines
  const label = (v) => tickLabel(v, entry.fmt);
  const ticks = niceTicks(stats.min, stats.max, W - 2 * pad, label, entry.fmt === fmtDuration);
  const axis =
    `<line class="sw-axis" x1="0" x2="${W}" y1="${plotH + 0.5}" y2="${plotH + 0.5}"></line>` +
    ticks
      .map((v) => {
        const tx = x(v).toFixed(1);
        const anchor = x(v) < 24 ? "start" : x(v) > W - 24 ? "end" : "middle";
        return (
          `<line class="sw-grid" x1="${tx}" x2="${tx}" y1="0" y2="${plotH}"></line>` +
          `<text class="hax" style="text-anchor:${anchor}" x="${tx}" y="${H - 4}">${esc(label(v))}</text>`
        );
      })
      .join("");
  // the boxplot sits behind the dots: p25–p75 box, median line, whiskers to p10/p90
  const top = plotH * 0.3, bottom = plotH * 0.7;
  const box =
    `<g class="sw-box"><line x1="${x(stats.p10).toFixed(1)}" x2="${x(stats.p25).toFixed(1)}" y1="${mid}" y2="${mid}"></line>` +
    `<line x1="${x(stats.p75).toFixed(1)}" x2="${x(stats.p90).toFixed(1)}" y1="${mid}" y2="${mid}"></line>` +
    `<rect x="${x(stats.p25).toFixed(1)}" y="${top}" width="${Math.max(1, x(stats.p75) - x(stats.p25)).toFixed(1)}" height="${bottom - top}"></rect>` +
    `<line class="median" x1="${x(stats.median).toFixed(1)}" x2="${x(stats.median).toFixed(1)}" y1="${top}" y2="${bottom}"></line></g>`;
  return `<svg class="swarm" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><rect class="sw-bg" width="${W}" height="${H}"></rect>${axis}${box}<g class="sw-pts">${circles.join("")}</g></svg>`;
}

/* Large evals send the constant chips with the summary. Only plotted
   distributions need their raw values. Group visible cards into one request
   and drop both values and rank permutations when a card leaves the viewport. */
class EvalDistributions {
  constructor(m) {
    this.run = encodeURIComponent(activeRun());
    this.end = m.evalCount;
    this.generation = m.evalGeneration;
    this.series = m.evalSeries;
    this.pending = new Map();
  }

  destroy() {
    this.controller?.abort();
    clearTimeout(this.timer);
    this.pending.clear();
  }

  show(host, entry) {
    this.pending.set(host, entry);
    if (!this.loading && !this.timer) this.timer = setTimeout(() => this.load(), 0);
  }

  // Keep a column download if another visible environment needs its fields.
  prune() {
    if (!this.fields || [...this.pending.values()].some(e => this.fields.includes(e.field))) return;
    if (this.controller) this.controller.abort();
    else if (this.timer) {
      clearTimeout(this.timer);
      this.fields = null;
      this.retry = false;
      this.timer = this.pending.size ? setTimeout(() => this.load(), 0) : null;
    }
  }

  async load() {
    this.timer = null;
    if (!this.pending.size) return;
    this.loading = true;
    this.controller = new AbortController();
    const signal = this.controller.signal;
    const fields = [...new Set(Array.from(this.pending.values(), e => e.field))].slice(0, 16);
    this.fields = fields;
    let delay = 0;
    try {
      let columns;
      for (let after = 0; after < this.end;) {
        const qs = new URLSearchParams({ generation: this.generation, after, end: this.end });
        const data = await readViewBody(`/api/runs/${this.run}/episodes/columns?${qs}`, signal, "json", postJSON(fields));
        if (signal.aborted) return;
        if (data.after !== after || data.count <= after || data.count > this.end ||
            fields.some(field => data.series[field]?.length !== data.count - after))
          throw new Error("missing episode columns");
        if (!columns) columns = data.series;
        else for (const field of fields) {
          const dst = columns[field];
          for (const v of data.series[field]) dst.push(v);
        }
        after = data.count;
      }
      const visible = [];
      for (const [host, source] of this.pending) {
        if (!columns[source.field]) continue;
        this.pending.delete(host);
        if (host.isConnected && host._shown) visible.push([host, source, host.clientWidth, host.clientHeight]);
      }
      const scratch = { buffer: null };
      for (const [host, source, w, h] of visible) {
        const { key, label, field, indices, fmt } = source;
        const entry = episodeEntry(key, label, this.series, columns[field], indices, fmt, scratch);
        if (!entry) continue;
        entry.source = source;
        swarmRegistry.set(key, entry);
        host.closest(".swarm-card").querySelector(".chart-last").textContent = entry.headline;
        queueSwarm(host, w, h);
      }
      paintSwarms();
    } catch (err) {
      if (signal.aborted) return;
      const m = state.metrics;
      if (err.status === 409 && performance.now() >= (m.evalRepairAfter ?? 0)) {
        // A stale generation cannot recover by replaying the same request.
        m.evalRepairAfter = performance.now() + POLL_MS;
        if (m.evalPending) await m.evalPending;
        if (signal.aborted) return;
        m.evalEtag = null;
        await fetchEvalSeries();
        if (signal.aborted) return;
      }
      for (const host of this.pending.keys()) host.textContent = "retrying…";
      delay = this.retry ? POLL_MS : 300;
    } finally {
      this.loading = false;
      this.controller = null;
      this.retry = delay > 0;
      if (!this.retry) this.fields = null;
      if (this.pending.size) this.timer = setTimeout(() => this.load(), delay);
    }
  }
}

function distributionEntries(env, idx, scratch) {
  const m = state.metrics;
  const { ok, error } = state.filter.outcome;
  const scopes = m.evalDistributions?.[env];
  const selected = [ok && scopes?.[0], error && scopes?.[1]].filter(Boolean);
  const names = m.evalDistributions
    ? [...new Set(selected.flatMap(Object.keys))]
    : Object.keys(m.evalSeries || {});
  const entries = [];
  for (const [prefix, fmt] of [["rewards/", fmtReward], ["metrics/", fmtNum]]) {
    const fields = names.filter(k => k.startsWith(prefix)).sort();
    for (const field of fields) {
      const key = `${env}|${field}`, label = field.slice(prefix.length);
      if (!m.evalDistributions) {
        entries.push(episodeEntry(key, label, m.evalSeries, m.evalSeries[field], idx, fmt, scratch));
        continue;
      }
      // Absent means no data, null means varying, [count, value] a constant.
      const shapes = selected.map(s => s[field]).filter(v => v !== undefined);
      if (shapes.every(s => s && s[1] === shapes[0][1])) {
        const stats = { n: shapes.reduce((n, s) => n + s[0], 0), min: shapes[0][1] };
        entries.push({ key, label, fmt, shape: "constant", stats });
      } else {
        entries.push({ key, label, fmt, headline: "…", field, indices: idx });
      }
    }
  }
  return entries;
}

/* swarms are drawn to their host's pixel size, so they redraw with the panes */
let swarmObserver, swarmResize, swarmFrame;
const swarmQueue = new Map();

function queueSwarm(host, width, height) {
  const entry = swarmRegistry.get(host.closest(".swarm-card")?.dataset.key);
  if (!entry || !width || !height) {
    swarmQueue.delete(host);
    return;
  }
  if (entry.field) return state.metrics.distributions.show(host, entry);
  const same = host._width === width && host._height === height;
  if (host._width && (!same || swarmQueue.has(host))) {
    // Fit the previous viewBox immediately during a drag, including when
    // the pointer returns to the original size before the next frame.
    host.firstElementChild.setAttribute("width", width);
    host.firstElementChild.setAttribute("height", height);
  }
  if (same) swarmQueue.delete(host);
  else swarmQueue.set(host, { entry, width, height });
}

// Mount small cards together, but give layout and input a turn between
// dense SVG batches. Resizes replace pending dimensions in the same queue.
function paintSwarms() {
  if (!swarmQueue.size || swarmFrame != null) return;
  const start = performance.now();
  for (const [host, { entry, width, height }] of swarmQueue) {
    swarmQueue.delete(host);
    if (!host.isConnected || !host._shown) continue;
    host._width = width;
    host._height = height;
    host.innerHTML = (entry.shape === "dots" ? dotPlotSvg : swarmSvg)(entry, width, height);
    if (swarmQueue.size && performance.now() - start >= 5) {
      swarmFrame = requestAnimationFrame(() => {
        swarmFrame = null;
        paintSwarms();
      });
      break;
    }
  }
}

function drawSwarms() {
  if (swarmObserver) return;
  swarmResize = new ResizeObserver((changes, observer) => {
    if (swarmResize !== observer) return;
    for (const { target: host, contentRect } of changes) {
      if (host.isConnected && host._shown) queueSwarm(host, Math.round(contentRect.width), Math.round(contentRect.height));
    }
    paintSwarms();
  });
  swarmObserver = new IntersectionObserver((changes, observer) => {
    if (observer !== swarmObserver) return;
    for (const { target: host, isIntersecting, boundingClientRect } of changes) {
      if (!host.isConnected) continue;
      host._shown = isIntersecting;
      if (isIntersecting) {
        swarmResize.observe(host);
        queueSwarm(host, Math.round(boundingClientRect.width), Math.round(boundingClientRect.height));
      } else {
        swarmResize.unobserve(host);
        state.metrics.distributions?.pending.delete(host);
        const queued = swarmQueue.delete(host);
        if (!queued && !host._width && !host.firstChild) continue;
        host.replaceChildren();
        host._width = 0;
        const entry = swarmRegistry.get(host.closest(".swarm-card")?.dataset.key);
        if (entry?.source) swarmRegistry.set(entry.key, entry.source);
        else if (entry) entry.order = null;
      }
    }
    state.metrics.distributions?.prune();
    paintSwarms();
  }, {root: $("#overview-body"), rootMargin: "240px"});
  for (const host of document.querySelectorAll("#overview-body .swarm-host")) swarmObserver.observe(host);
}

const SWARM_STAT_ROWS = ["min", "p10", "median", "p90", "max"];

/* an episode's outcome mark: a timeout reads yellow, an error red, a clean one unmarked */
function outcomeClass(series, i) {
  if (series.timeout?.[i] === true) return "timeout";
  return series.ok?.[i] === false ? "err" : "";
}

function markClass(point) {
  return point.timeout ? "timeout" : point.err ? "err" : "";
}

function swarmTipHtml(entry, point) {
  const row = (k, v) => `<div class="tip-row"><span>${esc(k)}</span><span>${v}</span></div>`;
  if (point) {
    const rows = point.group
      ? [row("rollouts", point.n), row(entry.label, entry.fmt(point.v))]
      : [row(entry.label, entry.fmt(point.v)), ...(point.reward != null ? [row("reward", fmtReward(point.reward))] : [])];
    if (point.err) rows.push(row("errors", point.group ? "in a rollout" : "yes"));
    if (point.timeout) rows.push(row("timeout", point.group ? "in a rollout" : "yes"));
    rows.push(row("", point.group ? "click opens its first rollout" : "click opens the trace"));
    return `<div class="tip-head">${point.group ? `task ${esc(point.group.slice(0, 8))}` : `episode #${point.line}`}</div>${rows.join("")}`;
  }
  const rows = entry.rows ?? SWARM_STAT_ROWS.map((k) => [k, entry.fmt(entry.stats[k])]);
  return `<div class="tip-head">${esc(entry.label)} · ${fmtCompact(entry.stats.n)} episodes</div>${rows.map(([k, v]) => row(k, v)).join("")}`;
}

/* unbiased pass@k for one task's binary rewards, k over the powers of two up to n
   (the orchestrator's compute_pass_metrics) */
function passAtK(n, c, k) {
  if (!c) return 0;
  if (n - c < k) return 1;
  if (k === 1) return 1 - (n - c) / n;
  const comb = (a, b) => {
    if (b < 0 || b > a) return 0;
    b = Math.min(b, a - b);
    let out = 1;
    for (let i = 1; i <= b; i++) out = (out * (a - b + i)) / i;
    return out;
  };
  const denominator = comb(n, k);
  if (Number.isFinite(denominator)) return 1 - comb(n - c, k) / denominator;
  // Large rollout groups can overflow the binomial coefficients.
  let miss = 1;
  for (let i = 0; i < k && miss; i++) miss *= (n - c - i) / (n - i);
  return 1 - miss;
}

function evalScoreEntries(idx) {
  const series = state.metrics.evalSeries || {};
  const entries = [];
  // Index tasks in arrival order. Parallel counts and sums avoid one
  // object per task while preserving the order of both reductions.
  const byTask = new Map(), counts = [], sums = [];
  let binary = true, k = 0;
  for (const i of idx) {
    // An errored episode without a reward scores 0 when included.
    const reward = series.reward?.[i] ?? (series.ok?.[i] === false ? 0 : null);
    if (reward == null) continue;
    const task = series.group?.[i] ?? String(i);
    let j = byTask.get(task);
    if (j === undefined) {
      j = counts.length;
      byTask.set(task, j);
      counts.push(0);
      sums.push(0);
    }
    sums[j] += reward;
    k = Math.max(k, ++counts[j]);
    if (reward !== 0 && reward !== 1) binary = false;
  }
  if (!counts.length) return entries;
  const means = new Float64Array(counts.length);
  let finite = 0;
  for (let i = 0; i < counts.length; i++) {
    const mean = sums[i] / counts[i];
    if (Number.isFinite(mean)) means[finite++] = mean;
  }
  const avg = sortedStats(sortNumbers(means.subarray(0, finite)));
  if (avg) entries.push({ label: `avg@${k}`, fmt: fmtReward, stats: avg, headline: fmtReward(avg.mean) });
  if (binary) {
    const rows = [];
    let stats, headline;
    for (let draws = 1; draws <= k; draws *= 2) {
      let sum = 0, n = 0;
      for (let j = 0; j < counts.length; j++) {
        if (counts[j] < draws) continue;
        sum += passAtK(counts[j], sums[j], draws);
        n++;
      }
      headline = fmtReward(sum / n);
      rows.push([`pass@${draws}`, headline]);
      if (draws * 2 > k) stats = { n };
    }
    entries.push({ label: rows.at(-1)[0], fmt: fmtReward, stats, headline, rows });
  }
  return entries;
}

/* ------------------------------------------------------------ eval timing */
/* one pane for the whole timing hierarchy: the phases are key paths (agent/model),
   every level sums to its parent with an `other` remainder, and the pane zooms
   into a node — an icicle of mean composition above per-episode strips */

/* one colour per phase, told apart at a glance; `other` is the grey remainder */
/* the dash's own palette: the accent for the agent, greys for the infrastructure
   around it, one chart tone each for its model/harness split and for scoring */
const PHASE_COLORS = {
  boot: "#767676", setup: "#bcbcbc", agent: "#b6ff3c", finalize: "#5a5a5a", scoring: "#fcdaa4",
  model: "#78f8a5", harness: "#b7a6fa", other: "#2a2a2a",
};
const TOKEN_COLORS = { input: PHASE_COLORS.agent, output: PHASE_COLORS.harness };

function phaseColor(name) {
  if (PHASE_COLORS[name]) return PHASE_COLORS[name];
  const names = state.metrics.phaseNames ??= [...new Set(Object.keys(state.metrics.evalSeries || {}).filter((k) => k.startsWith("timing/")).map((k) => k.split("/").pop()))].sort();
  return PALETTE[names.indexOf(name) % PALETTE.length];
}

/* label text dark on light segments, light on dark ones */
function onColor(hex) {
  const [r, g, b] = [1, 3, 5].map((k) => parseInt(hex.slice(k, k + 2), 16));
  return 0.299 * r + 0.587 * g + 0.114 * b > 140 ? "#111" : "#eee";
}

const compModels = new Map(); // pane key -> {rows, segments, meanTotal, kids}
let paneTips = [];

/* phases in the order a rollout runs them; anything unknown follows, by name */
const PHASE_ORDER = ["boot", "setup", "agent", "model", "harness", "finalize", "scoring"];

function phaseRank(name) {
  const k = PHASE_ORDER.indexOf(name);
  return k === -1 ? PHASE_ORDER.length : k;
}

function comparePhasePaths(a, b) {
  const pa = a.split("/"), pb = b.split("/");
  for (let k = 0; k < Math.min(pa.length, pb.length); k++) {
    if (pa[k] === pb[k]) continue;
    return phaseRank(pa[k]) - phaseRank(pb[k]) || pa[k].localeCompare(pb[k]);
  }
  return pa.length - pb.length;
}

/* the leaf phases of the timing hierarchy: a phase with children (agent → model,
   harness) is shown as its children, so the pane is flat; the episode's wall time
   minus every leaf is `other` */
function timingLeaves(series) {
  const paths = Object.keys(series)
    .filter((k) => k.startsWith("timing/"))
    .map((k) => k.slice("timing/".length))
    .sort(comparePhasePaths);
  const parents = new Set();
  for (const path of paths) {
    for (let k = path.indexOf("/"); k >= 0; k = path.indexOf("/", k + 1)) parents.add(path.slice(0, k));
  }
  return paths.filter((p) => !parents.has(p));
}

/* a composition pane's shell: a horizontal legend, then the plots (the section's
   heading names it, the summary tiles carry its mean) */
function compositionPaneHtml(key, parts, color) {
  const legend = parts
    .map((name) => `<span class="tm-node child" data-part="${esc(name)}"><span class="phase-dot" style="background:${color(name)}"></span>${esc(name)}</span>`)
    .join("");
  return `<div class="chart-card comp-pane" data-model="${esc(key)}"><div class="tm-legend">${legend}</div><div class="tm-icicle"></div><div class="tm-strips"></div></div>`;
}

function composition(series, idx, kind, env, columns, names) {
  const timing = kind === "timing";
  const total = timing ? i => series.duration?.[i] : i => (columns[0]?.[i] ?? 0) + (columns[1]?.[i] ?? 0);
  // Store a permutation, not an array of objects per phase and episode.
  const rows = new Uint32Array(idx.length);
  let n = 0;
  for (const i of idx) {
    if (timing ? total(i) != null : columns[0]?.[i] || columns[1]?.[i]) rows[n++] = i;
  }
  if (!n) return "";
  let ids = n < rows.length / 2 ? rows.slice(0, n) : rows.subarray(0, n);
  // Only the count and sampling stride affect the placeholder height.
  // Wait for the pane to approach the viewport before sorting its rows.
  let segments, meanTotal;
  function prepare() {
    if (segments) return;
    ids = rankedRows(ids, i => -total(i));
    let sum = 0;
    for (const i of ids) sum += total(i);
    meanTotal = sum / ids.length;
    const used = timing ? new Float64Array(ids.length) : null;
    const values = new Float64Array(ids.length);
    segments = names.map((name, k) => {
      const other = k === columns.length;
      for (let j = 0; j < ids.length; j++) {
        const i = ids[j];
        values[j] = other ? Math.max(0, total(i) - used[j]) : columns[k]?.[i] ?? 0;
        if (used && !other) used[j] += values[j];
      }
      const stats = sortedStats(sortNumbers(values));
      return { name, stats, share: meanTotal ? stats.mean / meanTotal : 0 };
    });
  }
  const key = `${kind}:${env}`;
  const model = {
    count: ids.length, kids: names, prepare,
    get segments() { prepare(); return segments; },
    get meanTotal() { prepare(); return meanTotal; },
    row(rank) {
      prepare();
      const i = ids[rank];
      const parts = columns.map((col, j) => ({ name: names[j], v: col?.[i] ?? 0 }));
      if (timing) parts.push({ name: "other", v: Math.max(0, total(i) - parts.reduce((s, p) => s + p.v, 0)) });
      return { i, line: series.line?.[i], err: series.ok?.[i] === false, timeout: series.timeout?.[i] === true, total: total(i), parts };
    },
    sample: [],
  };
  const step = Math.max(1, ids.length / TM_MAX_STRIPS);
  for (let k = 0; k < ids.length; k += step) model.sample.push(Math.floor(k));
  compModels.set(key, model);
  return compositionPaneHtml(key, names, COMP_KINDS[kind].color);
}

function timingPaneHtml(idx, env) {
  const series = state.metrics.evalSeries || {};
  const leaves = timingLeaves(series);
  if (!leaves.length) return "";
  const names = [...leaves.map(p => p.split("/").pop()), "other"];
  return composition(series, idx, "timing", env, leaves.map(p => series[`timing/${p}`]), names);
}

function tokensPaneHtml(idx, env) {
  const series = state.metrics.evalSeries || {};
  if (!series.input_tokens && !series.output_tokens) return "";
  return composition(series, idx, "tokens", env, [series.input_tokens, series.output_tokens], ["input", "output"]);
}

const TM_MAX_STRIPS = 40;

const COMP_KINDS = {
  timing: { fmt: fmtDuration, time: true, color: phaseColor },
  tokens: { fmt: (v) => fmtCompact(Math.round(v)), time: false, color: (n) => TOKEN_COLORS[n] || "#3a3a3a" },
};

let compositionObserver;
const STRIP_PITCH = 19, STRIP_AXIS = 20, STRIP_VIEW = 560;

function refreshComposition(pane) {
  const kind = pane.dataset.model.split(":")[0];
  const model = compModels.get(pane.dataset.model);
  const more = model.count > TM_MAX_STRIPS;
  const expanded = more && state.metrics.allStrips.has(kind);
  const host = pane.querySelector(".tm-strips");
  const ice = pane.querySelector(".tm-icicle");
  // Reserve the exact block height so mounting panels never shifts the page.
  host.style.height = `${expanded ? STRIP_VIEW : model.sample.length * STRIP_PITCH + STRIP_AXIS + (more ? 20 : 0)}px`;
  if (!pane._shown) {
    if (pane._width) {
      pane._savedTop = host.scrollTop;
      host.onscroll = null;
      host.replaceChildren();
      ice.replaceChildren();
      pane._tips = null;
      pane._width = 0;
    }
    return;
  }
  const width = ice.clientWidth;
  if (!width || (width === pane._width && expanded === pane._expanded)) return;
  pane._width = width;
  pane._expanded = expanded;
  drawComposition(pane, model, { kind, ...COMP_KINDS[kind] });
}

function drawTiming() {
  if (compositionObserver) {
    for (const pane of document.querySelectorAll("#overview-body .comp-pane")) refreshComposition(pane);
    return;
  }
  compositionObserver = new IntersectionObserver((changes, observer) => {
    if (observer !== compositionObserver) return;
    for (const {target: pane, isIntersecting} of changes) {
      if (!pane.isConnected) continue;
      pane._shown = isIntersecting;
      refreshComposition(pane);
    }
  }, {root: $("#overview-body"), rootMargin: "300px"});
  for (const pane of document.querySelectorAll("#overview-body .comp-pane")) {
    refreshComposition(pane);
    compositionObserver.observe(pane);
  }
  // Warm large tables only after the last progressive render. A scrolled
  // pane still prepares synchronously if it beats the idle callback.
  if (!state.metrics.evalLoading && globalThis.requestIdleCallback) {
    const observer = compositionObserver;
    for (const [key, model] of compModels) {
      if (model.count < 2048) continue;
      requestIdleCallback(() => {
        if (observer === compositionObserver) compModels.get(key)?.prepare();
      });
    }
  }
}

/* an icicle of the mean composition above one strip per episode; every segment
   carries its part's name so a hover can light one part up across the pane */
function drawComposition(pane, model, { kind, fmt, time, color }) {
  if (!pane || !model) return;
  const { count, segments, meanTotal, sample } = model;
  const tips = pane._tips = [];
  const tip = (html) => tips.push(html) - 1;
  const rowTip = (k, v) => `<div class="tip-row"><span>${esc(k)}</span><span>${v}</span></div>`;
  const ice = pane.querySelector(".tm-icicle");
  const W = pane._width, IH = 36;
  if (!W) return;
  let x = 0;
  const iceSegs = segments
    .map((seg) => {
      const w = meanTotal ? (seg.stats.mean / meanTotal) * W : 0;
      if (w <= 0) return "";
      const label = `${seg.name} · ${fmt(seg.stats.mean)} · ${Math.round(seg.share * 100)}%`;
      const shown = w > label.length * 6.5 + 12 ? label : w > 40 ? seg.name : "";
      const t = tip(
        `<div class="tip-head">${esc(seg.name)}</div>${rowTip("share", `${Math.round(seg.share * 100)}%`)}` +
          `${rowTip("median", fmt(seg.stats.median))}${rowTip("p90", fmt(seg.stats.p90))}${rowTip("max", fmt(seg.stats.max))}` +
          (seg.zoomable ? rowTip("", "click zooms in") : "")
      );
      const html =
        `<g class="tm-seg${seg.zoomable ? " zoomable" : ""}" data-tip="${t}" data-part="${esc(seg.name)}" ${seg.zoomable ? `data-zoom="${esc(seg.path)}"` : ""}>` +
        `<rect x="${x.toFixed(1)}" y="0" width="${Math.max(1, w - 1).toFixed(1)}" height="${IH}" fill="${color(seg.name)}"></rect>` +
        (shown ? `<text x="${(x + 6).toFixed(1)}" y="${IH / 2 + 4}" style="fill:${onColor(color(seg.name))}">${esc(shown)}</text>` : "") +
        `</g>`;
      x += w;
      return html;
    })
    .join("");
  ice.innerHTML = `<svg width="${W}" height="${IH}" viewBox="0 0 ${W} ${IH}">${iceSegs}</svg>`;
  // strips: one per episode, largest first, the same segments in the same colours;
  // past the cap they are sampled evenly unless the reader asked for all of them,
  // which scroll inside the pane
  const host = pane.querySelector(".tm-strips");
  const all = pane._expanded;
  host.classList.toggle("scroll", all);
  const length = all ? count : sample.length;
  const SH = 14, GAP = 5, PAD_L = 40, AX = STRIP_AXIS;
  const H = length * STRIP_PITCH + AX;
  const maxTotal = Math.max(model.row(0).total, 1e-9);
  const sx = (v) => (v / maxTotal) * (W - PAD_L - 8);
  // a row's hover shows every part of that episode; a hit rect behind the segments
  // catches the gaps and the label too
  const strip = (n) => {
      const r = model.row(all ? n : sample[n]);
      const y = n * STRIP_PITCH;
      let sxPos = PAD_L;
      const parts = r.parts;
      const t = tip(
        `<div class="tip-head">episode #${r.line} · ${fmt(r.total)}</div>` +
          parts.map((p) => rowTip(p.name, `${fmt(p.v)} · ${Math.round((p.v / (r.total || 1)) * 100)}%`)).join("") +
          `${r.err ? rowTip("errors", "yes") : ""}${r.timeout ? rowTip("timeout", "yes") : ""}${rowTip("", "click opens the trace")}`
      );
      const segs = parts
        .map((p) => {
          const w = sx(p.v);
          if (w <= 0) return "";
          const html = `<rect class="tm-strip-seg" data-tip="${t}" data-row="${n}" data-part="${esc(p.name)}" data-line="${r.line}" x="${sxPos.toFixed(1)}" y="${y}" width="${Math.max(1, w - 1).toFixed(1)}" height="${SH}" fill="${color(p.name)}"></rect>`;
          sxPos += w;
          return html;
        })
        .join("");
      return (
        `<rect class="tm-row-hit" data-tip="${t}" data-row="${n}" data-line="${r.line}" x="0" y="${y - GAP / 2}" width="${W}" height="${SH + GAP}"></rect>` +
        `<text class="hax tm-line ${markClass(r)}" data-row="${n}" x="${PAD_L - 6}" y="${y + SH - 1}" style="text-anchor:end">#${r.line}</text>${segs}`
      );
  };
  const ticks = niceTicks(0, maxTotal, W - PAD_L - 8, (v) => tickLabel(v, fmt), time)
    .map((v) => {
      const tx = (PAD_L + sx(v)).toFixed(1);
      return `<line class="sw-grid" x1="${tx}" x2="${tx}" y1="0" y2="${H - AX}"></line><text class="hax" style="text-anchor:middle" x="${tx}" y="${H - 4}">${esc(tickLabel(v, fmt))}</text>`;
    })
    .join("");
  const extent = Math.min(H, 16000000);
  const note = count > TM_MAX_STRIPS
    ? `<div class="muted tm-note">${all ? `all ${fmtCompact(count)} episodes` : `${length} of ${fmtCompact(count)} episodes, evenly across the range`}` +
      ` · <span class="tm-more" data-kind="${kind}">${all ? `show ${TM_MAX_STRIPS}` : "show all"}</span></div>` : "";
  const top = pane._savedTop ?? host.scrollTop;
  pane._savedTop = null;
  host.innerHTML = `<div style="position:relative;height:${extent}px"></div>${note}`;
  const surface = host.firstElementChild;
  const fixed = tips.length;
  let first = -1;
  const paint = () => {
    const scroll = host.scrollTop;
    const position = scroll * (H - STRIP_VIEW) / (extent - STRIP_VIEW || 1);
    const start = all ? Math.max(0, Math.floor(position / STRIP_PITCH) - 15) : 0;
    if (start === first && H === extent) return;
    first = start;
    const end = all ? Math.min(length, start + 62) : length;
    const y = start * STRIP_PITCH;
    const height = (end - start) * STRIP_PITCH + AX;
    tips.length = fixed;
    let strips = "";
    for (let n = start; n < end; n++) strips += strip(n);
    const axis = end === length
      ? ticks + `<line class="sw-axis" x1="${PAD_L}" x2="${W}" y1="${H - AX + 0.5}" y2="${H - AX + 0.5}"></line>` : "";
    surface.innerHTML = `<svg style="position:absolute;top:${scroll + y - position}px" width="${W}" height="${height}" viewBox="0 ${y} ${W} ${height}">${axis}${strips}</svg>`;
  };
  host.scrollTop = all ? top : 0;
  host.onscroll = all ? paint : null;
  paint();
}

/* hovering a legend entry or icicle segment lights that part up across the pane;
   hovering an episode's strip lights up the whole row and dims the other rows */
function highlightPart(pane, name) {
  for (const el of pane.querySelectorAll("[data-part]")) el.classList.toggle("dim", name != null && el.dataset.part !== name);
}

function highlightRow(pane, row) {
  for (const el of pane.querySelectorAll(".tm-strip-seg, .tm-line")) el.classList.toggle("dim", row != null && el.dataset.row !== row);
  for (const el of pane.querySelectorAll(".tm-legend [data-part], .tm-seg")) el.classList.remove("dim");
}

/* the summary tiles: the run's headline numbers, each with its distribution on hover */
/* a rate reads as a warning past 10% and as bad past 50% */
function rateClass(rate) {
  return rate > 0.5 ? " rate-bad" : rate > 0.1 ? " rate-warn" : "";
}

const rowTip = (k, v) => `<div class="tip-row"><span>${esc(k)}</span><span>${v}</span></div>`;

/* a summary tile: a label, its headline with an optional change mark beside it, a hover card */
function tileHtml(label, value, tipHtml, { cls = "", corner = "" } = {}) {
  return (
    `<div class="stat-card sum-tile${cls}" data-tip="${paneTips.push(tipHtml) - 1}">` +
    `<div class="stat-label">${esc(label)}</div><div class="stat-value">${value}${corner}</div></div>`
  );
}

function summaryTilesHtml(idx, all, scoreEntries, scratch) {
  const series = state.metrics.evalSeries || {};
  const tiles = [];
  const tile = (label, value, tipHtml, opts) => tiles.push(tileHtml(label, value, tipHtml, opts));
  for (const entry of scoreEntries.filter(Boolean)) {
    const rows = entry.rows ?? SWARM_STAT_ROWS.map((k) => [k, entry.fmt(entry.stats[k])]);
    tile(entry.label, entry.headline, `<div class="tip-head">${esc(entry.label)} · ${fmtCompact(entry.stats.n)} tasks</div>${rows.map(([k, v]) => rowTip(k, v)).join("")}`, { cls: " score" });
  }
  // failure rates count every landed episode, the errors filter notwithstanding;
  // the timeout rate reads yellow as soon as any episode timed out
  let costs = 0, total = 0;
  if (all.length) {
    let errored = 0, truncated = 0, timedOut = 0;
    for (const i of all) {
      if (series.ok?.[i] === false) errored++;
      if (series.truncated?.[i] === true) truncated++;
      if (series.timeout?.[i] === true) timedOut++;
      const cost = series.cost?.[i];
      if (Number.isFinite(cost)) { total += cost; costs++; }
    }
    for (const [label, n, what, cls] of [
      ["error rate", errored, "errored", rateClass],
      ["truncation rate", truncated, "truncated", rateClass],
      ["timeout rate", timedOut, "timed out", (rate) => (rate > 0 ? " rate-timeout" : "")],
    ]) {
      const rate = n / all.length;
      tile(label, `${Math.round(rate * 100)}%`, `<div class="tip-head">${esc(label)}</div>${rowTip(what, `${n} of ${all.length} episodes`)}`, { cls: cls(rate) });
    }
  }
  const turns = distStats(series.turns, idx, scratch);
  const branches = distStats(series.branches, idx, scratch);
  if (turns || branches) {
    const block = (name, stats) => (stats ? `<div class="tip-head">${name} · ${fmtCompact(stats.n)} episodes</div>${SWARM_STAT_ROWS.map((k) => rowTip(k, fmtNum(stats[k]))).join("")}` : "");
    tile("mean turns / branches", `${turns ? fmtNum(turns.mean) : "–"}/${branches ? fmtNum(branches.mean) : "–"}`, block("turns", turns) + block("branches", branches));
  }
  const duration = distStats(series.duration, idx, scratch);
  if (duration) tile("mean episode time", fmtDuration(duration.mean), `<div class="tip-head">episode time · ${fmtCompact(duration.n)} episodes</div>${SWARM_STAT_ROWS.map((k) => rowTip(k, fmtDuration(duration[k]))).join("")}`);
  const tok = (v) => fmtCompact(Math.round(v));
  const inTok = distStats(series.input_tokens, idx, scratch);
  const outTok = distStats(series.output_tokens, idx, scratch);
  if (inTok || outTok) {
    const block = (name, stats) => (stats ? `<div class="tip-head">${name} tokens · ${fmtCompact(stats.n)} episodes</div>${SWARM_STAT_ROWS.map((k) => rowTip(k, tok(stats[k]))).join("")}` : "");
    tile("mean in / out tokens", `${inTok ? tok(inTok.mean) : "–"}/${outTok ? tok(outTok.mean) : "–"}`, block("input", inTok) + block("output", outTok));
  }
  // cost is spent whether or not an episode errored, so the total covers every landed one
  if (costs) {
    tile("total cost", `$${total.toFixed(2)}`, `<div class="tip-head">cost · ${fmtCompact(costs)} episodes</div>${rowTip("total", fmtCost(total))}${rowTip("mean per episode", fmtCost(total / costs))}`);
  }
  return tiles.length ? `<div class="stat-grid sum-grid">${tiles.join("")}</div>` : "";
}


function evalLiveRows(rows) {
  const groups = new Map();
  for (const row of rows || []) {
    appendToGroup(groups, row.env, row);
  }
  return groups;
}

function visibleEvalEnvs(meta) {
  return evalEnvs(meta).filter(env => !state.filter.env || env === state.filter.env);
}

function renderEvalPane(body) {
  // The overview regex belongs to training runs. Its input is hidden on
  // eval, so carrying a saved search over here would silently hide scores.
  clearEvalTip();
  state.metrics.evalPaintedCount = state.metrics.evalCount;
  swarmRegistry.clear();
  compModels.clear();
  if (state.metrics.evalDistributions) state.metrics.distributions = new EvalDistributions(state.metrics);
  const envs = visibleEvalEnvs();
  if (!envs.length) {
    body.innerHTML = emptyState("no episodes yet", "metrics appear as episodes land");
    $("#overview-status").textContent = "";
    return;
  }
  const groups = evalLiveRows(state.traces.live);
  let done = 0, live = 0;
  for (const env of envs) {
    // several envs follow one another as blocks; the progress head names each
    let host = body;
    if (envs.length > 1) {
      host = document.createElement("div");
      host.className = "eval-env";
      body.appendChild(host);
    }
    const counts = renderEvalEnv(host, env, groups.get(env) || [], envs.length > 8 && env !== envs[0]);
    done += counts.done;
    live += counts.live;
  }
  updateEvalStatus(done, live);
  drawSwarms();
  drawTiming();
}

let progressObserver;

function insertEvalProgress(body, env, idx, live, defer = false) {
  const total = evalExpected(env);
  // Fixed-height bars with no live cells have a known footprint. Keep the
  // first bar, wrapping rows and live updates synchronous.
  const lazy = defer && Number.isInteger(total) && total > 0 && !live.length;
  const cells = lazy ? "" : evalProgressCells(idx, live, total);
  body.insertAdjacentHTML("afterbegin", progressHtml(cells, idx.length, total, { name: esc(env) }));
  if (!body.classList.contains("eval-env")) return;
  const bar = body.firstElementChild.querySelector(".ep-blocks");
  const n = idx.length;
  body.style.setProperty("--ep-cells", lazy ? Math.min(EP_CELL_CAP, Math.max(total, n)) : bar.childElementCount);
  if (!lazy) return;
  // Streaming may append indices before the next progressive render.
  bar._cells = () => evalProgressCells(idx.length === n ? idx : idx.slice(0, n), live, total);
  progressObserver ??= new IntersectionObserver((changes, observer) => {
    if (observer !== progressObserver) return;
    for (const {target, isIntersecting} of changes) {
      if (!target.isConnected) continue;
      if (isIntersecting) target.innerHTML = target._cells();
      else if (target.firstChild) target.replaceChildren();
    }
  }, {root: $("#overview-body"), rootMargin: "300px"});
  progressObserver.observe(bar);
}

function updateEvalLive(before, previous = null) {
  if (!previous && !before?.length && !state.traces.live.length) return;
  const m = state.metrics;
  // Live turns only affect progress. Keep mounted swarms, pending column
  // reads and the scroll positions of expanded composition panes intact.
  if (m.evalLoading && m.evalPaintedCount !== m.evalCount) return; // next progressive paint owns these rows
  const envs = visibleEvalEnvs();
  const bars = document.querySelectorAll("#overview-body .eval-progress");
  if (envs.length !== bars.length) return renderMetricsBody();
  if (!envs.length) return;
  const old = evalLiveRows(before), groups = evalLiveRows(state.traces.live);
  let done = 0, live = 0;
  for (const [i, env] of envs.entries()) {
    const idx = evalIndices(env), prev = old.get(env) || [], rows = groups.get(env) || [];
    done += idx.length;
    live += rows.length;
    if ((!previous || evalExpected(env, previous) === evalExpected(env)) && prev.length === rows.length) {
      if (Math.max(evalExpected(env) ?? 0, idx.length + rows.length) > EP_CELL_CAP) continue;
      if (rows.every((row, k) => row.trace === prev[k].trace)) {
        // A turn on the same trace only changes the live cell's tooltip.
        let cells;
        for (let k = 0; k < rows.length; k++) {
          const row = rows[k];
          if (row.stage === prev[k].stage && row.task === prev[k].task) continue;
          cells ??= bars[i].querySelector(".ep-blocks").children;
          cells[idx.length + k].title = `${row.stage} · ${row.task ?? ""}`;
        }
        continue;
      }
    }
    progressObserver?.unobserve(bars[i].querySelector(".ep-blocks"));
    insertEvalProgress(bars[i].parentElement, env, idx, rows, envs.length > 8 && i > 0);
    bars[i].remove();
  }
  updateEvalStatus(done, live);
}

function updateEvalStatus(done, live) {
  // the toolbar line reads like the traces tab's
  $("#overview-status").textContent = [...(live ? [`${live} live`] : []), `${fmtCompact(done)} completed episode${done === 1 ? "" : "s"}`].join(" · ");
  if (state.metrics.evalLoading) $("#overview-status").textContent += " · loading more";
  if (state.metrics.evalFailed) $("#overview-status").textContent += " · could not load episode metrics";
}

/* one env's block: its progress, summary tiles and the distributions of everything
   its episodes carry */
function renderEvalEnv(body, env, live, deferProgress = false) {
  const series = state.metrics.evalSeries || {};
  const all = evalIndices(env);
  insertEvalProgress(body, env, all, live, deferProgress);
  // the outcome filter picks the episodes the distributions read; errored ones read red
  const idx = all.filter((i) => (series.ok?.[i] === false ? state.filter.outcome.error : state.filter.outcome.ok));
  // sections are flat: a muted heading, the constants as chips (a pane for a value
  // every episode shares would only take space), then the panes
  const evalSection = (name, inner) => {
    body.insertAdjacentHTML("beforeend", `<div class="eval-sec"><div class="eval-sec-title">${esc(name)}</div>${inner}</div>`);
  };
  const section = (name, entries) => {
    const kept = entries.filter(Boolean);
    if (!kept.length) return 0;
    for (const entry of kept) swarmRegistry.set(entry.key, entry);
    const constants = kept.filter((e) => e.shape === "constant");
    const panes = kept.filter((e) => e.shape !== "constant");
    evalSection(
      name,
      (constants.length ? `<div class="const-row">${constants.map(constChipHtml).join("")}</div>` : "") +
        (panes.length ? `<div class="chart-grid">${panes.map(swarmCardHtml).join("")}</div>` : "")
    );
    return kept.length;
  };
  let shown = 0;
  const scores = evalScoreEntries(idx);
  const scratch = { buffer: null };
  const summary = summaryTilesHtml(idx, all, scores, scratch);
  if (summary) {
    evalSection("summary", summary);
    shown += 1;
  }
  shown += section("env metrics", distributionEntries(env, idx, scratch));
  const tokensHtml = tokensPaneHtml(idx, env);
  if (tokensHtml) {
    evalSection("usage", tokensHtml);
    shown += 1;
  }
  const timingHtml = timingPaneHtml(idx, env);
  if (timingHtml) {
    evalSection("timing", timingHtml);
    shown += 1;
  }
  if (!shown && !idx.length) body.insertAdjacentHTML("beforeend", emptyState("no episodes yet", "metrics appear as episodes land"));
  return { done: all.length, live: live.length };
}

let activeComposition = null;

function focusComposition(pane, row, part) {
  if (activeComposition) {
    const old = activeComposition;
    if (pane === old.pane && row === old.row && part === old.part) return;
    for (const el of old.pane.querySelectorAll(".dim")) el.classList.remove("dim");
  }
  activeComposition = pane && (row || part) ? { pane, row, part } : null;
  if (pane && row) highlightRow(pane, row);
  else if (pane && part) highlightPart(pane, part);
}

$("#overview-body").addEventListener("mousemove", (e) => {
  const tip = $("#swarm-tip");
  const timed = e.target.closest("[data-tip]");
  const pane = e.target.closest(".comp-pane");
  const rowEl = e.target.closest("[data-row]");
  const part = rowEl ? null : e.target.closest("[data-part]");
  focusComposition(pane, rowEl?.dataset.row, part?.dataset.part);
  const svg = e.target.closest(".swarm");
  const entry = svg && swarmRegistry.get(svg.closest(".swarm-card")?.dataset.key);
  if (!entry && !timed) {
    tip.hidden = true;
    return;
  }
  if (timed) tip.innerHTML = (pane?._tips || paneTips)[+timed.dataset.tip] ?? "";
  else {
    const dot = e.target.closest("circle");
    tip.innerHTML = swarmTipHtml(entry, dot ? entry.point(+dot.dataset.i) : null);
  }
  tip.hidden = false;
  const host = $("#tab-overview").getBoundingClientRect();
  const left = Math.min(e.clientX - host.left + 12, host.width - tip.offsetWidth - 8);
  tip.style.left = `${Math.max(4, left)}px`;
  tip.style.top = `${e.clientY - host.top + 14}px`;
});
function clearEvalTip() {
  $("#swarm-tip").hidden = true;
  focusComposition(null);
}

$("#overview-body").addEventListener("mouseleave", clearEvalTip);
$("#overview-body").addEventListener("scroll", clearEvalTip, true);

$("#overview-body").addEventListener("click", (e) => {
  clearEvalTip();
  const strip = e.target.closest(".tm-strip-seg[data-line], .tm-row-hit[data-line]");
  if (strip) {
    openEpisode(+strip.dataset.line);
    return;
  }
  const more = e.target.closest(".tm-more[data-kind]");
  if (more) {
    const kinds = state.metrics.allStrips;
    if (kinds.has(more.dataset.kind)) kinds.delete(more.dataset.kind);
    else kinds.add(more.dataset.kind);
    drawTiming();
    return;
  }
  const dot = e.target.closest(".swarm circle");
  if (dot) {
    const entry = swarmRegistry.get(dot.closest(".swarm-card")?.dataset.key);
    const line = entry?.point(+dot.dataset.i)?.line;
    if (line != null) openEpisode(line);
    return;
  }
  const cell = e.target.closest(".ep-cell[data-line], .ep-cell[data-live], .ep-cell[data-step]");
  if (!cell) return;
  if (cell.dataset.live) openLiveTrace(cell.dataset.live);
  else if (cell.dataset.step) openStep(+cell.dataset.step);
  else openEpisode(+cell.dataset.line);
});

// A slow catalog must not block another run or grow a list of waiting
// poll callbacks. Only the newly toggled run needs to delay its caller.
function fetchCompares(selected, pendingOnly = false) {
  const compare = state.compare;
  let added;
  // Don't queue the requested catalog behind every previously shown run.
  const names = selected && compare.runs.includes(selected)
    ? [selected, ...compare.runs.filter(name => name !== selected)] : compare.runs;
  for (const name of names) {
    let store = compare.data.get(name);
    if (!store) {
      store = {};
      store.reader = new MetricReader(name, store);
      compare.data.set(name, store);
    }
    if (store.reader.advancing || (pendingOnly && store.reader.deferBackfill())) continue;
    const pending = refreshComparison(name, store, name === selected);
    if (name === selected) added = pending;
  }
  return added;
}

function relabelComparisons(labels) {
  const { runs, data } = state.compare;
  const next = runs.map(name => labels[data.get(name)?.reader.source] ?? name);
  if (!next.some((name, i) => name !== runs[i])) return false;
  // A concurrent toggle or a newly missing run can temporarily occupy
  // a destination. Apply a complete, unambiguous set on the next poll.
  if (next.includes(state.run) || new Set(next).size !== runs.length) return false;
  state.compare.runs = next;
  state.compare.data = new Map(next.map((name, i) => [name, data.get(runs[i])]));
  for (const [name, store] of state.compare.data) store.label = name;
  $("#compare-menu").list = null;
  return true;
}

async function refreshComparison(name, store, added) {
  try {
    const changed = await store.reader.advance();
    name = store.label ?? name;
    if (state.compare.data.get(name) !== store || !rowsChartHere()) return;
    if (added) renderMetricsBody();
    else {
      // Several comparisons can discover new producers in the same frame.
      state.metrics.rebuildComparison ||= changed;
      requestChartData();
    }
    metricProgress();
  } catch (err) {
    name = store.label ?? name;
    if (state.compare.data.get(name) !== store) return;
    if (err.missingPeer) {
      toastMsg(`${esc(name)} is no longer available · removed from comparison`);
      $("#compare-menu").list = null;
      return toggleCompare(name, false);
    }
    console.warn(`compare fetch failed for ${name}`, err);
    if (rowsChartHere()) metricProgress();
  }
}

function buildSections(meta) {
  // panel order: reward (effective, then all) -> turns/tokens/branches -> truncation/error
  const trainSection = (name, scope, env) => ({
    name,
    kind: "train",
    env,
    panels: [
      // one banded plot per agent, not a multi-color overlay
      { regex: `${escRe(scope)}/effective/[^/]+/reward/mean`, split: true },
      { regex: `${escRe(scope)}/all/[^/]+/reward/mean`, split: true },
      ...COMMON_METRICS.map((m) => ({ metric: `${scope}/${m}` })),
      ...COMMON_REGEXES.map((r) => ({ regex: `${escRe(scope)}/${r}` })),
    ],
  });
  const evalSection = (name, envPattern, configured = false, env = undefined) => ({
    name,
    kind: "eval",
    env,
    configured,
    // avg@k is the mean reward over the same traces reward/mean averages, so it
    // stands alone as the score
    panels: [
      { regex: `eval/${envPattern}/all/[^/]+/avg@.*`, split: true },
      { regex: `eval/${envPattern}/effective/[^/]+/avg@.*`, split: true },
      { regex: `eval/${envPattern}/all/cancelled/mean` },
      ...COMMON_METRICS.map((m) => ({ regex: `eval/${envPattern}/${m}` })),
      ...COMMON_REGEXES.map((r) => ({ regex: `eval/${envPattern}/${r}` })),
    ],
  });
  const sections = [];
  const evalEnvs = meta.eval_envs || [];
  if (meta.type === "sft") {
    // the val panes show once a validation value is logged, not on the config alone
    const trainPanels = SFT_TRAIN_METRICS.map((m) => (m.startsWith("val/") ? { regex: escRe(m) } : { metric: m }));
    sections.push({ name: "train", panels: [...trainPanels, ...PRETRAIN_VAL_REGEXES.map((regex) => ({ regex }))] });
    if (evalEnvs.length) sections.push(...evalEnvs.map((e) => evalSection(`eval/${e}`, escRe(e), true, e)));
    else sections.push(evalSection("eval", ".*"));
    sections.push({ name: "stability", panels: SFT_STABILITY_PANELS });
    sections.push({ name: "performance", panels: SFT_PERFORMANCE_METRICS.map((m) => ({ metric: m })) });
    return sections;
  }
  const trainEnvs = meta.train_envs || [];
  // one section per env; the cross-env aggregate stays on the metrics tab
  if (trainEnvs.length) sections.push(...trainEnvs.map((e) => trainSection(`train/${e}`, `train/${e}`, e)));
  else sections.push(trainSection("train", "train/agg"));
  if (evalEnvs.length) sections.push(...evalEnvs.map((e) => evalSection(`eval/${e}`, escRe(e), true, e)));
  else sections.push(evalSection("eval", ".*"));
  sections.push({ name: "stability", panels: STABILITY_METRICS.map((m) => ({ metric: m })) });
  sections.push({ name: "inference", panels: INFERENCE_PANELS.map((metrics) => ({ metrics })) });
  sections.push({ name: "performance", panels: PERFORMANCE_METRICS.map((m) => ({ metric: m })) });
  return sections;
}

let activeFilter = null;

/* the overview names its panels for reading and says how each is computed; the raw
   key stays in the panel's hover card, and the metrics tab keeps every key as logged.
   Group 1 of a pattern is the agent (or the validation set), `$k` the k of avg@k / pass@k */
const PANEL_INFO = [
  [/\/effective\/([^/]+)\/reward\/mean$/, "mean reward", "mean reward over the effective traces of the batch (error-free and trainable), one point per step"],
  [/\/all\/([^/]+)\/reward\/mean$/, "mean reward (all)", "mean reward over every trace of the batch, errored ones counted as zero"],
  [/\/all\/([^/]+)\/avg@(\d+)$/, "avg@$k", "mean reward over the $k rollouts of each task, averaged over the tasks, errored rollouts counted as zero"],
  [/\/effective\/([^/]+)\/avg@(\d+)$/, "avg@$k (effective)", "mean reward over the $k rollouts of each task, averaged over the tasks, errored rollouts left out"],
  [/\/effective\/([^/]+)\/pass@(\d+)$/, "pass@$k", "share of tasks with at least one correct rollout among $k, the unbiased estimate"],
  [/\/effective\/num_turns\/mean$/, "mean turns", "mean turns per episode"],
  [/\/effective\/num_total_tokens\/mean$/, "mean tokens", "mean tokens per episode, prompt and completion together"],
  [/\/effective\/num_branches\/mean$/, "mean branches", "mean prefix branches per episode"],
  [/\/effective\/([^/]+)\/is_truncated\/mean$/, "truncation rate", "share of the effective traces cut off by a length or turn limit"],
  [/\/all\/([^/]+)\/is_timeout\/mean$/, "timeout rate", "share of the batch's traces that hit a stage timeout"],
  [/\/all\/([^/]+)\/has_error\/mean$/, "error rate", "share of the batch's traces that errored"],
  [/\/all\/cancelled\/mean$/, "cancelled rate", "share of the eval's episodes the pipeline cancelled"],
  ["optim/grad_norm", "grad norm", "gradient norm of the optimizer step"],
  ["optim/lr", "learning rate", "learning rate of the optimizer step"],
  ["entropy/all/mean", "entropy", "mean token entropy of the policy over the batch"],
  ["mismatch_kl/all/mean", "mismatch KL", "KL between the trainer's logprobs and the sampling logprobs of the same tokens"],
  ["kl_ent_ratio/mean", "KL / entropy", "mismatch KL over entropy"],
  ["max_vio/mean", "max vio", "expert load imbalance: the busiest expert's tokens over the balanced load, minus one; mean over layers, the worst layer dashed"],
  ["loss/mean", "loss", "mean training loss of the step"],
  ["loss/perplexity", "perplexity", "perplexity of the training loss"],
  ["val/loss", "val loss", "mean loss over the validation set"],
  ["val/perplexity", "val perplexity", "perplexity over the validation set"],
  [/^val\/([^/]+)\/loss@[^/]+$/, "val loss", "mean loss per scored token of the validation set"],
  [/^val\/([^/]+)\/bpb@[^/]+$/, "val bpb", "bits per UTF-8 byte of the validation set's scored tokens"],
  ["loss/nan_count", "NaN count", "non-finite losses in the step"],
  ["progress/epoch", "epoch", "passes over the dataset so far"],
  ["progress/num_samples", "total samples", "samples trained on so far"],
  ["progress/num_tokens", "total tokens", "tokens trained on so far"],
  ["perf/mfu", "MFU", "model FLOPs utilization of the trainer"],
  ["perf/throughput", "throughput", "trainer tokens per second"],
  ["perf/peak_memory", "peak memory", "peak GPU memory of the trainer from all sources, max over ranks"],
  ["time/step", "step time", "wall time of one training step"],
  ["time/wait_for_batch", "wait for batch", "time the trainer waited for the next batch"],
  ["time/wait_for_policy", "wait for policy", "time the orchestrator waited for the next policy"],
  ["time/forward_backward", "forward / backward", "time of the step's forward and backward passes"],
  ["time/save_ckpt", "checkpoint time", "time spent saving the checkpoint"],
  ["inference/agg/kv_cache_usage_perc/mean", "KV cache usage", "share of the KV cache in use, mean / min / max over the engines"],
  ["inference/agg/num_preemptions_total:rate/sum", "preemptions", "preemptions per second, sum / max over the engines"],
  ["inference/agg/num_requests_running/mean", "running requests", "requests running per engine, mean / min / max"],
  ["inference/agg/num_requests_waiting/mean", "waiting requests", "requests queued per engine, mean / min / max"],
  ["inference/agg/prefix_cache_hit_rate/pooled", "prefix cache hit rate", "share of prompt tokens served from the prefix cache, pooled / min over the engines"],
  ["inference/agg/generation_tokens_total:rate/sum", "generation tok/s", "completion tokens generated per second over the engines"],
  ["inference/agg/prompt_tokens_total:rate/sum", "prompt tok/s", "prompt tokens processed per second over the engines"],
  ["dispatcher/inflight/train", "inflight rollouts", "rollouts in flight, train and eval, against the concurrency limit"],
];

function describeKey(key) {
  for (const [pattern, label, info] of PANEL_INFO) {
    if (typeof pattern === "string") {
      if (pattern === key) return { label, info, agent: null };
      continue;
    }
    const m = key.match(pattern);
    if (m) return { label: label.replace("$k", m[2]), info: info.replaceAll("$k", m[2]), agent: m[1] ?? null };
  }
  return null;
}

/* the hover card of a described panel or tile: what it is, how it is computed, its key */
function infoTipHtml(label, info, key, rows = "") {
  return `<div class="tip-head">${esc(label)}</div><div class="tip-note">${esc(info)}</div>${rows}<div class="tip-key">${esc(key)}</div>`;
}

function compareStores() {
  const stores = [{ run: state.run, store: state.metrics }];
  for (const name of state.compare.runs) {
    const store = state.compare.data.get(name);
    if (store) stores.push({ run: name, store });
  }
  return stores;
}

function metricPatternPrefix(pattern) {
  // escRe quotes punctuation in configured environment names. Keep those
  // literal path components even when they aren't simple ASCII identifiers.
  let end = 0;
  const syntax = /[.*+?^${}()|[\]\\]/;
  for (let i = 0; i < pattern.length; i++) {
    const c = pattern[i];
    if (c === "\\" && syntax.test(pattern[i + 1])) i++;
    else if (syntax.test(c)) {
      // A later alternative may not share any of the prefix.
      if (pattern.includes("|", i)) return "";
      break;
    } else if (c === "/" && !"*?{".includes(pattern[i + 1])) {
      // A separator with a zero-count quantifier might be absent.
      end = i + 1;
    }
  }
  return pattern.slice(0, end).replace(/\\(.)/g, "$1");
}

// Pending environments may never have a matching key. Compile only
// when the catalog first reaches this literal namespace.
function scanMetricKeys(keys, pattern, entry, matches) {
  const prefix = entry.prefix ??= metricPatternPrefix(pattern);
  for (let i = metricKeyIndex(keys, prefix); i < keys.length && keys[i].startsWith(prefix); i++) {
    entry.re ??= new RegExp("^(?:" + pattern + ")$");
    if (!entry.re.test(keys[i])) continue;
    if (!matches) return true;
    matches.push(keys[i]);
  }
  return !!matches?.length;
}

// Overview patterns start with a literal namespace. Binary-search the
// ordered catalog before trying the full expression on candidate keys.
function matchingKeys(store, pattern) {
  const view = state.metrics.overviewKeys;
  let entry = view?.patterns.get(pattern);
  if (!entry) {
    entry = {};
    view?.patterns.set(pattern, entry);
  }
  if (!store.byKey.size) return [];
  if (store.matches.has(pattern)) return store.matches.get(pattern);
  const keys = store.sortedKeys ??= [...store.byKey.keys()].sort();
  const matches = [];
  scanMetricKeys(keys, pattern, entry, matches);
  store.matches.set(pattern, matches);
  return matches;
}

/* split panels fan a regex out into one card per matched key */
function splitPanelKeys(panel) {
  const keys = new Set();
  for (const { store } of compareStores())
    for (const key of matchingKeys(store, panel.regex)) if (!activeFilter || activeFilter.test(key)) keys.add(key);
  return [...keys].sort();
}

function resolvePanel(panel) {
  const view = state.metrics.overviewKeys;
  if (view && panel.metric != null) view.explicit.add(panel.metric);
  if (view && panel.metrics) for (const key of panel.metrics) view.explicit.add(key);
  const series = [];
  for (const { run, store } of compareStores()) {
    let keys;
    if (panel.metric != null) keys = store.byKey.has(panel.metric) ? [panel.metric] : [];
    else if (panel.metrics) keys = panel.metrics.filter((k) => store.byKey.has(k));
    else keys = matchingKeys(store, panel.regex);
    if (activeFilter) keys = keys.filter((k) => activeFilter.test(k));
    for (const key of keys) {
      const group = store.byKey.get(key);
      for (const {producer, points} of Array.isArray(group) ? group : [group])
        series.push({ key, producer, points, run, time: store.timeKeys.has(key), window: store.windowKeys.has(key) });
    }
  }
  return series;
}

/* series in one panel group by (run, key-minus-stat) into a single color: the
   mean draws solid, p10/p90 (or min/max) draw dashed with a shaded band, other
   stats draw dashed, and a second producer of the same key draws dashed too */
const STAT_SUFFIXES = new Set(["mean", "median", "min", "max", "p10", "p50", "p90", "p99", "sum", "pooled", "std"]);
const MAIN_STAT_PRIORITY = ["mean", "sum", "pooled"];

function statOf(key) {
  const suffix = key.slice(key.lastIndexOf("/") + 1);
  return STAT_SUFFIXES.has(suffix) ? suffix : null;
}

function familyOf(key) {
  const stat = statOf(key);
  return stat ? key.slice(0, -stat.length - 1) : key;
}

function panelGroups(seriesList) {
  const groups = new Map();
  for (const s of seriesList) {
    const groupKey = `${s.run}|${familyOf(s.key)}`;
    if (!groups.has(groupKey)) groups.set(groupKey, { run: s.run, strands: new Map() });
    const group = groups.get(groupKey);
    const producer = s.producer ?? "";
    appendToGroup(group.strands, producer, s);
  }
  return [...groups.values()].map((group) => ({
    run: group.run,
    strands: [...group.strands.values()].map((members) => {
      const byStat = new Map(members.map((s) => [statOf(s.key), s]));
      const main = MAIN_STAT_PRIORITY.map((p) => byStat.get(p)).find(Boolean) ?? members[0];
      let lo = null;
      let hi = null;
      if (byStat.has("p10") && byStat.has("p90")) [lo, hi] = [byStat.get("p10"), byStat.get("p90")];
      else if (byStat.has("min") && byStat.has("max") && !["min", "max"].includes(statOf(main.key)))
        [lo, hi] = [byStat.get("min"), byStat.get("max")];
      return { main, lo, hi, overlays: members.filter((s) => s !== main && s !== lo && s !== hi) };
    }),
  }));
}

function groupColors(groups) {
  if (state.compare.runs.length) {
    const runs = [state.run, ...state.compare.runs];
    return groups.map((g) => PALETTE[Math.max(0, runs.indexOf(g.run)) % PALETTE.length]);
  }
  return groups.length > 1 ? groups.map((_, i) => PALETTE[i % PALETTE.length]) : [SINGLE_SERIES];
}

function singletonPoints(cols, color) {
  // Follow the original source size, including sparse singletons on
  // a shared axis. Teardown empties cols even if the plot is retained.
  return {
    show: (_u, i) => cols[i - 1]?.s.points.size === 1,
    size: 6,
    width: 0,
    fill: color,
  };
}

/* flatten groups into uPlot series defs + data columns + tooltip meta */
function buildChartLayout(entry, timeAxis) {
  const groups = panelGroups(entry.series);
  const colors = groupColors(groups);
  const mains = [];
  for (const group of groups) for (const strand of group.strands) mains.push(strand.main);
  const labels = seriesLabels(mains);
  const cols = []; // parallel to uPlot series[1..]: {s, role: ghost|main|aux}
  const uSeries = [{ label: timeAxis ? "time" : entry.series.every((s) => s.window) ? "rollout window" : "step" }];
  const bands = [];
  const meta = [];
  let mainIdx = 0;
  for (const [gi, group] of groups.entries()) {
    const color = colors[gi];
    for (const [si, strand] of group.strands.entries()) {
      cols.push({ s: strand.main, role: "ghost" });
      uSeries.push({ show: state.metrics.smooth > 1, stroke: hexToRgba(color, 0.25), width: 1, spanGaps: true, points: { show: false } });
      cols.push({ s: strand.main, role: "main" });
      uSeries.push({
        label: labels[mainIdx] || "value",
        stroke: color,
        width: 1.25,
        dash: si > 0 ? [6, 4] : undefined,
        spanGaps: true,
        points: singletonPoints(cols, color),
      });
      const m = { label: labels[mainIdx] || "value", stat: statOf(strand.main.key) ?? "value", color, dataIdx: cols.length };
      meta.push(m);
      mainIdx++;
      const aux = [strand.lo, strand.hi, ...strand.overlays].filter(Boolean);
      const bandIdx = {};
      for (const s of aux) {
        cols.push({ s, role: "aux" });
        const auxColor = hexToRgba(color, 0.55);
        uSeries.push({
          stroke: auxColor,
          width: 1,
          dash: [3, 3],
          spanGaps: true,
          points: singletonPoints(cols, auxColor),
        });
        if (s === strand.lo) bandIdx.lo = cols.length;
        if (s === strand.hi) bandIdx.hi = cols.length;
      }
      if (bandIdx.lo && bandIdx.hi) {
        bands.push({ series: [bandIdx.hi, bandIdx.lo], fill: hexToRgba(color, 0.09) });
        // the tooltip spells out lo/mean/hi so the band is interpretable
        m.lo = { dataIdx: bandIdx.lo, stat: statOf(strand.lo.key) };
        m.hi = { dataIdx: bandIdx.hi, stat: statOf(strand.hi.key) };
      }
    }
  }
  return { cols, uSeries, bands, meta };
}

function layoutData(layout, trim = false) {
  const series = new Set(layout.cols.map(c => c.s.points));
  let steps = trim && layout.alignment && extendSteps(series, layout.alignment);
  const previous = steps ? layout.alignment.columns : null;
  if (!steps) {
    steps = NO_POINTS;
    for (const p of series) {
      steps = mergeSteps(steps, p.x);
      // A sorted union no longer than the incoming series is identical.
      // Share established axes across runs, preserving growAxis ownership.
      if (steps !== p.x && steps.length === p.size && p.size >= 32 * 1024 && axisOwners.has(steps.buffer))
        p.x = steps;
    }
  }
  layout.alignment = trim && series.size > 1 && steps.length >= 32 * 1024
    ? { steps, borrowed: [...series].some(p => p.x === steps), columns: new Map() }
    : null;
  const window = state.metrics.smooth;
  const out = [steps];
  let last, raw, prior;
  for (const c of layout.cols) {
    if (c.role === "ghost" && window <= 1) {
      out.push(NO_POINTS);
      continue;
    }
    if (last !== c.s.points) {
      last = c.s.points;
      prior = previous?.get(last);
      raw = alignPoints(steps, last, trim, prior);
      if (layout.alignment) layout.alignment.columns.set(last, { size: last.size, revision: last.revision, raw });
    }
    out.push(c.role === "ghost" ? raw : rollingMean(raw, window, c, prior?.raw === raw));
  }
  return out;
}

function seriesLabels(series) {
  const comparing = state.compare.runs.length > 0;
  if (series.length === 1 && !comparing) return [""];
  const runName = ({ run }) => run.length > 24 ? `${run.slice(0, 22)}…` : run;
  if (comparing && series.every(s => s.key === series[0].key)) return series.map(runName);

  // A producer suffix is only needed for a repeated key in the same run.
  const duplicates = new Map();
  let prefix = series[0]?.key ?? "";
  for (const { run, key } of series) {
    let keys = duplicates.get(run);
    if (!keys) duplicates.set(run, keys = new Map());
    keys.set(key, keys.has(key));
    if (!key.startsWith(prefix)) {
      let i = 0;
      while (i < prefix.length && key[i] === prefix[i]) i++;
      prefix = prefix.slice(0, i);
    }
  }
  // Keep the leaf even when every matching key is identical.
  const start = prefix.lastIndexOf("/") + 1;
  return series.map((s) => {
    const tail = s.key.slice(start);
    const label = duplicates.get(s.run).get(s.key) ? `${tail} (${s.producer})` : tail;
    return comparing ? `${runName(s)} · ${label}` : label;
  });
}

// Index complete blocks during a full smoothing pass. On append,
// metricExtrema extends the existing index from its last whole block.
function meanBlocks(length, first) {
  if (first || length < 32 * 1024) return null;
  const size = Math.floor(length / METRIC_BLOCK) * 2;
  return new Float64Array(size + (size >> 2)).subarray(0, size);
}

function denseMeans(values, means, i, sum, window) {
  const n = values.length;
  // The initial, growing window must fit in the first indexed block.
  const pairs = window <= METRIC_BLOCK ? meanBlocks(n, i) : null;
  let lo = Infinity, hi = -Infinity;
  for (; i < window && i < n; i++) {
    sum += values[i];
    const mean = sum / (i + 1);
    means[i] = mean;
    if (mean < lo) lo = mean;
    if (mean > hi) hi = mean;
  }
  for (let k = 0; i < n; k += 2) {
    const end = pairs ? Math.min(n, (k / 2 + 1) * METRIC_BLOCK) : n;
    for (; i < end; i++) {
      sum += values[i];
      sum -= values[i - window];
      const mean = sum / window;
      means[i] = mean;
      if (mean < lo) lo = mean;
      if (mean > hi) hi = mean;
    }
    if (pairs && k < pairs.length) {
      pairs[k] = lo;
      pairs[k + 1] = hi;
      lo = Infinity;
      hi = -Infinity;
    }
  }
  if (pairs) extremaCache.set(means, { pairs, origin: 0 });
  return sum;
}

function rollingMean(values, window, col, sameArray) {
  // Appends preserve the prefix and its rolling sum. A backfill or a
  // correction increments the revision and replays in exact sample order.
  const prev = col.mean;
  col.mean = null;
  if (window <= 1) return values;
  if (values instanceof Float64Array) {
    const revision = col.s.points.revision;
    const sameSeries = prev && prev.revision === revision;
    const reuse = sameSeries && prev.window === window;
    const i = reuse ? prev.means.length : 0;
    let sum = reuse ? prev.sum : 0;
    // A new window or a backfill invalidates the sums and extrema, but
    // a fresh view can reuse their storage. During backfills mirror only
    // part of the input's spare space to limit memory on sparse histories.
    const old = prev?.means;
    const capacity = (values.buffer.byteLength - values.byteOffset) / 8;
    const reserve = old?.length && !sameSeries ? Math.min(values.byteOffset / 8, values.length >> 1) : 0;
    const means = old instanceof Float64Array && old.length <= values.length && old.buffer.byteLength >= values.byteLength
      ? new Float64Array(old.buffer, 0, values.length)
      : new Float64Array(capacity + reserve).subarray(0, values.length);
    if (reuse && means.buffer !== prev.means.buffer) means.set(prev.means);
    if (reuse) carryExtrema(prev.means, means);
    sum = denseMeans(values, means, i, sum, window);
    col.mean = { means, sum, revision, window };
    return means;
  }
  const sameSeries = sameArray && prev;
  const reuse = sameSeries && prev.window === window;
  const holes = gappedNumbers.has(values);
  // Preserve gap positions up front. Writing the first mean far into
  // an empty array can trigger sparse storage in Firefox.
  const out = sameSeries ? prev.means : values.slice();
  const first = reuse ? out.length : 0;
  if (holes) out.length = values.length;
  // Sparse arrays retain their identity, so changing the window must
  // explicitly discard the prior view's cached extrema.
  if (sameSeries && !reuse) extremaCache.delete(out);
  // Keep each column's partial window in independent numeric storage.
  // After drawing dense lines, Chromium sometimes carried a neighboring
  // sparse column's sum into the next append.
  const tail = sameSeries ? prev.tail : new Float64Array(2);
  let sum = reuse ? tail[0] : 0, count = reuse ? tail[1] : 0;
  const n = values.length;
  const pairs = meanBlocks(n, first);
  let lo = Infinity, hi = -Infinity, k = 0;
  for (let i = first; i < n; i++) {
    const v = values[i];
    if (v != null) {
      sum += v;
      count++;
    }
    if (i >= window) {
      const prior = values[i - window];
      if (prior != null) {
        sum -= prior;
        count--;
      }
    }
    if (v != null) {
      const mean = sum / count;
      out[i] = mean;
      if (mean < lo) lo = mean;
      if (mean > hi) hi = mean;
    } else if (!holes && i >= out.length) out[i] = null;
    if (pairs && (i + 1) % METRIC_BLOCK === 0) {
      pairs[k++] = lo;
      pairs[k++] = hi;
      lo = Infinity;
      hi = -Infinity;
    }
  }
  if (pairs) extremaCache.set(out, { pairs, origin: 0 });
  tail[0] = sum;
  tail[1] = count;
  col.mean = { means: out, window, tail };
  return out;
}


function chartHeight() {
  return state.metrics.paneH;
}

function chartWidth(card) {
  return card.clientWidth - 22;
}

/* axis ticks, at most ~5 chars: 1e5 · 1e4 · 1000 · 100 · 10 · 1 · 0.3 · 0.01 ·
   0.001 · 1e-4 — decimals only below 10, exponent form outside [0.001, 10000) */
function fmtAxis(v) {
  if (v == null) return "";
  if (v === 0) return "0";
  const abs = Math.abs(v);
  if (abs >= 1e4 || abs < 1e-3) {
    const exp = Math.floor(Math.log10(abs));
    const mant = +(v / 10 ** exp).toFixed(1);
    return `${mant}e${exp}`;
  }
  if (abs >= 10) return String(Math.round(v));
  return String(+v.toPrecision(2));
}

function fmtTickDur(secs) {
  if (secs == null) return "";
  if (secs < 60) return `${Math.round(secs)}s`;
  if (secs < 3600) return `${+(secs / 60).toFixed(secs < 600 ? 1 : 0)}m`;
  if (secs < 86400) return `${+(secs / 3600).toFixed(secs < 36000 ? 1 : 0)}h`;
  return `${+(secs / 86400).toFixed(1)}d`;
}

function hexToRgba(hex, alpha) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${alpha})`;
}

/* a plain click (no drag) resets a drag-zoomed chart */
function unzoomPlugin() {
  let downX = 0;
  let downY = 0;
  return {
    hooks: {
      ready: (u) => {
        u.over.addEventListener("mousedown", (e) => {
          downX = e.clientX;
          downY = e.clientY;
        });
        u.over.addEventListener("click", (e) => {
          if (Math.abs(e.clientX - downX) > 3 || Math.abs(e.clientY - downY) > 3) return;
          u.setData(u.data); // re-autoscales
        });
      },
    },
  };
}

/* hover popover with the x value and every series' y value */
function tooltipPlugin(meta, timeAxis, axisLabel = "step") {
  let tip;
  let dots;
  const hide = () => {
    tip.style.display = "none";
    for (const dot of dots) dot.style.display = "none";
  };
  const write = (el, text) => {
    if (!el.firstChild) el.textContent = text;
    else if (el.firstChild.data !== text) el.firstChild.data = text;
  };
  return {
    hooks: {
      init: (u) => {
        tip = document.createElement("div");
        tip.className = "u-tip";
        tip.style.display = "none";
        u.over.appendChild(tip);
        dots = meta.map((m) => {
          const dot = document.createElement("div");
          dot.className = "u-dot";
          dot.style.background = m.color;
          dot.style.display = "none";
          u.over.appendChild(dot);
          return dot;
        });
        u.over.addEventListener("mouseleave", hide);
      },
      setCursor: (u) => {
        const { left, idx } = u.cursor;
        if (idx == null || left == null || left < 0) return hide();
        const x = u.data[0][idx];
        // Reuse the visible rows and their text nodes. Sparse strands may
        // change which label, color and band each row represents.
        let count = 0;
        meta.forEach((m) => {
          const v = u.data[m.dataIdx][idx];
          if (v == null) return;
          const lo = m.lo ? u.data[m.lo.dataIdx][idx] : null;
          const hi = m.hi ? u.data[m.hi.dataIdx][idx] : null;
          const row = (swatch, label, value) => {
            if (!tip.firstChild) tip.innerHTML = '<div class="u-tip-x"></div>';
            let line = tip.children[++count];
            if (!line) {
              line = document.createElement("div");
              line.className = "u-tip-row";
              line.innerHTML = '<span></span><span class="u-tip-v"></span>';
              tip.appendChild(line);
            }
            const marker = line.firstChild;
            const style = swatch ? `background:${m.color}` : `border-color:${m.color}`;
            if (marker.getAttribute("style") !== style) {
              marker.className = swatch ? "sw" : "sw sw-band";
              marker.setAttribute("style", style);
            }
            if (label) {
              if (line.childElementCount === 2) {
                const el = document.createElement("span");
                el.className = "u-tip-l";
                line.insertBefore(el, line.lastChild);
              }
              // Preserve HTML's newline and null handling for metric names.
              write(line.children[1], label.replace(/\r\n?/g, "\n").replaceAll("\0", ""));
            } else if (line.childElementCount === 3) line.children[1].remove();
            write(line.lastChild, fmtNum(value));
          };
          if (lo != null && hi != null) {
            row(false, m.hi.stat, hi);
            row(true, meta.length > 1 ? m.label : m.stat, v);
            row(false, m.lo.stat, lo);
          } else row(true, meta.length > 1 ? m.label : "", v);
        });
        if (!count) return hide();
        write(tip.firstChild, timeAxis ? fmtTickDur(x) : axisLabel + " " + x);
        while (tip.childElementCount > count + 1) tip.lastChild.remove();
        tip.style.display = "block";
        // anchor to the snapped data point (nearest x), not the mouse cursor,
        // with a highlight dot on each series' point
        const xPos = u.valToPos(x, "x");
        let yPos = null;
        meta.forEach((m, i) => {
          const v = u.data[m.dataIdx][idx];
          if (v == null) {
            dots[i].style.display = "none";
            return;
          }
          const py = u.valToPos(v, "y");
          if (yPos == null) yPos = py;
          dots[i].style.display = "block";
          dots[i].style.transform = `translate(${Math.round(xPos - 3)}px, ${Math.round(py - 3)}px)`;
        });
        if (yPos == null) yPos = u.over.clientHeight / 2;
        let tx = xPos + 12;
        if (tx + tip.offsetWidth > u.over.clientWidth) tx = xPos - tip.offsetWidth - 12;
        const ty = Math.max(0, Math.min(u.over.clientHeight - tip.offsetHeight, yPos - tip.offsetHeight / 2));
        tip.style.transform = `translate(${Math.round(tx)}px, ${Math.round(ty)}px)`;
      },
    },
  };
}

// On long lines each pixel column can cover thousands of
// samples. Match the bundled linear path's first, low, high and last
// non-null vertices. Cursors still use every point.
const linearMetricPath = uPlot.paths.linear();
function metricPath(u, si, first, last, bound) {
  const xs = u.data[0], ys = u.data[si];
  last = Math.min(last, ys.length - 1);
  if (!(ys instanceof Float64Array)) {
    while (first <= last && ys[first] == null) first++;
    while (first <= last && ys[last] == null) last--;
  }
  if (last - first < 32 * u.bbox.width || !u.bbox.width)
    return linearMetricPath(u, si, first, last);
  const { pairs, origin } = metricExtrema(ys) ?? {};
  const stroke = new Path2D();
  const round = u.series[si].pxRound;
  const py = v => round(u.valToPos(v, "y", true));
  for (let i = first; i <= last;) {
    const x = round(u.valToPos(xs[i], "x", true));
    const end = u.posToVal(x + 1, "x", true);
    let initial = ys[i], final = initial;
    let low = initial ?? Infinity, high = initial ?? -Infinity;
    for (i++; i <= last && xs[i] < end;) {
      const offset = pairs ? (i - origin + METRIC_BLOCK) % METRIC_BLOCK : -1;
      if (offset === 0 && i + METRIC_BLOCK - 1 <= last && xs[i + METRIC_BLOCK - 1] < end) {
        const k = ((i - origin) / METRIC_BLOCK) * 2;
        if (pairs[k] <= pairs[k + 1]) {
          if (initial == null) {
            let j = i;
            while (ys[j] == null) j++;
            initial = ys[j];
          }
          let j = i + METRIC_BLOCK - 1;
          while (ys[j] == null) j--;
          final = ys[j];
          low = Math.min(low, pairs[k]);
          high = Math.max(high, pairs[k + 1]);
        }
        i += METRIC_BLOCK;
        continue;
      }
      // Check alignment again only at the next block boundary.
      const stop = pairs ? Math.min(last + 1, i + METRIC_BLOCK - offset) : last + 1;
      for (; i < stop && xs[i] < end; i++) {
        const value = ys[i];
        if (value == null) continue;
        initial ??= value;
        final = value;
        if (value < low) low = value;
        if (value > high) high = value;
      }
    }
    if (initial == null) continue;
    const start = py(initial);
    stroke.lineTo(x, start);
    const a = py(low), b = py(high);
    if (a === b) continue;
    const finish = py(final);
    if (a !== start && a !== finish) stroke.lineTo(x, a);
    if (b !== start && b !== finish) stroke.lineTo(x, b);
    stroke.lineTo(x, finish);
  }
  if (!bound) return { stroke, flags: 1 };

  // Close the upper stroke to the bottom of the axis, then clip it
  // with the area above the lower stroke. Each uses its own endpoints.
  const area = new Path2D(stroke);
  const x0 = round(u.valToPos(xs[first], "x", true));
  const y = py(bound === "upper" ? u.scales.y.min : u.scales.y.max);
  area.lineTo(round(u.valToPos(xs[last], "x", true)), y);
  area.lineTo(x0, y);
  if (bound === "upper") return { stroke, fill: area, flags: 1 };
  area.lineTo(x0, py(ys[first]));
  return { stroke, band: area, flags: 1 };
}

const upperMetricPath = (u, si, first, last) => metricPath(u, si, first, last, "upper");
const lowerMetricPath = (u, si, first, last) => metricPath(u, si, first, last, "lower");

// Use the same visible extrema and padding as uPlot's numeric scale.
function metricRange(u) {
  const [first, end] = u.series[0].idxs;
  let lo = Infinity, hi = -Infinity;
  if (end == null) return [null, null];
  for (let si = 1; si < u.data.length; si++) {
    const ys = u.data[si];
    if (!u.series[si].show || !ys.length) continue;
    const last = Math.min(end, ys.length - 1);
    const { pairs, origin } = metricExtrema(ys) ?? {};
    for (let i = first; i <= last; i++) {
      if (pairs && (i - origin) % METRIC_BLOCK === 0 && i + METRIC_BLOCK - 1 <= last) {
        const k = ((i - origin) / METRIC_BLOCK) * 2;
        lo = Math.min(lo, pairs[k]);
        hi = Math.max(hi, pairs[k + 1]);
        i += METRIC_BLOCK - 1;
      } else {
        const y = ys[i];
        if (y == null) continue;
        if (y < lo) lo = y;
        if (y > hi) hi = y;
      }
    }
  }
  return lo === Infinity ? [null, null] : uPlot.rangeNum(lo, hi, 0.1, true);
}

function makeChart(el, layout, width, timeAxis = false) {
  for (let i = 1; i < layout.uSeries.length; i++) {
    layout.uSeries[i].auto = false;
    layout.uSeries[i].paths = metricPath;
  }
  for (const { series: [hi, lo] } of layout.bands) {
    layout.uSeries[hi].paths = upperMetricPath;
    layout.uSeries[lo].paths = lowerMetricPath;
  }
  const axis = {
    stroke: "#767676",
    grid: { stroke: "rgba(255,255,255,0.06)", width: 1 },
    ticks: { stroke: "rgba(255,255,255,0.10)" },
    font: "10px 'ABC Favorit Mono', 'JetBrains Mono', ui-monospace, monospace",
  };
  const xAxis = timeAxis
    ? {
        ...axis,
        size: 28,
        values: (u, vals) => vals.map(fmtTickDur),
        incrs: [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400, 43200, 86400, 172800],
      }
    : // step axis: integer ticks only
      { ...axis, size: 28, incrs: [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000] };
  return new uPlot(
    {
      width,
      height: chartHeight(),
      padding: [10, 12, 0, 0],
      // The tooltip and dots use the exact step. Searching for an
      // adjacent value can scan an entire missing run on each move.
      cursor: {
        dataIdx: (_u, _series, idx) => idx,
        points: { show: false },
        drag: { x: true, y: false },
      },
      scales: { x: { time: false }, y: { range: metricRange } },
      axes: [xAxis, { ...axis, size: 54, values: (u, vals) => vals.map(fmtAxis) }],
      legend: { show: false },
      bands: layout.bands,
      plugins: [tooltipPlugin(layout.meta, timeAxis, layout.uSeries[0].label), unzoomPlugin()],
      series: layout.uSeries,
    },
    [[], ...layout.cols.map(() => [])],
    el
  );
}

/* Charts below the fold mount only when scrolled into view — the all-metrics
   mode renders hundreds of panels. */
let lazyObserver = null;

function unmountChart(entry) {
  entry.pendingPaint = null;
  smoothQueue.delete(entry);
  if (!entry.u) return;
  const canvas = entry.u.ctx.canvas;
  // The browser can retain a destroyed plot through its property getters.
  // Drop the aligned arrays and paths without scheduling a redraw.
  entry.u.setData(entry.u.data.map(() => NO_POINTS), false);
  entry.u.destroy();
  entry.layout.cols.length = 0;
  canvas.width = 0; // Release the bitmap before the next viewport is drawn.
  entry.u = entry.layout = null;
}

// Keep every overview title searchable and draggable. Add the remaining
// controls only as their plot approaches the viewport.
function fillChartControls(entry) {
  if (entry.pendingInfo === undefined) return;
  entry.card.firstElementChild.insertAdjacentHTML("beforeend", entry.pendingInfo + '<div class="chart-last"></div>');
  entry.card.insertAdjacentHTML("beforeend",
    '<div class="rz rz-e" data-rz="x"></div><div class="rz rz-s" data-rz="y"></div>' +
    '<div class="rz rz-se" data-rz="xy" title="drag to resize all panes"></div>');
  entry.pendingInfo = undefined;
}

function mountChart(entry, width, remounts) {
  if (entry.u) return;
  fillChartControls(entry);
  const plotEl = document.createElement("div");
  entry.card.appendChild(plotEl);
  const timeAxis = entry.series.every((s) => s.time);
  entry.layout = buildChartLayout(entry, timeAxis);
  entry.u = makeChart(plotEl, entry.layout, width ?? chartWidth(entry.card), timeAxis);
  if (remounts && entry.series.some(s => s.points.size >= FIRST_PAINT_POINTS)) remounts.push(entry);
  else updateChart(entry);
  requestChartData();
}

/* panel titles show the matched key(s), never the regex; the section's scope
   prefix is dropped since the section header already carries it */
function panelTitle(panel, series, sectionName) {
  const keys = [...new Set(series.map((s) => s.key))];
  let title;
  if (!keys.length) title = panel.metric || panel.metrics?.[0] || panel.regex || "";
  else if (keys.length === 1) title = keys[0];
  else {
    const parts = keys[0].split("/");
    while (parts.length && !keys.every((k) => `${k}/`.startsWith(`${parts.join("/")}/`))) parts.pop();
    title = parts.join("/") || keys[0];
  }
  if (sectionName && title.startsWith(`${sectionName}/`)) title = title.slice(sectionName.length + 1);
  // overview: a lone mean is implied - all mode keeps the stat next to its /min//p10 siblings
  if (metricsMode() === "overview" && title.endsWith("/mean")) title = title.slice(0, -"/mean".length);
  return title;
}

let dragCard = null;

// Text while the chart is waiting to mount.
function addMetricCard(grid, key) {
  const card = document.createElement("div");
  const parent = grid.parentElement.dataset.name;
  card.className = "chart-card";
  card.dataset.title = metricTitle(key, parent);
  card.textContent = card.dataset.title;
  card.__metric = key;
  grid.appendChild(card);
  state.metrics.nearObserver?.observe(card);
  lazyObserver.observe(card);
  return card;
}

function renderPanelCard(grid, panel, card = null, width = null, remounts = null) {
  const series = resolvePanel(panel);
  if (!series.length && (panel.regex || panel.metrics || activeFilter)) return; // no matches (yet)
  const deferred = !!card;
  card ??= document.createElement("div");
  card.className = "chart-card";
  const sectionName = grid.parentElement?.dataset?.name;
  const title = panelTitle(panel, series, sectionName);
  card.dataset.title = title;
  const keys = series.length ? series.map((s) => s.key) : [panel.metric ?? panel.metrics?.[0] ?? ""];
  const key = keys.find(describeKey) ?? keys[0];
  const described = metricsMode() === "overview" ? describeKey(key) : null;
  // several agents in one section fan the same metric out: the agent tells the cards apart
  const label = described ? described.label + (panel.tagAgent && described.agent ? ` · ${described.agent}` : "") : title;
  const info = described ? `<span class="chart-info" data-tip="${paneTips.push(infoTipHtml(label, described.info, key)) - 1}">i</span>` : "";
  card.innerHTML =
    `<div class="chart-head" draggable="true"><div class="chart-title" title="${esc(title)}">${esc(label)}</div></div>`;
  if (!deferred) grid.appendChild(card);
  const entry = { card, u: null, series, pendingInfo: info };
  state.metrics.charts.push(entry);
  if (!series.length) {
    fillChartControls(entry);
    const empty = document.createElement("div");
    empty.className = "chart-empty";
    empty.style.height = `${chartHeight()}px`;
    empty.textContent = "no data yet";
    card.append(empty);
    return;
  }
  card.__entry = entry;
  if (deferred) mountChart(entry, width, remounts);
}

function paneOrderKey(sectionName) {
  return `${metricsMode()}:${sectionName ?? ""}`;
}

function persistPaneOrder(grid) {
  const sectionName = grid?.closest(".section")?.dataset?.name;
  if (!sectionName) return;
  const group = grid.parentElement.__group;
  if (group) {
    const moved = [...grid.children].map(c => c.__metric);
    group.keys.splice(grid.__from, moved.length, ...moved);
  }
  state.metrics.paneOrder[paneOrderKey(sectionName)] = group
    ? group.keys.map(key => metricTitle(key, sectionName))
    : [...grid.querySelectorAll(".chart-card")].map(c => c.dataset.title);
  savePrefs();
}

function applyPaneOrder(grid) {
  const sectionName = grid.closest(".section")?.dataset?.name;
  const saved = sectionName && state.metrics.paneOrder[paneOrderKey(sectionName)];
  if (!saved) return;
  const rank = new Map(saved.map((t, i) => [t, i]));
  [...grid.children]
    .sort((a, b) => (rank.get(a.dataset.title) ?? 1e9) - (rank.get(b.dataset.title) ?? 1e9))
    .forEach((c) => grid.appendChild(c));
}

// A long comparison can spend over a frame smoothing a single chart.
// A pending plot always uses the newest slider value. Keep insertion
// order so continued input does not starve the last visible chart.
const smoothQueue = new Map();
let smoothScheduled = false;

// Estimate the work on a shared step grid, counting at most one line
// per run and allowing for missing comparisons.
function chartSamples(entry) {
  // A remount starts with an empty plot even when its full history
  // is already loaded in the comparison stores.
  let size = entry.u.data[0].length;
  if (!size && state.compare.runs.length > 1)
    for (const { points } of entry.series) size = Math.max(size, points.size);
  return size * Math.min(entry.series.length, 1 + state.compare.runs.length);
}

function scheduleSmoothing() {
  const plots = state.metrics.charts.filter(e => e.u);
  if ((state.metrics.smooth <= 1 && state.compare.runs.length < 2) || plots.length < 2 ||
      !plots.some(e => chartSamples(e) >= 256 * 1024)) {
    for (const entry of plots) updateChart(entry);
    return;
  }
  queueChartUpdates(plots);
}

function queueChartUpdates(plots) {
  for (const entry of plots) {
    if (smoothQueue.has(entry)) continue;
    const { min, max } = entry.pendingPaint ?? entry.u.scales.x;
    smoothQueue.set(entry, { min, max });
  }
  scheduleSmoothBatch();
}

function scheduleSmoothBatch() {
  if (smoothScheduled || !smoothQueue.size) return;
  smoothScheduled = true;
  // A rejected scheduler task must not leave the queue blocked.
  yieldForMetrics().then(drawSmoothBatch, drawSmoothBatch);
}

function drawSmoothBatch() {
  smoothScheduled = false;
  const batch = chartPaintBatch();
  let samples = 0, count = 0;
  for (const [entry, before] of smoothQueue) {
    samples += chartSamples(entry);
    drawPendingChart(entry, before);
    if (++count >= batch || samples >= 256 * 1024) break;
  }
  if (count) state.metrics.stagedAt = performance.now();
  scheduleSmoothBatch();
}

function drawPendingChart(entry, before) {
  const { min, max } = entry.u.scales.x;
  updateChart(entry);
  // Keep zooms made while a slider or staged draw was pending.
  if (min != null && max != null && (min !== before.min || max !== before.max))
    entry.u.setScale("x", { min, max });
}

function updateChart(entry) {
  entry.pendingPaint = null;
  smoothQueue.delete(entry);
  if (!entry.u) return;
  for (const [i, col] of entry.layout.cols.entries()) {
    if (col.role === "ghost") entry.u.series[i + 1].show = state.metrics.smooth > 1;
  }
  entry.u.setData(layoutData(entry.layout, true));
  const last = entry.series[0]?.points;
  if (last?.size) {
    entry.card.querySelector(".chart-last").textContent = fmtNum(last.y[last.size - 1]);
  }
}

const FIRST_PAINT_BATCH = 6;
const FIRST_PAINT_POINTS = 256;

// A comparison can multiply the cost of rasterizing each plot, much
// of which happens after setData returns. Keep dense batches small.
function chartPaintBatch() {
  return Math.max(1, Math.min(FIRST_PAINT_BATCH, Math.floor(8 / (1 + state.compare.runs.length))));
}

// A handful of short lines cost less to draw together than to schedule.
// Path cost levels off as many samples collapse into a single pixel.
function denseChartBatch(plots) {
  if (plots.length <= FIRST_PAINT_BATCH) return false;
  const maxPerLine = 2048;
  let samples = 0;
  for (const { series } of plots) {
    for (const { points } of series) {
      samples += Math.min(points.size, maxPerLine);
      if (samples > FIRST_PAINT_BATCH * maxPerLine) return true;
    }
  }
  return false;
}

function updateCharts(touched = null, signal, immediate = false) {
  const plots = state.metrics.charts.filter(e => e.u && (!touched || e.series.some(s => touched.has(s.key))));
  // Several readers can update the same dense overlays before the next
  // frame. Draw the latest points once, and start the next page now.
  // In-place corrections still need to draw synchronously.
  const runs = state.compare.runs.length;
  // Two histories can be a page apart during backfill. Coalesce
  // their draws before repeatedly aligning the temporary gaps.
  const loadingPair = runs === 1 && state.metrics.reader?.reading &&
    state.compare.data.get(state.compare.runs[0])?.reader?.reading;
  if (!immediate && touched && runs &&
      (runs > 1 ? plots.some(e => e.u.data[0].length >= 32 * 1024)
                : plots.length > 1 && plots.some(e => e.u.data[0].length >= (loadingPair ? 128 * 1024 : 1 << 20)))) {
    if (!smoothQueue.size && plots.length > 1) prioritizeVisibleCharts(plots);
    return queueChartUpdates(plots);
  }
  // Many dense first draws can spend a full frame per few plots in
  // native canvas rasterization, after the uPlot callbacks have returned.
  if (!immediate && touched && plots.length > FIRST_PAINT_BATCH) {
    const first = plots.some(e => e.u.data[0].length < FIRST_PAINT_POINTS &&
      e.series.some(s => s.points.size >= FIRST_PAINT_POINTS));
    const overlay = !first && state.compare.runs.length && denseChartBatch(plots) &&
      plots.some(e => e.layout.cols.some((c, i) =>
        c.role !== "ghost" && !e.u.data[i + 1].length && c.s.points.size >= FIRST_PAINT_POINTS));
    if (first || overlay) return paintFirstCharts(plots, signal);
  }
  for (const entry of plots) updateChart(entry);
}

function prioritizeVisibleCharts(plots) {
  // Render the actual viewport before the prefetch margin. Background
  // tasks leave room for input and a paint between sets of canvases.
  const view = $(chartView().body).getBoundingClientRect();
  const visible = new Set(plots.filter(({ card }) => {
    const bounds = card.getBoundingClientRect();
    return bounds.top < view.bottom && bounds.bottom > view.top;
  }));
  plots.sort((a, b) => visible.has(b) - visible.has(a));
}

function redrawMountedCharts(plots) {
  // A layout change can mount dozens of charts with data already present.
  // Reuse the slider's queue so scrolling away or newer data cancels work.
  const denseComparison = plots.length > 1 && state.compare.runs.length > 1 &&
    plots.reduce((rows, e) => rows + chartSamples(e), 0) >= (1 << 20);
  if (denseComparison || denseChartBatch(plots)) {
    prioritizeVisibleCharts(plots);
    const batch = denseComparison ? 1 : chartPaintBatch();
    for (const entry of plots.splice(batch)) smoothQueue.set(entry, { min: null, max: null });
    scheduleSmoothBatch();
  }
  for (const entry of plots) updateChart(entry);
}

async function paintFirstCharts(plots, signal) {
  prioritizeVisibleCharts(plots);
  const pending = plots.map(entry => {
    smoothQueue.delete(entry);
    const { min, max } = entry.pendingPaint ?? entry.u.scales.x;
    entry.pendingPaint = { min, max };
    return entry.pendingPaint;
  });
  try {
    const batch = chartPaintBatch();
    for (let i = 0; i < plots.length; i += batch) {
      while (i < plots.length && plots[i].pendingPaint !== pending[i]) i++;
      if (i === plots.length) return;
      if (i) await yieldForMetrics(signal);
      if (signal?.aborted) return;
      for (let j = i; j < Math.min(i + batch, plots.length); j++) {
        const entry = plots[j];
        if (entry.pendingPaint === pending[j]) drawPendingChart(entry, pending[j]);
      }
    }
  } finally {
    // Discard the pending zoom anchor if a request was aborted.
    for (const [i, entry] of plots.entries())
      if (entry.pendingPaint === pending[i]) entry.pendingPaint = null;
  }
}

/* the overview reads top to bottom under plain headings; the metrics tab, with a
   section per key family, folds its sections */
function addSection(body, name, count, display = name) {
  const flat = metricsMode() === "overview";
  const div = document.createElement(flat ? "div" : "details");
  div.className = flat ? "section eval-sec" : "section";
  div.dataset.name = name;
  if (flat) div.innerHTML = `<div class="eval-sec-title">${esc(display)}</div>`;
  else {
    // an active search auto-expands sections so hits are visible; the persisted
    // collapse state comes back when the query clears
    div.open = activeFilter ? true : !state.metrics.collapsedSections.has(name);
    div.innerHTML =
      `<summary>${esc(display)}${count != null ? ` <span class="muted">${count}</span>` : ""}` +
      `<span class="sec-chev">›</span></summary>`;
  }
  const grid = document.createElement("div");
  grid.className = "chart-grid";
  div.appendChild(grid);
  body.appendChild(div);
  return { div, grid };
}

function disposeCharts() {
  cancelPaneResize?.();
  cancelAnimationFrame(resizeFrame);
  resizeFrame = 0;
  const m = state.metrics;
  if (!rowsChartHere()) for (const { store } of compareStores()) store.reader?.pause();
  m.nearObserver?.disconnect();
  m.nearObserver = m.nearCards = null;
  lazyObserver?.disconnect();
  lazyObserver = null;
  activeComposition = null;
  compositionObserver?.disconnect();
  compositionObserver = null;
  progressObserver?.disconnect();
  progressObserver = null;
  swarmObserver?.disconnect();
  swarmResize?.disconnect();
  swarmObserver = swarmResize = null;
  if (swarmFrame != null) cancelAnimationFrame(swarmFrame);
  swarmFrame = null;
  swarmQueue.clear();
  m.distributions?.destroy();
  m.distributions = null;
  m.grid?.destroy();
  m.grid = dragCard = null;
  m.tiles = new Set();
  m.chartTips = null;
  m.overviewKeys = null;
  m.waitCharts = m.rebuildComparison = false;
  m.remounting = isChartTab() && m.charts.length > 0;
  for (const entry of m.charts) {
    unmountChart(entry);
    entry.card.__entry = null;
  }
  m.charts = [];
  m.renderedKeys = -1;
  for (const body of chartBodies()) body.replaceChildren();
  paneTips = [];
  swarmRegistry.clear();
  compModels.clear();
  requestChartData();
}

function requestPanelPoints(cards) {
  const points = new Set(state.metrics.tiles);
  for (const card of cards) {
    if (!card.isConnected) continue;
    const series = card.__entry?.series ?? resolvePanel({ metric: card.__metric });
    for (const s of series) points.add(s.points);
  }
  if (cards === state.metrics.nearCards) state.metrics.grid?.lookAhead(points, cards);
  for (const { store } of compareStores()) store.reader?.demand(points, false);
}

function unmountPanel(card, removed) {
  const entry = card.__entry;
  if (!entry?.u) return;
  const plot = entry.u.root.parentElement;
  unmountChart(entry);
  plot.remove();
  if (card.__metric != null && card !== dragCard) {
    card.textContent = card.dataset.title;
    card.__entry = null;
    removed.add(entry);
  }
}

function renderMetricsBody() {
  const m = state.metrics;
  const view = chartView();
  const body = $(view.body);
  const { scrollTop, clientHeight } = body;
  let requested = false;
  disposeCharts();
  if (!isChartTab()) {
    m.renderedKeys = -1; // nothing on screen: the next chart tab renders afresh
    return;
  }
  m.renderedKeys = m.byKey.size;
  m.pendingCatalog = false;
  m.paintedAt = performance.now();
  // In large grids, keep fetching and retaining zoom across the same
  // 400px margin. Only allocate a new canvas closer to the viewport.
  if (state.tab === "metrics" && !state.compare.runs.length && m.byKey.size > 256) {
    const cards = new Set();
    m.nearCards = cards;
    m.nearObserver = new IntersectionObserver((entries, observer) => {
      if (observer !== state.metrics.nearObserver) return;
      const removed = new Set();
      for (const { target, isIntersecting } of entries) {
        if (isIntersecting && target.isConnected) cards.add(target);
        else {
          cards.delete(target);
          unmountPanel(target, removed);
        }
      }
      if (removed.size) m.charts = m.charts.filter(c => !removed.has(c));
      requestPanelPoints(cards);
    }, { root: body, rootMargin: "400px" });
  }
  lazyObserver = new IntersectionObserver(
    (entries, observer) => {
      if (observer !== lazyObserver) return;
      const removed = new Set();
      // Measure before adding any chart DOM to avoid a layout per card.
      const widths = entries.map(e => (e.isIntersecting || e.target.__prime) ? chartWidth(e.target) : 0);
      // Only one observer should start a request. The outer observer,
      // when present, already covers all these cards.
      if (!m.nearCards && m.waitCharts && !requested && !m.remounting && m.reader?.generation) {
        const cards = entries.filter(e => e.isIntersecting || e.target.__prime).map(e => e.target);
        requestPanelPoints(cards);
      }
      const remounts = m.remounting ? [] : null;
      m.waitCharts = false;
      for (const [i, { target: card, isIntersecting }] of entries.entries()) {
        if (!card.isConnected) continue;
        const entry = card.__entry;
        if (isIntersecting || card.__prime) {
          if (card.__prime) observer.unobserve(card);
          if (entry) mountChart(entry, widths[i], remounts);
          else renderPanelCard(card.parentElement, { metric: card.__metric }, card, widths[i], remounts);
        } else if (!m.nearCards) unmountPanel(card, removed);
      }
      if (removed.size) m.charts = m.charts.filter(c => !removed.has(c));
      m.remounting = false;
      if (!m.nearCards) syncChartData();
      if (remounts?.length && observer === lazyObserver) redrawMountedCharts(remounts);
    },
    { root: body, rootMargin: view.mode === "overview" ? "1400px" : m.nearCards ? "120px" : "400px" }
  );
  if (state.tab === "overview" && state.meta?.type === "eval") {
    renderEvalPane(body);
    if (scrollTop) body.scrollTop = scrollTop;
    return;
  }
  activeFilter = makeFilter(m.searches[state.tab].trim());
  if (!state.meta?.has_metrics && !m.byKey.size) {
    body.innerHTML = emptyState("no metrics yet");
    $(view.status).textContent = "";
    return;
  }
  if (view.mode === "overview") {
    m.overviewKeys = { explicit: new Set(), patterns: new Map() };
    $(view.status).textContent = "";
    const f = state.filter;
    if (!activeFilter) body.insertAdjacentHTML("beforeend", `<div class="ov-head"></div>`);
    for (const section of buildSections(state.meta)) {
      // the filter narrows the rollout sections; the run-level ones always show
      if (section.kind && !f.kinds[section.kind]) continue;
      if (f.env && section.kind && section.env !== f.env) continue;
      const { div, grid } = addSection(body, section.name);
      for (const panel of section.panels) {
        if (panel.split) {
          const keys = splitPanelKeys(panel);
          for (const key of keys) renderPanelCard(grid, { metric: key, tagAgent: keys.length > 1 });
        } else renderPanelCard(grid, panel);
      }
      if (!grid.children.length) {
        // a configured eval env stays visible before its first eval fires
        if (section.configured && !activeFilter) grid.innerHTML = `<div class="chart-empty">no data yet</div>`;
        else div.remove();
      } else applyPaneOrder(grid);
    }
    if (activeFilter && !body.children.length)
      body.innerHTML = emptyState("no keys match", "no overview panels match the filter");
    if (!activeFilter) updateTrainHead();
    // The first logged metrics may be far below a long list of pending
    // training environments. Always prime a handful of real charts.
    // Grab all first-frame widths from one observer delivery. Reading
    // clientWidth here forces layout and starts a second, smaller request
    // before the browser has told us which other plots are visible.
    let primed = 0;
    for (const entry of m.charts) {
      if (!entry.series.length) continue;
      if (++primed <= 5) entry.card.__prime = true;
      lazyObserver.observe(entry.card);
    }
    m.waitCharts = primed > 0;
    // The observer will mount every primed card. If that covers the
    // entire view, we already know the exact first request.
    if (primed && primed <= 5 && clientHeight && !document.hidden) {
      requested = true;
      requestPanelPoints(m.charts.filter(e => e.series.length).map(e => e.card));
    }
    if (scrollTop) body.scrollTop = scrollTop;
    return;
  }
  // all: one pane per key - flat lists a section per parent path, nested walks
  // the path segments as a tree of sections
  let keys;
  if (activeFilter && !m.sortedKeys) {
    // Sort only the matches on a narrow deep link. Broad searches
    // share the full sorted list with subsequent edits and resets.
    const matches = [];
    for (const key of m.byKey.keys()) {
      if (activeFilter.test(key)) matches.push(key);
      if (matches.length * 4 >= m.byKey.size) break;
    }
    if (matches.length * 4 < m.byKey.size) keys = matches.sort();
  }
  if (!keys) {
    const all = m.sortedKeys ??= [...m.byKey.keys()].sort();
    keys = activeFilter ? all.filter(key => activeFilter.test(key)) : all;
  }
  m.matched = keys.length;
  $(view.status).textContent = activeFilter ? `${keys.length} / ${m.byKey.size} keys` : "";
  if (!keys.length) {
    body.innerHTML = emptyState("no keys match", `0 of ${m.byKey.size} keys match the filter`);
    return;
  }
  m.grid = new MetricGrid(body, keys);
  // A short grid fits entirely in the viewport before the first
  // observer delivery. Taller grids still wait for intersections.
  if (m.waitCharts && m.grid.visible?.at(-1)?.bottom <= clientHeight && !document.hidden) {
    requested = true;
    requestPanelPoints(m.grid.content.querySelectorAll(".chart-card"));
  }
  if (scrollTop) {
    body.scrollTop = scrollTop;
    m.grid.paint();
  }
}

/* the latest value of a key with the first logged one as the base to read its change from */
function keyTrend(key) {
  const group = state.metrics.byKey.get(key);
  const points = (Array.isArray(group) ? group[0] : group)?.points;
  if (!points) return null;
  state.metrics.tiles.add(points);
  if (!points.size) return null;
  const end = points.size - 1;
  return { key, x: points.x[end], v: points.y[end], baseX: points.x[0], base: points.y[0] };
}

function keysMatching(regex) {
  return matchingKeys(state.metrics, regex);
}

/* the change from the base value beside a tile's headline, green when it moved the right way */
function deltaCorner(trend, fmt, { lowerIsBetter = false } = {}) {
  if (!trend || trend.baseX === trend.x || trend.base == null || trend.v == null) return "";
  const d = trend.v - trend.base;
  const tone = d === 0 ? "flat" : d > 0 !== lowerIsBetter ? "good" : "bad";
  const arrow = d > 0 ? "▲" : d < 0 ? "▼" : "•";
  return `<span class="tile-delta ${tone}" title="change since step ${trend.baseX}">${arrow} ${d > 0 ? "+" : ""}${fmt(d)}</span>`;
}

const fmtPct = (v) => (v == null || Number.isNaN(v) ? "n/a" : `${Math.round(v * 100)}%`);

/* the step bar: one cell per step shipped so far (click opens its batch), the rest
   to the configured horizon; an open-ended run has no rest, its bar just grows */
function trainProgressHtml() {
  const meta = state.meta;
  const step = currentStep();
  const total = meta.max_steps;
  const shown = step != null && total ? Math.min(step, total) : step;
  // Aggregated bars use only the count, even after millions of steps.
  const done = shown > EP_CELL_CAP ? { length: Math.floor(shown) } : Array.from({ length: shown ?? 0 }, (_, i) => ({ attrs: `data-step="${i + 1}" title="step ${i + 1} · click for its batch"` }));
  return progressHtml(blockBarHtml(done, [], total), shown ?? 0, total);
}

/* the headline tiles of a training run: the scores the filter keeps (reward per train
   env, avg@k per eval env, each against its base value), the failure rates of the
   shown scope, and the run's pace: the step time, or for SFT the samples and tokens processed, throughput and MFU */
function trainTiles() {
  const meta = state.meta;
  const f = state.filter;
  const tiles = [];
  const trendRows = (trend, fmt) =>
    trend ? rowTip(`latest · step ${trend.x}`, fmt(trend.v)) + (trend.baseX !== trend.x ? rowTip(`base · step ${trend.baseX}`, fmt(trend.base)) : "") : rowTip("latest", "no data yet");
  // one tile per matched key: with several agents in a scope the agent tells them apart
  const trendTiles = (regex, label, fmt, { cls = "", lowerIsBetter = false, delta = true, empty = false } = {}) => {
    const keys = keysMatching(regex);
    if (!keys.length && empty) tiles.push(tileHtml(label(null), "–", infoTipHtml(label(null), "no data yet", regex)));
    for (const key of keys) {
      const trend = keyTrend(key);
      const described = describeKey(key);
      const name = keys.length > 1 && described?.agent ? `${label(described)} · ${described.agent}` : label(described);
      const tip = infoTipHtml(name, described?.info ?? "", key, trendRows(trend, fmt));
      const tone = typeof cls === "function" ? cls(trend?.v ?? 0) : cls;
      tiles.push(tileHtml(name, fmt(trend?.v), tip, { cls: tone, corner: delta ? deltaCorner(trend, fmt, { lowerIsBetter }) : "" }));
    }
  };
  const envs = (meta.train_envs || []).filter((e) => !f.env || e === f.env);
  const evalEnvs = (meta.eval_envs || []).filter((e) => !f.env || e === f.env);
  if (meta.type === "sft") {
    trendTiles("loss/mean", () => "loss", fmtNum, { cls: " score", lowerIsBetter: true });
    trendTiles("val/loss|val/[^/]+/loss@[^/]+", () => "val loss", fmtNum, { cls: " score", lowerIsBetter: true });
  } else if (f.kinds.train) {
    // with several envs the aggregate is a section of its own, so its tile would only repeat them
    const scopes = envs.length ? envs.map((e) => [`train/${escRe(e)}`, e]) : [["train/agg", "train"]];
    for (const [scope, name] of scopes) trendTiles(`${scope}/effective/[^/]+/reward/mean`, () => `${name} reward`, fmtReward, { cls: " score" });
  }
  if (f.kinds.eval)
    for (const env of evalEnvs) trendTiles(`eval/${escRe(env)}/all/[^/]+/avg@\\d+`, (d) => `${env} ${d?.label ?? "avg@k"}`, fmtReward, { cls: " score", empty: true });
  if (meta.type !== "sft" && f.kinds.train) {
    const scope = f.env ? `train/${escRe(f.env)}` : (meta.train_envs || []).length > 1 ? "train/agg" : `train/${escRe(meta.train_envs?.[0] ?? "agg")}`;
    trendTiles(`${scope}/all/[^/]+/has_error/mean`, () => "error rate", fmtPct, { cls: rateClass, lowerIsBetter: true });
    trendTiles(`${scope}/effective/[^/]+/is_truncated/mean`, () => "truncation rate", fmtPct, { cls: rateClass, lowerIsBetter: true });
    trendTiles(`${scope}/all/[^/]+/is_timeout/mean`, () => "timeout rate", fmtPct, { cls: (rate) => (rate > 0 ? " rate-timeout" : ""), lowerIsBetter: true });
  }
  if (meta.type === "sft") {
    trendTiles("progress/num_samples", () => "total samples", fmtCompact, { delta: false });
    trendTiles("progress/num_tokens", () => "total tokens", fmtCompact, { delta: false });
    trendTiles("perf/throughput", () => "throughput", (v) => (v == null ? "n/a" : `${fmtCompact(Math.round(v))} tok/s`), { delta: false });
    trendTiles("perf/mfu", () => "MFU", (v) => (v == null ? "n/a" : `${fmtNum(v)}%`), { delta: false }); // logged in percent
  } else trendTiles("time/step", () => "step time", fmtDuration, { delta: false });
  return tiles;
}

/* new rows for known keys only redraw the charts; the step bar and tiles read the
   latest values, so they are rebuilt on their own (their hover cards join paneTips) */
function updateTrainHead() {
  const head = document.querySelector("#overview-body .ov-head");
  if (head) {
    // Keep the indices of chart tips stable, but reuse the suffix for new tiles.
    state.metrics.chartTips ??= paneTips.length;
    paneTips.length = state.metrics.chartTips;
    const previous = head.summary;
    const tiles = trainTiles();
    // Most of a large summary may be waiting for its first evaluation.
    // Keep unchanged tiles in place, with bounded markup and mutation costs.
    const step = currentStep(), total = state.meta.max_steps;
    head.summary = tiles.length >= 32 && tiles.reduce((n, html) => n + html.length, 0) <= 256 * 1024
      ? { tiles, step, total } : null;
    if (previous?.tiles.length === tiles.length) {
      const changed = [];
      for (let i = 0; i < tiles.length && changed.length <= 16; i++) {
        if (tiles[i] !== previous.tiles[i]) changed.push(i);
      }
      if (changed.length <= 16) {
        if (previous.step !== step || previous.total !== total) head.firstElementChild.outerHTML = trainProgressHtml();
        const grid = head.querySelector(".sum-grid");
        for (const i of changed) grid.children[i].outerHTML = tiles[i];
        return;
      }
    }
    const summary = tiles.length ? `<div class="eval-sec"><div class="eval-sec-title">summary</div><div class="stat-grid sum-grid">${tiles.join("")}</div></div>` : "";
    head.innerHTML = trainProgressHtml() + summary;
  }
}

/* a step cell on the overview opens the batch shipped at that step */
async function openStep(step) {
  const t = state.traces;
  t.mode = "step";
  t.step = step;
  t.bin = null;
  savePrefs();
  await activateTab("traces", true);
}

async function initMetrics() {
  state.metrics.loaded = true;
  await fetchMetrics();
}

/* ----------------------------------------------------------------- config */


/* Only the selected attempt owns a cache and active requests. A later
   switch must never display an earlier run's command or document. */
function runConfig(fmt, preview = null) {
  return {
    loaded: false, attempt: "latest", latestAttempt: null, attempts: [],
    files: [], file: null, fmt, commandText: "", cache: new Map(), preview,
  };
}

function cancelConfig() {
  stopConfigView(state.config);
  state.config.request?.abort();
  state.config.document?.abort();
}

function configError(error, retry) {
  $("#config-view").innerHTML = emptyState("could not load config", esc(error.message)) +
    `<button class="btn" data-retry-config="${retry}">retry</button>`;
}

async function fetchConfigText(file, signal) {
  const config = state.config;
  if (config.cache.has(file)) return config.cache.get(file);
  // Pin the manifest's actual attempt even if the latest link moves.
  const attempt = config.number ?? config.attempt;
  const url = `api/runs/${encodeURIComponent(state.run)}/config/content?file=${encodeURIComponent(file)}&attempt=${encodeURIComponent(attempt)}`;
  const text = await readViewBody(url, signal, "text").catch(error => {
    if (error.status) throw new Error(`${file}: ${error.status}`);
    throw error;
  });
  if (!signal.aborted && text.length <= 2 ** 20) config.cache.set(file, text);
  return text;
}

async function loadConfig() {
  const config = state.config;
  config.document?.abort();
  stopConfigView(config);
  const {signal} = config.document = new AbortController();
  config.text = null;
  $("#config-hits").textContent = "";
  if (!config.cache.has(config.file)) $("#config-view").textContent = "loading…";
  try {
    const text = await fetchConfigText(config.file, signal);
    if (signal.aborted) return;
    config.text = text;
    await applyConfigSearch();
  } catch (error) {
    if (!signal.aborted) configError(error, "document");
  } finally {
    if (config.document?.signal === signal) config.document = null;
  }
}

/* TOML = launch config, JSON = resolved dumps */
function configFileFor(fmt) {
  const files = state.config.files || [];
  if (fmt === "toml") return files.find((f) => f.endsWith(".toml"));
  if (fmt === "json") return files.find((f) => f === "resolved");
  return files.find((f) => f === "command.txt");
}

function renderConfigFormat() {
  for (const btn of document.querySelectorAll("#config-format button")) {
    btn.disabled = !configFileFor(btn.dataset.fmt);
    btn.classList.toggle("active", btn.dataset.fmt === state.config.fmt);
  }
}

function renderConfigAttempts() {
  const config = state.config;
  const latest = config.latestAttempt == null ? "latest" : `latest (attempt ${config.latestAttempt})`;
  const select = $("#config-attempt-select");
  // Reusing the list avoids rebuilding every option when only the
  // selection changes or a single attempt has been appended.
  const old = select.attempts;
  const append = old && select.length === old.length + 1 && old.length <= config.attempts.length &&
    old.every((a, i) => a === config.attempts[i]);
  const start = append ? old.length : 0;
  const html = config.attempts.slice(start).map(a => `<option value="${a}">attempt ${a}</option>`).join("");
  if (append) {
    if (html) select.insertAdjacentHTML("beforeend", html);
    if (select.options[0].textContent !== latest) select.options[0].textContent = latest;
  } else replaceOptions(select, `<option value="latest">${latest}</option>` + html);
  select.attempts = config.attempts;
  select.selectedIndex = config.attempts.lastIndexOf(Number(config.attempt)) + 1;
  const wrap = select.closest(".dd-wrap");
  if (wrap && !wrap.querySelector(".dd-menu").hidden) rebuildSelectMenu(wrap);
  syncDressedSelects();
}

function renderConfigCommand() {
  const command = state.config.commandText.trimEnd();
  $("#config-command").classList.toggle("empty", !command);
  $("#config-command-text").textContent = command || "command unavailable for this attempt";
  $("#config-command-copy").disabled = !command;
}

async function loadConfigCommand(config, signal) {
  const file = configFileFor("command");
  if (!file) return;
  try {
    const text = await fetchConfigText(file, signal);
    if (signal.aborted) return;
    try {
      config.commandText = JSON.stringify(JSON.parse(text), null, 2);
    } catch {
      config.commandText = text;
    }
    renderConfigCommand();
  } catch (error) {
    if (signal.aborted) return;
    $("#config-command-text").textContent = "command unavailable for this attempt";
    console.warn("could not read launch command", error);
  }
}

async function loadConfigAttempt() {
  const config = state.config;
  cancelConfig();
  const {signal} = config.request = new AbortController();
  config.commandText = "";
  config.file = null;
  config.files = [];
  config.text = null;
  config.cache.clear();
  renderConfigFormat();
  renderConfigCommand();
  $("#config-hits").textContent = "";
  $("#config-view").textContent = "loading…";
  try {
    const data = config.preview || await readView(
      `/api/runs/${encodeURIComponent(state.run)}/configs?attempt=${encodeURIComponent(config.attempt)}&preview=true`, signal
    );
    if (signal.aborted) return;
    config.preview = null;
    config.number = data.attempt;
    if (config.attempt === "latest") config.latestAttempt = data.attempt;
    config.attempts = data.attempts;
    config.files = data.files;
    config.cache = new Map(Object.entries(data.content ?? {}));
    renderConfigAttempts();
    const command = loadConfigCommand(config, signal);
    if (!configFileFor("toml") && !configFileFor("json")) {
      $("#config-view").innerHTML = emptyState("no configs", "this attempt has no config files");
      return await command;
    }
    if (!configFileFor(config.fmt)) config.fmt = configFileFor("toml") ? "toml" : "json";
    config.file = configFileFor(config.fmt);
    renderConfigFormat();
    await Promise.all([loadConfig(), command]);
  } catch (error) {
    if (!signal.aborted) configError(error, "attempt");
  } finally {
    if (config.request?.signal === signal) config.request = null;
  }
}

async function initConfig() {
  state.config.loaded = true;
  await loadConfigAttempt();
}

/* ------------------------------------------------------------------- logs */

const LEVEL_RANK = { DEBUG: 0, INFO: 1, SUCCESS: 1, WARNING: 2, ERROR: 3, CRITICAL: 3 };

function ansiToHtml(raw, write) {
  if (!write && !raw.includes("\x1b[")) return esc(raw);
  let out = "", bold = false, dim = false, fg = null, idx = 0, match;
  const re = /\x1b\[([0-9;]*)m/g;
  const flush = (text) => {
    if (!text) return;
    let cls = bold ? "a-bold" : "";
    if (dim) cls += cls ? " a-dim" : "a-dim";
    if (fg) cls += (cls ? " fg" : "fg") + fg;
    if (write) return write(text, cls);
    out += cls ? `<span class="${cls}">${esc(text)}</span>` : esc(text);
  };
  while ((match = re.exec(raw))) {
    flush(raw.slice(idx, match.index));
    idx = re.lastIndex;
    // Empty parameters reset the style. Parse in place so even a very
    // long control sequence never allocates an array of parameters.
    const params = match[1];
    let code = 0;
    for (let i = 0; i <= params.length; i++) {
      if (i < params.length && params[i] !== ";") {
        code = code * 10 + (params.charCodeAt(i) - 48);
        continue;
      }
      if (code === 0) { bold = dim = false; fg = null; }
      else if (code === 1) bold = true;
      else if (code === 2) dim = true;
      else if (code === 22) bold = dim = false;
      else if ((code >= 30 && code <= 37) || (code >= 90 && code <= 97)) fg = code;
      else if (code === 39) fg = null;
      code = 0;
    }
  }
  flush(raw.slice(idx));
  return out;
}

const BASE_LOG_PANES = [
  { comp: "trainer", title: "trainer", match: (f) => f.component === "trainer" },
  { comp: "orch", title: "orchestrator", match: (f) => f.component === "orch" },
  { comp: "infer", title: "inference", match: (f) => f.component === "infer" },
  { comp: "eval", title: "eval", match: (f) => f.component === "eval" },
  { comp: "envs", title: "all envs", match: (f) => f.component.startsWith("env:"), merged: true },
];

/* the panes this run can show: the fixed components plus one pane per env worker pool
   (`env:<name>`), so a single env's log can be read on its own; "all envs" merges
   them all and is the default, the per-env panes are opted into */
function logPanes() {
  const logs = state.logs;
  if (logs.groupedFiles === logs.files) return logs.panes;
  const panes = BASE_LOG_PANES.map(p => ({ ...p, files: logs.files.filter(p.match) }));
  const envs = new Map();
  for (const f of logs.files) {
    if (!f.component.startsWith("env:")) continue;
    if (!envs.has(f.component))
      envs.set(f.component, { comp: f.component, title: f.label ?? f.component.slice(4), env: true, files: [] });
    envs.get(f.component).files.push(f);
  }
  logs.groupedFiles = logs.files;
  return logs.panes = panes.concat([...envs.values()]);
}

function paneEnabled(pane) {
  const components = state.logs.components;
  if (components) return components.has(pane.comp);
  return !pane.env; // per-env panes are opt-in
}

function paneSelectedIds(pane) {
  if (pane.merged) return pane.files.map((f) => f.id);
  const id = state.logs.paneFile[pane.comp];
  if (pane.comp === "infer" && id === "__router__") {
    // virtual selection: router lines live inside the single-node inference.log
    const master = pane.files.find((f) => f.master);
    return master ? [master.id] : [];
  }
  return id ? [id] : [];
}

function allSelectedIds() {
  const ids = new Set();
  for (const pane of enabledPanes()) for (const id of paneSelectedIds(pane)) ids.add(id);
  return ids;
}

function enabledPanes() {
  return logPanes().filter((p) => p.files.length && paneEnabled(p));
}

function renderLogCompMenu() {
  const available = logPanes().filter((p) => p.files.length);
  const menu = $("#log-comp-menu");
  menu.innerHTML = available
    .map(
      (p) =>
        `<label class="file-item${p.env ? " sub" : ""}"><input type="checkbox" data-comp="${esc(p.comp)}"` +
        `${paneEnabled(p) ? " checked" : ""}><span>${esc(p.title)}</span></label>`
    )
    .join("");
  const enabled = enabledPanes().length;
  const fixed = available.filter((p) => !p.env).length;
  $("#log-comp-btn").textContent = enabled === fixed ? "components" : `components (${enabled})`;
  $("#log-comp-btn").classList.toggle("active", enabled !== fixed);
}

function dressLogPaneSelects() {
  for (const select of dressedSelects) if (!select.isConnected) dressedSelects.delete(select);
  document.querySelectorAll("#log-panes select.lp-file").forEach(dressSelect);
}

function renderLogPanes() {
  const logs = state.logs;
  const latest = logs.latestAttempt == null ? "latest" : `latest (attempt ${logs.latestAttempt})`;
  $("#attempt-select").innerHTML =
    `<option value="latest" ${logs.attempt === "latest" ? "selected" : ""}>${latest}</option>` +
    logs.attempts
      .map((a) => `<option value="${a}" ${String(a) === String(logs.attempt) ? "selected" : ""}>attempt ${a}</option>`)
      .join("");
  renderLogCompMenu();
  const container = $("#log-panes");
  container.innerHTML = "";
  const panes = enabledPanes();
  // pick default files for every enabled component (used by both views)
  for (const pane of panes) {
    const files = pane.files;
    const isVirtual = pane.comp === "infer" && logs.paneFile[pane.comp] === "__router__";
    if (!pane.merged && !isVirtual && !files.some((f) => f.id === logs.paneFile[pane.comp]))
      logs.paneFile[pane.comp] = (files.find((f) => f.master) ?? files[0]).id;
  }
  if (logs.maximized && !panes.some(p => p.comp === logs.maximized)) logs.maximized = null;
  if (!panes.length) {
    container.classList.remove("maxed");
    container.innerHTML = emptyState("no log files", "this run has no logs or every component is toggled off");
    return;
  }
  if (logs.view === "merge") {
    container.classList.remove("maxed");
    const el = document.createElement("div");
    el.className = "log-pane merged";
    el.dataset.comp = "__merged__";
    el.innerHTML =
      `<div class="log-pane-head"><span class="lp-title">${panes.map((p) => esc(p.title)).join(" \u00b7 ")}</span>` +
      `<span class="lp-count"></span><div class="spacer"></div></div>` +
      `<div class="log-pane-stream"></div>`;
    container.appendChild(el);
    return;
  }
  container.classList.toggle("maxed", !!logs.maximized);
  for (const pane of panes) {
    const files = pane.files;
    const el = document.createElement("div");
    el.className = `log-pane${logs.maximized === pane.comp ? " maximized" : ""}`;
    el.dataset.comp = pane.comp;
    el.innerHTML =
      `<div class="log-pane-head"><span class="lp-title">${esc(pane.title)}</span>` +
      (pane.merged
        ? `<span class="lp-count muted">${files.length} file${files.length === 1 ? "" : "s"} merged</span>`
        : `<select class="lp-file">${files
            .map((f) => `<option value="${esc(f.id)}"${f.id === logs.paneFile[pane.comp] ? " selected" : ""}>${esc(f.label)}</option>`)
            .join("")}${
            pane.comp === "infer" && files.some((f) => f.master)
              ? `<option value="__router__"${logs.paneFile.infer === "__router__" ? " selected" : ""}>router</option>`
              : ""
          }</select>`) +
      `<span class="lp-count"></span><div class="spacer"></div>` +
      `<button class="btn lp-max" title="${logs.maximized === pane.comp ? "restore" : "maximize"}">${logs.maximized === pane.comp ? "\u2921" : "\u2922"}</button></div>` +
      `<div class="log-pane-stream"></div>`;
    container.appendChild(el);
  }
}

function compName(component) {
  if (component.startsWith("env:")) return component.slice(4);
  return BASE_LOG_PANES.find((p) => p.comp === component)?.title ?? component;
}

async function renderLogPane({ el, badge, panes }, logs, query, current, unpacked) {
  const multi = badge || (panes.length && paneSelectedIds(panes[0]).length > 1);
  const { shown, count } = selectLogRows(panes, multi, query, LEVEL_RANK[logs.level] ?? 0);
  await paintLogRows(el.querySelector(".log-pane-stream"), shown, badge, current, unpacked);
  if (current()) el.querySelector(".lp-count:not(.muted)").textContent = `${fmtCompact(count)} lines`;
}

async function renderLogGroup(changed, unpacked) {
  const logs = state.logs;
  if (logs.needsFull) { changed = null; logs.needsFull = false; }
  if (logs.render) {
    // The new render also owns any panes the previous one had yet to draw.
    logs.render.abort();
    changed = null;
  }
  const request = logs.render = new AbortController();
  const { signal } = request;
  const current = () => !signal.aborted && logs === state.logs;
  const query = $("#log-search").value.trim();
  const views = [];
  for (const el of document.querySelectorAll("#log-panes .log-pane")) {
    const comp = el.dataset.comp;
    if (logs.view !== "merge" && logs.maximized && logs.maximized !== comp) continue;
    const badge = comp === "__merged__";
    const panes = badge ? enabledPanes() : logPanes().filter(p => p.comp === comp);
    if (!changed || panes.some(p => paneSelectedIds(p).some(id => changed.has(id))))
      views.push({ el, badge, panes });
  }
  try {
    if (query) await searchLogBlocks(views.flatMap(v => v.panes), query, signal, unpacked ??= new Map());
    if (current()) await Promise.all(views.map(view => renderLogPane(view, logs, query, current, unpacked)));
  } catch (err) {
    if (current()) console.warn("could not render logs", err);
  } finally {
    if (logs.render === request) logs.render = null;
  }
}

function renderAllLogPanes() {
  return renderLogGroup(null);
}

async function loadLogfiles() {
  const logs = state.logs;
  const {signal} = logs.request;
  const path = "api/runs/" + encodeURIComponent(state.run) + "/logfiles?attempt=" + encodeURIComponent(logs.attempt);
  const initial = !logs.components;
  const url = initial ? path + "&initial=true&pack=" + (typeof DecompressionStream === "function") : path;
  const page = initial && decodeLogPage(new Uint8Array(await readViewBody(url, signal, "arrayBuffer")));
  const data = page ? page.listing : await readView(url, signal);
  if (logs !== state.logs || signal.aborted) return;
  if (page?.count) logs.initialPage = page;
  logs.attempts = data.attempts;
  if (logs.attempt === "latest") logs.latestAttempt = data.attempt;
  logs.files = data.files;
  logs.byId = new Map(data.files.map(f => [f.id, f]));
  logs.listed = true;
  renderLogPanes();
  dressLogPaneSelects();
}

async function initLogs() {
  state.logs.loaded = true;
  await pollLogs();
}

/* ----------------------------------------------------------------- traces */

// The table and live list can outlive their tab. A stalled read must
// not keep the next visit, or the dashboard's poll loop, waiting for it.
async function readTracePage(traces, path, stream = false) {
  const controller = new AbortController();
  const pending = traces.reads ??= new Set();
  pending.add(controller);
  try {
    if (stream) return await readViewBody(path, controller.signal, "json");
    return await readView(path, controller.signal);
  } catch (err) {
    if (!controller.signal.aborted && err.status !== 404) traces.retryReads = true;
    throw err;
  } finally {
    pending.delete(controller);
  }
}

function cancelTraceReads() {
  const traces = state.traces;
  if (!traces.reads?.size) return;
  for (const controller of traces.reads) controller.abort();
  traces.reads.clear();
  traces.fetching = traces.liveInflight = traces.paging = false;
  traces.histRequest = traces.preview = null;
  traces.episodeRequest = null;
  traces.retryReads = true;
}

// Keep the server's step ranges compact. Arrow keys search their numeric
// bounds, while the bar and its click targets use positions across gaps.
function rolloutSteps(data = {}) {
  const rows = Array.isArray(data?.ranges) ? data.ranges : Array.isArray(data?.steps) ? data.steps : [];
  // Even a fully fragmented run only needs two bounds and the eval marker per range.
  const starts = new Float64Array(rows.length);
  const ends = new Float64Array(rows.length);
  const evals = new Uint8Array(rows.length);
  let length = 0, size = 0, previous = -Infinity;
  for (const row of rows) {
    const [start, count, kinds] = Array.isArray(row) ? row : [row?.step, 1, row?.kinds];
    if (!Number.isInteger(start) || !Number.isSafeInteger(count) || count < 1 || !Number.isSafeInteger(length + count))
      continue;
    const last = start + (count - 1);
    // Only singletons can fall outside the browser's exact integer range.
    if (count > 1 && (start < -(2 ** 53) || last >= 2 ** 53)) continue;
    if (start < previous) continue;
    previous = last;
    length += count;
    starts[size] = start;
    ends[size] = length;
    evals[size] = Array.isArray(kinds) && kinds.includes("eval");
    size++;
  }
  const offset = r => r ? ends[r - 1] : 0;
  function locate(value, byStep) {
    let lo = 0, hi = size;
    while (lo < hi) {
      const mid = lo + ((hi - lo) >>> 1);
      const end = byStep ? starts[mid] + (ends[mid] - offset(mid) - 1) : ends[mid] - 1;
      if (value > end) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }
  function get(i) {
    if (!Number.isInteger(i) || i < 0 || i >= length) return;
    const r = locate(i, false);
    return {step: starts[r] + (i - offset(r)), hasEval: !!evals[r]};
  }
  function index(step) {
    if (!Number.isInteger(step)) return -1;
    const r = locate(step, true);
    return r < size && step >= starts[r] ? offset(r) + (step - starts[r]) : -1;
  }

  // Build up to 240 targets once. A click selects the last step in its cell.
  const perCell = Math.max(1, Math.ceil(length / 240));
  const cells = [];
  for (let first = 0; first < length; first += perCell) {
    const last = Math.min(first + perCell, length) - 1;
    let r = locate(first, false);
    while (ends[r] <= last && !evals[r]) r++;
    const hasEval = !!evals[r];
    const title = first === last ? `step ${get(first).step}` : `steps ${get(first).step}–${get(last).step}`;
    cells.push(
      `<span class="sb-cell${hasEval ? " eval" : ""}" data-i="${last}"` +
        ` title="${title}${hasEval ? " · eval" : ""}"></span>`
    );
  }
  if (!cells.length) cells.push(`<span class="sb-cell placeholder"></span>`);
  return {length, get, index, last: get(length - 1), perCell, blocks: cells.join("")};
}

async function loadRollouts() {
  const traces = state.traces;
  const request = traces.fetching;
  const previousStep = traces.step;
  const previousTarget = traces.steps.last;
  const wasFollowing = traces.step == null || traces.step === previousTarget?.step;
  const version = traces.stepEtag ? "&etag=" + encodeURIComponent(traces.stepEtag) : "";
  const path = `/api/runs/${encodeURIComponent(state.run)}/rollouts?compact=true${version}`;
  const data = await readTracePage(traces, path, true);
  if (traces !== state.traces || traces.fetching !== request) return;
  if (!data?.unchanged) {
    traces.steps = rolloutSteps(data);
    traces.stepEtag = data?.etag;
  }
  const target = traces.steps.last;
  setHeaderStep(target?.step ?? null);
  // Follow new work while the user is on the latest preferred step. Keep a
  // manually selected historical step stable, especially while its modal is open.
  if (target && wasFollowing && traces.step === previousStep && $("#trace-modal").hidden) traces.step = target.step;
  clampStep();
  if (pendingHighlight && pendingHighlight.line === currentLine && pendingHighlight.step === previousStep)
    pendingHighlight.step = traces.step;
  renderStepControl();
  if (!$("#trace-modal").hidden && traces.pageStep === traces.step) renderModalStep();
}

/* a step is only meaningful once a cohort shipped at it; the latest stands in for
   one that has not */
function clampStep() {
  const traces = state.traces;
  const steps = traces.steps;
  if (traces.mode === "step" && steps.index(traces.step) < 0) traces.step = steps.last?.step ?? null;
}

function renderStepControl() {
  const traces = state.traces;
  const steps = traces.steps;
  const step = Number.isInteger(traces.step) ? traces.step : null;
  const idx = steps.index(step);
  const hasEval = steps.get(idx)?.hasEval;
  const bar = $("#step-blocks");
  if (traces.stepBlocks !== steps.blocks) {
    traces.stepBlocks = bar.innerHTML = steps.blocks;
    traces.activeCell = -1;
  }
  const selected = Math.floor(idx / steps.perCell);
  const previous = traces.activeCell;
  for (let i = Math.min(previous, selected) + 1; i <= Math.max(previous, selected); i++)
    bar.children[i].classList.toggle("on", i <= selected);
  traces.activeCell = selected;
  const signature = `${idx}|${step}|${steps.length}|${steps.last?.step}|${hasEval}`;
  if (signature === traces.stepControlSignature) return;
  traces.stepControlSignature = signature;
  $("#step-prev").disabled = idx <= 0;
  $("#step-next").disabled = idx < 0 || idx >= steps.length - 1;
  $("#step-label").innerHTML =
    step == null
      ? `<span class="muted">no steps yet</span>`
      : `step ${step}${steps.length > 1 ? `<span class="muted">/${steps.last.step}</span>` : ""}` +
        (hasEval ? ' <span class="eval-dot" title="eval rollouts"></span>' : "");
}

function selectStepByIndex(index) {
  const step = state.traces.steps.get(index);
  if (!step || step.step === state.traces.step) return;
  state.traces.step = step.step;
  clampStep();
  renderStepControl();
  loadEpisodes();
}

// the table chrome stays in place; the message renders as a spanning row so
// arriving traces cause no layout shift
function showTraceEmpty(title, detail) {
  state.traces.tableWindow = state.traces.tableHtml = null;
  $("#episode-table tbody").innerHTML = `<tr class="empty"><td colspan="11">${emptyState(title, detail)}</td></tr>`;
}

/* the live rows arrive by their own poll, so the filter the server applied to the
   table is applied to them here: kind and env, and an outcome that is still open */
function liveMatches(r) {
  const f = state.filter;
  const kind = activeKind();
  return (!kind || r.kind === kind) && (!f.env || r.env === f.env) && activeOutcome() == null;
}

function liveRows() {
  const t = state.traces;
  const { env } = state.filter;
  const kind = activeKind(), outcome = activeOutcome();
  const cache = t.matching;
  if (cache && cache.source === t.live && cache.env === env && cache.kind === kind && cache.outcome === outcome)
    return cache.rows;
  const rows = outcome == null ? newestLiveRows(t.live || [], kind, env) : [];
  t.matching = { source: t.live, env, kind, outcome, rows };
  return rows;
}

// LiveTable emits ascending dispatch times. Walk backwards by timestamp
// group so equal times keep the server's pending-first order.
function newestLiveRows(source, kind, env) {
  const rows = kind || env ? [] : new Array(source.length);
  let count = 0;
  for (let end = source.length; end > 0;) {
    let i = end - 1;
    const time = source[i].started ?? 0;
    while (i > 0 && (source[i - 1].started ?? 0) === time) i--;
    if (typeof time !== "number" || (i > 0 && (source[i - 1].started ?? 0) > time))
      return source.filter(liveMatches).sort(newestFirst);
    for (let j = i; j < end; j++) {
      const row = source[j];
      if ((!kind || row.kind === kind) && (!env || row.env === env)) rows[count++] = row;
    }
    end = i;
  }
  return rows;
}

function newestFirst(a, b) {
  return (b.started ?? 0) - (a.started ?? 0);
}

function traceStatusText(total) {
  const live = liveRows().length;
  const parts = [];
  if (live && state.filter.status.live) parts.push(`${live} live`);
  if (state.traces.livePartial && state.filter.status.live && state.traces.mode === "stream") parts.push("loading live traces…");
  if (state.filter.status.done) {
    const n = total ?? state.traces.total ?? 0;
    parts.push(`${fmtCompact(n)} completed episode${n === 1 ? "" : "s"}`);
  }
  return parts.join(" · ");
}

const PAGE = 128;

/* both kinds on means no filter; exactly one narrows to it. Turning both off would
   only ever show nothing, so the last one on stays on. */
function activeKind() {
  const { train, eval: ev } = state.filter.kinds;
  return train && ev ? "" : train ? "train" : ev ? "eval" : "";
}

/* the outcome the filter narrows to: true for clean episodes, false for errored, null for every one */
function activeOutcome() {
  const { ok, error } = state.filter.outcome;
  return ok && error ? null : ok;
}

function traceSort() {
  return state.traces.sorts[state.traces.mode] ?? DEFAULT_SORTS[state.traces.mode];
}

function traceQuery(extra = {}) {
  const t = state.traces;
  const [sort, order] = traceSort().split(":");
  const qs = new URLSearchParams({ sort, order });
  const kind = activeKind();
  if (kind) qs.set("kind", kind);
  const outcome = activeOutcome();
  if (outcome != null) qs.set("ok", outcome);
  if (state.filter.env) qs.set("env", state.filter.env);
  if (t.mode === "step" && t.step != null) qs.set("step", t.step);
  if (t.bin) {
    qs.set("start", t.bin[0]);
    qs.set("end", t.bin[1]);
  }
  for (const [key, value] of Object.entries(extra)) qs.set(key, value);
  return qs;
}

function traceFiltered() {
  return !!(activeFilters() || state.traces.bin);
}

/* how many of the shared filter's controls narrow anything */
function activeFilters() {
  const f = state.filter;
  return [f.env, activeKind(), activeOutcome() != null, !(f.status.live && f.status.done)].filter(Boolean).length;
}

/* what a loaded table answers to: the run and the exact query that produced it, so
   the query itself decides whether a load continues the table or replaces it */
function traceKey() {
  return `${activeRun()}|${state.traces.mode}|${traceQuery()}`;
}

function addTraceIds(ids, episodes) {
  for (const ep of episodes) for (const id of ep.trace_ids || []) ids.add(id);
}

function setTracePage(t, episodes, append = false) {
  // Pinned pages extend the same snapshot. Touch only the arriving rows.
  if (append) {
    t.episodes.push(...episodes);
    if (t.loadedTraces) addTraceIds(t.loadedTraces, episodes);
    // A newly finished row may hide a duplicate in the live prefix.
    const cache = t.tableRows;
    if (cache?.episodes === t.episodes && !cache.live.some(r => t.loadedTraces.has(r.trace)))
      cache.length += episodes.length;
    else t.tableRows = null;
  } else {
    t.pageStep = t.step;
    t.episodes = episodes;
    t.loadedTraces = t.tableRows = null;
  }
  t.sidebar = null;
}

/* the table holds one page at a time and grows as the reader scrolls, so a run of
   any length costs the same to open */
async function loadEpisodes({ append = false, poll = false } = {}) {
  const traces = state.traces;
  syncFilterControls();
  if (traces.mode === "step" && traces.step == null) {
    setTracePage(traces, []);
    traces.total = 0;
    traces.etag = traces.key = null;
    $("#trace-status").textContent = "";
    showTraceEmpty("no shipped batches yet");
    return;
  }
  const key = traceKey();
  // A background poll must not supersede navigation or a requested next page.
  if (poll && traces.episodeRequest?.key === key) return;
  const fresh = !append || traces.key !== key;
  if (fresh) traces.paging = false;
  const offset = fresh ? 0 : traces.episodes.length;
  if (!fresh && offset >= traces.total) return;
  const request = traces.episodeRequest = { key };
  const obsolete = () => state.traces !== traces || traceKey() !== key || request !== traces.episodeRequest;
  // a later page is pinned to the stream length the first page saw, so a live run
  // growing at the head cannot shift what the offset addresses
  const qs = traceQuery(fresh ? { offset, limit: PAGE } : { offset, limit: PAGE, upto: traces.lines });
  // The tag covers both the episode index and every producer.
  if (fresh && traces.key === key && traces.etag && !append) qs.set("etag", traces.etag);
  if (!traces.key && !append) {
    qs.set("preview", "true");
    const linked = traces.linkProbe?.trace;
    if (linked && linked.length <= 1024 && new URLSearchParams({ preview_trace: linked }).toString().length <= 1024)
      qs.set("preview_trace", linked);
  }
  const url = `/api/runs/${encodeURIComponent(state.run)}/episodes?`;
  let data, previewed = false;
  try {
    data = await readTracePage(traces, url + qs);
    if (data.preview && !obsolete()) {
      previewed = true;
      setTracePage(traces, data.episodes);
      $("#trace-status").textContent = "loading cohorts…";
      renderEpisodeRows(true);
      qs.delete("preview");
      const path = `/api/runs/${encodeURIComponent(activeRun())}/episodes?${qs}`;
      const ready = traces.preview = readTracePage(traces, path);
      traces.followLink?.();
      try {
        data = await ready;
      } finally {
        if (traces.preview === ready) {
          traces.preview = null;
          if (state.traces === traces && currentEpisode?.pendingInfo && episodeController)
            finishEpisodeInfo(currentEpisode, currentLine, episodeController.signal);
        }
      }
    }
  } catch (err) {
    if (obsolete()) return;
    if (err.status !== 404) {
      console.warn("could not load episodes", err);
      $("#trace-status").textContent = "could not load episodes";
      return false;
    }
    // no finished stream yet: the live rollouts (if any) are the whole table
    setTracePage(traces, []);
    traces.total = 0;
    traces.etag = traces.key = traces.hist = null;
    $("#trace-status").textContent = traceStatusText(0);
    renderEpisodeRows(fresh);
    syncTraceChart();
    return true;
  } finally {
    request.key = null;
  }
  if (obsolete()) return;
  if (data.unchanged) return true;
  // A live run answers every poll with a new first page. Rebuilding from it would
  // drop the pages a reader has scrolled through and send them back to the top, so
  // while they are scrolled only the count moves. The etag is deliberately left
  // behind: the next poll after they return to the top refreshes for real.
  if (poll && !append && traces.key === key && (
    $("#episode-table-wrap").scrollTop > 0 ||
    (!currentLive && !$("#trace-modal").hidden && $("#tm-list").scrollTop > 0)
  )) {
    $("#trace-status").textContent = traceStatusText(data.total);
    return;
  }
  traces.key = key;
  traces.total = data.total;
  traces.runKinds = data.kinds;
  traces.envs = data.envs;
  if (fresh) {
    // Pinned later pages may already carry the next stream version.
    // Only the head can acknowledge that it displayed those new rows.
    traces.etag = data.etag;
    traces.lines = data.lines;
  }
  setTracePage(traces, data.episodes, !fresh);
  traces.followLink?.(data.linked);
  syncFilterControls();
  if (!data.total) {
    $("#trace-status").textContent = traceStatusText(0);
    renderEpisodeRows(fresh); // live rollouts, or the empty state
    return true;
  }
  renderEpisodeRows(fresh && !previewed);
  if (!$("#trace-modal").hidden) renderRolloutWindow();
  // the count is the run's, not the page's: a later page reports the pinned snapshot
  if (fresh) $("#trace-status").textContent = traceStatusText(data.total);
  return true;
}

function episodeCount(n) {
  return `${fmtCompact(n)} episode${n === 1 ? "" : "s"}`;
}

function loadMoreEpisodes() {
  const traces = state.traces;
  if (traces.episodes.length >= traces.total) return;
  const key = traceKey();
  if (traces.key !== key) return;
  if (traces.paging?.key === key) return traces.paging.promise;
  const paging = traces.paging = { key };
  return paging.promise = loadEpisodes({ append: true }).finally(() => {
    if (traces.paging === paging) traces.paging = false;
  });
}

/* episodes finished per time bin: the stream's shape, and the thing you click to
   narrow the table to a moment */
async function loadHistogram() {
  const traces = state.traces;
  if (traces.mode !== "stream") return;
  const qs = traceQuery();
  qs.delete("start");
  qs.delete("end");
  qs.delete("sort");
  qs.delete("order");
  traces.histRequest = qs;
  let data;
  try {
    data = await readTracePage(traces, `/api/runs/${encodeURIComponent(state.run)}/episodes/histogram?${qs}`);
  } catch {
    return;
  }
  if (state.traces !== traces || traces.mode !== "stream" || traces.histRequest !== qs) return;
  traces.hist = data;
  renderHistogram();
}

/* the chart belongs to the stream, and only once there is something to plot: an
   empty frame reads as a broken chart rather than an empty run */
function syncTraceChart() {
  const t = state.traces;
  $("#trace-chart").hidden = t.mode !== "stream" || !t.hist?.bins?.length;
}

const HIST_H = 148;
const HIST_BAR_MAX = 46;

function renderHistogram() {
  const data = state.traces.hist;
  const host = $("#trace-hist");
  // unhide before measuring: a hidden host measures 0, and a chart drawn to a guessed
  // width would keep it for the life of the page
  syncTraceChart();
  if (!data || !data.bins.length) return;
  if (!host.clientWidth) return; // not laid out yet - the observer redraws once it is
  const width = Math.max(320, host.clientWidth);
  state.traces.histWidth = width;
  const bins = data.bins;
  const max = Math.max(...bins.map((b) => b[1]), 1);
  // real pixels, and the plot always spans the width; capping the bar itself is
  // what keeps a two-bar series from becoming two slabs
  const padL = 46, padR = 8, padB = 20, padT = 12;
  const plot = width - padL - padR;
  const slot = plot / bins.length;
  const barW = Math.max(1, Math.min(slot - Math.min(3, slot * 0.25), HIST_BAR_MAX));
  const scale = (count) => (count / max) * (HIST_H - padB - padT);
  const selected = state.traces.bin;
  const bars = bins
    .map(([t, count], i) => {
      const h = scale(count);
      const on = selected && t >= selected[0] && t < selected[1];
      return (
        `<rect class="hbar${on ? " on" : ""}" x="${(padL + i * slot + (slot - barW) / 2).toFixed(2)}" ` +
        `y="${(HIST_H - padB - h).toFixed(2)}" width="${barW.toFixed(2)}" height="${Math.max(h, count ? 1 : 0).toFixed(2)}" ` +
        `data-t="${t}" data-count="${count}"></rect>`
      );
    })
    .join("");
  const grid = [0, max / 2, max]
    .map((v) => {
      const y = HIST_H - padB - scale(v);
      return (
        `<line class="hgrid" x1="${padL}" y1="${y.toFixed(2)}" x2="${(padL + plot).toFixed(2)}" y2="${y.toFixed(2)}"></line>` +
        `<text class="hax hval" x="${padL - 8}" y="${(y + 3).toFixed(2)}">${fmtCompact(Math.round(v))}</text>`
      );
    })
    .join("");
  // label a few bars: seconds only when consecutive ticks could not differ without
  // them, and the date once the axis crosses a day
  const spanS = data.end - data.start || 1;
  const every = Math.max(1, Math.ceil(bins.length / Math.max(2, Math.floor(plot / 110))));
  const withSeconds = every * (data.bin || spanS) < 60;
  const label = (t) => (spanS > 86400 ? `${fmtDay(t)} ${fmtClock(t, withSeconds)}` : fmtClock(t, withSeconds));
  // The axis is mono, so a label's width is known without measuring it. Ticks are
  // placed by that width rather than by index: the ends anchor the axis and the
  // strided ones fill in between, and any that would collide is dropped instead of
  // printed over its neighbour.
  const CHAR_W = 6, TICK_GAP = 12;
  const placed = [];
  const tick = (i, anchor) => {
    const text = label(bins[i][0]);
    const x = padL + i * slot + slot / 2;
    const width = text.length * CHAR_W;
    const x0 = anchor === "start" ? x : anchor === "end" ? x - width : x - width / 2;
    const x1 = x0 + width;
    if (placed.some(([a, b]) => x0 < b + TICK_GAP && x1 > a - TICK_GAP)) return "";
    placed.push([x0, x1]);
    return `<text class="hax" style="text-anchor:${anchor}" x="${x.toFixed(2)}" y="${HIST_H - 5}">${text}</text>`;
  };
  const ticks = [
    tick(0, "start"),
    ...(bins.length > 1 ? [tick(bins.length - 1, "end")] : []),
    ...Array.from({ length: Math.floor((bins.length - 2) / every) }, (_, k) => tick((k + 1) * every, "middle")),
  ].join("");
  host.innerHTML =
    `<svg width="${width}" height="${HIST_H}" viewBox="0 0 ${width} ${HIST_H}">${grid}${bars}${ticks}</svg>`;
  const span = `${fmtDay(data.start)} ${fmtClock(data.start)} → ${fmtClock(data.end)}`;
  const picked = selected ? ` · selected ${fmtClock(selected[0])}–${fmtClock(selected[1])} (${fmtBin(data.bin)})` : "";
  $("#trace-chart-sub").textContent = `${fmtCompact(data.total)} episodes · ${fmtBin(data.bin)} bins · ${span}${picked}`;
}

function histTipHtml(start, count, bin) {
  const end = start + bin;
  return (
    `<div class="tip-head">${episodeCount(count)}</div>` +
    `<div class="tip-row"><span>start</span><span>${fmtDay(start)} ${fmtClock(start)}</span></div>` +
    `<div class="tip-row"><span>end</span><span>${fmtDay(end)} ${fmtClock(end)}</span></div>` +
    `<div class="tip-row"><span>duration</span><span>${fmtBin(bin)}</span></div>`
  );
}

// Constructing a formatter per cell dominates scrolling a table of live rows.
const clockHM = new Intl.DateTimeFormat([], { hour: "2-digit", minute: "2-digit" });
const clockHMS = new Intl.DateTimeFormat([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
const dayShort = new Intl.DateTimeFormat([], { month: "short", day: "numeric" });
const fmtTime = (format, t) => Math.abs(t * 1000) <= 8.64e15 ? format.format(t * 1000) : "Invalid Date";
const fmtClock = (t, seconds = true) => fmtTime(seconds ? clockHMS : clockHM, t);
const fmtDay = (t) => fmtTime(dayShort, t);

function fmtBin(seconds) {
  if (seconds < 60) return `${Math.round(seconds)}s`;
  if (seconds < 3600) return `${Math.round(seconds / 60)}m`;
  if (seconds < 86400) return `${Math.round(seconds / 3600)}h`;
  return `${Math.round(seconds / 86400)}d`;
}

function fmtStamp(epoch) {
  const d = new Date(epoch * 1000);
  return d.toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

/* "dispatched → arrived": the day once, then the times; a rollout still in flight has
   no arrival yet */
function fmtSpan(dispatched, arrived, elapsed) {
  if (!dispatched && !arrived) return "";
  const took = elapsed != null ? ` <span class="muted">(${fmtDuration(elapsed)})</span>` : "";
  const stamp = (epoch) => `<span class="day">${fmtDay(epoch)}</span>${fmtClock(epoch)}`;
  const from = dispatched ? new Date(dispatched * 1000) : null;
  const to = arrived ? new Date(arrived * 1000) : null;
  const left = from ? stamp(dispatched) : "–";
  if (!to) return `${left} → –${took}`;
  const sameDay = from && from.toDateString() === to.toDateString();
  return `${left} → ${sameDay ? fmtClock(arrived) : stamp(arrived)}${took}`;
}

function episodeRowHtml(ep) {
  // an ok episode keeps the errors of the attempts it recovered from; they mark the
  // row as retried, not as failed
  const failed = !ep.ok;
  const phase = failed ? "error" : "done";
  const dispatched = ep.dispatch ?? (ep.arrival != null && ep.duration != null ? ep.arrival - ep.duration : null);
  return `<tr data-line="${esc(ep.line)}" class="${episodeRowClass(ep)}" title="${esc(episodeRowTitle(ep))}">
        <td class="muted">${esc(ep.line)}</td>
        <td><span class="badge stage stage-${phase}">${phase}</span></td>
        <td class="muted nowrap">${fmtSpan(dispatched, ep.arrival, ep.duration)}</td>
        <td class="muted">${esc(ep.kind ?? "")}</td>
        <td>${esc(ep.env ?? "?")}</td>
        <td class="muted" title="${esc(ep.group ?? "")}">${ep.group ? esc(ep.group.slice(0, 8)) : "n/a"}</td>
        <td>${
          ep.input_tokens != null || ep.output_tokens != null
            ? `<span class="muted">in</span> ${fmtCompact(ep.input_tokens ?? 0)} <span class="muted">· out</span> ${fmtCompact(ep.output_tokens ?? 0)}`
            : ""
        }</td>
        <td>${esc(ep.turns ?? "")}</td>
        <td>${esc(ep.branches ?? "")}</td>
        <td class="muted">${esc(ep.stop_condition ?? "")}</td>
        <td class="${rewardClass(ep.reward)}">${fmtReward(ep.reward)}</td>
      </tr>`;
}

/* a live rollout, streamed by its env worker pool: the same columns, a pulsing dot for
   its number, no arrival yet, counts that grow with every turn, no reward yet */
function liveRowHtml(r) {
  return `<tr class="live stage-${esc(r.stage)}${r.landedAt ? " landing" : ""}" ${r.trace && !r.landedAt ? `data-live="${esc(r.trace)}"` : ""} title="${esc(r.task ?? "")}${r.last ? ` — ${esc(r.last)}` : ""}">
        <td><span class="live-dot" title="live rollout"></span></td>
        <td><span class="badge stage stage-${esc(r.stage)}">${esc(r.stage)}</span></td>
        <td class="muted nowrap">${fmtSpan(r.started, null, liveElapsed(r))}</td>
        <td class="muted">${esc(r.kind ?? "")}</td>
        <td>${esc(r.env ?? "?")}</td>
        <td class="muted" title="${esc(r.group ?? "")}">${r.group ? esc(r.group.slice(0, 8)) : ""}</td>
        <td>${r.turns ? `<span class="muted">in</span> ${fmtCompact(r.input_tokens ?? 0)} <span class="muted">· out</span> ${fmtCompact(r.output_tokens ?? 0)}` : ""}</td>
        <td>${esc(r.turns ?? "")}</td>
        <td>${esc(r.branches ?? "")}</td>
        <td class="muted">${esc(r.stop_condition ?? "")}</td>
        <td></td>
      </tr>`;
}

/* the table's rows: live rollouts first (stream mode, newest dispatch on top),
   then the finished episodes, as the status filter allows */
const NO_ROWS = [];
function traceRows() {
  const t = state.traces;
  const episodes = state.filter.status.done ? t.episodes || NO_ROWS : NO_ROWS;
  const live = state.filter.status.live && t.mode === "stream" ? liveRows() : NO_ROWS;
  if (live === NO_ROWS || (!live.length && !t.landing.size)) return { live, episodes, length: episodes.length };

  // Build the lookup on demand and extend it on append. The filtered live array keeps its
  // identity across turns that do not change membership or dispatch order.
  if (!t.loadedTraces) {
    t.loadedTraces = new Set();
    addTraceIds(t.loadedTraces, t.episodes || []);
  }
  const loaded = t.loadedTraces;
  if (t.landing.size) pruneLandings(loaded);
  const cached = t.tableRows;
  if (cached && cached.source === live && cached.loaded === loaded && cached.episodes === episodes)
    return cached;
  const rows = loaded.size || t.landing.size ? live.filter(r => !loaded.has(r.trace)) : live;
  if (t.landing.size) {
    for (const row of t.landing.values()) if (liveMatches(row)) rows.push(row);
    rows.sort(newestFirst);
  }
  const result = { source: live, loaded, live: rows, episodes, length: rows.length + episodes.length };
  t.tableRows = result;
  return result;
}

function traceRowHtml(rows, i) {
  return i < rows.live.length ? liveRowHtml(rows.live[i]) : episodeRowHtml(rows.episodes[i - rows.live.length]);
}

/* windowed table: only rows in (and around) the viewport exist in the DOM, spacer
   rows stand in for the rest, and the page itself grows as the reader scrolls */
let episodeRowH = 0;

// On most live polls the same rows are still visible. Replace only a
// changed turn. The clock labels can advance without replacing their rows.
function refreshTraceWindow(tbody, rows, start, end) {
  const view = state.traces.tableWindow;
  // Existing rows on pinned pages are immutable. Live tables track which rows
  // changed since their last paint. Reuse just their shared interval.
  if (!view || (rows.live.length ? view !== rows.window : view.finished !== rows.episodes) ||
      view.length > rows.length || start >= view.end || end <= view.start) return false;
  if (view.start !== start || view.end !== end || view.length !== rows.length) {
    if (view.start) tbody.firstElementChild.remove();
    if (view.end < view.length) tbody.lastElementChild.remove();
    for (let i = view.start; i < start; i++) tbody.firstElementChild.remove();
    for (let i = end; i < view.end; i++) tbody.lastElementChild.remove();
    const before = traceSpacer(start) + traceRange(rows, start, view.start);
    const after = traceRange(rows, view.end, end) + traceSpacer(rows.length - end);
    if (before) tbody.insertAdjacentHTML("afterbegin", before);
    if (after) tbody.insertAdjacentHTML("beforeend", after);
    view.start = start;
    view.end = end;
    view.length = rows.length;
    state.traces.tableHtml = null;
  }
  if (!rows.live.length) return true;
  state.traces.tableHtml = null;
  const stop = Math.min(end, rows.live.length);
  for (let i = start, j = start ? 1 : 0; i < stop; i++, j++) {
    const row = rows.live[i], tr = tbody.rows[j];
    if (!tr) return false;
    if (view.changed?.has(row)) tr.outerHTML = liveRowHtml(row);
    else if (row.started && row.elapsed != null) {
      const text = tr.cells[2]?.querySelector(".muted")?.firstChild;
      if (!text) return false;
      const elapsed = `(${fmtDuration(liveElapsed(row))})`;
      if (text.data !== elapsed) text.data = elapsed;
    }
  }
  view.changed = null;
  return true;
}

function traceSpacer(count) {
  return count ? `<tr class="vpad"><td colspan="11" style="height:${count * episodeRowH}px"></td></tr>` : "";
}

function traceRange(rows, start, end) {
  let html = "";
  for (let i = start; i < end; i++) html += traceRowHtml(rows, i);
  return html;
}

function renderEpisodeRows(reset = false) {
  const wrap = $("#episode-table-wrap");
  const tbody = $("#episode-table tbody");
  const rows = traceRows();
  if (reset) {
    wrap.scrollTop = 0;
    episodeRowH = 0;
  }
  if (!rows.length) {
    if (!state.filter.status.done) showTraceEmpty("no live rollouts", "rollouts show here while their env worker pools stream them");
    else if (traceFiltered()) showTraceEmpty("no episodes", "nothing matches the current filters");
    else showTraceEmpty("no traces yet");
    return;
  }
  if (!episodeRowH) {
    tbody.innerHTML = traceRowHtml(rows, 0);
    episodeRowH = tbody.firstElementChild?.offsetHeight || 28;
  }
  const start = Math.min(rows.length - 1, Math.max(0, Math.floor(wrap.scrollTop / episodeRowH) - 20));
  const end = Math.min(rows.length, start + Math.ceil(wrap.clientHeight / episodeRowH) + 40);
  if (!reset && refreshTraceWindow(tbody, rows, start, end)) return;
  state.traces.tableWindow = rows.window = {
    start, end, length: rows.length, finished: rows.live.length ? null : rows.episodes,
  };
  const html = traceSpacer(start) + traceRange(rows, start, end) + traceSpacer(rows.length - end);
  if (reset || html !== state.traces.tableHtml) {
    tbody.innerHTML = html;
    state.traces.tableHtml = html;
  }
}

async function initTraces() {
  state.traces.loaded = true;
  await refreshTraces();
}

/* ------------------------------------------------------------ live traces */

/* the env worker pools stream every live rollout turn by turn; the run's file
   monitor keeps one file of deltas per live trace and drops it when the episode
   lands in the stream, so this table is exactly what is running right now */
function refreshEvalLive() {
  return loadLive({ render: state.tab === "traces" });
}

// The filtered table and sidebar both reference the live row objects.
// A turn can update them in place only if every row keeps its identity,
// filter membership and dispatch order. Eval compares before/after snapshots.
function patchLiveRows(traces, data) {
  if (data.order || state.tab !== "traces" || !traces.liveCursor) return false;
  const slots = traces.liveSlots;
  for (let i = 0; i < data.slots.length; i++) {
    const old = slots.get(data.slots[i]), row = data.rows[i];
    if (!old || !row || Object.hasOwn(row, "__proto__") || old.trace !== row.trace || old.kind !== row.kind ||
        old.env !== row.env || old.started !== row.started) return false;
  }
  for (let i = 0; i < data.slots.length; i++) {
    const old = slots.get(data.slots[i]), row = data.rows[i];
    for (const key in old) if (!Object.hasOwn(row, key)) delete old[key];
    Object.assign(old, row);
    if (traces.tableWindow) (traces.tableWindow.changed ??= new WeakSet()).add(old);
  }
  return true;
}

async function loadLive({ render = true } = {}) {
  const traces = state.traces;
  if (traces.liveInflight) return false;
  const request = traces.liveInflight = {};
  // A paused overview must resume a failed or interrupted initial scan.
  if (state.meta?.type === "eval") state.metrics.evalLiveRetry = true;
  let data;
  try {
    const qs = "?progressive=true&cursor=" + encodeURIComponent(traces.liveCursor) + (traces.liveEtag ? `&etag=${encodeURIComponent(traces.liveEtag)}` : "");
    data = await readTracePage(traces, `/api/runs/${encodeURIComponent(state.run)}/live${qs}`);
    if (traces.liveInflight !== request) return false;
  } catch {
    return false; // a failed poll keeps the rows it had; the next one refreshes them
  } finally {
    if (traces.liveInflight === request) traces.liveInflight = false;
  }
  if (state.traces !== traces) return false;
  traces.livePartial = !!data.partial;
  if (state.meta?.type === "eval") state.metrics.evalLiveRetry = traces.livePartial;
  if (data.partial) {
    // Complete the initial scan without blocking access to finished episodes.
    setTimeout(() => {
      if (state.traces !== traces || !traces.livePartial) return;
      if (state.tab === "traces" && traces.mode === "stream" && state.filter.status.live) loadLive();
      else if (state.tab === "overview" && state.meta?.type === "eval") refreshEvalLive();
    }, 30);
  }
  // Eval Overview polls live rows without ever drawing the trace table.
  // Age out finished rows there too, including during an idle interval.
  if (data.unchanged && traces.landing.size) pruneLandings();
  if (!data.unchanged) {
    // a live row that vanished has finished: it stays in place as "landing" until its
    // episode is in the table, and the table is refreshed now rather than at the next poll
    let rows = data.rows || [];
    let stable = false, sameProgress = false;
    if (data.cursor && patchLiveRows(traces, data)) {
      stable = true;
      rows = traces.live;
      traces.liveCursor = data.cursor;
    } else if (data.cursor) {
      // Slots are stable while visible. A fresh snapshot, an addition or a
      // removal also carries the complete display order. A normal turn only
      // replaces a few rows and keeps the insertion order of the Map.
      let slots = traces.liveSlots;
      // On first load the payload already follows the full display order.
      const initial = !slots.size && data.order?.length === data.slots.length &&
        data.order.every((slot, i) => slot === data.slots[i]);
      // The server sends order on additions and removals. A changed slot
      // may still replace its trace, so verify those identities as well.
      stable = !data.order;
      sameProgress = stable && state.tab === "overview" && state.meta?.type === "eval";
      for (let i = 0; i < data.slots.length; i++) {
        const slot = data.slots[i], row = rows[i];
        if (stable) {
          const before = slots.get(slot);
          stable = !!before && !!row && before.trace === row.trace;
          sameProgress &&= stable && before.env === row.env && before.stage === row.stage && before.task === row.task;
        }
        slots.set(slot, row);
      }
      if (!initial || slots.size !== rows.length) {
        if (data.order) {
          const ordered = new Map();
          for (const slot of data.order) ordered.set(slot, slots.get(slot));
          slots = ordered;
        }
        rows = Array.from(slots.values());
      }
      if (rows.includes(undefined)) {
        traces.liveEtag = null;
        traces.liveCursor = "";
        traces.liveSlots.clear();
        return false;
      }
      traces.liveCursor = data.cursor;
      traces.liveSlots = slots;
    }
    const still = !stable && (traces.live.length || traces.landing.size) ? new Set(rows.map(r => r.trace)) : null;
    if (traces.landing.size) pruneLandings(still);
    let landed = false;
    if (still) {
      for (const r of traces.live || []) {
        if (r.trace && !still.has(r.trace)) {
          traces.landing.set(r.trace, { ...r, stage: "done", landedAt: Date.now() });
          landed = true;
        }
      }
    }
    const previous = traces.live;
    traces.live = rows;
    traces.followLink?.();
    if (rows !== previous) traces.matching = traces.tableRows = traces.sidebar = null;
    traces.liveEtag = data.etag ?? null;
    traces.liveAt = Date.now();
    traces.liveTime = data.time;
    // A request begun on Traces may finish after the switch to Overview.
    if (!sameProgress && state.tab === "overview" && state.meta?.type === "eval" && state.metrics.loaded) updateEvalLive(previous);
    if (landed && render && !traces.fetching) loadEpisodes({ poll: true });
  }
  if (render && state.tab === "traces" && traces.mode === "stream") renderLiveRows();
  return !data.unchanged;
}

const LANDING_MS = 15000;

/* live rows whose episode has not reached the table yet; a row whose episode is
   loaded, or that waited too long, is dropped */
function pruneLandings(visible) {
  const rows = state.traces.landing;
  const now = Date.now();
  for (const [trace, row] of rows) {
    if (visible?.has(trace) || now - row.landedAt > LANDING_MS) {
      rows.delete(trace);
      state.traces.tableRows = null;
    }
  }
}

/* A reused row shares the same server clock as newly received rows. */
function liveElapsed(r) {
  if (r.elapsed == null) return null;
  const t = state.traces;
  const elapsed = t.liveTime && r.started ? t.liveTime - r.started : r.elapsed;
  return elapsed + (Date.now() - t.liveAt) / 1000;
}

function renderLiveRows() {
  renderEpisodeRows();
  const status = $("#trace-status"), text = traceStatusText();
  if (status.textContent !== text) status.textContent = text;
  if ($("#trace-modal").hidden) return;
  const listed = renderRolloutList();
  if (currentLive) {
    if (listed || state.traces.livePartial || state.traces.live.some((r) => r.trace === currentLive))
      openLiveTrace(currentLive, { refresh: true });
    else finishLiveTrace(currentLive);
  }
}

function findCompletedTrace(run, trace, signal) {
  const query = new URLSearchParams({ trace, limit: 1 });
  return readView(`/api/runs/${encodeURIComponent(run)}/episodes?${query}`, signal);
}

// A burst of completions, filter, or pinned table can leave the finished
// trace outside the loaded page. Its old live messages are already gone.
let landingRequest = null;
async function finishLiveTrace(traceId) {
  const landed = state.traces.episodes.find(ep => ep.trace_ids?.includes(traceId));
  if (landed) return openEpisode(landed.line, { traceId });
  $("#tm-live-label").textContent = "finished · now in the stream";
  if (landingRequest && performance.now() < landingRequest.retryAt) return;
  const misses = landingRequest?.misses ?? 0;
  const lookup = landingRequest = { retryAt: Infinity, misses };
  const signal = episodeController.signal;
  let data;
  try {
    data = await findCompletedTrace(state.run, traceId, signal);
    if (!data.episodes.length) lookup.misses++;
  } catch (error) {
    if (error.status === 404) lookup.misses++; // the first episode may still be publishing
    else if (!signal.aborted) console.warn("could not find finished trace", error);
  } finally {
    // The writer may publish the index just after removing the live file.
    // Try the next two live polls before backing off on a discarded trace.
    const soon = misses < 2 && lookup.misses > misses;
    lookup.retryAt = performance.now() + (soon ? LIVE_POLL_MS / 2 : POLL_MS);
  }
  if (landingRequest === lookup && currentLive === traceId && data?.episodes.length)
    return openEpisode(data.episodes[0].line, { traceId });
}

let currentLive = null;
let currentLiveEtag = null;

function extendLiveTrace(episode, update) {
  // The server checked every link against the node count at that point
  // in the stream. A retry or a replacement is always a fresh snapshot.
  let trace = episode.traces[0];
  for (const change of update.changes) {
    for (const [index, parents] of Object.entries(change.links ?? {})) {
      const target = trace.nodes.at(Number(index));
      for (const parent of parents) target.semantic_parents.push(parent);
    }
    for (const node of change.nodes || []) {
      node.semantic_parents ??= [];
      trace.nodes.push(node);
    }
    for (const field of ["calls", "request_rewrites", "response_rewrites"])
      for (const item of change[field] || []) trace[field].push(item);
    if (change.set) trace = { ...trace, ...change.set };
    if ("pending" in change) trace.pending = change.pending;
  }
  if (update.bodyTag) {
    // As an open trace grows, release messages outside its small inline
    // tail. Visible bodies stay available in the active page cache.
    for (let i = episode.deferUntil || 0; i < update.deferUntil; i++) {
      const node = trace.nodes[i];
      if (!node.message || node.deferred) continue;
      if (messagePages) messagePages.bodies.set(i, node.message);
      const { role, content, tool_call_id, tool_calls } = node.message;
      if (content?.length > 49152) node.messageBytes = content.length;
      node.message = { role, tool_call_id, tool_calls: Array.isArray(tool_calls) ? tool_calls.map(call => ({ id: call?.id })) : undefined };
      node.deferred = true;
    }
    episode.bodyTag = update.bodyTag;
    episode.deferUntil = update.deferUntil;
  }
  return { ...episode, etag: update.etag, live: { ...episode.live, stage: update.stage }, traces: [trace] };
}

async function openLiveTrace(traceId, { refresh = false, resync = false } = {}) {
  if (refresh && (currentLive !== traceId || (!resync && liveRequest === traceId))) return;
  if (!refresh) {
    currentLiveEtag = null;
    traceView = "transcript"; // the timeline and token views read the finished stream
    releaseEpisodeView();
    episodeController = new AbortController();
    $("#trace-modal").hidden = false;
    $("#drawer-backdrop").hidden = false;
    currentTraceIdx = 0;
    currentBranchIdx = 0;
    currentEvidenceView = null;
    resetTranscript(`<div class="chart-empty">loading live trace…</div>`);
  }
  currentLive = traceId;
  if (!refresh) updateHash();
  const requestVersion = ++episodeOpenVersion;
  liveRequest = traceId;
  let episode;
  try {
    const qs = "?compact=true&updates=true&paged=true" + (refresh && !resync && currentLiveEtag ? `&etag=${encodeURIComponent(currentLiveEtag)}` : "");
    episode = await readViewBody(`/api/runs/${encodeURIComponent(state.run)}/live/${encodeURIComponent(traceId)}${qs}`, episodeController.signal, "json");
  } catch (error) {
    if (currentLive === traceId && requestVersion === episodeOpenVersion) {
      if (!currentEpisode) resetTranscript(emptyState("live trace unavailable", "this trace may have finished"));
      if (error.status === 404) await finishLiveTrace(traceId);
      else $("#tm-live-label").textContent = "live trace unavailable";
    }
    return;
  } finally {
    if (requestVersion === episodeOpenVersion) liveRequest = null;
  }
  if (currentLive !== traceId || requestVersion !== episodeOpenVersion) return;
  landingRequest = null;
  if (episode.unchanged) return;
  if (episode.changes) episode = extendLiveTrace(currentEpisode, episode);
  if (resync && messagePages && episode.bodyTag) {
    // Keep the measured page sizes and the reader's position while the
    // server recreates an expired offset index.
    messagePages.tag = episode.bodyTag;
    messagePages.bodies.clear();
  }
  currentLiveEtag = episode.etag;
  currentEpisode = episode;
  const live = episode.live || {};
  $("#tm-live-label").innerHTML = `<span class="badge stage stage-${esc(live.stage)}">${esc(live.stage)}</span> live · ${esc(live.task ?? "")}`;
  // follow the rollout: stay pinned to the newest turn unless the reader scrolled up, and
  // keep the entries they folded or unfolded the way they left them
  const messages = $("#tm-messages");
  const pinned = !refresh || messages.scrollTop + messages.clientHeight >= messages.scrollHeight - 40;
  const scrollTop = messages.scrollTop;
  const folded = new Map([...messages.querySelectorAll("details[data-node]")].map((d) => [d.dataset.node, d.open]));
  renderEpisode();
  for (const entry of messages.querySelectorAll("details[data-node]"))
    if (folded.has(entry.dataset.node)) entry.open = folded.get(entry.dataset.node);
  messages.scrollTop = pinned ? messages.scrollHeight : scrollTop;
}

async function refreshTraces(force = false) {
  const traces = state.traces;
  if (traces.fetching && !force) return;
  if (force && traces.fetching) cancelTraceReads();
  const request = traces.fetching = {};
  traces.retryReads = false;
  try {
    if (traces.mode === "stream" && state.filter.status.live) loadLive();
    const rollouts = loadRollouts();
    if (traces.mode === "step" && traces.step != null) {
      // A known cohort can load in parallel with the step bar. On a
      // rewrite, clampStep may redirect to a different cohort.
      const asked = traces.step;
      await Promise.all([rollouts, loadEpisodes({ poll: !force })]);
      if (asked === traces.step) return;
    } else if (traces.mode === "step") await rollouts;
    if (state.traces !== traces || traces.fetching !== request) return;
    await Promise.all([rollouts, loadEpisodes({ poll: !force }), loadHistogram()]);
  } catch (err) {
    if (traces.fetching === request) console.warn("trace refresh failed", err);
  } finally {
    if (traces.fetching === request) traces.fetching = false;
  }
}

/* ----------------------------------------------------------- episode view */

let currentEpisode = null;
let currentLine = null;
let currentTraceIdx = 0;
let currentBranchIdx = 0;
let currentEvidenceView = null;
let episodeOpenVersion = 0;
let episodeEnrichmentVersion = 0;
let episodeController = null;
let timelineRequest = null;
let timelineError = null;
let currentTimeline = null;
let timelineScroll = null;
let preferredTraceView = ["timeline", "semantic"].includes(prefs.traceView) ? prefs.traceView : "transcript";
let traceView = preferredTraceView;
let pendingTimelineNode = null;
let pendingTimelineCall = null;
let semanticSelection = null;
let semanticTranscriptOrigin = null;
const semanticExpandedRuns = new Set();

function clearSemanticTranscriptOrigin() {
  semanticTranscriptOrigin?.classList.remove("semantic-origin");
  semanticTranscriptOrigin = null;
}
let replay = null;
let liveRequest = null;

function releaseEpisodeView() {
  state.traces.linkProbe?.abort();
  episodeOpenVersion++;
  episodeEnrichmentVersion++;
  episodeController?.abort();
  episodeController = null;
  timelineRequest = null;
  timelineError = null;
  currentEpisode?._tokensPending?.controller.abort();
  clearTimeout(currentEpisode?._coverageTimer);
  releaseTimelineWindow();
  timelineScroll = null;
  branchBar = null;
  $("#tm-branch-tabs").replaceChildren();
  $("#tm-trace-tabs").replaceChildren();
  releaseTokenView();
  stopReplay();
  replay = null;
  liveRequest = null;
  landingRequest = null;
  entriesObserver?.disconnect();
  entriesObserver = null;
  releaseMessagePages();
  semanticNodeDetails.clear();
  semanticScopeDetails.clear();
  semanticSelection = null;
  semanticExpandedRuns.clear();
  clearSemanticTranscriptOrigin();
  currentLive = null;
  currentLine = null;
  currentEpisode = null;
  currentTimeline = null;
  pendingTimelineNode = null;
  pendingTimelineCall = null;
  $("#tm-live-label").textContent = "";
  $("#tm-tabs-row").hidden = true;
  $("#trace-modal").classList.remove("semantic-view");
  $("#tm-semantic-nav").hidden = true;
  $("#tm-messages").hidden = false;
  $("#tm-meta").replaceChildren();
  const canvas = $("#tm-timeline");
  canvas.hidden = true;
  canvas.replaceChildren();
  canvas.classList.remove("semantic-canvas");
  delete canvas.dataset.semanticEpisode;
  $("#sg-inspector").hidden = true;
  $("#sg-inspector-body").replaceChildren();
  tokTip.hidden = true;
  timelineTip.hidden = true;
}

const TRAINER_SIGNALS = new Set(["entropy", "mismatch_kl", "stable_mask"]);

const SORT_SVG =
  '<svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">' +
  '<path d="M3 6h11M3 12h8M3 18h5"></path><path d="M18 7v11M15 15l3 3 3-3"></path></svg>';

const COPY_SVG =
  `<svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">` +
  `<rect x="9" y="9" width="12" height="12"></rect><path d="M5 15V5a2 2 0 0 1 2-2h10"></path></svg>`;

function copyText(text, el) {
  navigator.clipboard
    ?.writeText(text)
    .then(() => {
      el.classList.add("copied");
      setTimeout(() => el.classList.remove("copied"), 700);
    })
    .catch(() => {});
}

/* the sidebar walks the same rows as the table: live rollouts first (stream
   mode), then the finished episodes */
function filteredRollouts() {
  const t = state.traces;
  const live = t.mode === "stream" && state.filter.status.live ? liveRows() : NO_ROWS;
  const episodes = state.filter.status.done ? t.episodes || NO_ROWS : NO_ROWS;
  if (t.sidebar?.source === live && t.sidebar.episodes === episodes) return t.sidebar;
  // Keep active and completed rows separate. Only the viewport needs
  // wrapped items, and an unchanged selection need not search either list.
  const active = live.every(r => r.trace) ? live : live.filter(r => r.trace);
  t.sidebar = {
    source: live, episodes, active, length: active.length + episodes.length,
    at(index) {
      if (index < 0) return;
      return index < active.length ? { live: active[index] } : episodes[index - active.length];
    },
    selected() {
      if (this.trace === currentLive && this.line === currentLine && this.index != null) return this.index;
      this.trace = currentLive;
      this.line = currentLine;
      let index = currentLive == null ? -1 : active.findIndex(r => r.trace === currentLive);
      if (index < 0 && currentLine != null) {
        index = episodes.findIndex(ep => ep.line === currentLine);
        if (index >= 0) index += active.length;
      }
      this.index = index;
      return index;
    },
  };
  return t.sidebar;
}

function rolloutActive(item) {
  return item.live ? item.live.trace === currentLive : currentLine != null && item.line === currentLine;
}

function tmItemHtml(item) {
  if (item.live) {
    const r = item.live;
    return (
      `<div class="tm-item live ${rolloutActive(item) ? "active" : ""}" data-live="${esc(r.trace)}" title="${esc(r.last ?? "")}">` +
      `<span class="tm-num"><span class="badge stage stage-${esc(r.stage)}">${esc(r.stage)}</span></span>` +
      `<span class="tm-env muted" title="${esc(r.task ?? "")}">${esc(r.env ?? "")} · ${esc(r.task ?? "")}</span></div>`
    );
  }
  const e = item;
  return (
    `<div class="tm-item ${rolloutActive(item) ? "active" : ""} ${episodeRowClass(e)}" data-line="${e.line}" title="${esc(episodeRowTitle(e))}">` +
    `<span class="tm-num">#${e.line}</span><span class="tm-env muted" title="${esc(e.env ?? "")}">${esc(e.env ?? "")}</span>` +
    `<span class="tm-reward ${rewardClass(e.reward)}">${fmtReward(e.reward)}</span></div>`
  );
}

/* windowed like the episode table — only the visible slice is in the DOM */
let tmItemH = 0;

function renderRolloutWindow(activeIdx = -1) {
  const list = $("#tm-list");
  const episodes = filteredRollouts();
  const live = episodes.active.length;
  const count = $("#tm-count");
  const text = (live ? `${live} live + ` : "") + fmtCompact(state.traces.total || episodes.length - live);
  if (count.textContent !== text) count.textContent = text;
  if (!episodes.length) {
    list.innerHTML = "";
    return;
  }
  if (!tmItemH) {
    list.innerHTML = tmItemHtml(episodes.at(0));
    tmItemH = list.firstElementChild?.offsetHeight || 33;
  }
  // Measure before choosing the slice. A first open has no row height
  // or scroll range until the list (including its spacers) is mounted.
  const height = list.clientHeight, previous = list.scrollTop;
  // A filter can remove the selected row and shrink a long list to a
  // handful of items. Do not leave a spacer taller than the new list.
  let scroll = previous >= episodes.length * tmItemH ? Math.max(0, episodes.length * tmItemH - height) : previous;
  if (activeIdx >= 0) {
    const top = activeIdx * tmItemH;
    if (top < scroll || top + tmItemH > scroll + height)
      scroll = Math.max(0, Math.min(top - height / 2, episodes.length * tmItemH - height));
  }
  const start = Math.max(0, Math.floor(scroll / tmItemH) - 20);
  const end = Math.min(episodes.length, start + Math.ceil(height / tmItemH) + 40);
  const old = episodes.visible, items = [];
  for (let i = start; i < end; i++) items.push(tmItemHtml(episodes.at(i)));
  if (old?.start === start && old.items.length === items.length && list.children.length === items.length + 2) {
    for (let i = 0; i < items.length; i++)
      if (old.items[i] !== items[i]) list.children[i + 1].outerHTML = items[i];
  } else {
    list.innerHTML =
      `<div style="height:${start * tmItemH}px"></div>` + items.join("") +
      `<div style="height:${(episodes.length - end) * tmItemH}px"></div>`;
  }
  episodes.visible = { start, items };
  if (scroll !== previous) list.scrollTop = scroll;
}

function renderRolloutList() {
  const episodes = filteredRollouts();
  const activeIdx = episodes.selected();
  renderRolloutWindow(activeIdx);
  return activeIdx >= 0 && activeIdx < episodes.active.length;
}

function renderSemanticEpisodeNav() {
  const episodes = filteredRollouts();
  const index = episodes.selected();
  const episode = episodes.at(index);
  $("#tm-episode-label").textContent = episode
    ? episode.live
      ? `live · ${episode.live.task ?? episode.live.env ?? ""}`
      : `#${episode.line}${episode.env ? ` · ${episode.env}` : ""}`
    : "episode";
  $("#tm-episode-prev").disabled = index <= 0;
  const hasLoadedNext = index >= 0 && index < episodes.length - 1;
  const hasUnloadedNext = index >= 0 && state.filter.status.done && state.traces.episodes.length < state.traces.total;
  $("#tm-episode-next").disabled = !hasLoadedNext && !hasUnloadedNext;
}

async function stepRollout(delta) {
  let episodes = filteredRollouts();
  let idx = episodes.selected();
  if (delta > 0 && idx + delta >= episodes.length) {
    const version = episodeOpenVersion, key = traceKey();
    await loadMoreEpisodes();
    if (version !== episodeOpenVersion || key !== traceKey() || $("#trace-modal").hidden) return;
    episodes = filteredRollouts();
    idx = episodes.selected();
    if (idx < 0) return;
  }
  const next = episodes.at(idx + delta);
  if (!next) return;
  if (next.live) openLiveTrace(next.live.trace);
  else openEpisode(next.line);
}

function renderModalStep() {
  const traces = state.traces;
  if (state.meta?.type === "eval") {
    $("#tm-step-label").innerHTML = "";
    return;
  }
  const idx = traces.steps.index(traces.step);
  const last = traces.steps.last?.step;
  $("#tm-step-label").textContent = `step ${traces.step}${traces.steps.length > 1 ? `/${last}` : ""}`;
  $("#tm-step-prev").disabled = idx <= 0;
  $("#tm-step-next").disabled = idx < 0 || idx >= traces.steps.length - 1;
}

async function modalStep(delta) {
  const traces = state.traces;
  if (traces.mode !== "step") return; // the stream has no step to move to
  const idx = traces.steps.index(traces.step);
  const target = traces.steps.get(idx + delta);
  if (!target) return;
  const version = episodeEnrichmentVersion;
  traces.step = target.step;
  clampStep();
  renderStepControl();
  const loaded = await loadEpisodes();
  if (state.traces !== traces || traces.step !== target.step || version !== episodeEnrichmentVersion) return;
  if (loaded === false) {
    traces.step = traces.pageStep;
    renderStepControl();
    renderModalStep();
    $("#trace-status").textContent = traceStatusText();
    toastMsg("could not load episodes");
  } else if (loaded) await reopenFirstEpisode("this step has no rollouts for the current filters");
}

// Each open mutates the decoded episode. Save only compressed bytes in
// this tab so subsequent opens start from an independent copy.
async function rememberManifest(source, entry) {
  try {
    const body = source.pipeThrough(new CompressionStream("gzip"));
    const buffer = await new Response(body).arrayBuffer();
    if (buffer.byteLength <= 1 << 20) entry.buffer = buffer;
  } catch {
    // An interrupted copy leaves the next request unconditional.
  }
}

function fetchEpisode(line, signal, highlight) {
  const preview = state.traces.preview || highlight ? "&preview=true" : "";
  const path = `/api/runs/${encodeURIComponent(state.run)}/episodes/${line}?compact=true&paged=true&framed=true${preview}`;
  const traces = state.traces;
  return readViewBody(path, signal, "json", null, async (pinned, options) => {
    const hit = traces.manifest;
    if (hit?.buffer && hit.path === pinned) options.headers = {"If-None-Match": hit.tag};
    const res = await checkedFetch(pinned, options);
    if (res.status === 304) {
      const body = new Response(hit.buffer).body.pipeThrough(new DecompressionStream("gzip"));
      return new Response(body);
    }
    const tag = res.headers.get("etag");
    if (!options.signal.aborted && tag?.startsWith('W/"episode-') && res.body?.tee &&
        window.CompressionStream && window.DecompressionStream) {
      traces.manifest = {path: pinned, tag};
      const [primary, copy] = res.body.tee();
      rememberManifest(copy, traces.manifest);
      return new Response(primary);
    }
    return res;
  });
}

async function finishEpisodeInfo(ep, line, signal) {
  // Only the currently displayed preview gets a follow-up when the
  // table is ready. Do not keep discarded episodes alive on its promise.
  if (ep._infoLoading || signal.aborted) return;
  ep._infoLoading = true;
  ep._infoError = false;
  try {
    const data = await readViewBody(`/api/runs/${encodeURIComponent(state.run)}/episodes/${line}/info`, signal, "json");
    if (signal.aborted || currentEpisode !== ep) return;
    if ((ep.id ?? null) !== data.id || ep.traces.length !== data.traces.length ||
        ep.traces.some((t, i) => (t.id ?? null) !== data.traces[i].id)) throw new Error("episode changed");
    for (let i = 0; i < ep.traces.length; i++) {
      const trace = ep.traces[i];
      if (data.traces[i].info != null) trace.info = data.traces[i].info;
      if (trace.train_annotations) trace.train_annotations.step = trace.info?.ship?.step;
    }
    delete ep.pendingInfo;
  } catch (error) {
    if (signal.aborted || currentEpisode !== ep) return;
    console.warn("could not load training details", error);
    ep._infoError = true;
  } finally {
    ep._infoLoading = false;
  }
  // No transcript replacement. Keep folds, selection and scroll position.
  const trace = ep.traces[currentTraceIdx];
  const branches = trace ? traceBranches(trace) : [];
  renderMeta(ep, trace, branches);
  refreshEvidenceTabs(trace, branches);
  if (trace?._scales) resolveSignal(trace, currentPath(trace, branches), episodeSignalScales(trace));
}

function fetchEpisodeTimeline(line, signal) {
  return readViewBody(`/api/runs/${encodeURIComponent(state.run)}/episodes/${line}/timeline?compact=true`, signal, "json");
}

function timelineHasSemantic(timeline = currentTimeline) {
  return (timeline?.semantic_lanes || []).some((lane) => lane.context);
}

// Timeline and semantic share one projection. Release it with the episode,
// and only let the latest view selection paint the completed request.
let traceViewVersion = 0;
async function showTraceView(fallback = false) {
  const version = ++traceViewVersion;
  const controller = episodeController;
  if ((traceView === "timeline" || traceView === "semantic") && !currentTimeline && controller) {
    if (!timelineRequest) {
      timelineError = null;
      timelineRequest = fetchEpisodeTimeline(currentLine, controller.signal)
        .then(data => { if (!controller.signal.aborted) currentTimeline = data; })
        .catch(error => { if (!controller.signal.aborted) timelineError = error.message; })
        .finally(() => { if (!controller.signal.aborted) timelineRequest = null; });
    }
    renderEpisode();
    await timelineRequest;
    if (controller.signal.aborted || version !== traceViewVersion) return;
    if (fallback && currentTimeline && traceView === "semantic" && !timelineHasSemantic()) traceView = "transcript";
  }
  renderEpisode();
}

// A compact transcript carries token counts. Resolve menu availability and
// normalization for every branch without transferring token-level streams.
async function signalCoverage(episode, line, force = false, previous = null) {
  if (force) delete episode._coverage;
  else if (!previous && episode._signalVersion && !episode._coverage) return;
  let url = `/api/runs/${encodeURIComponent(state.run)}/episodes/${line}/signals?menu=true` + (packedDeltas ? "&packed=true" : "");
  if (previous) url += "&previous=" + encodeURIComponent(previous);
  const request = episode._coverage ??= signalApi(url, { signal: episodeController?.signal });
  let data;
  try {
    data = await request;
  } catch (err) {
    if (request === episode._coverage) delete episode._coverage;
    throw err;
  }
  if (episode._coverage !== request) return;
  delete episode._coverage;
  if (episode !== currentEpisode || data.unchanged) return;
  if (data.pending && !episode._annotationsPending) episode._coverageAttempt = 0;
  episode._annotationsPending = !!data.pending;
  if (data.pending || episode._coverageTimer) retrySignalCoverage();
  if (data.version === episode._signalVersion) return;
  for (const [i, trace] of episode.traces.entries()) {
    const coverage = data.traces[i];
    if (!coverage || coverage.flags.length !== trace.nodes.length) throw new Error("episode changed while loading token coverage");
    const maxKl = mismatchScale(coverage.deltas);
    const { maxAbsAdv, maxEntropy, eps, annotated } = coverage;
    trace._scales = { maxAbsAdv, maxEntropy, maxKl, eps, deferred: coverage.deferred };
    trace.train_annotations = annotated ? { nodes: annotated, eps, step: trace.info?.ship?.step } : null;
    trace.nodes.forEach((node, index) => { node._flags = coverage.flags[index]; });
  }
  if (episode._tokenError?.key === "overlay") delete episode._tokenError;
  episode._signalVersion = data.version;
  episode._pageSize = data.pageSize;
  episode._shortParts = data.shortParts;
}

// An annotation index may arrive before its JSON or float data. Retry
// only while the reader can see the menu or overlay, with a finite budget.
function retrySignalCoverage() {
  const episode = currentEpisode;
  if (!episode) return;
  const select = $("#token-signal"), wrap = select.closest(".dd-select"), menu = wrap.querySelector(".dd-menu");
  const visible = () => !document.hidden && !wrap.hidden && (select.value || !menu.hidden);
  if (!episode._annotationsPending || !visible()) {
    clearTimeout(episode._coverageTimer);
    episode._coverageTimer = null;
    return;
  }
  const delay = [750, 2000, 5000, 12000][episode._coverageAttempt];
  if (!delay || episode._coverageTimer || episode._coverage) return;
  episode._coverageTimer = setTimeout(async () => {
    episode._coverageTimer = null;
    if (episode !== currentEpisode || !visible()) return;
    const version = episode._signalVersion;
    episode._coverageAttempt++;
    try {
      await signalCoverage(episode, currentLine, false, version);
      if (episode !== currentEpisode) return;
      if (episode._signalVersion !== version) refreshSignalMenu(episode, wrap, true);
    } catch { /* Keep the current transcript available on a transient failure. */ }
    if (episode === currentEpisode) retrySignalCoverage();
  }, delay);
}

function refreshSignalMenu(episode, wrap, repaint) {
  const active = episode.traces[currentTraceIdx];
  resolveSignal(active, currentPath(active, traceBranches(active)), episodeSignalScales(active));
  if (!wrap.querySelector(".dd-menu").hidden) rebuildSelectMenu(wrap);
  if (repaint && tokenTarget() && $("#token-signal").value) renderEpisode();
}

async function prepareSignalMenu(wrap) {
  const episode = currentEpisode;
  const trace = episode?.traces?.[currentTraceIdx];
  if (!trace?.nodes?.some(n => n.token_count) || currentLive) return;
  const previous = episode._signalVersion;
  const menu = wrap.querySelector(".dd-menu");
  const version = episodeEnrichmentVersion;
  if (!previous) menu.innerHTML = '<div class="dd-note">loading token coverage…</div>';
  try {
    // The first producer can appear after an unannotated episode opened.
    // Keep the existing choices usable during the conditional read.
    await signalCoverage(episode, currentLine, false, previous);
    if (currentEpisode !== episode || version !== episodeEnrichmentVersion) return;
    if (previous && previous === episode._signalVersion) {
      if (episode._annotationsPending) retrySignalCoverage();
      return;
    }
    refreshSignalMenu(episode, wrap, !!previous);
  } catch (err) {
    if (currentEpisode !== episode) return;
    if (err.status === 409)
      menu.innerHTML = '<div class="dd-note">Episode changed. Reopen it to view the new signals.</div>';
    else if (!previous) menu.innerHTML = `<div class="dd-note">${esc(err.message)}</div>`;
  }
}

/* Every path that replaces the transcript with a placeholder goes through here, so the
   previous episode's error strip never outlives its episode. */
function resetTranscript(html) {
  const episodeErrors = $("#tm-episode-errors");
  episodeErrors.hidden = true;
  episodeErrors.innerHTML = "";
  $("#tm-messages").innerHTML = html;
}

async function openEpisode(line, target = {}) {
  releaseEpisodeView();
  const requestVersion = episodeOpenVersion;
  $("#trace-modal").hidden = false;
  $("#drawer-backdrop").hidden = false;
  currentLine = line;
  renderModalStep();
  resetTranscript(`<div class="chart-empty">loading episode…</div>`);
  // A fast response can replace the loading state before layout resets
  // the previous episode's scroll position.
  $("#tm-messages").scrollTop = 0;
  renderRolloutList();
  let episode, index;
  episodeController = new AbortController();
  const { signal } = episodeController;
  try {
    episode = target.record ?? await fetchEpisode(line, signal, target.highlight).catch(err => {
      if (target.traceId && err.status === 404) return null;
      throw err;
    });
    if (target.traceId) {
      index = episode?.traces?.findIndex(trace => trace.id === target.traceId) ?? -1;
      if (index < 0) {
        // Rotation can replace a line between the table and the transcript.
        // Resolve the ID once more. Never display an unrelated trace.
        if (!target.rechecked && !signal.aborted) {
          const latest = await findCompletedTrace(state.run, target.traceId, signal);
          if (signal.aborted || requestVersion !== episodeOpenVersion) return;
          const next = latest.episodes[0]?.line;
          if (Number.isSafeInteger(next) && next > 0)
            return openEpisode(next, { traceId: target.traceId, rechecked: true });
        }
        throw new Error("linked trace is no longer in this episode");
      }
    }
  } catch (err) {
    if (requestVersion === episodeOpenVersion) {
      $("#tm-timeline").hidden = true;
      $("#tm-messages").hidden = false;
      resetTranscript(emptyState("could not load episode", err.message));
    }
    return;
  }
  if (line !== currentLine || requestVersion !== episodeOpenVersion) return;
  currentEpisode = episode;
  if (target.messageRetry) episode._messageRetry = target.messageRetry;
  currentTraceIdx = index ?? target.trace ?? traceOrder(episode.traces)[0] ?? 0;
  currentBranchIdx = target.branch ?? 0;
  currentEvidenceView = target.evidence ?? null;
  traceView = !target.highlight && !target.messageRetry && currentEvidenceView == null ? preferredTraceView : "transcript";
  if (episode.pendingInfo && !state.traces.preview) finishEpisodeInfo(episode, line, episodeController.signal);
  await showTraceView(true);
  await episode._tokensPending?.promise;
}

function closeDrawer() {
  releaseEpisodeView();
  resetTranscript("");
  $("#trace-modal").hidden = true;
  $("#drawer-backdrop").hidden = true;
  $("#tm-back").hidden = true;
  reportOrigin = null;
  pendingHighlight = null;
  updateHash();
}

// Child indexes in write order give the same lexicographic fork order as
// sorting every full path. Keep just the leaf and first descendant branch
// of each node. A common prefix can be many thousands of messages long.
const branchIndexes = new WeakMap();
function traceBranches(trace) {
  const nodes = trace.nodes || [];
  const n = nodes.length;
  const cached = branchIndexes.get(nodes);
  if (cached?.count === n) return cached;
  // Parents are immutable in live deltas. Appends change the node count,
  // and a replacement snapshot has its own nodes array.
  const parent = new Int32Array(n);
  const child = new Int32Array(n).fill(-1);
  const sibling = new Int32Array(n);
  const first = new Int32Array(n).fill(-1);
  const stack = [], leaves = [];
  for (let i = 0; i < n; i++) {
    const p = nodes[i]?.parent;
    if (Number.isInteger(p) && p >= 0 && p < n) {
      parent[i] = p;
      sibling[i] = child[p];
      child[p] = i;
    } else {
      parent[i] = -1;
      stack.push(i);
    }
  }
  stack.reverse();
  function walk() {
    while (stack.length) {
      const i = stack.pop();
      first[i] = leaves.length;
      const depth = stack.length;
      for (let j = child[i]; j >= 0; j = sibling[j]) if (first[j] < 0) stack.push(j);
      if (stack.length === depth) leaves.push(i);
    }
  }
  walk();
  // A malformed cycle lacks a root. Cut the cycle for display rather
  // than trapping the browser in an unbounded parent walk.
  for (let i = 0; i < n; i++) if (first[i] < 0) {
    parent[i] = -1;
    stack.push(i);
    walk();
  }
  let last, path;
  const index = {
    count: n, length: leaves.length, first,
    path(branch) {
      const leaf = leaves[branch];
      if (leaf == null) return;
      if (leaf === last) return path;
      path = [];
      for (let i = leaf; i >= 0; i = parent[i]) path.push(i);
      last = leaf;
      return path.reverse();
    },
  };
  branchIndexes.set(nodes, index);
  return index;
}

/* branch -1 = the concatenated conversation view: every node once, top to bottom
   in write order, so shared prefixes never repeat */
function currentPath(trace, branches) {
  if (currentBranchIdx === -1) return (trace.nodes || []).map((_, i) => i);
  return branches.path(Math.min(currentBranchIdx, branches.length - 1)) || [];
}

function messageText(message) {
  const content = message?.content;
  if (typeof content === "string") return content;
  if (Array.isArray(content))
    return content.map((part) => (part == null ? "[null]" : part.type === "text" ? part.text : `[${part.type}]`)).join("");
  return content == null ? "" : JSON.stringify(content);
}

function reasoningText(content) {
  return typeof content === "string" ? content : content == null ? "" : JSON.stringify(content, null, 2);
}

/* logprobs may cover only masked positions; map token index -> logprob index */
function alignedSignal(node, values) {
  const n = (node.token_ids || []).length;
  if (!Array.isArray(values) || !values.length) return () => null;
  if (values.length === n) return (i) => values[i];
  const mask = node.mask || [];
  const index = new Array(n).fill(null);
  let j = 0;
  for (let i = 0; i < n; i++) if (mask[i]) index[i] = j++;
  if (j !== values.length) return () => null;
  return (i) => (index[i] == null ? null : values[index[i]]);
}

/* per-episode normalization constants for the token-signal overlays, plus the
   run's IPO eps for the stable mask (server-stamped on annotated traces) */
function episodeSignalScales(trace) {
  if (trace._scales) return trace._scales;
  let maxAbsAdv = 0, maxEntropy = 0, maxKl = 0;
  for (const node of trace.nodes || []) {
    for (const a of node.advantages || []) maxAbsAdv = Math.max(maxAbsAdv, Math.abs(a));
    for (const h of node.entropies || []) if (h != null) maxEntropy = Math.max(maxEntropy, h);
    const trainer = node.trainer_logprobs, inference = node.logprobs;
    if (Array.isArray(trainer) && Array.isArray(inference) && trainer.length === inference.length)
      for (let j = 0; j < trainer.length; j++) {
        if (trainer[j] == null || inference[j] == null) continue;
        const dlp = trainer[j] - inference[j];
        maxKl = Math.max(maxKl, Math.exp(dlp) - dlp - 1);
      }
  }
  return { maxAbsAdv, maxEntropy, maxKl, eps: trace.train_annotations?.eps ?? 0.1 };
}

const SIGNAL_LABELS = {
  advantage: "Advantage",
  entropy: "Entropy",
  mismatch_kl: "Mismatch",
  stable_mask: "The stable mask",
  mask: "The loss mask",
  is_content: "The content mask",
};

/* how many of a node's tokens the signal would actually colour. ``limit`` stops the
   walk early for callers that only need to know whether it colours anything at all */
const SIGNAL_BITS = { mask: 1, is_content: 2, advantage: 4, entropy: 8, mismatch_kl: 16, stable_mask: 16 };
function paintedCount(node, signal, scales, limit = Infinity) {
  if (node._flags != null && !node.token_ids) {
    if (signal === "advantage" && !scales.maxAbsAdv) return 0;
    if (signal === "entropy" && !scales.maxEntropy) return 0;
    if (signal === "mismatch_kl" && !scales.maxKl) return 0;
    return (node._flags & SIGNAL_BITS[signal]) ? 1 : 0;
  }
  const n = node.token_ids?.length || 0;
  const count = (at) => {
    let painted = 0;
    for (let i = 0; i < n && painted < limit; i++) if (at(i) != null) painted++;
    return painted;
  };
  if (!n) return 0;
  if (signal === "mask") return count((i) => node.mask?.[i] || null);
  if (signal === "is_content") return count((i) => node.is_content?.[i] || null);
  if (signal === "advantage") return scales.maxAbsAdv > 0 ? count(alignedSignal(node, node.advantages)) : 0;
  if (signal === "entropy") return scales.maxEntropy > 0 ? count(alignedSignal(node, node.entropies)) : 0;
  if (signal === "mismatch_kl" && !(scales.maxKl > 0)) return 0;
  // the mismatch and the stable mask both read the trainer against the sampler
  const trainerAt = alignedSignal(node, node.trainer_logprobs);
  const logprobAt = alignedSignal(node, node.logprobs);
  return count((i) => (trainerAt(i) != null && logprobAt(i) != null ? 1 : null));
}

// Compact coverage is a set of availability bits, with one scale
// per trace. Union the bits once, including the zero-advantage marker.
// Older transcripts with inline streams still need per-node alignment.
function signalNodes(trace, path) {
  let tokens = 0, flags = 0;
  for (const index of path) {
    const node = trace.nodes[index];
    if (!node) continue;
    if (node.token_ids) return path.map(i => trace.nodes[i]).filter(Boolean);
    tokens += node.token_count ?? 0;
    flags |= node._flags;
    if (node.advantages?.length) flags |= 32;
  }
  return [{token_count: tokens, _flags: flags}];
}

/* Why the selected signal coloured nothing, or null when it coloured something. An
   overlay that paints nothing is indistinguishable from a broken one, so each way of
   coming up empty names itself rather than leaving the reader to guess. */
function signalNote(trace, nodes, signal, scales) {
  if (!signal) return null;
  const tokens = nodes.reduce((total, node) => total + (node.token_count ?? node.token_ids?.length ?? 0), 0);
  if (nodes.some((node) => paintedCount(node, signal, scales, 1))) return null;
  const label = SIGNAL_LABELS[signal] || signal;
  const isEval = trace.info?.kind === "eval";
  if (!tokens)
    return [
      "no tokens to colour",
      `${label} colours recorded tokens, and this trace recorded none.` +
        (isEval ? " Eval rollouts are sampled through the chat API, which returns text rather than tokens." : ""),
    ];
  if (TRAINER_SIGNALS.has(signal) && !trace.train_annotations)
    return [
      "no trainer streams",
      `${label} comes from the trainer. ` +
        (isEval
          ? "The trainer only sees train episodes, so an eval episode never carries recomputed logprobs."
          : trace.info?.effective
            ? "This episode shipped in a batch, but the trainer has not annotated it yet."
            : "This episode has not shipped in a batch, so the trainer has not trained it yet."),
    ];
  if (TRAINER_SIGNALS.has(signal)) {
    // the stable mask paints wherever both logprobs exist, so it reads coverage
    // without a scale - a zero mismatch is only news once the tokens are covered
    if (signal !== "entropy" && nodes.some((node) => paintedCount(node, "stable_mask", scales, 1)))
      return ["no mismatch", "The trainer's logprobs match the sampling logprobs exactly on every token here."];
    return [
      "not covered on this branch",
      `The trainer annotated this episode, but its streams reach none of this branch's tokens, so ${label.toLowerCase()} has nothing to colour.`,
    ];
  }
  if (signal === "advantage")
    return nodes.some((node) => node.advantages?.length || (node._flags & 32))
      ? ["every advantage is 0", "Every member of this trace's group scored the same reward, so the group carries no learning signal."]
      : [
          "no advantage assigned",
          trace.info?.effective
            ? "This trace shipped in a batch but carries no advantage stream."
            : "A trace is assigned its advantage when a batch ships it. This one has not shipped in a batch.",
        ];
  return [`${label.toLowerCase()} is empty`, `No token on this branch is in ${label.toLowerCase()}.`];
}

/* Disable the overlays this episode cannot show, each labelled with the reason, and
   return the one to actually render with. The selection stays as the reader left it -
   it is sticky across episodes - so an episode that cannot honour it falls back to
   plain text here and picks the choice back up on an episode that carries it. */
function resolveSignal(trace, path, scales) {
  const select = $("#token-signal");
  const compact = !trace._scales && trace.nodes?.some((node) => node.token_count);
  const nodes = compact ? null : signalNodes(trace, path);
  let unavailable = 0;
  for (const option of select.options) {
    const note = option.value && !compact ? signalNote(trace, nodes, option.value, scales) : null;
    option.disabled = !!note;
    if (note) {
      option.dataset.reason = note[0];
      option.title = note[1];
      unavailable++;
    } else {
      delete option.dataset.reason;
      option.title = "";
    }
  }
  // every overlay is empty here, so say it once rather than only per option
  if (unavailable === select.options.length - 1) select.dataset.note = "no token overlay available";
  else delete select.dataset.note;
  syncDressedSelects();
  return compact || select.selectedOptions[0]?.disabled ? "" : select.value;
}

function renderTokenNode(node, signal, scales, offset = 0) {
  const ids = node.token_ids || [];
  const strs = node.token_strs;
  const logprobAt = alignedSignal(node, node.logprobs);
  const advantageAt = alignedSignal(node, node.advantages);
  const trainerLpAt = alignedSignal(node, node.trainer_logprobs);
  const entropyAt = alignedSignal(node, node.entropies);
  const spans = ids.map((id, i) => {
    const text = strs?.[i] ?? ` ${id} `;
    const logprob = logprobAt(i), advantage = advantageAt(i);
    const trainerLp = trainerLpAt(i), entropy = entropyAt(i);
    const dlp = trainerLp != null && logprob != null ? trainerLp - logprob : null;
    const kl = dlp != null ? Math.exp(dlp) - dlp - 1 : null;
    const probDelta = dlp != null ? Math.exp(trainerLp) - Math.exp(logprob) : null;
    let bg = "";
    if (signal === "advantage" && advantage != null && scales.maxAbsAdv > 0) {
      const alpha = Math.min(1, Math.abs(advantage) / scales.maxAbsAdv) * 0.45;
      bg = `background:rgba(${advantage > 0 ? "182,255,60" : "255,69,57"},${alpha.toFixed(3)})`;
    } else if (signal === "entropy" && entropy != null && scales.maxEntropy > 0) {
      bg = `background:rgba(94,234,212,${(Math.min(1, entropy / scales.maxEntropy) * 0.5).toFixed(3)})`;
    } else if (signal === "mismatch_kl" && kl != null && scales.maxKl > 0) {
      bg = `background:rgba(255,69,57,${(Math.min(1, kl / scales.maxKl) * 0.55).toFixed(3)})`;
    } else if (signal === "stable_mask" && probDelta != null) {
      // the IPO mask: a token whose probability moved further than eps is dropped
      bg =
        probDelta > scales.eps ? "background:rgba(255,69,57,0.35)"
        : probDelta < -scales.eps ? "background:rgba(255,176,32,0.35)"
        : "background:rgba(74,158,255,0.15)";
    } else if (signal === "mask" && node.mask?.[i]) {
      bg = "background:rgba(74,158,255,0.3)";
    } else if (signal === "is_content" && node.is_content?.[i]) {
      bg = "background:rgba(252,218,164,0.28)";
    }
    let tip = `#${offset + i} id=${id}`;
    if (signal === "advantage" && advantage != null) tip += ` adv=${fmtNum(advantage)}`;
    else if (signal === "entropy" && entropy != null) tip += ` H=${entropy.toFixed(4)} nats`;
    else if (signal === "mismatch_kl" && kl != null)
      tip += ` trainer=${trainerLp.toFixed(4)} inference=${logprob.toFixed(4)} kl=${kl.toFixed(6)}`;
    // the mask reads in probabilities, since eps is a probability distance
    else if (signal === "stable_mask" && probDelta != null)
      tip +=
        ` p_trainer=${Math.exp(trainerLp).toFixed(4)} p_inference=${Math.exp(logprob).toFixed(4)}` +
        ` Δp=${probDelta.toFixed(4)} eps=${scales.eps} ${Math.abs(probDelta) > scales.eps ? `masked ${probDelta > 0 ? "high" : "low"}` : "kept"}`;
    else if (signal === "mask") tip += ` mask=${node.mask?.[i] ?? "?"}`;
    else if (signal === "is_content") tip += ` content=${node.is_content?.[i] ?? "?"}`;
    return `<span class="tok" style="${bg}" data-tip="${esc(tip)}">${esc(text)}</span>`;
  });
  return spans.join("");
}

/* tool calls render directly as python-style calls, e.g. ipython("!ls -la /app") */
function pyLiteral(value) {
  if (value === null) return "None";
  if (value === true) return "True";
  if (value === false) return "False";
  if (typeof value === "string") return JSON.stringify(value);
  if (typeof value === "number") return String(value);
  return JSON.stringify(value);
}

function toolCallHtml(toolCall, results = "", blocks) {
  return `<div class="tool-call">${entryText(toolCallText(toolCall), blocks)}${results}</div>`;
}

// A partial record can have a missing call between two valid ones.
// Keep the original indices for result links, copy and timeline jumps.
const NO_CALLS = Object.freeze([]);
const callList = value => Array.isArray(value) ? value : NO_CALLS;

function toolCallText(toolCall) {
  if (toolCall == null) return "[null]";
  const name = toolCall.function?.name ?? toolCall.name ?? "?";
  const raw = toolCall.function?.arguments ?? toolCall.arguments;
  // A single string argument is shown as a JSON literal. Reuse its spelling
  // if every character is already canonical. Unusual JSON, Unicode escapes
  // and surrogate pairs use the regular parse/stringify path below.
  if (typeof raw === "string" && raw.length >= 65536 && raw.endsWith('"}')) {
    const start = /^\{"[^"\\\x00-\x1f]{1,128}": ?"/.exec(raw)?.[0].length;
    const end = raw.length - 2;
    if (start && start <= end) {
      const part = /^[^"\\\x00-\x1f\ud800-\udfff]*(?:\\["\\bfnrt][^"\\\x00-\x1f\ud800-\udfff]*)*$/;
      // Bound regex stack usage. Only an escape pair can cross a valid cut.
      let i = start;
      while (i < end) {
        let next = Math.min(i + 16384, end);
        if (!part.test(raw.slice(i, next))) {
          if (next === end || raw[next - 1] !== "\\" || !part.test(raw.slice(i, next + 1))) break;
          next++;
        }
        i = next;
      }
      if (i === end) return `${name}(${raw.slice(start - 1, end + 1)})`;
    }
  }
  let args;
  try {
    const parsed = typeof raw === "string" ? JSON.parse(raw) : raw;
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      const entries = Object.entries(parsed);
      // one argument reads best positionally: ipython("!ls -la /app")
      args = entries.length === 1 ? pyLiteral(entries[0][1]) : entries.map(([k, v]) => `${k}=${pyLiteral(v)}`).join(", ");
    } else args = pyLiteral(parsed);
  } catch {
    args = String(raw ?? "");
  }
  return `${name}(${args})`;
}

function reasoningBlock(text, ranges, blocks) {
  // A highlight in the reasoning opens the block.
  const marked = !!ranges;
  return (
    `<details class="sub"${marked ? " open" : ""}><summary><span class="sub-name">Reasoning</span>` +
    `<span class="entry-preview">${preview(text, 140)}</span>` +
    `<span class="entry-chev">›</span></summary>` +
    `<div class="entry-body">${marked ? quoteMarkedHtml(text, ranges, blocks) : entryText(text, blocks)}</div></details>`
  );
}

function normalizedTools(tools) {
  if (tools == null) return [];
  return Array.isArray(tools) ? tools : [tools];
}

function toolParts(tool, index) {
  if (!tool || typeof tool !== "object" || Array.isArray(tool))
    return { name: `tool ${index + 1}`, description: "Malformed tool definition", parameters: tool };
  const value = tool.function && typeof tool.function === "object" ? tool.function : tool;
  return {
    name: typeof value.name === "string" && value.name ? value.name : `tool ${index + 1}`,
    description: typeof value.description === "string" ? value.description : "No description recorded.",
    parameters: value.parameters ?? value.input_schema ?? value.schema ?? null,
  };
}

// HTML drops one leading newline after a pre start tag.
const preText = (s) => s.replace(/^\0*(?:\r\n?|\n)/, "");

// Headers and tails keep their markup across live updates, outside the
// paged message body. Defer their giant wrapped fields in the same way.
function detailHtml(value, { prefix = "", pre = false } = {}) {
  const text = String(value);
  const escape = (s) => s.replaceAll("&", "&amp;").replaceAll("<", "&lt;");
  if (text.length < ENTRY_TEXT_LIMIT) return prefix + escape(text);
  const body = pre ? preText(text) : text;
  const sections = [];
  for (let from = 0; from < body.length;) {
    const to = textBlockEnd(body, from);
    const part = body.slice(from, to);
    // Separate adjacent text nodes for shaping. An empty comment keeps
    // native selection and Find connected across the inline runs.
    const html = textRuns(part)?.map(escape).join("<!---->") ?? escape(part);
    const lines = Math.max(Math.ceil(part.length / 80), part.split("\n").length - 1);
    const budget = TRANSCRIPT_RESERVE * part.length / body.length;
    const height = lines * 18 > budget ? budget + "px" : "auto " + lines + "lh";
    sections.push(`<span class="entry-text-section" style="contain-intrinsic-block-size:${height}">${from ? "" : prefix}${html}</span>`);
    from = to;
  }
  return sections.join("");
}

function toolDefinitionsHtml(trace) {
  const tools = normalizedTools(trace.tools);
  if (!tools.length) return "";
  const names = tools.map((tool, i) => toolParts(tool, i).name);
  const body = tools.map((tool, i) => {
    const parts = toolParts(tool, i);
    const schema = parts.parameters == null ? "No parameters/schema recorded." :
      typeof parts.parameters === "string" ? parts.parameters : JSON.stringify(parts.parameters, null, 2);
    return (
      `<details class="tool-definition"><summary><span class="tool-def-name">${esc(parts.name)}</span>` +
      `<span class="entry-preview">${preview(parts.description, 140)}</span>` +
      `<button class="icon-btn" data-copy-tool="${i}" title="copy full tool definition">${COPY_SVG}</button>` +
      `<span class="entry-chev">›</span></summary>` +
      `<div class="tool-description">${detailHtml(parts.description)}</div>` +
      `<div class="schema-head"><span>Parameters / JSON schema</span>` +
      `<button class="icon-btn" data-copy-schema="${i}" title="copy parameters/schema">${COPY_SVG}</button></div>` +
      `<pre class="tool-schema">${esc(schema)}</pre></details>`
    );
  }).join("");
  return (
    `<details class="tool-definitions"><summary><span class="context-label">Tool definitions</span>` +
    `<span class="chip">${tools.length} tool${tools.length === 1 ? "" : "s"}</span>` +
    `<span class="entry-preview">${esc(names.join(", "))}</span>` +
    `<button class="icon-btn" data-copy-tools title="copy all tool definitions">${COPY_SVG}</button>` +
    `<span class="entry-chev">›</span></summary>` +
    body + `</details>`
  );
}

const TASK_SCAFFOLD_FIELDS = new Set([
  "idx", "name", "description", "prompt", "system_prompt", "image", "workdir",
  "network_allow", "network_block", "artifacts", "timeout", "resources",
]);
const TASK_EVIDENCE_FIELD_ORDER = new Map([["question", 0], ["answer", 1]]);

function evidenceText(value) {
  if (typeof value === "string") return value;
  return JSON.stringify(value, null, 2);
}

function evidencePre(text, blocks) {
  if (!blocks || text.length < ENTRY_TEXT_LIMIT) return esc(text);
  const value = preText(text);
  return value.length < ENTRY_TEXT_LIMIT ? esc(text) : entryText(value, blocks);
}

function taskEvidenceHtml(trace, blocks) {
  const data = trace.task?.data;
  if (!data || typeof data !== "object") return "";
  const fields = Object.entries(data)
    .filter(([key, value]) => !TASK_SCAFFOLD_FIELDS.has(key) && value != null)
    .sort(
      ([a], [b]) =>
        (TASK_EVIDENCE_FIELD_ORDER.get(a) ?? 2) - (TASK_EVIDENCE_FIELD_ORDER.get(b) ?? 2)
    );
  if (!fields.length) return "";
  const previewKeys = fields.map(([key]) => key).join(" · ");
  const body = fields
    .map(
      ([key, value]) =>
        `<section class="evidence-field"><header><span>${esc(key)}</span>` +
        `<button class="icon-btn" data-copy-task="${esc(key)}" title="copy ${esc(key)}">${COPY_SVG}</button></header>` +
        `<pre>${evidencePre(evidenceText(value), blocks)}</pre></section>`
    )
    .join("");
  return (
    `<details class="task-evidence standalone" open><summary><span class="context-label">Task data</span>` +
    `<span class="entry-preview">${esc(previewKeys)}</span><span class="entry-chev">›</span></summary>` +
    `<div class="evidence-fields">${body}</div></details>`
  );
}

function judgeEvidenceHtml(trace, blocks) {
  const records = Array.isArray(trace.info?.judge_calls) ? trace.info.judge_calls : [];
  if (!records.length) return "";
  const calls = records
    .map((record, index) => {
      const header =
        `<details class="entry judge-entry" open><summary><span class="entry-num">J${String(index + 1).padStart(2, "0")}</span>` +
        `<span class="entry-role">${esc(record?.name)}</span>`;
      const controls =
        `<button class="icon-btn" data-copy-judge="${index}" title="copy judge call">${COPY_SVG}</button>` +
        `<span class="entry-chev">›</span></summary>`;
      const request = record?.request;
      const response = record?.response;
      const messages = request?.messages;
      const invalid = message => message == null || (Array.isArray(message.content) && message.content.includes(null));
      if (!Array.isArray(messages) || !response || messages.some(invalid) || (response.message && invalid(response.message))) {
        // A partial record should not hide the other judge calls.
        const raw = JSON.stringify(record, null, 2) ?? "null";
        return header + '<span class="entry-preview">incomplete judge call</span>' + controls +
          `<section class="judge-result"><pre>${evidencePre(raw, blocks)}</pre></section></details>`;
      }
      const responseText = messageText(response.message);
      const { input, cached, output } = normalizedCallUsage(response.usage);
      const chips = [];
      if (request.model) chips.push(request.model);
      if (input != null) chips.push(`${fmtCompact(input)} in`);
      if (cached != null) chips.push(`${fmtCompact(cached)} cache`);
      if (output != null) chips.push(`${fmtCompact(output)} out`);
      // A judge prompt can repeat the whole transcript. Estimate row
      // heights before layout so a Find jump stays close to its match.
      const cols = messages.length > 40 ? Math.max(20, ($("#tm-messages").clientWidth - 170) / 7) : 0;
      const prompt = messages.map((message, messageIndex) => {
        const text = messageText(message);
        let style = "";
        if (cols) {
          let lines = 1;
          for (let i = text.indexOf("\n"); i >= 0 && lines < 1024; i = text.indexOf("\n", i + 1)) lines++;
          const height = Math.min(TRANSCRIPT_RESERVE / messages.length, 18 + 17 * Math.max(lines, Math.ceil(text.length / cols)));
          style = ` style="contain-intrinsic-block-size:auto ${height}px"`;
        }
        return `<section class="judge-message"${style}><header><span>${String(messageIndex + 1).padStart(2, "0")}</span>` +
          `<strong>${esc(message.role || "message")}</strong></header>` +
          `<div>${entryText(text, blocks)}</div></section>`;
      }).join("");
      const parsed = response.parsed == null
        ? ""
        : `<section class="judge-result parsed"><header>Parsed verdict</header><pre>${evidencePre(evidenceText(response.parsed), blocks)}</pre></section>`;
      return (
        header +
        `<span class="entry-preview">${preview(responseText, 180)}</span>` +
        chips.map((chip) => `<span class="chip">${esc(chip)}</span>`).join("") +
        controls +
        `<div class="judge-call-grid"><section class="judge-request"><header>Judge prompt</header>${prompt}</section>` +
        `<section class="judge-result"><header>Judge response</header><pre>${evidencePre(responseText, blocks)}</pre></section>${parsed}</div>` +
        `</details>`
      );
    })
    .join("");
  return (
    `<div class="judging-divider"><span>Judging</span><span>${records.length} call${records.length === 1 ? "" : "s"}</span></div>` +
    calls
  );
}

function renderedTokensHtml(trace, branches) {
  const rendered = renderedSelection(currentEpisode) ?? { status: "missing_token_ids" };
  const errors = scopedErrorsHtml("trace", scopedErrors(currentEpisode, trace).trace);
  const path = currentPath(trace, branches);
  const tokenCount = path.reduce((count, index) => count + (trace.nodes[index]?.token_count || 0), 0);
  const unavailable = {
    missing_token_ids: ["no recorded token IDs", "This trace cannot provide post-renderer text because its nodes have no token_ids."],
    missing_model: ["tokenizer model unavailable", "Neither renderer_model_name nor the run model was recorded."],
    tokenizer_unavailable: ["tokenizer unavailable", `Could not load the recorded renderer tokenizer${rendered.model ? ` (${rendered.model})` : ""}. Token IDs remain authoritative.`],
    decode_error: ["recorded tokens could not be decoded", "The tokenizer was found, but it could not decode this recorded sequence."],
  };
  const scales = episodeSignalScales(trace);
  const signal = resolveSignal(trace, path, scales);
  if (signal && tokenCount) {
    const body = renderedTokenHosts(trace, path);
    return errors + renderedBoxHtml(tokenCount, body, rendered.text != null);
  }
  if (rendered.text == null) {
    const [title, detail] = unavailable[rendered.status] ?? ["rendered text unavailable", "The recorded token sequence could not be decoded."];
    return errors + emptyState(title, detail);
  }
  return errors + renderedBoxHtml(tokenCount, "", true);
}

/* the whole point of this view is the sequence, so it is always open and leads with
   it rather than a preview of what is right below */
function renderedBoxHtml(tokenCount, body, canCopyText) {
  return (
    `<div class="rendered-transcript">` +
    `<div class="rendered-head"><span class="context-label">Rendered tokens/text</span>` +
    `<span class="chip">${fmtCompact(tokenCount)} tokens</span>` +
    `<div class="spacer"></div>` +
    (canCopyText ? `<button class="icon-btn" data-copy-rendered="text" title="copy decoded text">${COPY_SVG}</button>` : "") +
    `<button class="icon-btn" data-copy-rendered="ids" title="copy authoritative token IDs">IDs</button></div>` +
    `<pre class="rendered-text">${body}</pre></div>`
  );
}

let entriesObserver = null;

/* Errors carried by the episode and by the open trace, each split by what they mean.
   Verifiers keeps every attempt's errors on the final record and stamps success as `ok`,
   so the errors of an ok episode or trace are history it recovered from, while a failed
   one's errors describe its outcome. A failure recorded on both the episode and its
   trace shows once, as the trace's, keeping whichever copy carries the traceback. */
function scopedErrors(ep, trace) {
  const record = (error) => (error && typeof error === "object" ? error : { message: String(error) });
  const key = (r) => `${r.type ?? "Error"}|${r.message ?? ""}`;
  const keep = (map, r) => {
    const kept = map.get(key(r));
    if (!kept || (!kept.traceback && r.traceback)) map.set(key(r), r);
  };
  const onTrace = new Map();
  for (const error of trace?.errors || []) keep(onTrace, record(error));
  const onEpisode = new Map();
  for (const error of ep.errors || []) {
    const r = record(error);
    if (onTrace.has(key(r))) keep(onTrace, r);
    else keep(onEpisode, r);
  }
  const split = (records, ok) => ({ failed: ok ? [] : records, recovered: ok ? records : [] });
  return { episode: split([...onEpisode.values()], ep.ok), trace: split([...onTrace.values()], trace?.ok) };
}

function errorEntryHtml(scope, record) {
  const type = record.type ?? "Error";
  const message = record.message ?? "No error message";
  const traceback = Array.isArray(record.traceback) ? record.traceback.join("") : record.traceback;
  const prefix = `<span class="trace-error-scope">${scope} error</span><span class="trace-error-type">${esc(type)}</span> `;
  return (
    `<div class="trace-error-message">${detailHtml(message, { prefix })}</div>` +
    (traceback
      ? `<details class="trace-error-tb"><summary><span>traceback</span><span class="entry-chev">›</span></summary><pre>${detailHtml(traceback, { pre: true })}</pre></details>`
      : "")
  );
}

function scopedErrorsHtml(scope, { failed, recovered }) {
  const banners = failed.length
    ? `<div class="trace-errors">${failed.map((record) => `<section class="trace-error-banner">${errorEntryHtml(scope, record)}</section>`).join("")}</div>`
    : "";
  const history = recovered.length
    ? `<details class="trace-recovered"><summary><span>recovered from ${recovered.length} ${scope} error${recovered.length === 1 ? "" : "s"} in earlier attempts</span><span class="entry-chev">›</span></summary>` +
      recovered.map((record) => `<section class="trace-recovered-item">${errorEntryHtml(scope, record)}</section>`).join("") +
      `</details>`
    : "";
  return banners + history;
}

function episodeRowClass(ep) {
  if (ep.timeout) return "timeout";
  if (!ep.ok) return "err";
  return ep.num_errors ? "retried" : "";
}

function episodeRowTitle(ep) {
  const n = ep.num_errors || 0;
  const errors = `${n || 1} error${n === 1 ? "" : "s"}`;
  const timeout = ep.timeout ? `timed out (${ep.stop_condition ?? "timeout"})` : "";
  if (!ep.ok) return [timeout, errors].filter(Boolean).join(" · ");
  if (timeout) return timeout;
  return n ? `recovered from ${errors} in earlier attempts` : "";
}


function normalizedCallUsage(usage) {
  usage ??= {};
  let input = usage.prompt_tokens;
  let cached = usage.cached_input_tokens;
  if (cached == null) {
    cached = usage.prompt_tokens_details?.cached_tokens;
    if (input != null && cached) input = Math.max(0, input - cached);
  }
  return {
    input,
    cached,
    output: usage.completion_tokens,
    reasoning: usage.reasoning_tokens ?? usage.completion_tokens_details?.reasoning_tokens,
    cost: usage.cost,
  };
}

function modelCallError(call) {
  if (!call.error) return null;
  return typeof call.error === "object" ? call.error : { message: String(call.error) };
}

function modelCallErrorHtml(call) {
  const error = modelCallError(call);
  return error ? `<div class="model-call-error">${errorEntryHtml("model call", error)}</div>` : "";
}

// Keep a detached summary of an oversized immutable message. A token
// overlay needs only the summary unless the user requests a copy.
const overlayPreviews = new WeakMap();

// A missing call, or an ID present only on another branch, can force
// a walk to the root for every result. For such traces index all links
// in one traversal, restoring shadowed IDs whenever we leave a branch.
function toolOwners(nodes) {
  const root = nodes.length;
  const child = new Int32Array(root + 1).fill(-1), sibling = new Int32Array(root);
  for (let i = 0; i < root; i++) {
    const p = nodes[i].parent;
    const parent = Number.isInteger(p) && p >= 0 && p < root ? p : root;
    sibling[i] = child[parent];
    child[parent] = i;
  }
  const owners = new Array(root), path = new Map(), todo = [root];
  while (todo.length) {
    const i = todo.pop();
    if (i < 0) {
      for (const call of nodes[~i].message.tool_calls) path.set(call?.id, path.get(call?.id).outer);
      continue;
    }
    const message = nodes[i]?.message;
    if (message?.role === "tool") owners[i] = path.get(message.tool_call_id) ?? null;
    const calls = callList(message?.tool_calls);
    if (calls.length) {
      todo.push(~i);
      // Match the first occurrence when a single node repeats an ID.
      for (let j = calls.length - 1; j >= 0; j--) {
        const call = calls[j];
        path.set(call?.id, {parent: i, call, outer: path.get(call?.id)});
      }
    }
    for (let j = child[i]; j >= 0; j = sibling[j]) todo.push(j);
  }
  return owners;
}

function linkToolResults(nodes, messagePath) {
  const toolResults = new Map(), resultOwners = new Map();
  let budget = 2 * nodes.length + 64, owners;
  for (const idx of messagePath) {
    const node = nodes[idx];
    if (node.message?.role !== "tool" || !node.message.tool_call_id) continue;
    if (budget <= 0) owners ??= toolOwners(nodes);
    const match = owners?.[idx];
    let parent = match?.parent, call = match?.call;
    // Ordinary results are adjacent to their call. Keep that path cheap
    // and retain the bounded walk for malformed cycles outside the tree.
    if (match === undefined) {
      let remaining = nodes.length;
      for (let p = node.parent; p != null && nodes[p] && remaining--; p = nodes[p].parent) {
        const calls = callList(nodes[p].message?.tool_calls);
        budget -= 1 + calls.length;
        call = calls.find(c => c?.id === node.message.tool_call_id);
        if (call) {
          parent = p;
          break;
        }
      }
    }
    if (!call) continue;
    appendToGroup(toolResults, call, idx);
    resultOwners.set(idx, parent);
  }
  return {toolResults, resultOwners};
}

function renderMessages(ep, trace, branches) {
  releaseTokenView();
  if (messagePages && (!currentLive || !trace || currentEvidenceView || messagePages.branch !== currentBranchIdx || (messagePages.tag && messagePages.tag !== ep.bodyTag))) releaseMessagePages();
  const container = $("#tm-messages");
  entriesObserver?.disconnect();
  entriesObserver = null;
  const errorsHtml = scopedErrorsHtml("trace", scopedErrors(ep, trace).trace);
  if (!trace) {
    container.innerHTML = errorsHtml + emptyState("no traces", "this episode carries no trace data");
    return;
  }
  if (currentEvidenceView === "task") {
    const blocks = [];
    container.innerHTML = errorsHtml + (taskEvidenceHtml(trace, blocks) || emptyState("no task data", "this trace carries no task-specific evidence"));
    fillEntryText(container, blocks);
    return;
  }
  if (currentEvidenceView === "judge") {
    const blocks = [];
    const judgesHtml = judgeEvidenceHtml(trace, blocks);
    container.innerHTML = errorsHtml + (judgesHtml ? `<div class="judging-view">${judgesHtml}</div>` : emptyState("no judge calls", "this trace has no recorded judge evidence"));
    fillEntryText(container, blocks);
    return;
  }
  if (!currentLive && loadTranscriptTokens(ep, container)) return;
  if (!currentLive && state.traces.viewMode === "rendered") {
    container.innerHTML = renderedTokensHtml(trace, branches);
    const pre = container.querySelector(".rendered-text");
    if (pre && !pre.hasChildNodes()) showRenderedText(pre, container, ep);
    else if (pre) observeTokenHosts(container, ep, $("#token-signal").value, episodeSignalScales(trace));
    return;
  }
  const path = currentPath(trace, branches);
  const concatenated = currentBranchIdx === -1;
  const pending = currentLive ? trace.pending || [] : [];
  const nodes = !pending.length ? trace.nodes : [...trace.nodes, ...pending.map((message, i) => ({
    message, parent: i ? trace.nodes.length + i - 1 : path.at(-1),
  }))];
  const messagePath = !pending.length ? path : [...path, ...pending.map((_, i) => trace.nodes.length + i)];
  const positions = new Int32Array(nodes.length);
  for (let i = 0; i < messagePath.length; i++) positions[messagePath[i]] = i;
  const {toolResults, resultOwners} = linkToolResults(nodes, messagePath);
  const entryPath = resultOwners.size ? messagePath.filter((idx) => !resultOwners.has(idx)) : messagePath;
  const toolsHtml = toolDefinitionsHtml(trace);
  const systemPosition = path.findIndex((idx) => trace.nodes[idx]?.message?.role === "system");
  const scales = currentLive ? null : episodeSignalScales(trace);
  const signal = currentLive ? "" : resolveSignal(trace, path, scales);
  // Index calls by node without allocating one array and object per
  // call. Reverse insertion keeps the original order of retries.
  const calls = callList(trace.calls);
  const firstCall = calls.length ? new Int32Array(nodes.length) : null;
  const nextCall = new Int32Array(calls.length);
  const unlinked = [];
  for (let i = calls.length - 1; i >= 0; i--) {
    const idx = calls[i]?.node;
    if (Number.isInteger(idx) && idx >= 0 && idx < nodes.length) {
      nextCall[i] = firstCall[idx];
      firstCall[idx] = i + 1; // zero ends the chain
    }
    if (!Number.isInteger(idx) || idx < 0 || idx >= trace.nodes.length)
      unlinked.push({call: calls[i] ?? {}, index: i});
  }
  const callChipHtml = ({ call, index }) => {
    const fields = [`call ${index + 1}`];
    const error = modelCallError(call);
    if (error) {
      fields.push("failed");
      if (error.status_code != null) fields.push(`HTTP ${error.status_code}`);
    }
    if (call.finish_reason) fields.push(call.finish_reason);
    const { input, cached, output } = normalizedCallUsage(call.usage);
    if (input != null) fields.push(`${fmtCompact(input)} in`);
    if (cached != null) fields.push(`${fmtCompact(cached)} cache`);
    if (output != null) fields.push(`${fmtCompact(output)} out`);
    return `<span class="chip${error ? " call-failed" : ""}" data-call-index="${index}">${esc(fields.join(" · "))}</span>`;
  };
  // agent highlights (sticky until the next view command or drawer close)
  const hl =
    pendingHighlight &&
    pendingHighlight.run === state.run &&
    pendingHighlight.step === state.traces.step &&
    pendingHighlight.kind === activeKind() &&
    pendingHighlight.subset === (state.traces.mode === "step" ? "effective" : "all") &&
    pendingHighlight.line === currentLine &&
    pendingHighlight.trace === currentTraceIdx
      ? pendingHighlight
      : null;
  const hlByNode = new Map();
  for (const h of hl?.highlights || []) {
    appendToGroup(hlByNode, h.node, h);
  }
  const required = (roots) => {
    const indices = [...roots];
    for (const idx of indices) {
      for (const call of callList(nodes[idx].message?.tool_calls))
        for (const result of toolResults.get(call) || []) indices.push(result);
    }
    return indices.filter((i) => {
      const node = nodes[i];
      if (!node.deferred) return false;
      if (!signal || !node.token_count || hlByNode.has(i) || node.message?.tool_calls?.length) return true;
      return !resultOwners.has(i) && !overlayPreviews.has(node);
    });
  };
  const entryHtml = (idx, blocks) => {
    const stored = nodes[idx];
    const node = stored.deferred ? { ...stored, message: messagePages.bodies.get(idx) ?? stored.message } : stored;
    const i = positions[idx];
    const isPending = idx >= trace.nodes.length;
    const role = node.message?.role ?? "?";
    const marks = hlByNode.get(idx) || [];
    const chips = [];
    if (isPending) chips.push("awaiting model");
    if (concatenated && node.parent != null && node.parent !== idx - 1) chips.push(`↳ branches from ${node.parent + 1}`);
    if (node.sampled) chips.push("sampled");
    const nodeCalls = [];
    for (let ref = firstCall?.[idx]; ref; ref = nextCall[ref - 1])
      nodeCalls.push({call: calls[ref - 1], index: ref - 1});
    const tokenCount = node.token_count ?? node.token_ids?.length;
    if (!nodeCalls.length && tokenCount) chips.push(`${tokenCount} tok`);
    const text = messageText(node.message);
    const contentMarks = quoteRanges(text, marks, "content");
    const reasoning = node.message?.reasoning_content ?? node.message?.reasoning;
    // a node with no recorded token ids carries nothing to colour - it still shows its
    // message, whole, and says why it is uncoloured
    const overlayable = !!(node.token_count || node.token_ids?.length);
    const showingTokens = !contentMarks && signal && overlayable;
    const showReason = reasoning && (!signal || (!contentMarks && !showingTokens));
    const reasonText = showReason || marks.some(h => !h.field || h.field === "reasoning") ? reasoningText(reasoning) : "";
    const reasoningMarks = quoteRanges(reasonText, marks, "reasoning");
    const marked = !!(contentMarks || reasoningMarks);
    // mark the entries a signal skipped. A prompt entry carries no sampled token, so
    // leaving it uncoloured is the expected result, not a gap.
    if (signal) {
      if (!overlayable) chips.push("no tokens to overlay");
      else if (node.sampled && !paintedCount(node, signal, scales, 1)) chips.push("not covered");
    }
    const whole = signal && !contentMarks && !showingTokens && reasoning ? `${reasonText}\n\n${text}`.trim() : text;
    const body = contentMarks
      ? quoteMarkedHtml(text, contentMarks, blocks)
      : !showingTokens ? entryText(whole, blocks)
      : ep._signalVersion ? tokenHost(idx, tokenCount)
      : renderTokenNode(node, signal, scales);
    const subs = [];
    subs.push(...nodeCalls.map(({ call }) => modelCallErrorHtml(call)));
    // Reasoning is parsed into its own box only in the text view; under a signal the
    // recorded sequence is what is being read, so it stays inline with the message.
    if (reasoning && !signal) subs.push(reasoningBlock(reasonText, reasoningMarks, blocks));
    const toolCalls = callList(node.message?.tool_calls).map((call, j) =>
      toolCallHtml(call, (toolResults.get(stored.message.tool_calls[j]) || []).map((i) => entryHtml(i, blocks)).join(""), blocks)
    );
    const copyButton = isPending ? "" : `<button class="icon-btn" data-copy="${idx}" title="copy message">${COPY_SVG}</button>`;
    if (resultOwners.has(idx)) {
      return `<details class="tool-result${isPending ? " pending" : ""}${marked ? " hl-entry" : ""}" data-node="${idx}"${marked || pendingTimelineNode === idx ? " open" : ""}>` +
        `<summary class="tool-result-meta"><span class="entry-num">${String(i + 1).padStart(2, "0")}</span><span>result</span>` +
        chips.map((c) => `<span class="chip">${esc(c)}</span>`).join("") + nodeCalls.map(callChipHtml).join("") + copyButton + `<span class="entry-chev">›</span></summary>` +
        subs.join("") + `<div class="entry-body">${body}</div></details>`;
    }
    let summary = overlayPreviews.get(stored);
    if (summary == null) {
      summary = preview(text, 180);
      if (!currentLive && stored.deferred && stored.messageBytes >= ENTRY_TEXT_LIMIT &&
          overlayable && !stored.message?.tool_calls?.length) {
        // A sliced string can keep the full decoded body alive in V8.
        overlayPreviews.set(stored, Array.from(summary).join(""));
      }
    }
    const messageHtml =
      `<details class="entry ${esc(role)}${isPending ? " pending" : ""}${marked ? " hl-entry" : ""}" data-node="${idx}"${(role === "system" || role === "tool") && !marked ? "" : " open"}>` +
      `<summary><span class="entry-num">${String(i + 1).padStart(2, "0")}</span>` +
      `<span class="entry-role">${esc(role)}</span>` +
      `<span class="entry-preview">${summary}</span>` +
      chips.map((c) => `<span class="chip">${esc(c)}</span>`).join("") +
      nodeCalls.map(callChipHtml).join("") +
      copyButton +
      `<span class="entry-chev">›</span></summary>` +
      subs.join("") +
      (body ? `<div class="entry-body">${body}</div>` : "") +
      toolCalls.join("") +
      `</details>`;
    return messageHtml + (i === systemPosition ? toolsHtml : "");
  };
  // long traces render in chunks as the reader scrolls — a 1MB episode with
  // hundreds of turns paints the first screen immediately; a highlight past the
  // first chunk forces enough entries into the DOM to scroll to
  const CHUNK = 30;
  const marks = [...hlByNode.keys()].map(n => entryPath.indexOf(resultOwners.get(n) ?? n)).filter(i => i >= 0);
  const lastMark = Math.max(-1, ...marks);
  const targetPosition = pendingTimelineNode == null ? -1 : entryPath.indexOf(resultOwners.get(pendingTimelineNode) ?? pendingTimelineNode);
  let rendered = currentLive ? entryPath.length : Math.min(entryPath.length, Math.max(CHUNK, lastMark + 3, targetPosition + 1));
  // Preserve native Find even for collapsed call JSON and tracebacks.
  // Defer layout in small groups, keeping expanded groups visible.
  const groupCalls = unlinked.length > 256, groupSize = 24;
  const unlinkedCallsHtml = unlinked.reverse()
    .map((item, i) => {
      const error = modelCallError(item.call);
      const description = error ? `${error.type || "Error"}: ${error.message || "No error message"}` : item.call.model || "unlinked call";
      return (
        (groupCalls && i % groupSize === 0
          ? `<div class="model-calls" style="--rows:${Math.min(groupSize, unlinked.length - i)}">` : "") +
        `<details class="entry model-call${error ? " failed" : ""}" data-call-index="${item.index}">` +
        `<summary><span class="entry-num">C${String(item.index + 1).padStart(2, "0")}</span>` +
        `<span class="entry-role">${error ? "failed model call" : "model call"}</span><span class="entry-preview">${esc(description)}</span>` +
        `${callChipHtml(item)}<span class="entry-chev">›</span></summary>` +
        modelCallErrorHtml(item.call) +
        `<pre class="entry-body">${detailHtml(JSON.stringify(calls[item.index], null, 2))}</pre></details>` +
        (groupCalls && ((i + 1) % groupSize === 0 || i + 1 === unlinked.length) ? "</div>" : "")
      );
    })
    .join("");
  const head = errorsHtml + (systemPosition === -1 ? toolsHtml : "");
  if (ep.bodyTag || (currentLive ? messagePages || entryPath.length > 4 * MESSAGE_PAGE : entryPath.length > 256)) {
    const target = targetPosition >= 0 ? targetPosition : hl?.scrolled || !marks.length ? -1 : Math.min(...marks);
    const estimate = ep.bodyTag && (!currentLive || ((!messagePages || messagePages.size > 1) &&
      nodes.some(n => n.messageBytes || n.message?.content?.length > 49152)));
    const layout = estimate ? transcriptPageSize(nodes, entryPath, container.clientWidth, !!currentLive) : null;
    renderMessagePages(container, entryPath, entryHtml, required, head, unlinkedCallsHtml, { target, signal, scales, hl, ...layout });
    return;
  }
  const blocks = [];
  container.innerHTML =
    head +
    entryPath.slice(0, rendered).map((i) => entryHtml(i, blocks)).join("") +
    (rendered < entryPath.length ? `<div id="tm-more" class="chart-empty">scroll for ${entryPath.length - rendered} more entries</div>` : "") +
    unlinkedCallsHtml;
  fillEntryText(container, blocks);
  blocks.length = 0;
  observeTokenHosts(container, ep, signal, scales);
  showTranscriptTarget(container, hl);
  if (rendered < entryPath.length) {
    const sentinel = container.querySelector("#tm-more");
    entriesObserver = new IntersectionObserver((hits, observer) => {
      if (entriesObserver !== observer || !hits.some((h) => h.isIntersecting)) return;
      const next = entryPath.slice(rendered, rendered + CHUNK).map((i) => entryHtml(i, blocks)).join("");
      rendered += CHUNK;
      sentinel.insertAdjacentHTML("beforebegin", next);
      fillEntryText(container, blocks);
      blocks.length = 0;
      observeTokenHosts(container, ep, signal, scales);
      if (rendered >= entryPath.length) {
        entriesObserver.disconnect();
        sentinel.remove();
      } else {
        sentinel.textContent = `scroll for ${entryPath.length - rendered} more entries`;
      }
    });
    entriesObserver.observe(sentinel);
  }
}

function metaRow(key, value, asId = false) {
  if (value == null) return "";
  return (
    `<div class="meta-row"><span class="k">${esc(key)}</span>` +
    `<span class="v${asId ? " id" : ""}" title="${esc(value)}">${esc(value)}</span>` +
    (asId ? `<button class="icon-btn" data-copytext="${esc(value)}" title="copy">${COPY_SVG}</button>` : "") +
    `</div>`
  );
}

/* mirrors verifiers Branch token counts: each call on the path adds its prompt beyond
   the previous call's final sequence (clamped at zero) plus its output */
function branchTokens(trace, path) {
  const onPath = new Set(path);
  let input = null;
  let output = null;
  let previous = 0;
  for (const call of callList(trace.calls)) {
    if (!call?.usage || !onPath.has(call.node)) continue;
    const usage = normalizedCallUsage(call.usage);
    if (usage.input == null) continue;
    const prompt = usage.input + (usage.cached ?? 0);
    input = (input ?? 0) + Math.max(0, prompt - previous);
    output = (output ?? 0) + (usage.output ?? 0);
    previous = prompt + (usage.output ?? 0);
  }
  return { input, output, total: input == null ? null : input + output };
}

function renderMeta(ep, trace, branches) {
  const parts = [];
  const headline = (label, value) =>
    `<div class="meta-row"><span class="k">${label}</span>` +
    `<span class="tm-reward-big${value != null && value < 0 ? " neg" : ""}${value == null ? " na" : ""}" style="margin-left:auto">` +
    `${value != null ? fmtReward(value) : "n/a"}</span></div>`;
  const rewardValue = trace && Object.keys(trace.rewards || {}).length ? trace.reward ?? null : null;
  parts.push(headline("reward", rewardValue));
  if (ep.pendingInfo) {
    parts.push(ep._infoError
      ? '<button class="chip" data-retry-info>retry training details</button>'
      : '<div class="meta-row muted">loading training details…</div>');
  } else parts.push(headline("advantage", trace?.info?.advantage ?? null));

  if (trace) {
    const rewards = Object.entries(trace.rewards || {});
    if (rewards.length) {
      parts.push(`<div class="meta-sec">rewards</div>`);
      for (const [name, r] of rewards) parts.push(metaRow(name, `${fmtReward(r?.score)} × ${fmtNum(r?.weight ?? 1)}`));
    }
    const metrics = Object.entries(trace.metrics || {});
    if (metrics.length) {
      parts.push(`<div class="meta-sec">metrics</div>`);
      for (const [name, value] of metrics)
        parts.push(metaRow(name, typeof value === "number" ? fmtNum(value) : String(value)));
    }
  }

  if (trace) {
    const tokenRows = (input, output, total) => {
      if (input != null) parts.push(metaRow("input tokens", fmtCompact(input)));
      if (output != null) parts.push(metaRow("output tokens", fmtCompact(output)));
      if (total != null) parts.push(metaRow("total tokens", fmtCompact(total)));
    };
    const activityRows = (nodes, turns) => {
      parts.push(metaRow("messages", nodes.filter((n) => n.message).length));
      parts.push(metaRow("turns", turns));
      parts.push(metaRow("tool calls", nodes.reduce((acc, n) => acc + (n.message?.tool_calls?.length || 0), 0)));
    };

    const traces = ep.traces || [];
    if (traces.length > 1) {
      parts.push(`<div class="meta-sec">episode</div>`);
      parts.push(metaRow("traces", traces.length));
      tokenRows(ep.num_input_tokens, ep.num_output_tokens, ep.num_total_tokens);
    }

    parts.push(`<div class="meta-sec">trace</div>`);
    activityRows(trace.nodes || [], trace.num_turns);
    parts.push(metaRow("branches", trace.num_branches));
    const judgeRecords = Array.isArray(trace.info?.judge_calls) ? trace.info.judge_calls : [];
    if (judgeRecords.length) parts.push(metaRow("judge calls", judgeRecords.length));
    tokenRows(trace.num_input_tokens, trace.num_output_tokens, trace.num_total_tokens);
    const cost = trace.usage?.cost;
    if (cost != null) parts.push(metaRow("cost", fmtCost(cost)));

    if (branches.length > 1 && currentBranchIdx !== -1) {
      const branchIdx = Math.min(currentBranchIdx, branches.length - 1);
      const path = branches.path(branchIdx) || [];
      const tokens = branchTokens(trace, path);
      parts.push(`<div class="meta-sec">branch ${branchIdx}</div>`);
      const nodes = path.map((i) => trace.nodes[i]);
      activityRows(nodes, nodes.filter((n) => n.sampled).length);
      tokenRows(tokens.input, tokens.output, tokens.total);
    }

    parts.push(`<div class="meta-sec">state</div>`);
    parts.push(metaRow("stop_condition", trace.stop_condition));
    parts.push(metaRow("is_completed", trace.is_completed));
    parts.push(metaRow("is_truncated", !!trace.is_truncated));
    parts.push(metaRow("is_timeout", !!trace.is_timeout));
    parts.push(metaRow("ok", trace.ok));

    const durations = [];
    (function walkTiming(obj, prefix) {
      if (!obj || typeof obj !== "object") return;
      const started = !("start" in obj) || obj.start > 0;
      // an open span (no end yet) of a live trace shows its elapsed time
      if (started && "start" in obj && !obj.end) {
        if (currentLive) durations.push([prefix, Date.now() / 1000 - obj.start]);
      } else if (started && typeof obj.duration === "number") durations.push([prefix, obj.duration]);
      for (const [k, v] of Object.entries(obj)) if (typeof v === "object") walkTiming(v, prefix ? `${prefix}/${k}` : k);
    })(trace.timing, "");
    if (durations.length) {
      parts.push(`<div class="meta-sec">timing</div>`);
      for (const [name, secs] of durations) {
        // nested phases (agent/model, agent/harness) render as a tree under their parent
        const segments = (name || "total").split("/");
        const depth = segments.length - 1;
        const label = depth
          ? `<span class="tree" style="padding-left:${depth * 12}px">└</span> ${esc(segments[segments.length - 1])}`
          : esc(name || "total");
        parts.push(`<div class="meta-row"><span class="k">${label}</span><span class="v">${secs.toFixed(2)}s</span></div>`);
      }
    }
  }

  parts.push(`<div class="meta-sec">identity</div>`);
  parts.push(metaRow("episode ID", ep.id, true));
  if (trace?.id) parts.push(metaRow("trace ID", trace.id, true));
  if (ep.group?.id) parts.push(metaRow("group ID", ep.group.id, true));
  if (ep.task?.key) parts.push(metaRow("task ID", ep.task.key, true));
  if (trace?.agent?.runtime?.id) parts.push(metaRow("runtime ID", trace.agent.runtime.id, true));

  $("#tm-meta").innerHTML = parts.join("");
}

function timelineClock(ts) {
  return ts == null ? "—" : fmtClock(ts);
}

function timelineTipAttr(payload) {
  return ` data-timeline-tip="${esc(JSON.stringify(payload))}"`;
}

function appendTimelineUsage(rows, usage, aggregate = false) {
  if (!usage) return;
  if (aggregate && usage.model_calls != null) rows.push(["model calls", fmtNum(usage.model_calls)]);
  if (usage.input_tokens != null) rows.push(["input tokens", fmtCompact(usage.input_tokens)]);
  if (usage.output_tokens != null) rows.push(["output tokens", fmtCompact(usage.output_tokens)]);
  if (usage.total_tokens != null) rows.push(["total tokens", fmtCompact(usage.total_tokens)]);
  if (usage.cost != null) rows.push(["cost", fmtCost(usage.cost)]);
}

// One call's input is its whole prompt, cached part included.
function callTimelineUsage(span) {
  const input = span.input_tokens == null ? null : span.input_tokens + (span.cached_tokens || 0);
  return {
    input_tokens: input,
    output_tokens: span.output_tokens,
    total_tokens: input == null || span.output_tokens == null ? null : input + span.output_tokens,
    cost: span.cost,
  };
}

function aggregateTimelineUsage(items) {
  const summedFields = [
    "model_calls",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cost",
  ];
  const aggregate = {};
  for (const field of summedFields) {
    const values = items.map((usage) => usage?.[field]).filter((value) => typeof value === "number");
    aggregate[field] = values.length ? values.reduce((total, value) => total + value, 0) : null;
  }
  const contextLengths = items
    .map((usage) => usage?.max_context_tokens)
    .filter((value) => typeof value === "number");
  const latestContextLengths = items
    .map((usage) => usage?.latest_context_tokens)
    .filter((value) => typeof value === "number");
  aggregate.latest_context_tokens = latestContextLengths.at(-1) ?? null;
  aggregate.max_context_tokens = contextLengths.length ? contextLengths.reduce((a, b) => Math.max(a, b)) : null;
  return aggregate;
}

function semanticContextRows(usage, compact = true) {
  const tokens = (value) => compact ? fmtCompact(value) : Math.round(value).toLocaleString();
  const rows = [];
  if (usage?.latest_context_tokens != null) rows.push(["current prompt", tokens(usage.latest_context_tokens)]);
  if (usage?.max_context_tokens != null) rows.push(["peak prompt", tokens(usage.max_context_tokens)]);
  return rows;
}

function semanticCumulativeUsageRows(usage, compact = true) {
  const tokens = (value) => compact ? fmtCompact(value) : Math.round(value).toLocaleString();
  const rows = [];
  if (usage?.model_calls != null) rows.push(["model calls", fmtNum(usage.model_calls)]);
  if (usage?.input_tokens != null) rows.push(["input", tokens(usage.input_tokens)]);
  if (usage?.output_tokens != null) rows.push(["output", tokens(usage.output_tokens)]);
  if (usage?.total_tokens != null) rows.push(["total", tokens(usage.total_tokens)]);
  if (usage?.cost != null) rows.push(["cost", fmtCost(usage.cost)]);
  return rows;
}

function semanticUsageRows(usage, compact = true) {
  return [...semanticContextRows(usage, compact), ...semanticCumulativeUsageRows(usage, compact)];
}

function timelineSpanHtml(lane, span, start, total) {
  const { partial, left, width } = spanGeometry(span, start, total);
  const rows = [
    ["start", span.started_at == null ? "unknown" : timelineClock(span.started_at)],
    ["end", span.ended_at == null ? (span.status === "running" ? "open" : "unknown") : timelineClock(span.ended_at)],
    ["duration", partial ? "—" : fmtDuration(span.ended_at - span.started_at)],
  ];
  if (span.track === "activity") {
    if (span.shared) rows.push(["branch role", "shared prefix"]);
    appendTimelineUsage(rows, callTimelineUsage(span));
  } else {
    appendTimelineUsage(rows, lane.usage, true);
  }
  const tip = timelineTipAttr({
    kind: span.track === "activity" ? "activity" : "lifecycle",
    title: `${lane.label} — ${span.label}`,
    snippet: span.snippet || "",
    rows,
    hint: span.track === "activity" ? "Click to open this call in the transcript." : "Click to open this trace transcript.",
  });
  const node = span.node_index == null ? "" : ` data-tl-node="${span.node_index}"`;
  const call = span.call_index == null ? "" : ` data-tl-call="${span.call_index}"`;
  return (
    `<button class="tl-span ${esc(span.track)} ${esc(span.kind)} ${span.shared ? "shared" : ""} ${span.status === "running" ? "running" : ""} ${partial ? "untimed" : ""}"` +
    ` style="left:${left.toFixed(3)}%;width:${width.toFixed(3)}%" data-tl-trace="${lane.trace_index}"${node}${call}${tip}></button>`
  );
}

function timelineLaneHtml(lane, start, total, strips) {
  const grids = [25, 50, 75].map((left) => `<i class="tl-gridline" style="left:${left}%"></i>`).join("");
  const spans = timelineMarks(lane, start, total, strips);
  const duration = lane.started_at == null || lane.ended_at == null ? "—" : fmtDuration(lane.ended_at - lane.started_at);
  const ended = lane.ended_at == null ? (lane.status === "running" ? "open" : "unknown") : timelineClock(lane.ended_at);
  const model = lane.model
    ? `<div class="tl-label-meta" title="${esc(lane.model)}">${esc(lane.model)}</div>`
    : "";
  return (
    `<div class="tl-lane" data-tl-trace="${lane.trace_index}">` +
    `<div class="tl-label" style="padding-left:${10 + (lane.depth || 0) * 18}px">` +
    `${lane.depth ? '<span class="tl-tree">└</span>' : ""}<span class="tl-dot" style="background:${PALETTE[lane.trace_index % PALETTE.length]}"></span>` +
    `<span class="tl-label-copy"><div class="tl-label-name" title="${esc(lane.label)}">${esc(lane.label)}</div>` +
    `${model}</span></div>` +
    `<div class="tl-track">${grids}${spans}</div>` +
    `<div class="tl-time"><span>${duration}</span><span class="muted">${ended}</span></div>` +
    `<div class="tl-outcome"><span class="tl-state ${esc(lane.status)}">${esc(lane.outcome || lane.status)}</span></div></div>`
  );
}

function semanticEdgeKind(type) {
  if (type === "continuation") return "continuation";
  if (type === "subagent_call") return "subagent-call";
  if (type === "subagent_return") return "subagent-return";
  if (type === "subagent_cancel") return "subagent-cancel";
  if (type === "subagent_failed") return "subagent-failed";
  if (type === "compaction_attempt") return "compaction-attempt";
  if (type === "compaction") return "compaction";
  return "custom";
}

function semanticEdgeLabel(type) {
  if (type === "continuation") return "context flow";
  return type.replaceAll("_", " ");
}

function timelineLegendHtml(edges) {
  const types = [...new Set((edges || []).map((edge) => edge.type))];
  if (!types.length) return "";
  return (
    `<div class="tl-edge-legend"><span class="tl-edge-legend-title">semantic edges</span>` +
    types
      .map(
        (type) =>
          `<span class="tl-edge-key"><i class="${semanticEdgeKind(type)}"></i>${esc(semanticEdgeLabel(type))}</span>`
      )
      .join("") +
    `</div>`
  );
}

function renderTimeline() {
  releaseTimelineWindow();
  const target = $("#tm-timeline");
  target.classList.remove("semantic-canvas");
  const timeline = currentTimeline;
  if (!timeline) {
    target.innerHTML = `<div class="chart-empty">loading timeline…</div>`;
    return;
  }
  const lanes = timeline.lanes;
  if (!(lanes || []).length) {
    target.innerHTML = emptyState("no timeline", "this episode carries no agent traces");
    return;
  }
  let start = Infinity, end = -Infinity;
  for (const lane of lanes) {
    if (lane.started_at != null) start = Math.min(start, lane.started_at);
    const stop = lane.ended_at ?? lane.started_at;
    if (stop != null) end = Math.max(end, stop);
  }
  if (start === Infinity) start = 0;
  if (end === -Infinity) end = start + 1;
  const total = Math.max(1, end - start);
  const axis = [0, 0.25, 0.5, 0.75, 1]
    .map((fraction) => `<span style="left:${fraction * 100}%">${fraction ? fmtDuration(total * fraction) : "0"}</span>`)
    .join("");
  const render = (lane, strips) => timelineLaneHtml(physicalBranch(lane, timeline, true), start, total, strips);
  const strips = [];
  const paged = lanes.length > 64;
  target.innerHTML =
    `<div class="tl-shell physical">` +
    `<div class="tl-head"><span>branches</span><div class="tl-axis">${axis}</div><span>duration / end</span><span>state / outcome</span></div>` +
    (paged ? '<div class="tl-window"></div>' : lanes.map(lane => render(lane, strips)).join("")) +
    `</div>`;
  if (paged) mountTimelineLanes(target, lanes, render);
  else if (strips.length) {
    mountActivityStrips(target, strips);
    watchTimeline(target, () => resizeActivityStrips(target));
  }
}

const semanticNodeDetails = new Map();
const semanticScopeDetails = new Map();

function semanticNodeKey(traceIndex, nodeIndex) {
  return `${traceIndex}:${nodeIndex}`;
}

function semanticNodeTip(event) {
  const span = event.span;
  const rows = [
    ["agent", event.agent.label],
    ["context", String(event.contextIndex)],
    ["start", span.started_at == null ? "unknown" : timelineClock(span.started_at)],
    ["end", span.ended_at == null ? "unknown" : timelineClock(span.ended_at)],
    ["duration", span.started_at == null || span.ended_at == null ? "—" : fmtDuration(span.ended_at - span.started_at)],
  ];
  if (event.compactionAttempt) {
    rows.splice(2, 0,
      ["compaction", event.compactionAttempt.accepted ? "accepted" : "rejected"],
      ["training branch", event.compactionAttempt.accepted ? "included" : "excluded"]
    );
  }
  appendTimelineUsage(rows, callTimelineUsage(span));
  return timelineTipAttr({
    kind: event.compactionAttempt ? "compaction attempt" : "model call",
    title: event.compactionAttempt
      ? `${event.agent.label} — attempt ${event.compactionAttemptIndex}`
      : `${event.agent.label} — ${span.label}`,
    snippet: span.snippet || "",
    rows,
    hint: "Click to inspect this call. Exact wall-clock placement is available in Timeline.",
  });
}

function renderSemanticGraph() {
  releaseTimelineWindow();
  const target = $("#tm-timeline");
  const wasSemantic = target.classList.contains("semantic-canvas");
  target.classList.add("semantic-canvas");
  const episodeKey = String(currentLine);
  const preserveViewport = wasSemantic && target.dataset.semanticEpisode === episodeKey;
  const previousScrollLeft = target.scrollLeft;
  const previousScrollTop = target.scrollTop;
  const timeline = currentTimeline;
  const lanes = (timeline?.semantic_lanes || []).filter((lane) => lane.context);
  const edges = timeline?.semantic_edges || [];
  semanticNodeDetails.clear();
  semanticScopeDetails.clear();
  if (!lanes.length) {
    target.innerHTML = emptyState(
      "no semantic graph",
      "this harness did not attach semantic relationships to the model-call nodes"
    );
    return;
  }

  const agentsByKey = new Map();
  const segments = [];
  const events = [];
  lanes.forEach((lane, laneIndex) => {
    const agentKey = `${lane.trace_index}:${lane.context.agent}`;
    let agent = agentsByKey.get(agentKey);
    if (!agent) {
      agent = {
        key: agentKey,
        label: lane.context.agent,
        traceIndex: lane.trace_index,
        depth: lane.depth || 0,
        startedAt: lane.started_at,
        segments: [],
      };
      agentsByKey.set(agentKey, agent);
    } else {
      agent.startedAt = Math.min(agent.startedAt ?? Infinity, lane.started_at ?? Infinity);
      agent.depth = Math.min(agent.depth, lane.depth || 0);
    }
    const segment = {
      key: `${agentKey}:${lane.context.index}:${laneIndex}`,
      agent,
      contextIndex: lane.context.index,
      unlinked: !!lane.context.unlinked,
      lane,
      compactionAttempt: lane.compaction_attempt || null,
      events: [],
    };
    agent.segments.push(segment);
    segments.push(segment);
    for (const span of lane.spans || []) {
      if (span.track !== "activity" || span.node_index == null) continue;
      const event = {
        key: semanticNodeKey(lane.trace_index, span.node_index),
        traceIndex: lane.trace_index,
        nodeIndex: span.node_index,
        callIndex: span.call_index,
        contextIndex: lane.context.index,
        lane,
        agent,
        segment,
        compactionAttempt: segment.compactionAttempt,
        span,
      };
      segment.events.push(event);
      events.push(event);
    }
  });
  const agents = [...agentsByKey.values()].sort(
    (left, right) =>
      left.depth - right.depth ||
      (left.startedAt ?? Infinity) - (right.startedAt ?? Infinity) ||
      left.label.localeCompare(right.label)
  );
  for (const [index, agent] of agents.entries()) {
    agent.color = PALETTE[index % PALETTE.length];
    agent.events = [];
    agent.firstRow = Infinity;
    agent.lastRow = -Infinity;
    agent.segments.sort((left, right) => left.contextIndex - right.contextIndex);
    agent.contextSegments = agent.segments.filter((segment) => !segment.compactionAttempt);
    agent.usage = aggregateTimelineUsage(agent.segments.map((segment) => segment.lane.usage));
    agent.contextUsage = new Map();
    const segmentsByContext = new Map();
    for (const segment of agent.segments) appendToGroup(segmentsByContext, segment.contextIndex, segment);
    for (const [contextIndex, contextSegments] of segmentsByContext) {
      agent.contextUsage.set(
        contextIndex,
        aggregateTimelineUsage(contextSegments.map((candidate) => candidate.lane.usage))
      );
    }
    for (const segment of agent.contextSegments) {
      segment.contextUsage = agent.contextUsage.get(segment.contextIndex);
    }
    semanticScopeDetails.set(`agent:${agent.key}`, { kind: "agent", agent });
  }
  for (const segment of segments) {
    if (!segment.compactionAttempt) {
      semanticScopeDetails.set(`context:${segment.key}`, { kind: "context", segment });
    }
  }
  events.sort(
    (left, right) =>
      (left.span.started_at ?? Infinity) - (right.span.started_at ?? Infinity) ||
      left.traceIndex - right.traceIndex ||
      left.nodeIndex - right.nodeIndex
  );
  for (const event of events) if (!event.compactionAttempt) event.agent.events.push(event);
  if (!events.length) {
    target.innerHTML = emptyState("no semantic graph", "this trace has semantic contexts but no model calls");
    return;
  }

  // Semantic vertical placement follows causal rank, not wall-clock time. Add
  // per-agent ordering links as a defensive fallback for harnesses that omit
  // explicit continuation edges; Timeline remains the wall-clock view.
  const eventByKey = new Map(events.map((event) => [event.key, event]));
  const outgoing = new Map(events.map((event) => [event.key, new Set()]));
  const indegree = new Map(events.map((event) => [event.key, 0]));
  const addCausalLink = (sourceKey, targetKey) => {
    if (sourceKey === targetKey || !eventByKey.has(sourceKey) || !eventByKey.has(targetKey)) return;
    const targets = outgoing.get(sourceKey);
    if (targets.has(targetKey)) return;
    targets.add(targetKey);
    indegree.set(targetKey, indegree.get(targetKey) + 1);
  };
  edges.forEach((edge) => {
    addCausalLink(
      semanticNodeKey(edge.trace_index, edge.source_node),
      semanticNodeKey(edge.trace_index, edge.target_node)
    );
  });
  // Each agent's events are a chronological subsequence of events.
  connectAgentEvents(agents, events, eventByKey, outgoing, addCausalLink);
  const eventOrder = (leftKey, rightKey) => {
    const left = eventByKey.get(leftKey);
    const right = eventByKey.get(rightKey);
    return (
      (left.span.started_at ?? Infinity) - (right.span.started_at ?? Infinity) ||
      left.traceIndex - right.traceIndex ||
      left.nodeIndex - right.nodeIndex
    );
  };
  const ranks = new Map(events.map((event) => [event.key, 0]));
  const ready = new TimelineHeap(eventOrder);
  for (const event of events) if (indegree.get(event.key) === 0) ready.push(event.key);
  const ranked = new Set();
  while (ready.length) {
    const sourceKey = ready.pop();
    ranked.add(sourceKey);
    for (const targetKey of outgoing.get(sourceKey)) {
      ranks.set(targetKey, Math.max(ranks.get(targetKey), ranks.get(sourceKey) + 1));
      indegree.set(targetKey, indegree.get(targetKey) - 1);
      if (indegree.get(targetKey) === 0) ready.push(targetKey);
    }
  }
  let fallbackRank = 1;
  for (const rank of ranks.values()) fallbackRank = Math.max(fallbackRank, rank + 1);
  for (const event of events) {
    if (!ranked.has(event.key)) ranks.set(event.key, fallbackRank++);
  }
  const rankValues = [...new Set(ranks.values())].sort((left, right) => left - right);
  const rows = rankValues.map((rank, index) => ({ index, rank, events: [] }));
  const rowByRank = new Map(rows.map((row) => [row.rank, row]));
  for (const event of events) {
    const row = rowByRank.get(ranks.get(event.key));
    row.events.push(event);
    event.row = row.index;
    event.agent.firstRow = Math.min(event.agent.firstRow, row.index);
    event.agent.lastRow = Math.max(event.agent.lastRow, row.index);
  }

  segments.forEach((segment) => {
    segment.events.sort((left, right) => left.row - right.row);
    segment.firstEvent = segment.events[0];
    segment.lastEvent = segment.events[segment.events.length - 1];
  });
  const compactionTargets = new Set(
    edges
      .filter((edge) => edge.type === "compaction")
      .map((edge) => semanticNodeKey(edge.trace_index, edge.target_node))
  );
  const inferredContinuationTargets = new Set(
    edges
      .filter((edge) => edge.type === "continuation" && edge.inferred)
      .map((edge) => semanticNodeKey(edge.trace_index, edge.target_node))
  );
  for (const event of events) {
    event.inferredContinuation = inferredContinuationTargets.has(event.key);
  }
  for (const segment of segments) {
    segment.isCompacted = compactionTargets.has(segment.firstEvent?.key);
  }

  // Fold only long, uninterrupted runs of ordinary model calls. Context
  // boundaries, semantic-edge endpoints, active calls, and the selected call
  // stay explicit so folding never removes execution structure.
  const protectedEventKeys = new Set();
  for (const segment of segments) {
    if (segment.firstEvent) protectedEventKeys.add(segment.firstEvent.key);
    if (segment.lastEvent) protectedEventKeys.add(segment.lastEvent.key);
  }
  for (const edge of edges) {
    if (edge.type === "continuation") continue;
    protectedEventKeys.add(semanticNodeKey(edge.trace_index, edge.source_node));
    protectedEventKeys.add(semanticNodeKey(edge.trace_index, edge.target_node));
  }
  for (const event of events) {
    if (event.span.status !== "completed") protectedEventKeys.add(event.key);
  }
  if (semanticSelection?.key) protectedEventKeys.add(semanticSelection.key);

  const collapseRuns = [];
  const foldRun = (segment, ordinaryEvents) => {
    const contextCalls = 2;
    const minimumOrdinaryCalls = contextCalls * 2 + 3;
    if (ordinaryEvents.length < minimumOrdinaryCalls) return;
    const hiddenEvents = ordinaryEvents.slice(contextCalls, -contextCalls);
    const first = hiddenEvents[0];
    const last = hiddenEvents[hiddenEvents.length - 1];
    const key = `${currentLine}:${segment.key}:${first.key}:${last.key}`;
    collapseRuns.push({
      key,
      segment,
      events: hiddenEvents,
      firstEvent: first,
      expanded: semanticExpandedRuns.has(key),
    });
  };
  for (const segment of segments) {
    let ordinaryEvents = [];
    for (const event of segment.events) {
      if (protectedEventKeys.has(event.key)) {
        foldRun(segment, ordinaryEvents);
        ordinaryEvents = [];
      } else {
        ordinaryEvents.push(event);
      }
    }
    foldRun(segment, ordinaryEvents);
  }
  const collapsedEventKeys = new Set(
    collapseRuns.filter((run) => !run.expanded).flatMap((run) => run.events.map((event) => event.key))
  );
  const collapsedRunRows = new Set(
    collapseRuns.filter((run) => !run.expanded).map((run) => run.firstEvent.row)
  );
  const layoutRows = rows.filter(
    (row) => row.events.some((event) => !collapsedEventKeys.has(event.key)) || collapsedRunRows.has(row.index)
  );

  const rootAgent = agents[0];
  for (const agent of agents) {
    agent.displayLabel = agent === rootAgent
      ? agent.label === "agent" ? "root agent" : `root · ${agent.label}`
      : agent.label;
  }
  const radius = placeAgents(agents);

  const sidePadding = 44;
  const laneMinWidth = 340;
  const laneMaxWidth = 400;
  const turnMarkWidth = 64;
  const turnMarkHeight = 10;
  const turnLabelOffset = turnMarkWidth / 2 + 9;
  const turnHitWidth = 124;
  const turnHitHeight = 40;
  const slotCount = radius * 2 + 1;
  const viewportWidth = Math.max(320, target.clientWidth);
  const laneWidth = Math.min(
    laneMaxWidth,
    Math.max(laneMinWidth, (viewportWidth - sidePadding * 2) / slotCount)
  );
  const graphWidth = slotCount * laneWidth;
  const width = Math.max(viewportWidth, graphWidth + sidePadding * 2);
  const graphLeft = (width - graphWidth) / 2;
  const rootX = graphLeft + (radius + 0.5) * laneWidth;
  const segmentStarts = new Set(segments.map((segment) => segment.firstEvent?.key).filter(Boolean));
  let rowCursor = 84;
  layoutRows.forEach((row, index) => {
    const beginsContext = row.events.some((event) => segmentStarts.has(event.key));
    const semanticLandmark = row.events.some((event) => protectedEventKeys.has(event.key));
    const foldedRun = collapsedRunRows.has(row.index);
    if (index && beginsContext) rowCursor += 28;
    row.y = rowCursor;
    rowCursor += semanticLandmark ? 44 : foldedRun ? 30 : 34;
  });
  const height = Math.max(260, rowCursor + 42);
  const positions = new Map();
  for (const event of events) {
    if (collapsedEventKeys.has(event.key)) continue;
    const x = rootX + event.agent.offset * laneWidth;
    const y = rows[event.row].y;
    positions.set(event.key, { x, y });
    semanticNodeDetails.set(event.key, event);
  }

  const attemptsBySource = new Map();
  for (const edge of edges) {
    if (edge.type !== "compaction_attempt") continue;
    const sourceKey = semanticNodeKey(edge.trace_index, edge.source_node);
    const targetKey = semanticNodeKey(edge.trace_index, edge.target_node);
    appendToGroup(attemptsBySource, sourceKey, targetKey);
  }
  const attemptSpread = Math.min(96, laneWidth * 0.27);
  for (const [sourceKey, targetKeys] of attemptsBySource) {
    const source = positions.get(sourceKey);
    if (!source) continue;
    targetKeys.sort((leftKey, rightKey) => {
      const left = eventByKey.get(leftKey);
      const right = eventByKey.get(rightKey);
      return eventOrder(left.key, right.key);
    });
    const acceptedIndex = targetKeys.findIndex(
      (key) => eventByKey.get(key)?.compactionAttempt?.accepted
    );
    let rejectedSlot = 0;
    targetKeys.forEach((targetKey, index) => {
      const event = eventByKey.get(targetKey);
      const position = positions.get(targetKey);
      if (!event || !position) return;
      event.compactionAttemptIndex = index + 1;
      let offset;
      if (acceptedIndex >= 0 && index === acceptedIndex) {
        offset = 0;
      } else if (acceptedIndex >= 0) {
        offset = rejectedSlot % 2 === 0
          ? -(Math.floor(rejectedSlot / 2) + 1)
          : Math.floor(rejectedSlot / 2) + 1;
        rejectedSlot += 1;
      } else {
        offset = index - (targetKeys.length - 1) / 2;
      }
      positions.set(targetKey, { x: source.x + offset * attemptSpread, y: position.y });
    });
  }

  const markerColors = {
    continuation: "#767676",
    "subagent-call": "#4a9eff",
    "subagent-return": "#ff6b4a",
    "subagent-cancel": "#ff4539",
    "subagent-failed": "#ff4539",
    "compaction-attempt": "#b7a6fa",
    compaction: "#b7a6fa",
    custom: "#b6ff3c",
  };
  const markerKinds = Object.keys(markerColors);
  const markers = markerKinds
    .map(
      (kind) =>
        `<marker id="sg-arrow-${kind}" viewBox="0 0 10 10" refX="9" refY="5" ` +
        `markerWidth="10" markerHeight="10" markerUnits="userSpaceOnUse" orient="auto" overflow="visible">` +
        `<path d="M0.75 0.75L9.5 5L0.75 9.25Z" fill="${markerColors[kind]}"></path></marker>`
    )
    .join("");
  const roundedReturnPath = (source, destination) => {
    const direction = Math.sign(destination.x - source.x);
    const portX = turnMarkWidth / 2 + 1;
    const sourceX = source.x + direction * portX;
    const sourceY = source.y + turnMarkHeight * 0.35;
    const targetX = destination.x - direction * portX;
    const targetY = destination.y - turnMarkHeight * 0.15;
    const railInset = Math.min(58, laneWidth * 0.17);
    const railX = targetX - direction * railInset;
    const bend = Math.min(14, Math.max(6, (targetY - sourceY) / 4));
    return (
      `M${sourceX} ${sourceY}` +
      `H${railX - direction * bend}` +
      `Q${railX} ${sourceY} ${railX} ${sourceY + bend}` +
      `V${targetY - bend}` +
      `Q${railX} ${targetY} ${railX + direction * bend} ${targetY}` +
      `H${targetX}`
    );
  };
  const paths = [];
  for (const edge of edges) {
    if (edge.type === "continuation") continue;
    const source = positions.get(semanticNodeKey(edge.trace_index, edge.source_node));
    const destination = positions.get(semanticNodeKey(edge.trace_index, edge.target_node));
    if (!source || !destination) continue;
    const kind = semanticEdgeKind(edge.type);
    let path;
    if (source.x === destination.x) {
      const portY = turnMarkHeight / 2 + 1;
      path = `M${source.x} ${source.y + portY}L${destination.x} ${destination.y - portY}`;
    } else if (edge.type === "subagent_return") {
      path = roundedReturnPath(source, destination);
    } else {
      const direction = Math.sign(destination.x - source.x);
      const portX = turnMarkWidth / 2 + 1;
      const portY = turnMarkHeight * 0.35;
      const sourceX = source.x + direction * portX;
      const sourceY = source.y + portY;
      const targetX = destination.x - direction * portX;
      const targetY = destination.y - portY;
      const handle = Math.min(laneWidth * 0.3, Math.max(70, Math.abs(targetX - sourceX) * 0.35));
      path = `M${sourceX} ${sourceY}C${sourceX + direction * handle} ${sourceY},${targetX - direction * handle} ${targetY},${targetX} ${targetY}`;
    }
    paths.push({ path, source, destination, kind });
  }
  const collapsedRunsBySegment = new Map(segments.map((segment) => [segment.key, []]));
  for (const run of collapseRuns) {
    if (!run.expanded) collapsedRunsBySegment.get(run.segment.key).push(run);
  }
  const lifelines = [];
  for (const segment of segments) {
    if (segment.compactionAttempt || !segment.firstEvent || !segment.lastEvent) continue;
    const first = positions.get(segment.firstEvent.key);
    const last = positions.get(segment.lastEvent.key);
    const color = segment.agent.color;
    const gaps = collapsedRunsBySegment
      .get(segment.key)
      .map((run) => rows[run.firstEvent.row].y)
      .sort((left, right) => left - right);
    const startY = first.y - 13;
    const endY = last.y + 16;
    const gapHalfHeight = 14;
    let cursorY = startY;
    let path = "";
    for (const gapY of gaps) {
      const gapStart = Math.max(cursorY, gapY - gapHalfHeight);
      const gapEnd = Math.min(endY, gapY + gapHalfHeight);
      if (gapStart > cursorY) path += `M${first.x} ${cursorY}V${gapStart}`;
      cursorY = gapEnd;
    }
    if (cursorY < endY) path += `M${first.x} ${cursorY}V${endY}`;
    lifelines.push({ path, first, last, color });
  }
  const laneBands = area => Array.from({ length: slotCount }, (_, index) => {
    const x = graphLeft + index * laneWidth;
    if (area && (x + laneWidth < area.left || x > area.right)) return "";
    const offset = index - radius;
    return (
      `<div class="sg-lane-band ${offset === 0 ? "root" : ""}" ` +
      `style="left:${graphLeft + index * laneWidth}px;width:${laneWidth}px"></div>`
    );
  })
    .join("");
  const agentLabels = area => segments
    .filter((segment) => !segment.compactionAttempt)
    .map((segment) => {
      if (!segment.firstEvent) return "";
      const position = positions.get(segment.firstEvent.key);
      if (area && !area.contains(position, 220 + 16 * segment.agent.displayLabel.length)) return "";
      const color = segment.agent.color;
      const successor = segment.unlinked
        ? "semantic link missing"
        : segment.isCompacted ? "new compacted context" : `context ${segment.contextIndex}`;
      const agentLabel = segment.agent.displayLabel;
      const isRoot = segment.agent === rootAgent;
      const labelWidth = isRoot ? 220 : 180;
      const side = Math.sign(segment.agent.offset);
      const labelDirection = side;
      const labelLeft = isRoot
        ? position.x - labelWidth / 2
        : position.x + labelDirection * 110 - labelWidth / 2;
      const labelTop = isRoot ? position.y - 56 : position.y - 52;
      const sideClass = isRoot ? "root" : labelDirection < 0 ? "side-left" : "side-right";
      const agentTip = timelineTipAttr({
        kind: "agent",
        title: agentLabel,
        snippet: "",
        rows: [["contexts", fmtNum(segment.agent.contextSegments.length)], ...semanticUsageRows(segment.agent.usage)],
        hint: "Current prompt is the latest model request. Click for exact usage.",
      });
      const contextTip = timelineTipAttr({
        kind: segment.unlinked ? "unlinked calls" : "context",
        title: segment.unlinked ? agentLabel : `${agentLabel} — context ${segment.contextIndex}`,
        snippet: "",
        rows: semanticUsageRows(segment.contextUsage || segment.lane.usage),
        hint: segment.unlinked
          ? "The trace did not provide enough lineage to place these calls."
          : "Current prompt is the latest model request. Click for exact usage.",
      });
      return (
        `<div class="sg-agent-label ${sideClass} ${segment.isCompacted ? "compacted" : ""} ${segment.unlinked ? "unlinked" : ""}" ` +
        `style="left:${labelLeft}px;top:${labelTop}px;width:${labelWidth}px">` +
        `<button class="sg-agent-name" data-sg-scope="agent:${esc(segment.agent.key)}" ` +
        `aria-label="Inspect ${esc(agentLabel)} usage across all contexts"${agentTip}>` +
        `<i style="background:${color}"></i>${esc(agentLabel)}</button>` +
        `<button class="sg-context-name" data-sg-scope="context:${esc(segment.key)}" ` +
        `aria-label="Inspect ${esc(agentLabel)} context ${segment.contextIndex} usage"${contextTip}>` +
        `${esc(successor)}</button></div>`
      );
    })
    .join("");
  const turns = area => events
    .map((event) => {
      if (collapsedEventKeys.has(event.key)) return "";
      const position = positions.get(event.key);
      if (area && !area.contains(position)) return "";
      const color = event.agent.color;
      const attemptClass = event.compactionAttempt
        ? ` compaction-attempt ${event.compactionAttempt.accepted ? "accepted" : "rejected"}`
        : "";
      const label = event.compactionAttempt
        ? `a${event.compactionAttemptIndex}${event.compactionAttempt.accepted ? " ✓" : " ×"}`
        : event.span.label.replace("turn ", "t");
      return (
        `<button class="sg-turn${attemptClass}" style="left:${position.x - turnHitWidth / 2}px;top:${position.y - turnHitHeight / 2}px;` +
        `width:${turnHitWidth}px;height:${turnHitHeight}px;--turn-color:${color};--turn-mark-width:${turnMarkWidth}px;` +
        `--turn-mark-height:${turnMarkHeight}px;--turn-label-offset:${turnLabelOffset}px" ` +
        `data-sg-key="${esc(event.key)}" data-tl-trace="${event.traceIndex}" data-tl-node="${event.nodeIndex}" ` +
        `data-tl-call="${event.callIndex}"${semanticNodeTip(event)}>` +
        `<span class="sg-turn-mark"></span><span class="sg-turn-index">${esc(label)}</span></button>`
      );
    })
    .join("");
  const runControls = area => collapseRuns
    .map((run) => {
      const color = run.segment.agent.color;
      const position = positions.get(run.firstEvent.key) || {
        x: rootX + run.segment.agent.offset * laneWidth,
        y: rows[run.firstEvent.row].y,
      };
      if (area && !area.contains(position)) return "";
      const width = 58;
      const height = 20;
      const centerX = position.x;
      const centerY = position.y - (run.expanded ? 17 : 0);
      const action = run.expanded ? "Collapse" : "Expand";
      const label = run.expanded ? `− ${run.events.length}` : `⋯ ${run.events.length}`;
      return (
        `<button class="sg-turn-run ${run.expanded ? "expanded" : "collapsed"}" ` +
        `style="left:${centerX - width / 2}px;top:${centerY - height / 2}px;width:${width}px;height:${height}px;` +
        `--turn-color:${color}" data-sg-collapse-run="${esc(run.key)}" aria-expanded="${run.expanded}" ` +
        `aria-label="${action} ${run.events.length} ordinary turns for ${esc(run.segment.agent.label)}" ` +
        `title="${action} ${run.events.length} ordinary turns">${label}</button>`
      );
    })
    .join("");

  const controls = area => laneBands(area) + semanticLinks(area, width, height, markers, lifelines, paths) +
    agentLabels(area) + turns(area) + runControls(area);
  const paged = positions.size + segments.length > 320;
  target.innerHTML =
    timelineLegendHtml(edges) +
    `<div class="sg-shell" style="width:${width}px;height:${height}px">` +
    (paged ? '<div class="sg-controls"></div>' : controls(null)) +
    `</div>`;
  if (preserveViewport) {
    target.scrollLeft = previousScrollLeft;
    target.scrollTop = previousScrollTop;
  } else {
    target.dataset.semanticEpisode = episodeKey;
    const visibleCenter = target.clientWidth / 2;
    target.scrollLeft = Math.max(0, rootX - visibleCenter);
    target.scrollTop = 0;
  }
  if (paged) mountSemanticWindow(target, controls);
}

function semanticInspectorRows(rows) {
  return rows
    .map(([key, value]) => `<div class="sg-inspector-row"><span>${esc(key)}</span><strong>${esc(value)}</strong></div>`)
    .join("");
}

function openSemanticCallInspector(event) {
  semanticSelection = { ...event, kind: "call" };
  const span = event.span;
  const usage = callTimelineUsage(span);
  const rows = [
    ["agent", event.agent.label],
    ["context", event.contextIndex],
    ["node", event.nodeIndex],
    ["call", event.callIndex],
    ["start", span.started_at == null ? "unknown" : timelineClock(span.started_at)],
    ["duration", span.started_at == null || span.ended_at == null ? "—" : fmtDuration(span.ended_at - span.started_at)],
    ["input", usage.input_tokens == null ? "n/a" : fmtCompact(usage.input_tokens)],
    ["output", usage.output_tokens == null ? "n/a" : fmtCompact(usage.output_tokens)],
    ["total", usage.total_tokens == null ? "n/a" : fmtCompact(usage.total_tokens)],
    ["cost", span.cost == null ? "n/a" : fmtCost(span.cost)],
  ];
  if (event.inferredContinuation) rows.splice(2, 0, ["lineage", "recovered from physical tool flow"]);
  if (event.compactionAttempt) {
    rows.splice(2, 0,
      ["compaction", event.compactionAttempt.accepted ? "accepted" : "rejected"],
      ["training branch", event.compactionAttempt.accepted ? "included" : "excluded"]
    );
  }
  $("#sg-inspector-title").textContent = event.compactionAttempt
    ? `${event.agent.label} · compaction attempt ${event.compactionAttemptIndex}`
    : `${event.agent.label} · ${span.label}`;
  $("#sg-inspector-body").innerHTML =
    `<div class="sg-inspector-section">model call</div>` +
    semanticInspectorRows(rows) +
    (span.snippet ? `<div class="sg-inspector-section">prompt</div><div class="sg-inspector-snippet">${esc(span.snippet)}</div>` : "");
  $("#sg-open-transcript").hidden = false;
  $("#sg-inspector").hidden = false;
}

function openSemanticScopeInspector(scope) {
  semanticSelection = scope;
  $("#sg-open-transcript").hidden = true;
  if (scope.kind === "agent") {
    const { agent } = scope;
    $("#sg-inspector-title").textContent = `${agent.displayLabel} · all contexts`;
    $("#sg-inspector-body").innerHTML =
      `<div class="sg-inspector-section">current context</div>` +
      semanticInspectorRows(semanticContextRows(agent.usage, false)) +
      `<div class="sg-inspector-section">cumulative usage</div>` +
      semanticInspectorRows([["contexts", fmtNum(agent.contextSegments.length)], ...semanticCumulativeUsageRows(agent.usage, false)]) +
      `<div class="sg-inspector-section">contexts</div>` +
      semanticInspectorRows(
        agent.contextSegments.map((segment) => [
          `context ${segment.contextIndex}`,
          segment.contextUsage?.latest_context_tokens == null
            ? "n/a"
            : `${Math.round(segment.contextUsage.latest_context_tokens).toLocaleString()} prompt · ${fmtNum(segment.contextUsage.model_calls || 0)} calls`,
        ])
      );
  } else {
    const { segment } = scope;
    $("#sg-inspector-title").textContent = segment.unlinked
      ? `${segment.agent.displayLabel} · semantic link missing`
      : `${segment.agent.displayLabel} · context ${segment.contextIndex}`;
    $("#sg-inspector-body").innerHTML =
      `<div class="sg-inspector-section">context length</div>` +
      semanticInspectorRows(semanticContextRows(segment.contextUsage || segment.lane.usage, false)) +
      `<div class="sg-inspector-section">cumulative usage</div>` +
      semanticInspectorRows(semanticCumulativeUsageRows(segment.contextUsage || segment.lane.usage, false));
  }
  $("#sg-inspector").hidden = false;
}

async function setTraceView(view, { persist = true } = {}) {
  if (persist && view !== "replay") preferredTraceView = view;
  stopReplay();
  replay = null;
  traceView = view;
  setActive("#tm-view", "view", view);
  savePrefs();
  await showTraceView();
}

/* trace indices in the order their agents started */
function traceOrder(traces) {
  const start = (trace) => trace.timing?.start ?? Infinity;
  return traces.map((_, i) => i).sort((a, b) => start(traces[a]) - start(traces[b]));
}

function refreshEvidenceTabs(trace, branches) {
  const traceTabs = $("#tm-trace-tabs");
  const graph = traceView === "timeline" || traceView === "semantic";
  const evidence = currentEvidenceView != null;
  const branchTabs = $("#tm-branch-tabs");
  const taskFields = Object.entries(trace?.task?.data || {}).filter(([key, value]) => !TASK_SCAFFOLD_FIELDS.has(key) && value != null);
  const judgeCalls = Array.isArray(trace?.info?.judge_calls) ? trace.info.judge_calls : [];
  const hasEvidence = taskFields.length > 0 || judgeCalls.length > 0;
  branchTabs.hidden = branches.length <= 1 && !hasEvidence;
  const evidenceTabs = $("#tm-evidence-tabs");
  evidenceTabs.hidden = !hasEvidence;
  evidenceTabs.innerHTML =
    (taskFields.length
      ? `<button data-evidence="task" class="${currentEvidenceView === "task" ? "active" : ""}">task data</button>`
      : "") +
    (judgeCalls.length
      ? `<button data-evidence="judge" class="${currentEvidenceView === "judge" ? "active" : ""}">judging · ${judgeCalls.length}</button>`
      : "");
  $("#tm-tabs-row").hidden = graph || (traceTabs.hidden && branchTabs.hidden && evidenceTabs.hidden);
  showBranchTabs(branchTabs, branches.length, evidence ? null : currentBranchIdx);
}

function renderEpisode() {
  const ep = currentEpisode;
  if (!ep) return;
  const traces = ep.traces || [];
  if (currentTraceIdx < 0 || currentTraceIdx >= traces.length) currentTraceIdx = traceOrder(traces)[0] ?? 0;
  const trace = traces[currentTraceIdx];
  updateHash();
  const branches = trace ? traceBranches(trace) : [];
  if (currentBranchIdx >= branches.length) currentBranchIdx = 0;
  cancelStaleTokens(ep);
  // the episode's own errors sit above the agent and branch selectors: they belong to
  // the whole episode, not to whichever trace is open
  const episodeErrors = $("#tm-episode-errors");
  episodeErrors.innerHTML = scopedErrorsHtml("episode", scopedErrors(ep, trace).episode);
  episodeErrors.hidden = !episodeErrors.innerHTML;
  const traceTabs = $("#tm-trace-tabs");
  traceTabs.hidden = traces.length <= 1;
  traceTabs.innerHTML =
    traces.length > 1
      ? traceOrder(traces)
          .map((i) => [traces[i], i])
          .map(([trace, i]) => `<button data-trace="${i}" class="${i === currentTraceIdx ? "active" : ""}${trace.is_timeout ? " timeout" : trace.ok ? "" : " err"}">${esc(trace.agent?.name || "agent")}</button>`)
          .join("")
      : "";
  setActive("#trace-view-mode", "mode", state.traces.viewMode);
  const timeline = traceView === "timeline";
  const semantic = traceView === "semantic";
  const replaying = traceView === "replay";
  const graph = timeline || semantic;
  const evidence = currentEvidenceView != null;
  if (graph || replaying) {
    releaseTokenView();
    releaseMessagePages();
    entriesObserver?.disconnect();
    entriesObserver = null;
    clearSemanticTranscriptOrigin();
    // Drop the old transcript before sidebar and tab measurements
    // can force the browser to lay it out again.
    $("#tm-messages").replaceChildren();
  }
  const semanticAvailable = timelineHasSemantic();
  const semanticButton = $('#tm-view [data-view="semantic"]');
  semanticButton.disabled = currentTimeline != null && !semanticAvailable;
  semanticButton.title = semanticAvailable || currentTimeline == null
    ? "causal relationships between model calls"
    : "this episode has no semantic relationships";
  // the other views and the token overlays read the finished stream: a live trace has
  // its transcript only
  const live = !!currentLive;
  for (const button of $("#tm-view").querySelectorAll("[data-view]:not([data-view=transcript])")) {
    if (live) {
      button.disabled = true;
      button.title = "available once the episode lands in the stream";
    } else if (button.dataset.view !== "semantic") {
      button.disabled = false;
      button.title = "";
    }
  }
  $("#trace-modal").classList.toggle("semantic-view", semantic);
  $("#tm-semantic-nav").hidden = !semantic;
  if (semantic) renderSemanticEpisodeNav();
  else renderRolloutList();
  refreshEvidenceTabs(trace, branches);
  const canvas = $("#tm-timeline");
  timelineTip.hidden = true;
  if (!graph && !canvas.hidden) {
    timelineScroll = {
      semantic: canvas.classList.contains("semantic-canvas"),
      left: canvas.scrollLeft,
      top: canvas.scrollTop,
    };
  }
  $("#tm-messages").hidden = graph;
  canvas.hidden = !graph;
  $("#trace-view-mode").hidden = graph || evidence || replaying || live;
  $("#token-signal").closest(".dd-select").hidden = graph || evidence || replaying || live;
  if (ep._annotationsPending) retrySignalCoverage();
  $("#tm-collapse").hidden = graph || evidence || replaying;
  $("#tm-expand").hidden = graph || evidence || replaying;
  if (!graph) {
    releaseTimelineWindow();
    canvas.replaceChildren();
  }
  if (!semantic) {
    semanticNodeDetails.clear();
    semanticScopeDetails.clear();
    $("#sg-inspector-body").replaceChildren();
    semanticSelection = null;
    $("#sg-inspector").hidden = true;
  }
  setActive("#tm-view", "view", traceView);
  if (graph && !currentTimeline) {
    releaseTimelineWindow();
    canvas.classList.remove("semantic-canvas");
    canvas.innerHTML = timelineError
      ? emptyState("could not load timeline", timelineError) + '<button class="chip" data-retry-timeline>retry</button>'
      : '<div class="chart-empty">loading timeline…</div>';
  } else if (timeline) renderTimeline();
  else if (semantic) renderSemanticGraph();
  else if (replaying) renderReplay(trace, branches);
  else renderMessages(ep, trace, branches);
  if (graph && currentTimeline && timelineScroll) {
    if (timelineScroll.semantic === semantic) {
      canvas.scrollLeft = timelineScroll.left;
      canvas.scrollTop = timelineScroll.top;
    }
    timelineScroll = null;
  }
  renderMeta(ep, trace, branches);
}

/* ----------------------------------------------------------------- report */
/* Markdown from <run>/reports/*.md. Prose is free; claims are
   addressed: [^id] markers reference JSON citation lines, each one a trace
   address plus a verbatim quote the frontend re-checks against the files. */

function runReport(wanted = null) {
  return {loaded: false, files: [], file: null, wanted, citations: {}, order: [], verify: new Map()};
}

async function initReport() {
  state.report.loaded = true;
  await refreshReport();
}

async function refreshReport() {
  const rep = state.report;
  rep.listing?.abort();
  const request = rep.listing = new AbortController();
  const params = new URLSearchParams({ version: rep.version || "", selected: rep.wanted || rep.file || "" });
  const current = !rep.wanted && rep.files.find(f => f.file === rep.file);
  if (rep.version && current?.version) params.set("previous", current.version);
  let data;
  try {
    const path = `api/runs/${encodeURIComponent(state.run)}/reports?${params}`;
    data = await readView(path, request.signal);
  } catch (err) {
    if (request.signal.aborted) return;
    throw err;
  } finally {
    if (rep.listing === request) rep.listing = null;
  }
  if (request.signal.aborted) return;
  if (data.updated) {
    const from = rep.files.indexOf(current);
    rep.files.splice(from, 1);
    rep.files.splice(data.index, 0, data.updated);
    rep.version = data.version;
    if (from !== data.index || current.title !== data.updated.title) renderReportSelect(from, data.index);
  } else if (data.reports) {
    rep.files = data.reports;
    rep.version = data.version;
  } else if (!rep.wanted && (rep.document || !rep.files.length)) return;

  if (!rep.files.length) {
    clearReport(rep);
    rep.file = null;
    renderReportSelect();
    $("#report-body").innerHTML = emptyState("no reports yet", "markdown files in <run>/reports/ appear here");
    return;
  }
  const entry = (rep.wanted && rep.files.find((f) => f.file === rep.wanted))
    || rep.files.find((f) => f.file === rep.file) || rep.files[0];
  rep.wanted = null;
  const changed = rep.file !== entry.file;
  rep.file = entry.file;
  if (changed || data.reports) renderReportSelect();
  if (rep.document === entry.version || rep.request?.version === entry.version) return;
  await loadReport(data.preview);
}

async function loadReport(preview) {
  const rep = state.report;
  const file = rep.file;
  const entry = rep.files.find((f) => f.file === file);
  if (!entry) return;
  clearReport(rep, file);
  const request = rep.request = new AbortController();
  request.version = entry.version;
  try {
    const data = preview?.file === file ? preview :
      await readViewBody(`/api/runs/${encodeURIComponent(state.run)}/report?file=${encodeURIComponent(file)}&plain=true`, request.signal, "report");
    if (request.signal.aborted) return;
    await renderReport(typeof data === "string" ? data : data.text);
    if (request.signal.aborted) return;
    rep.document = entry.version;
    if (state.tab === "report") updateHash();
  } catch (err) {
    if (request.signal.aborted) return;
    $("#report-body").innerHTML = emptyState("report unavailable", "reload this report to try again");
    toastMsg(esc(String(err)));
  } finally {
    if (rep.request === request) rep.request = null;
  }
}

function renderReportSelect(from = -1, to = -1) {
  const rep = state.report;
  const sel = $("#report-select");
  sel.disabled = !rep.files.length;
  if (from >= 0 && sel.options[from]?.value === rep.file) {
    const option = sel.options[from];
    option.textContent = rep.files[to].title || rep.file;
    if (from !== to) sel.insertBefore(option, sel.options[to + Number(from < to)] ?? null);
    sel.selectedIndex = to;
  } else {
    replaceOptions(sel, rep.files.length
      ? rep.files
          .map((f) => `<option value="${esc(f.file)}" ${f.file === rep.file ? "selected" : ""}>${esc(f.title || f.file)}</option>`)
          .join("")
      : `<option>no reports</option>`);
  }
  const wrap = sel.closest(".dd-wrap");
  const menu = wrap?.querySelector(".dd-menu");
  if (menu && !menu.hidden) {
    // A live edit can reorder the files. Never keep stale option indices.
    if (sel.disabled) closeDropdown(menu);
    else rebuildSelectMenu(wrap);
  }
  syncDressedSelects();
}

function clearReport(rep, file = "") {
  cancelReport(rep);
  rep.document = null;
  rep.citations = {};
  rep.order = [];
  rep.verify.clear();
  $("#report-verify").textContent = "";
  $("#report-status").textContent = file;
  $("#report-body").replaceChildren();
}

function cancelReport(rep) {
  rep.lookup?.controller.abort();
  rep.request?.abort();
  rep.listing?.abort();
  rep.lookup = rep.request = rep.listing = null;
}

// A browser Find result may land inside a scroll pane without revealing
// it. Leave visible ranges, cross-block copies and pointer drags alone.
document.addEventListener("selectionchange", () => {
  if (state.tab !== "report") return;
  const selection = getSelection();
  if (!selection?.rangeCount || selection.isCollapsed) return;
  const {anchorNode: anchor, focusNode: focus} = selection;
  const body = $("#report-body");
  if (anchor.nodeType !== Node.TEXT_NODE || focus.nodeType !== Node.TEXT_NODE ||
      !body.contains(focus) || body.matches(":active")) return;
  const block = "p,li,h1,h2,h3,h4,h5,h6,th,td,pre";
  const row = focus.parentElement?.closest(block);
  if (!row || (focus !== anchor && anchor.parentElement?.closest(block) !== row)) return;
  const wrap = $("#report-wrap");
  if (!wrap.clientHeight) return;
  const rect = selection.getRangeAt(0).getBoundingClientRect();
  const clip = wrap.getBoundingClientRect();
  if (rect.bottom < clip.top || rect.top > clip.bottom)
    wrap.scrollTop += (rect.top - clip.top) / (wrap.currentCSSZoom || 1) - wrap.clientHeight / 2;
  const pane = row.closest(".md-code, .md-table-wrap") || wrap;
  const bounds = pane === wrap ? clip : pane.getBoundingClientRect();
  if (rect.right < bounds.left || rect.left > bounds.right)
    pane.scrollLeft += (rect.left - bounds.left) / (pane.currentCSSZoom || 1) - pane.clientWidth / 2;
});

// The browser supplies a tab between cells in copied text. Restore the
// omitted trailing separators only for rows that intersect the selection.
document.addEventListener("copy", event => {
  const selected = getSelection();
  if (event.defaultPrevented || selected?.rangeCount !== 1 || selected.isCollapsed) return;
  const range = selected.getRangeAt(0), report = $("#report-body");
  if (range.commonAncestorContainer.nodeType === Node.TEXT_NODE || !report || !range.intersectsNode(report)) return;
  const cells = [];
  let total = 0;
  for (const table of report.querySelectorAll(".md-table.sparse")) {
    const body = table.tBodies[0];
    if (!range.intersectsNode(body)) continue;
    // Testing intersectsNode on every row can walk a long chain of
    // siblings each time. The intersecting rows are a contiguous slice.
    const rows = body.rows, width = table.tHead.rows[0].cells.length;
    const boundary = (node, offset, end) => {
      if (node === body) return offset; // Only tr children, no whitespace.
      const row = (node.nodeType === Node.ELEMENT_NODE ? node : node.parentElement)?.closest("tr");
      if (row?.parentElement === body) return row.sectionRowIndex + Number(end);
      return end ? rows.length : 0;
    };
    const from = boundary(range.startContainer, range.startOffset, false);
    const to = boundary(range.endContainer, range.endOffset, true);
    for (let i = from; i < to; i++) {
      const row = rows[i], n = width - row.cells.length;
      if (!n || row.querySelector(".md-pad")) continue;
      total += n;
      // A small document can imply gigabytes of empty columns. For
      // extreme copies keep all explicit cells, skipping implicit tabs.
      if (total > (16 << 20)) return;
      cells.push([row.lastElementChild, n, /^[ \t\n\f\r]*$/.test(row.textContent)]);
    }
  }
  if (!total) return;

  // Keep native rich copy for ordinary selections. For large ones insert
  // markers and expand them in plain text to avoid laying out every tab.
  const compact = total > (1 << 20);
  // Markdown text passes through HTML parsing, which strips or replaces
  // NULs. Only the temporary text nodes below can contain literal NULs.
  if (compact && (!event.clipboardData || selected.toString().includes("\x00"))) return;
  const pads = [];
  const start = range.startContainer;
  const first = start.childNodes[range.startOffset];
  for (const entry of cells) {
    const [cell, , blank] = entry;
    const pad = document.createElement("span");
    pad.className = "md-pad";
    let target = cell;
    if (blank) {
      // Don't give an empty row a line box. Chromium omits interior
      // empty rows on copy, while Firefox preserves their separators.
      pad.style.position = "absolute";
      const row = cell.parentElement;
      if (row.contains(start) || first === row) {
        // Selection may start after collapsed inline whitespace. Let
        // the browser decide whether to emit the first separator.
        target = row.insertCell();
        entry[1]--;
      } else pad.style.overflow = "hidden";
    }
    pad.textContent = compact ? "\x00" + pads.length + "\x00" : "\t".repeat(entry[1]);
    target.append(pad);
    pads.push(target === cell ? pad : target);
  }
  const clear = () => { for (const pad of pads) pad.remove(); };
  if (!compact) {
    setTimeout(clear, 0);
    return;
  }
  try {
    report.classList.add("md-plain-copy");
    // A marker identifies a measured row, never a repeat count from
    // the selection. Visit each row at most once, in document order.
    let last = -1;
    // Match native plain-text copy before expanding the missing columns.
    const plain = selected.toString().replaceAll("\u00a0", " ");
    const text = plain.replace(/\x00(\d{1,8})\x00/g, (marker, id) => {
      const i = Number(id);
      if (i <= last || i >= cells.length) return marker;
      last = i;
      return "\t".repeat(cells[i][1]);
    });
    if (last < 0 || text.includes("\x00")) return;
    event.clipboardData.setData("text/plain", text);
    event.preventDefault();
  } finally {
    report.classList.remove("md-plain-copy");
    clear();
  }
});

async function renderReport(text) {
  const rep = state.report;
  rep.lookup?.controller.abort();
  const { title, body, citations } = parseReport(text || "");
  rep.citations = citations;
  rep.verify = new Map();
  rep.lookup = { controller: new AbortController(), chips: new Map(), summaries: new Map(), episodes: new Map() };
  const ctx = { citations, order: [] };
  rep.order = ctx.order;
  const target = $("#report-body");
  const heading = title ? `<h1 class="report-title">${esc(title)}</h1>` : "";
  if (body.length < 24000) {
    target.innerHTML = heading + (mdToHtml(body, ctx) || emptyState("empty report", "this report has no content yet"));
  } else {
    // Keep the semantic HTML and native find/copy. Hand the browser
    // independent sections so it can skip layout far outside the viewport.
    const signal = rep.lookup.controller.signal;
    target.innerHTML = heading;
    let group = [], count = 0, until = performance.now() + 8;
    let hasLargeBlock = false;
    function append(height = group.length * 34 - 10) {
      if (count) target.append("\n");
      const page = document.createElement("div");
      page.className = "report-page";
      page.style.setProperty("--report-height", `${height}px`);
      page.innerHTML = group.join("\n");
      target.append(page);
      count++;
      group = [];
    }
    for (const block of markdownBlocks(body, ctx)) {
      // A single table or code block may be taller than a page of prose.
      // Isolate it without splitting text inside a mixed or Unicode fence.
      const large = typeof ResizeObserver !== "undefined" && block.length >= 24000;
      const table = large && block.startsWith('<div class="md-table-wrap">');
      const code = large && block.startsWith('<pre class="md-code');
      if ((table || code) && group.length) append();
      group.push(block);
      if (table || code) {
        hasLargeBlock = true;
        let rows = code && !block.endsWith("\n</code></pre>") ? 1 : 0;
        const token = code ? "\n" : "<tr";
        for (let at = block.indexOf(token); at >= 0; at = block.indexOf(token, at + token.length)) rows++;
        // Reserve the unwrapped height, including padding and borders.
        append(code ? rows * 18.6 + 26 : rows * 33.4);
      } else if (group.length === 48) append();
      else continue;
      if (performance.now() >= until) {
        await yieldToBrowser();
        if (signal.aborted) return;
        until = performance.now() + 8;
      }
    }
    if (group.length) append();
    if (hasLargeBlock && count > 1) preserveReportEnd(target, signal);
    if (!count) target.innerHTML = heading + emptyState("empty report", "this report has no content yet");
  }
  const entry = rep.files.find((f) => f.file === rep.file);
  $("#report-status").textContent = entry ? `${rep.file} · ${fmtAgo(entry.mtime)}` : (rep.file ?? "");
  $("#report-verify").textContent = rep.order.length ? "verifying citations…" : "";
  observeReportTables(target, rep.lookup.controller.signal);
  verifyCitations();
}

/* frontmatter title + [^id]: {json} citation definitions, stripped from the body */
function parseReport(text) {
  let title = null;
  let body = text;
  const fm = /^---\r?\n([\s\S]*?)\r?\n---\r?\n?/.exec(text);
  if (fm) {
    body = text.slice(fm[0].length);
    const t = /^title:\s*(.+)$/m.exec(fm[1]);
    if (t) title = t[1].trim().replace(/^["']|["']$/g, "");
  }
  const citations = Object.create(null);
  body = body.replace(/^\[\^([\w-]+)\]:[ \t]*(\{.*\})[ \t]*$/gm, (_, id, json) => {
    try {
      citations[id] = JSON.parse(json);
    } catch {
      citations[id] = { _invalid: json };
    }
    return "";
  });
  return { title, body, citations };
}

/* markdown subset renderer (headings, lists, tables, fences, quotes, inline
   marks) over fully escaped text — reports never inject markup */
function mdToHtml(src, ctx) {
  return Array.from(markdownBlocks(src, ctx)).join("\n");
}

function* markdownBlocks(src, ctx) {
  for (const block of reportBlocks(src.split("\n"), ctx)) {
    if (typeof block === "string") {
      yield block;
      continue;
    }
    // Model output can contain thousands of nested quotes. Keep the
    // render stack explicit and emit the entire quote as one page unit.
    const stack = [reportBlocks(block, ctx)];
    const html = ["<blockquote>"];
    while (stack.length) {
      const {value, done} = stack.at(-1).next();
      if (done) {
        html.push("</blockquote>");
        stack.pop();
        continue;
      }
      if (html.at(-1) !== "<blockquote>") html.push("\n");
      if (typeof value === "string") html.push(value);
      else {
        html.push("<blockquote>");
        stack.push(reportBlocks(value, ctx));
      }
    }
    yield html.join("");
  }
}

// Page large rectangular tables only when the body consists of simple
// monospace fields. Leave inline markup, citations and Unicode to the
// regular table algorithm. The longest value and the longest unbreakable
// part of a value determine each column's preferred and minimum widths.
function pagedReportTable(head, rows) {
  if (rows.length < 512 || head.length > 32 || rows.length * head.length < 4096 ||
      typeof ResizeObserver === "undefined" || !globalThis.CSS?.supports("content-visibility", "auto") ||
      !CSS.supports("contain-intrinsic-block-size", "1px") ||
      !head.every(text => /^[A-Za-z0-9]+(?:[ -][A-Za-z0-9]+)*$/.test(text))) return null;
  const widest = Array(head.length).fill(""), words = widest.slice();
  for (const row of rows) {
    if (row.length !== head.length) return null;
    for (let j = 0; j < row.length; j++) {
      const value = row[j];
      if (!/^(?:[A-Za-z0-9]+(?:-[A-Za-z0-9]+)?|[+-]?\d+(?:\.\d+)?)$/.test(value)) return null;
      if (value.length > widest[j].length) widest[j] = value;
      const split = value.indexOf("-") + 1;
      const word = split <= 1 ? value : split * 2 >= value.length ? value.slice(0, split) : value.slice(split);
      if (word.length > words[j].length) words[j] = word;
    }
  }
  const parts = [`<div class="md-table-wrap"><table class="md-table md-paged" aria-rowcount="${rows.length + 1}" ` +
    `aria-colcount="${head.length}"><thead><tr aria-rowindex="1">`];
  head.forEach((text, j) => parts.push(`<th scope="col" aria-colindex="${j + 1}" data-wide="${esc(widest[j])}" ` +
    `data-word="${esc(words[j])}"><span>${esc(text)}</span></th>`));
  parts.push("</tr></thead>");
  // Each lazy tbody contains one table grid. Size its columns only on
  // the first row and let following rows share those measurements.
  const sized = head.map((_, j) => `<td aria-colindex="${j + 1}" style="width:var(--col${j})">`);
  const ordinary = head.map((_, j) => `<td aria-colindex="${j + 1}">`);
  for (let i = 0; i < rows.length; i++) {
    if (i % 128 === 0) {
      if (i) parts.push("</tbody>");
      parts.push(`<tbody role="rowgroup" style="--rows:${Math.min(128, rows.length - i)}">`);
    }
    const cells = i % 128 ? ordinary : sized;
    let tr = `<tr aria-rowindex="${i + 2}">`;
    for (let j = 0; j < head.length; j++) tr += cells[j] + esc(rows[i][j]) + "</td>";
    parts.push(tr + "</tr>");
  }
  parts.push("</tbody></table></div>");
  return parts.join("");
}

// If End put the reader at the bottom, keep them there when a newly
// visible section wraps onto more lines. Otherwise leave scrolling alone.
function preserveReportEnd(target, signal) {
  const wrap = $("#report-wrap");
  let height;
  const observer = new ResizeObserver(() => {
    if (signal.aborted) return;
    const next = wrap.scrollHeight;
    if (height > wrap.clientHeight && next > height && Math.abs(wrap.scrollTop + wrap.clientHeight - height) <= 1)
      wrap.scrollTop = next;
    height = next;
  });
  observer.observe(target);
  signal.addEventListener("abort", () => observer.disconnect(), {once: true});
}

function observeReportTables(target, signal) {
  const heads = target.querySelectorAll(".md-table.md-paged thead");
  if (!heads.length) return;
  const observer = new ResizeObserver(entries => {
    if (signal.aborted) return;
    for (const {target: head, contentRect} of entries) {
      if (!contentRect.width) continue;
      const table = head.closest("table"), cells = Array.from(head.rows[0].cells);
      // Client rectangles include CSS zoom. Custom properties are CSS
      // lengths, so the browser will scale them again during layout.
      const zoom = table.currentCSSZoom || 1;
      const edge = getComputedStyle(cells[0]).borderBottomWidth;
      const widths = cells.map(cell => cell.getBoundingClientRect().width / zoom);
      // A wrapped sizing example means the rows no longer have a common
      // height. Let the browser lay out all groups in a narrow viewport.
      const oneLine = parseFloat(getComputedStyle(cells[0], "::after").lineHeight);
      const inset = parseFloat(getComputedStyle(cells[0]).paddingTop);
      const wrap = cells.some(cell => cell.scrollHeight - cell.firstElementChild.offsetHeight > inset + 1.5 * oneLine);
      table.classList.toggle("md-wrapped", wrap);
      table.style.setProperty("--edge", edge);
      table.style.setProperty("--total", `${head.getBoundingClientRect().width / zoom}px`);
      widths.forEach((w, i) => table.style.setProperty(`--col${i}`, `${w}px`));
      const height = table.tBodies[0].rows[0].getBoundingClientRect().height / zoom;
      table.style.setProperty("--row", height ? `${height}px` : "");
    }
  });
  heads.forEach(head => observer.observe(head));
  signal.addEventListener("abort", () => observer.disconnect(), {once: true});
}

// Blink can walk an entire mixed code fence for every Find hit. Limit
// this optimization to Blink. Gecko can miss overlapping, repeated Find
// patterns across adjacent text nodes, even without any intervening tags.
const splitCodeRuns = globalThis.navigator?.userAgent?.includes("Chrome/");

// Keep native Find and selection across runs. A comment gives the HTML
// parser a text-node boundary without creating another layout context.
function reportCodeText(text) {
  const runs = splitCodeRuns && text.length > 65536 && typeof textRuns === "function" && textRuns(text);
  return runs ? runs.map(esc).join("<!---->") : esc(text);
}

function longCodeLine(line) {
  return line.length > 128 * 1024 || (line.length > 8192 && line.includes("\t"));
}

// Lay out off-screen sections lazily. End at a natural separator so
// native Find can still match a whole token. Before another tab, keep
// the next section aligned with the default eight-column tab stops.
function reportCodeLine(line) {
  if (!longCodeLine(line)) return reportCodeText(line);
  const cr = line.endsWith("\r") ? "\r" : "";
  if (cr) line = line.slice(0, -1);
  if (/[^\t -~]/.test(line)) return reportCodeText(line) + cr;
  const lastTab = line.lastIndexOf("\t");
  const pieces = [];
  const target = 32768;
  for (let from = 0; from < line.length;) {
    let end = from, columns = 0, gap = 0, gapColumns = 0;
    while (end < line.length && columns < 512 * 1024) {
      const c = line[end++];
      columns += c === "\t" ? 8 - columns % 8 : 1;
      if (end <= lastTab && columns % 8) continue;
      if (c === "\t" || c === " " || c === "," || c === ";" || c === "|") {
        gap = end;
        gapColumns = columns;
        if (columns >= target) break;
      }
    }
    if (end < line.length && gap) { end = gap; columns = gapColumns; }
    // Avoid a separate Find boundary just before a small trailing field.
    // No tabs remain, so each extra character advances exactly one column.
    const tail = line.length - end;
    if (end > lastTab && tail <= target / 4 && columns + tail <= 512 * 1024) {
      columns += tail;
      end = line.length;
    }
    // Smaller inline runs bound shaping work within a long token.
    // Find, selection and clipboard can all cross these inner spans.
    let text = "";
    for (let i = from; i < end; i += target) {
      text += "<span>" + esc(line.slice(i, Math.min(end, i + target))) + "</span>";
    }
    pieces.push('<span class="md-wide" style="--columns:' + columns + '">' + text + '</span>');
    from = end;
  }
  return '<span class="md-long-row">' + pieces.join("") + '</span>' + cr;
}

// Large monospace logs can spend more time laying out offscreen lines
// than parsing the entire report. Keep actual newlines between sections
// so text selection and copying work across the boundary.
function reportCode(lines, language) {
  const lang = language ? ` data-lang="${esc(language)}"` : "";
  const wide = lines.some(longCodeLine);
  const supported = (wide || lines.length >= 4096) && globalThis.CSS?.supports("content-visibility", "auto") &&
    CSS.supports("contain-intrinsic-block-size", "1lh");
  const horizontal = supported && wide && CSS.supports("contain-intrinsic-inline-size", "auto 1ch");
  if (horizontal || !supported || lines.some(line => line.length > 4096 || /[^ -~]/.test(line))) {
    // Prefer existing line boundaries.
    const pieces = [];
    for (let start = 0; start < lines.length;) {
      let end = start;
      for (let size = 0; end < lines.length && (!splitCodeRuns || size < 8192); end++) size += lines[end].length + 1;
      const part = !start && end === lines.length ? lines : lines.slice(start, end);
      pieces.push(horizontal ? part.map(reportCodeLine).join("\n") : reportCodeText(part.join("\n")));
      start = end;
    }
    return `<pre class="md-code"${lang}><code>${pieces.join("\n<!---->")}</code></pre>`;
  }
  let widest = "";
  for (const line of lines) if (line.length > widest.length) widest = line;
  const pages = [];
  for (let start = 0; start < lines.length;) {
    let end = start + 1024;
    if (lines.length - end < 256) end = lines.length;
    else {
      // Prefer a blank line where there is one. Native multiline Find
      // may stop at an inline-block boundary.
      for (let i = Math.min(end + 128, lines.length - 256); i >= end - 128; i--) {
        if (/^ *$/.test(lines[i - 1])) {
          end = i;
          break;
        }
      }
    }
    const count = end - start - Number(end === lines.length && lines[end - 1] === "");
    pages.push(`<span class="md-page" style="--count:${count}">${esc(lines.slice(start, end).join("\n"))}</span>`);
    start = end;
  }
  return `<pre class="md-code md-pages" data-width="${esc(widest)}"${lang}><code>${pages.join("\n")}</code></pre>`;
}

function* reportBlocks(lines, ctx) {
  let para = [];
  const flush = () => {
    const text = para.join(" ");
    para = [];
    return `<p>${renderInline(text, ctx)}</p>`;
  };
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    // Commit to the end of each whitespace run. Otherwise a malformed
    // line can rescan its suffix for every possible split.
    const fence = /^(```|~~~)\s*(?!\s)(\S*)\s*$/.exec(line);
    if (fence) {
      if (para.length) yield flush();
      const buf = [];
      for (i++; i < lines.length && !lines[i].startsWith(fence[1]); i++) buf.push(lines[i]);
      yield reportCode(buf, fence[2]);
      continue;
    }
    const heading = /^(#{1,6})\s+(?!\s)(.*)$/.exec(line);
    if (heading) {
      if (para.length) yield flush();
      const level = heading[1].length;
      yield `<h${level}>${renderInline(heading[2], ctx)}</h${level}>`;
      continue;
    }
    if (/^\s*(-{3,}|\*{3,}|_{3,})\s*$/.test(line) && !para.length) {
      yield "<hr>";
      continue;
    }
    if (/^\s*>/.test(line)) {
      if (para.length) yield flush();
      const buf = [];
      for (; i < lines.length && /^\s*>/.test(lines[i]); i++) buf.push(lines[i].replace(/^\s*>\s?/, ""));
      i--;
      if (buf.length === 1 && /^\s*>/.test(buf[0])) {
        let inner = buf[0], depth = 1;
        do {
          inner = inner.replace(/^\s*>\s?/, "");
          depth++;
        } while (/^\s*>/.test(inner));
        // A single line with no remaining quote prefix cannot recurse.
        yield "<blockquote>".repeat(depth) + mdToHtml(inner, ctx) + "</blockquote>".repeat(depth);
      } else yield buf;
      continue;
    }
    if (line.includes("|") && /^[\s:|-]+$/.test(lines[i + 1] || "") && (lines[i + 1] || "").includes("-")) {
      if (para.length) yield flush();
      const cells = (row) => row.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
      const head = cells(line);
      const rows = [];
      for (i += 2; i < lines.length && lines[i].includes("|"); i++) rows.push(cells(lines[i]));
      i--;
      const paged = pagedReportTable(head, rows);
      if (paged) {
        yield paged;
        continue;
      }
      // Padding ragged rows can turn a few kilobytes of Markdown into
      // millions of empty cells, including a border grid inside the browser.
      const slots = rows.length * head.length;
      const sparse = slots > 8192 &&
        rows.reduce((count, row) => count + Math.max(0, head.length - row.length), 0) > slots / 2;
      const attrs = sparse ? ` class="md-table sparse" aria-colcount="${head.length}"` : ' class="md-table"';
      yield (
        `<div class="md-table-wrap"><table${attrs}><thead><tr>` +
          head.map(h => {
            const title = renderInline(h, ctx);
            return sparse ? `<th><span>${title}</span></th>` : `<th>${title}</th>`;
          }).join("") +
          `</tr></thead><tbody>` +
          rows.map(row => {
            const width = sparse ? Math.min(row.length, head.length) : head.length;
            let html = "<tr>";
            for (let j = 0; j < width; j++) {
              const value = renderInline(row[j] ?? "", ctx);
              html += sparse ? `<td aria-colindex="${j + 1}">${value}</td>` : `<td>${value}</td>`;
            }
            return html + "</tr>";
          }).join("") +
          `</tbody></table></div>`
      );
      continue;
    }
    const li = /^(\s*)([-*+]|\d+[.)])\s+(?!\s)(.*)$/.exec(line);
    if (li) {
      if (para.length) yield flush();
      const ordered = /\d/.test(li[2][0]);
      const items = [];
      for (; i < lines.length; i++) {
        const m = /^(\s*)([-*+]|\d+[.)])\s+(?!\s)(.*)$/.exec(lines[i]);
        if (!m) {
          // indented continuation lines fold into the previous item
          if (/^\s{2,}\S/.test(lines[i]) && items.length) {
            items[items.length - 1].text += " " + lines[i].trim();
            continue;
          }
          break;
        }
        if (m[1].length >= 2 && items.length) (items[items.length - 1].subs ??= []).push(m[3]);
        else items.push({ text: m[3] });
      }
      i--;
      const tag = ordered ? "ol" : "ul";
      yield (
        `<${tag}>` +
          items
            .map(
              (it) =>
                `<li>${renderInline(it.text, ctx)}` +
                (it.subs ? `<ul>${it.subs.map((s) => `<li>${renderInline(s, ctx)}</li>`).join("")}</ul>` : "") +
                `</li>`
            )
            .join("") +
          `</${tag}>`
      );
      continue;
    }
    if (!line.trim()) {
      if (para.length) yield flush();
      continue;
    }
    para.push(line.trim());
  }
  if (para.length) yield flush();
}

// Scan each label once. All '[' inside it have the same next ']'. A
// destination ending at whitespace also rules out starts inside that run.
function reportLinks(text) {
  const label = /\[([^\]]+)(?:\]|$)/g;
  const target = /\((https?:\/\/[^)\s]+|#[^)\s]*)/y;
  let html = "", from = 0, failed = 0;
  for (let match; (match = label.exec(text));) {
    if (label.lastIndex < failed) continue;
    target.lastIndex = label.lastIndex;
    const url = target.exec(text);
    if (!url) continue;
    if (text[target.lastIndex] !== ")") {
      failed = target.lastIndex;
      continue;
    }
    html += text.slice(from, match.index) + `<a href="${url[1]}" target="_blank" rel="noopener">${match[1]}</a>`;
    from = label.lastIndex = target.lastIndex + 1;
  }
  return from ? html + text.slice(from) : text;
}

function renderInline(text, ctx) {
  if (!/[&<>"`*_\[]/.test(text)) return text;
  let s = esc(text);
  // Keep literal NULs distinct from inline code placeholders. Otherwise
  // a short run of input markers can repeat a huge code span many times.
  const nul = s.includes("\x00") && s.includes("`");
  if (nul) s = s.replaceAll("\x00", "\x00:");
  const codes = [];
  s = s.replace(/`([^`]+)`/g, (_, c) => {
    codes.push(c);
    return `\x00${codes.length - 1}\x00`;
  });
  s = s.replace(/\[\^([\w-]+)\]/g, (_, id) => citeChipHtml(id, ctx));
  if (s.includes("](")) {
    if (s.length < 512) s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+|#[^)\s]*)\)/g, `<a href="$2" target="_blank" rel="noopener">$1</a>`);
    else s = reportLinks(s);
  }
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/(^|[\s(])\*([^*\n]+)\*/g, "$1<em>$2</em>");
  s = s.replace(/(^|[\s(])_([^_\n]+)_/g, "$1<em>$2</em>");
  if (codes.length) s = s.replace(/\x00(\d+)\x00/g, (_, i) => `<code>${codes[+i]}</code>`);
  return nul ? s.replaceAll("\x00:", "\x00") : s;
}

function citeChipHtml(id, ctx) {
  const numbers = (ctx.numbers ??= new Map());
  if (!numbers.has(id)) numbers.set(id, ctx.order.push(id));
  const n = numbers.get(id);
  if (!ctx.citations[id])
    return `<sup class="cite-chip missing" data-cite="${esc(id)}" title="[^${esc(id)}] has no citation definition">?</sup>`;
  return `<sup class="cite-chip" data-cite="${esc(id)}" title="citation ${esc(id)}">${n}</sup>`;
}

// Two-way substring search computes the maximal suffix in both alphabet
// orders. The later starting suffix gives the critical split.
function quoteSplit(term, reverse) {
  let left = -1, right = 0, offset = 1, period = 1;
  while (right + offset < term.length) {
    const a = term.charCodeAt(right + offset), b = term.charCodeAt(left + offset);
    if (a === b) {
      if (offset === period) { right += period; offset = 1; }
      else offset++;
    } else if ((a < b) !== reverse) {
      right += offset;
      offset = 1;
      period = right - left;
    } else {
      left = right++;
      offset = period = 1;
    }
  }
  return {cut: left + 1, period};
}

// Candidate positions advance strictly. For overlapping candidates, scan
// once through the original text, keeping only a reusable matched suffix.
function quoteCheck(text, term) {
  const n = term.length;
  let close = 0, overlaps = 0, cut, step, reuse = 0, pos, known = 0;
  return at => {
    if (at < 0 || at + n > text.length) return false;
    if (!step) {
      // Spaced at n/8 or farther, direct checks cost linear time.
      // Pay the split cost only after several closely spaced candidates.
      if (at >= close || ++overlaps <= 3) {
        close = at + n / 8;
        return text.slice(at, at + n) === term;
      }
      const a = quoteSplit(term, false), b = quoteSplit(term, true);
      const split = a.cut > b.cut ? a : b;
      cut = split.cut;
      step = split.period;
      let periodic = true;
      for (let i = 0; i < cut && periodic; i++) periodic = term.charCodeAt(i) === term.charCodeAt(i + step);
      // The right half's period permits reusing the overlap only if
      // it extends to the left half. Otherwise use the longer side's
      // non-periodic shift and compare the next window from scratch.
      if (periodic) reuse = n - step;
      else step = Math.max(cut - 1, n - cut) + 1;
      pos = at;
    }
    if (pos + n <= at) { pos = at; known = 0; }
    let matched = false;
    while (pos <= at) {
      let i = Math.max(cut, known);
      while (i < n && text.charCodeAt(pos + i) === term.charCodeAt(i)) i++;
      if (i < n) {
        // A right-side mismatch rules out starts through pos + i - cut.
        pos += i - cut + 1;
        known = 0;
        continue;
      }
      // A matching right side always allows a period shift. Compare
      // the left side just for the requested start, skipping known text.
      if (pos === at) {
        i = cut;
        while (i > known && text.charCodeAt(pos + i - 1) === term.charCodeAt(i - 1)) i--;
        matched = i <= known;
      }
      pos += step;
      known = reuse;
    }
    return matched;
  };
}

/* Whitespace-insensitive exact quote search; returns [start, end) ranges in
   the original text so highlights survive reflowed whitespace. When the quote
   repeats inside the text, optional prefix/suffix (verbatim adjacent text) pick
   the right occurrence. */
function findQuotes(text, quote, prefix = "", suffix = "", limit = Infinity) {
  return matchQuote(text, {quote, prefix, suffix}, limit);
}

function matchQuote(text, terms, limit) {
  const {quote, prefix, suffix} = terms;
  function collapse(s) {
    if (s.length < 65536) return s.replace(/\s+/g, " ");
    // Bound the temporary match list even when most characters alternate
    // between whitespace and text. Merge runs crossing a chunk boundary.
    const parts = [];
    for (let at = 0; at < s.length; at += 65536) {
      let part = s.slice(at, at + 65536).replace(/\s+/g, " ");
      if (part[0] === " " && parts.at(-1)?.endsWith(" ")) part = part.slice(1);
      if (part) parts.push(part);
    }
    return parts.join("");
  }
  const norm = s => collapse(String(s ?? "")).trim();
  if (!text) return [];
  if (text === quote && !prefix && !suffix) {
    const start = text.search(/\S/);
    return start < 0 ? [] : [[start, text.trimEnd().length]];
  }
  // A formatted citation can search every field in an episode. Collapse
  // the same phrase and optional context once for the entire search.
  const q = terms.q ??= norm(quote);
  if (!q) return [];
  const pre = terms.pre ??= norm(prefix);
  const post = terms.post ??= norm(suffix);
  const width = pre.length + q.length + post.length;
  if (width > text.length) return [];
  // Keep a possible single leading/trailing space. The query and its
  // context never start or end in whitespace.
  const whitespaceMatters = !!pre || !!post || q.includes(" ");
  const normalize = whitespaceMatters && /[^\S ]|  /.test(text);
  if (normalize && text.length >= 65536 && q.length + pre.length + post.length <= 512 &&
      (q + pre + post).split(" ").length <= 10) {
    // Match bounded literal phrases in the source. Each gap between
    // non-space characters is a single normalized run, and optional
    // context may touch the quote. Keep overlapping occurrences and
    // avoid long chains of repeated words on the regex path.
    const pattern = s => escRe(s).replaceAll(" ", "\\s+");
    const re = new RegExp("(" + (pre ? pattern(pre) + "\\s*" : "") + ")(" + pattern(q) + ")" +
      (post ? "\\s*" + pattern(post) : ""), "g");
    const ranges = [];
    for (let m; (m = re.exec(text)); re.lastIndex = m.index + 1) {
      const start = m.index + m[1].length;
      ranges.push([start, start + m[2].length]);
      if (ranges.length >= limit) break;
    }
    return ranges;
  }
  const normed = normalize ? collapse(text) : text;
  if (width > normed.length) return [];
  const ranges = [];
  const key = q.length < 64 ? q : q.slice(0, 32);
  const check = q.length !== key.length && quoteCheck(normed, q);
  let from = pre.length;
  if (check) {
    // The first matching suffix bounds the earliest possible start.
    const offset = q.length - key.length;
    from = normed.indexOf(q.slice(offset), offset + from) - offset;
    if (from < 0) return [];
  }
  const before = pre.length >= 64 && quoteCheck(normed, pre);
  const after = post.length >= 64 && quoteCheck(normed, post);
  const last = normed.length - q.length - post.length;
  for (let at = normed.indexOf(key, from); at >= 0 && at <= last; at = normed.indexOf(key, at + 1)) {
    if (check && !check(at)) continue;
    const end = at + q.length;
    if (pre) {
      const left = normed[at - 1] === " " ? at - 1 : at;
      if (before ? !before(left - pre.length) : !normed.endsWith(pre, left)) continue;
    }
    if (post) {
      const right = normed[end] === " " ? end + 1 : end;
      if (after ? !after(right) : !normed.startsWith(post, right)) continue;
    }
    ranges.push([at, end]);
    if (ranges.length >= limit) break;
  }
  if (normed.length !== text.length && ranges.length) {
    // Start and end offsets each increase, even for overlapping matches.
    // Restore their original UTF-16 positions in two forward passes,
    // without retaining an offset (or allocating a string) per character.
    for (const edge of [0, 1]) {
      const spaces = /\s{2,}/g;
      let run = spaces.exec(text);
      let removed = 0;
      for (const range of ranges) {
        while (run && run.index < range[edge] + removed) {
          removed += run[0].length - 1;
          run = spaces.exec(text);
        }
        range[edge] += removed;
      }
    }
  }
  return ranges;
}

const findQuote = (text, quote, prefix, suffix) => findQuotes(text, quote, prefix, suffix, 1)[0] || null;

// Match each field once. Reuse the same ranges to open the right entry,
// select the text view and paint the highlights, even for giant bodies.
function quoteRanges(text, marks, field) {
  if (!text || !marks.length) return null;
  const ranges = [];
  let previous;
  for (const h of marks) {
    if (h.field && h.field !== field) continue;
    if (previous && h.quote === previous.quote && h.prefix === previous.prefix && h.suffix === previous.suffix) continue;
    previous = h;
    const r = h.quote ? findQuote(text, h.quote, h.prefix, h.suffix) : null;
    if (r) ranges.push([...r, h.reason]);
  }
  if (!ranges.length) return null;
  ranges.sort((a, b) => a[0] - b[0]);
  const merged = [];
  for (const r of ranges) {
    const last = merged[merged.length - 1];
    if (last && r[0] <= last[1]) last[1] = Math.max(last[1], r[1]);
    else merged.push([...r]);
  }
  return merged;
}

function quoteMarkedHtml(text, merged, blocks) {
  if (blocks && text.length >= ENTRY_TEXT_LIMIT) return entryText(text, blocks, merged);
  let out = "";
  let pos = 0;
  for (const [s, e, tip] of merged) {
    out += esc(text.slice(pos, s)) + `<mark class="hl-quote"${tip ? ` data-tip="${esc(tip)}"` : ""}>${esc(text.slice(s, e))}</mark>`;
    pos = e;
  }
  return out + esc(text.slice(pos));
}

/* Each report owns its lookups. Validation and uncommon message formatting
   stay here. For ordinary text the server returns just the verdict and
   address, without downloading the conversation or retaining it in JS. */
const CITATION_KEYS = new Set([
  "run", "step", "kind", "subset", "episode", "trace", "branch",
  "node", "field", "quote", "prefix", "suffix", "note",
]);

function validateCitation(c) {
  if (!c) return { matched: false, reason: "missing citation definition" };
  if (typeof c !== "object" || c._invalid) return { matched: false, reason: "invalid citation JSON" };
  const unknown = Object.keys(c).filter((key) => !CITATION_KEYS.has(key));
  if (unknown.length) return { matched: false, reason: `unknown fields: ${unknown.join(", ")}` };
  const run = c.run || state.run;
  if (typeof run !== "string" || !run) return { matched: false, reason: "citation needs a run" };
  if (!Number.isInteger(c.step) || !["train", "eval"].includes(c.kind) || !["all", "effective"].includes(c.subset))
    return { matched: false, reason: "citation needs a valid step, kind, and subset" };
  for (const key of ["trace", "node"])
    if (c[key] != null && (!Number.isInteger(c[key]) || c[key] < 0)) return { matched: false, reason: `${key} must be a non-negative integer` };
  if (c.branch != null && (!Number.isInteger(c.branch) || c.branch < -1))
    return { matched: false, reason: "branch must be an integer >= -1" };
  if (c.field != null && !["content", "reasoning"].includes(c.field))
    return { matched: false, reason: "field must be content or reasoning" };
  if (typeof c.episode !== "string" || !c.episode) return { matched: false, reason: "citation needs an episode id" };
  if (typeof c.quote !== "string" || !c.quote.trim()) return { matched: false, reason: "citation needs a verbatim quote" };
  if (typeof c.note !== "string" || !c.note.trim()) return { matched: false, reason: "citation needs a note" };
  for (const key of ["prefix", "suffix"])
    if (c[key] != null && typeof c[key] !== "string") return { matched: false, reason: `${key} must be a string` };
  return null;
}

function quoteQuery(c) {
  return {
    episode: c.episode, trace: c.trace ?? 0, branch: c.branch ?? -1, node: c.node ?? null,
    field: c.field ?? null, quote: c.quote, prefix: c.prefix ?? "", suffix: c.suffix ?? "",
  };
}

async function citationBatch(run, queries, cache) {
  const path = `/api/runs/${encodeURIComponent(run)}/citations`;
  return readViewBody(path, cache.controller.signal, "json", postJSON(queries));
}

async function resolveCitation(c, cache) {
  const invalid = validateCitation(c);
  if (invalid) return invalid;
  let verdict;
  try {
    [verdict] = await citationBatch(c.run || state.run, [quoteQuery(c)], cache);
  } catch (err) {
    if (cache.controller.signal.aborted) throw err;
  }
  return verdict ?? resolveFormattedCitation(c, cache);
}

function formattedSearch({quote, prefix, suffix}) {
  return {quote, prefix, suffix};
}

async function resolveFormattedCitation(c, cache) {
  const [verdict] = await resolveFormattedCitations(c, [formattedSearch(c)], cache);
  return verdict;
}

async function resolveFormattedCitations(c, searches, cache, run = activeRun(c.run || state.run)) {
  const all = verdict => searches.map(() => verdict);
  const signal = cache.controller.signal;
  const base = `/api/runs/${encodeURIComponent(run)}/episodes`;
  const summaryKey = `${base}?episode=${encodeURIComponent(c.episode)}&limit=2`;
  if (!cache.summaries.has(summaryKey))
    cache.summaries.set(
      summaryKey,
      readView(summaryKey, signal).catch((err) => {
        cache.summaries.delete(summaryKey);
        throw err;
      })
    );
  const list = await cache.summaries.get(summaryKey);
  if (cache.summaries.size > 64) cache.summaries.delete(cache.summaries.keys().next().value);
  if (!list.total) return all({ matched: false, reason: `episode ${c.episode} not found` });
  if (list.total > 1) return all({ matched: false, reason: `episode ${c.episode} is not unique` });
  const line = list.episodes[0].line;
  const epKey = `${base}/${line}?compact=true&paged=true&framed=true`;
  if (!cache.episodes.has(epKey))
    cache.episodes.set(
      epKey,
      readViewBody(epKey, signal, "json").catch((err) => {
        cache.episodes.delete(epKey);
        throw err;
      })
    );
  const ep = await cache.episodes.get(epKey);
  if (cache.episodes.size > 2) cache.episodes.delete(cache.episodes.keys().next().value);
  const trace = (ep.traces || [])[c.trace ?? 0];
  if (!trace) return all({ matched: false, reason: "trace not found", line });
  let members;
  if (c.branch != null && c.branch !== -1) {
    const branch = traceBranches(trace).path(c.branch);
    if (!branch) return all({ matched: false, reason: "branch not found", line });
    members = new Set(branch);
  }
  const nodes = trace.nodes || [];
  const count = c.node == null ? nodes.length : 1;
  const path = `${base}/${line}/messages?trace=${c.trace ?? 0}&version=${ep.bodyTag}&framed=true`;
  let active = searches.length, checks = 0, until = performance.now() + 8;
  const fields = ["content", "reasoning"].filter(field => !c.field || field === c.field);
  let seen = false, after = 0, bodies;
  scan: for (let pos = 0; pos < count; pos++) {
    const i = c.node ?? pos;
    const node = nodes[i];
    if (!node || (members && !members.has(i))) continue;
    seen = true;
    let message = node.message;
    if (node.deferred) {
      if (pos >= after) {
        // Start small in case a repeated quote is immediately ambiguous.
        // Keep unknown and oversized bodies in requests of their own.
        const limit = after ? 128 : 8, budget = (after ? 256 : 32) * 1024;
        const indices = [];
        let bytes = 0;
        for (after = pos; after < count && indices.length < limit; after++) {
          const index = c.node ?? after;
          const next = nodes[index];
          if (!next?.deferred || (members && !members.has(index))) continue;
          const size = next.messageBytes > 0 ? next.messageBytes : Infinity;
          if (indices.length && bytes + size > budget) break;
          indices.push(index);
          bytes += size;
        }
        bodies = await messageBatch(path, indices, signal);
        until = performance.now() + 8;
      }
      message = bodies[i];
      delete bodies[i];
    }
    for (const field of fields) {
      const text = field === "content"
        ? messageText(message)
        : reasoningText(message?.reasoning_content ?? message?.reasoning);
      for (const search of searches) {
        if (search.verdict) continue;
        // A single page can contain enough text to occupy several frames
        // when checked against a whole batch. Sample time less often on
        // short fields so the clock itself doesn't dominate the search.
        if (searches.length > 1 && (++checks % 128 === 0 || text.length >= 4096) && performance.now() >= until) {
          await new Promise(resolve => setTimeout(resolve, 0));
          if (signal.aborted) throw signal.reason;
          until = performance.now() + 8;
        }
        const hits = matchQuote(text, search, search.match ? 1 : 2);
        if (!hits.length) continue;
        if (search.match || hits.length > 1) {
          search.verdict = { matched: false, reason: "quote is ambiguous — add node and prefix or suffix", line };
          if (--active === 0) break scan;
        } else search.match = {nodeIdx: i, field};
      }
    }
  }
  if (!seen) return all({ matched: false, reason: `node ${c.node} not found`, line });
  return searches.map(({match, verdict}) => {
    if (verdict) return verdict;
    if (match) return { matched: true, line, ...match };
    return { matched: false, reason: c.node != null ? "quote not found in node" : "quote not found in any node", line };
  });
}

function paintCitation(id, res) {
  state.report.lookup.chips.get(id)?.forEach((el) => {
    el.classList.toggle("ok", !!res.matched);
    el.classList.toggle("bad", !res.matched);
    el.title = res.matched ? "quote verified against the trace" : `⚠ ${res.reason || "quote not found"}`;
  });
}

// Long, near-identical quotes can share the browser's string hash. Sort
// the normalized queries directly without making extra JSON keys.
function compareCitationJobs(a, b) {
  for (const key in a.query) {
    const x = a.query[key], y = b.query[key];
    if (x === y) continue;
    if (x === null || y === null) return x === null ? -1 : 1;
    return x < y ? -1 : 1;
  }
  return 0;
}

async function verifyCitations() {
  const rep = state.report;
  const cache = rep.lookup;
  const signal = cache.controller.signal;
  if (!rep.order.length) return;
  let verified = 0;
  let broken = 0;
  function publish(ids, verdict) {
    for (const id of ids) {
      rep.verify.set(id, verdict);
      if (verdict.matched) verified++;
      else broken++;
      paintCitation(id, verdict);
    }
  }
  function progress() {
    $("#report-verify").textContent = `${verified}/${rep.order.length} verified${broken ? ` · ${broken} broken` : ""}`;
  }

  // A repeated footnote and several quotes from the same episode each
  // need only one lookup. Grouping keeps that record hot across batches.
  for (const el of $("#report-body").querySelectorAll(".cite-chip")) {
    const key = el.dataset.cite;
    appendToGroup(cache.chips, key, el);
  }
  const groups = new Map();
  for (const id of rep.order) {
    const c = rep.citations[id];
    const invalid = validateCitation(c);
    if (invalid) {
      publish([id], invalid);
      continue;
    }
    const run = activeRun(c.run || state.run);
    if (!groups.has(run)) groups.set(run, new Map());
    const episodes = groups.get(run);
    appendToGroup(episodes, c.episode, { query: quoteQuery(c), ids: [id] });
  }
  if (broken) progress();
  for (const [run, episodes] of groups) {
    const jobs = [];
    for (const quotes of episodes.values()) {
      if (quotes.length > 1) {
        // Stable sort preserves id order. Send batches in original order.
        let previous;
        for (const job of quotes.slice().sort(compareCitationJobs)) {
          if (previous && compareCitationJobs(previous, job) === 0) {
            previous.ids.push(job.ids[0]);
            job.ids = null;
          } else previous = job;
        }
      }
      for (const job of quotes) if (job.ids) jobs.push(job);
    }
    episodes.clear();
    let pos = 0;
    while (pos < jobs.length) {
      const batch = jobs.slice(pos, pos + 128);
      let verdicts;
      try {
        const pending = citationBatch(run, batch.map((job) => job.query), cache);
        cache.verifying = { batch, pending };
        verdicts = await pending;
        if (!verdicts?.length) verdicts = [null];
      } catch {
        verdicts = batch.map(() => null);
      } finally {
        cache.verifying = null;
      }
      if (signal.aborted) return;
      let limit = verdicts.length;
      for (let i = 0; i < verdicts.length;) {
        if (verdicts[i]) {
          publish(jobs[pos++].ids, verdicts[i++]);
          continue;
        }
        // Share deferred message reads for adjacent unresolved quotes on
        // the same fields. Keep query and result order unchanged.
        const first = rep.citations[jobs[pos].ids[0]];
        const group = [];
        let size = 0;
        for (let k = 0; k < limit && i + k < verdicts.length && !verdicts[i + k]; k++) {
          const c = rep.citations[jobs[pos + k].ids[0]];
          size += c.quote.length + (c.prefix?.length ?? 0) + (c.suffix?.length ?? 0);
          if (k && (c.episode !== first.episode || c.trace !== first.trace || c.branch !== first.branch ||
              c.node !== first.node || c.field !== first.field || size > 65536)) break;
          group.push(formattedSearch(c));
        }
        let checked;
        try {
          checked = await resolveFormattedCitations(first, group, cache, run);
        } catch (err) {
          if (signal.aborted) return;
          // Queries with two hits already have final verdicts. Report the
          // error for the first query still waiting on the failed page,
          // then continue individually with the normal read retry policy.
          limit = 1;
          checked = [];
          for (const {verdict} of group) {
            checked.push(verdict || { matched: false, reason: String(err) });
            if (!verdict) break;
          }
        }
        if (signal.aborted) return;
        for (const verdict of checked) publish(jobs[pos++].ids, verdict);
        i += checked.length;
      }
      progress();
    }
  }
  cache.episodes.clear();
  cache.summaries.clear();
  cache.chips.clear();
}

/* ------------------------------------------------------ citation click */
/* a chip is a link: clicking jumps straight to the trace with the quote
   highlighted; the citation's note surfaces on hover over the mark */

let reportOrigin = null;

async function openCitation(id) {
  const c = state.report.citations[id];
  const rep = state.report;
  const cache = rep.lookup;
  let res = rep.verify.get(id);
  if (!res) {
    try {
      // A chip may be clicked while its verification request is in flight.
      // Reuse a returned verdict. A short batch still needs a direct lookup.
      const current = cache.verifying;
      const i = current?.batch.findIndex(job => job.ids.includes(id));
      if (i >= 0) {
        const batch = await current.pending.catch(() => null);
        if (state.report !== rep || rep.lookup !== cache || cache.controller.signal.aborted) return;
        res = batch?.[i];
      }
      res ??= await resolveCitation(c, cache);
    } catch (err) {
      res = { matched: false, reason: String(err) };
    }
    if (state.report !== rep || rep.lookup !== cache) return;
    rep.verify.set(id, res);
    paintCitation(id, res);
  }
  if (!res.matched) return toastMsg(`[^${esc(id)}] is broken: ${esc(res.reason || "quote not found")}`);
  const origin = { run: state.run, report: rep.file, top: $("#report-wrap").scrollTop };
  const targetRun = c.run || state.run;
  await applyViewCommand({
    run: targetRun,
    tab: "traces",
    step: c.step,
    kind: c.kind,
    subset: c.subset,
    episode: c.episode,
    line: res.line,
    trace: c.trace,
    branch: c.branch ?? -1,
    highlight: [{ node: res.nodeIdx, field: res.field, quote: c.quote, prefix: c.prefix, suffix: c.suffix, reason: c.note }],
  });
  if (state.run === targetRun && currentLine === res.line && !$("#trace-modal").hidden) {
    reportOrigin = origin;
    $("#tm-back").hidden = false;
  }
}

/* ----------------------------------------------------------- view command */
/* SSE from /api/view/events: a local agent POSTs an on-disk address, every
   connected tab navigates there through the same functions clicks use. */

let pendingHighlight = null;
let lastViewSeq = 0;
let hadHashRun = false;
let applyingView = false;
const viewCommandQueue = [];
let viewDrain = Promise.resolve();
const MAX_PENDING_VIEW_COMMANDS = 32;

function primeTraceCommand(cmd) {
  const traces = state.traces;
  if (cmd.step != null) traces.step = cmd.step;
  // a command naming a kind narrows to it; both stay on otherwise
  if (cmd.kind) state.filter.kinds = { train: cmd.kind === "train", eval: cmd.kind === "eval" };
  // a citation addressed to a step wants the cohort view; `all` is the stream
  if (cmd.subset) traces.mode = cmd.subset === "effective" ? "step" : "stream";
  traces.bin = null;
  state.filter.env = "";
  state.filter.outcome = { ok: true, error: true };
  if (cmd.highlight?.length) traces.viewMode = "messages";
  pendingHighlight = null;
}

async function applyOneViewCommand(cmd) {
  let runChanged = false;
  if (cmd.run && (cmd.run !== state.run || state.meta?.unavailable)) {
    if (!state.runs.some((r) => r.name === cmd.run)) await loadRuns();
    if (!state.runs.some((r) => r.name === cmd.run)) return toastMsg(`unknown run ${esc(cmd.run)}`);
    await selectRun(cmd.run, true);
    if (state.run !== cmd.run) return;
    runChanged = true;
  }
  if (cmd.report) {
    state.report.wanted = cmd.report;
    state.report.loaded = false;
  }
  const traceCommand = ["step", "kind", "subset", "episode", "line", "trace", "branch", "highlight"].some(
    (key) => cmd[key] != null
  );
  if (traceCommand) primeTraceCommand(cmd); // target the requested file before the traces tab initializes
  if (cmd.tab && (cmd.tab !== state.tab || cmd.report || runChanged)) await activateTab(cmd.tab, true, traceCommand);
  else if (cmd.report && state.tab === "report") await initReport();
  else if (runChanged) await activateTab(state.tab, true, traceCommand);
  if (traceCommand && (!cmd.run || cmd.run === state.run)) await applyTraceCommand(cmd);
}

async function drainViewCommands() {
  while (viewCommandQueue.length) {
    const cmd = viewCommandQueue.shift();
    try {
      await applyOneViewCommand(cmd);
    } catch (err) {
      console.warn("view command failed", err);
    }
  }
  applyingView = false;
}

function applyViewCommand(cmd) {
  viewCommandQueue.push(cmd);
  if (viewCommandQueue.length > MAX_PENDING_VIEW_COMMANDS) viewCommandQueue.shift();
  if (!applyingView) {
    applyingView = true;
    viewDrain = drainViewCommands();
  }
  return viewDrain;
}

async function applyTraceCommand(cmd) {
  const traces = state.traces;
  // Both the view endpoint and verified report links already have a
  // concrete line. A slow table, histogram, or rollouts poll must not
  // delay the addressed episode, or trigger a second table request.
  const changed = traces.key !== traceKey();
  const loading = !traces.loaded ? initTraces()
    : changed || traces.fetching ? refreshTraces(true) : loadEpisodes();
  if (cmd.line == null) await loading;
  if (state.traces !== traces || (cmd.line == null && cmd.episode == null)) return;
  const line = cmd.line ?? traces.episodes.find(e => e.id === cmd.episode)?.line;
  if (line == null) return toastMsg(`episode ${esc(cmd.episode ?? "?")} not found at this address`);
  pendingHighlight = {
    run: state.run,
    step: traces.step,
    kind: activeKind(),
    subset: traces.mode === "step" ? "effective" : "all",
    line,
    trace: cmd.trace ?? 0,
    highlights: (cmd.highlight || []).filter((h) => h && h.node != null),
    scrolled: false,
  };
  const highlight = !!cmd.highlight?.length;
  const opening = openEpisode(line, {
    trace: cmd.trace ?? (highlight ? 0 : undefined),
    branch: cmd.branch ?? (highlight ? -1 : undefined),
    highlight,
  });
  await Promise.all([loading, opening]);
  if (state.traces === traces && currentLine === line) {
    renderModalStep();
    renderRolloutList();
  }
}

let toastEl = null;
let toastTimer = 0;

function toastMsg(html, ms = 6000) {
  if (!toastEl) {
    toastEl = document.createElement("div");
    toastEl.id = "view-toast";
    toastEl.hidden = true;
    document.body.appendChild(toastEl);
    toastEl.addEventListener("click", (e) => {
      if (e.target.closest(".toast-dismiss")) toastEl.hidden = true;
      const go = e.target.closest("[data-cmd]");
      if (go) {
        toastEl.hidden = true;
        applyViewCommand(JSON.parse(go.dataset.cmd));
      }
    });
  }
  toastEl.innerHTML = html;
  toastEl.hidden = false;
  clearTimeout(toastTimer);
  if (ms) toastTimer = setTimeout(() => (toastEl.hidden = true), ms);
}

function showViewToast(cmd) {
  const label = [cmd.run, cmd.tab, cmd.step != null ? `step ${cmd.step}` : null, cmd.episode ?? cmd.report]
    .filter(Boolean)
    .join(" · ");
  toastMsg(
    `<span class="t-label">agent</span><span class="toast-text">${esc(label)}</span>` +
      `<button class="btn" data-cmd="${esc(JSON.stringify(cmd))}">go</button><button class="btn toast-dismiss">✕</button>`,
    30000
  );
}

function connectViewEvents() {
  const source = new EventSource("api/view/events");
  let session;
  source.onmessage = (e) => {
    if (session !== e.lastEventId) {
      session = e.lastEventId;
      lastViewSeq = 0;
    }
    let cmd;
    try {
      cmd = JSON.parse(e.data);
    } catch {
      return;
    }
    if (!cmd || (cmd.seq && cmd.seq <= lastViewSeq)) return;
    if (cmd.seq) lastViewSeq = cmd.seq;
    // a stored command replays on connect: apply it only to a fresh bare tab —
    // a deep link or reload states its own target, and stale pointers stay dead
    if (cmd.replay && (hadHashRun || Date.now() / 1000 - (cmd.ts || 0) > 900)) return;
    if (!state.follow) return showViewToast(cmd);
    applyViewCommand(cmd);
  };
}

$("#follow-toggle").addEventListener("change", (e) => {
  state.follow = e.target.checked;
  savePrefs();
});
$("#report-select").addEventListener("change", async (e) => {
  state.report.wanted = null;
  state.report.file = e.target.value;
  await loadReport();
});
$("#report-body").addEventListener("click", (e) => {
  const chip = e.target.closest(".cite-chip");
  if (chip) openCitation(chip.dataset.cite);
});

/* ---------------------------------------------------------------- wiring */

$("#run-select").addEventListener("change", (e) => {
  selectRun(e.target.value).catch(err => toastMsg(esc(err.message)));
});
$("#live-toggle").addEventListener("change", async (e) => {
  state.live = e.target.checked;
  if (state.live) {
    if (state.tab === "traces" && state.traces.reads?.size) {
      cancelTraceReads();
      await refreshTraces();
    } else await pollDashboard();
  }
});
$("#compare-menu").addEventListener("change", (e) => {
  const box = e.target.closest("[data-compare]");
  if (box) toggleCompare(box.dataset.compare, box.checked);
});
// one delegated handler for every .dd-wrap dropdown: button toggles its menu,
// clicking anywhere else closes them all (a dropdown nested inside another
// menu, e.g. the env select in the trace filter, keeps its ancestors open)
// The wrap is read in the capture phase: a click handler inside a menu may re-render
// the clicked control before this runs, and a detached target has no wrap to find,
// which would close the menu the reader is still using.
let clickedWrap = null, clickedBtn = null;
document.addEventListener(
  "click",
  (e) => {
    clickedWrap = e.target.closest(".dd-wrap");
    clickedBtn = e.target.closest(".dd-btn");
  },
  true
);
document.addEventListener("click", () => {
  const wrap = clickedWrap;
  document.querySelectorAll(".dd-menu").forEach((menu) => {
    if (!wrap || !(wrap.contains(menu) || menu.contains(wrap))) closeDropdown(menu);
  });
  const btn = clickedBtn;
  if (btn && wrap) {
    const menu = wrap.querySelector(".dd-menu");
    if (!menu.hidden) return closeDropdown(menu);
    menu.hidden = false;
    if (wrap.classList.contains("dd-select")) rebuildSelectMenu(wrap);
    if (!menu.hidden && wrap.querySelector("#token-signal")) prepareSignalMenu(wrap);
    if (!menu.hidden && menu.id === "compare-menu") renderCompareMenu();
  }
});

/* native selects wear the compare-dropdown look: the hidden <select> stays the
   source of truth (existing change listeners keep working), the .dd-menu lists
   its live options each time it opens */
const dressedSelects = new Set();

function rebuildSelectMenu(wrap) {
  const select = wrap.querySelector("select");
  if (select.attempts || select.classList.contains("flt-env")) {
    const active = select.selectedIndex;
    const names = select.attempts ? select.attempts.map(a => "attempt " + a) : state.filter.envs;
    const labels = [select.options[0].textContent, ...names];
    fillRunMenu(wrap.querySelector(".dd-menu"), labels.map((label, i) =>
      `<div class="dd-opt${i === active ? " active" : ""}" data-i="${i}"><span>${esc(label)}</span></div>`
    ));
    return;
  }
  if (select.id === "run-select" || select.id === "report-select") {
    const active = select.selectedIndex;
    const options = select.id === "run-select" ? state.runs : state.report.files;
    fillRunMenu(wrap.querySelector(".dd-menu"), options.map((o, i) =>
      `<div class="dd-opt${i === active ? " active" : ""}" data-i="${i}">${esc(o.name ?? (o.title || o.file))}</div>`
    ));
    return;
  }
  // an option can carry the reason it has nothing to offer: it greys, keeps its
  // place, and says why beside its name
  const note = select.dataset.note ? `<div class="dd-note">${esc(select.dataset.note)}</div>` : "";
  wrap.querySelector(".dd-menu").innerHTML =
    note +
    [...select.options]
      .map((o, i) => {
        const reason = o.dataset.reason;
        const classes = ["dd-opt", o.selected && "active", o.disabled && "disabled", reason && "unavailable"];
        return (
          `<div class="${classes.filter(Boolean).join(" ")}" data-i="${i}"${o.title ? ` title="${esc(o.title)}"` : ""}>` +
          `<span>${esc(o.textContent)}</span>` +
          (reason ? `<span class="dd-why">${esc(reason)}</span>` : "") +
          `</div>`
        );
      })
      .join("");
}

function syncDressedSelects() {
  for (const select of dressedSelects) {
    const wrap = select.closest(".dd-wrap");
    if (!wrap) continue;
    const chosen = select.id === "run-select" && state.meta?.unavailable && select.selectedIndex === -1
      ? state.run + " (unavailable)" : select.selectedOptions[0]?.textContent ?? "";
    // a labelled select reads like the filter button: an icon, its name, its value
    const label = select.dataset.label;
    const span = wrap.querySelector(".dd-btn span");
    // a labelled select names itself and leaves its value to the menu, where the
    // active option is already marked - the same as the filter button
    if (label) {
      if (span.firstElementChild?.textContent !== label) span.innerHTML = `<b class="dd-label">${esc(label)}</b>`;
    } else if (span.firstElementChild || span.textContent !== chosen) span.textContent = chosen;
    const btn = wrap.querySelector(".dd-btn");
    if (btn.disabled !== select.disabled) btn.disabled = select.disabled;
    // a chosen option with nothing to offer greys the trigger too, and hovering it
    // gives the reason without opening the menu
    const chosenOption = select.selectedOptions[0];
    btn.classList.toggle("unavailable", !!chosenOption?.dataset.reason);
    const title = chosenOption?.dataset.reason ? chosenOption.title : "";
    if (btn.title !== title) btn.title = title;
  }
}

function dressSelect(select) {
  if (!select || select.parentElement?.classList.contains("dd-select")) return;
  const wrap = document.createElement("div");
  wrap.className = "dd-wrap dd-select";
  if (select.title) wrap.title = select.title;
  select.parentNode.insertBefore(wrap, select);
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "btn dd-btn";
  if (select.dataset.label) btn.insertAdjacentHTML("beforeend", SORT_SVG);
  btn.appendChild(document.createElement("span"));
  const menu = document.createElement("div");
  menu.className = "dd-menu dd-optlist";
  menu.hidden = true;
  menu.addEventListener("click", (e) => {
    const opt = e.target.closest(".dd-opt");
    if (!opt || opt.classList.contains("disabled")) return;
    select.selectedIndex = +opt.dataset.i;
    select.dispatchEvent(new Event("change", { bubbles: true }));
    closeDropdown(menu);
    syncDressedSelects();
  });
  wrap.append(btn, menu, select);
  select.hidden = true;
  dressedSelects.add(select);
  syncDressedSelects();
}
/* every env the run knows: configured, planned, streamed, or in the traces index */
function runEnvs() {
  const meta = state.meta || {};
  const streamed = state.metrics.evalByEnv?.keys() || [];
  return [...new Set([...(meta.train_envs || []), ...(meta.eval_envs || []), ...Object.keys(meta.eval_expected || meta.eval_plan || {}), ...streamed, ...(state.traces.envs || [])])];
}

function syncRunEnvs() {
  const names = runEnvs();
  if (sameNames(state.filter.envs, names)) return;
  const env = state.filter.env;
  syncFilterControls(names);
  if (env !== state.filter.env && state.tab === "traces" && state.traces.loaded) refreshTraces(true);
}

/* the overview, the traces table and the trace viewer each carry a copy of the
   filter menu over one shared state: a change in any of them shows up in all */
function syncFilterControls(names = runEnvs()) {
  const f = state.filter;
  const t = state.traces;
  const prior = f.envs;
  f.envs = names;
  if (f.env && !f.envs.includes(f.env)) f.env = "";
  const same = sameNames(prior, names);
  let options;
  const index = f.envs.indexOf(f.env) + 1;
  for (const sel of document.querySelectorAll(".flt-env")) {
    if (!same || sel.length !== f.envs.length + 1) {
      options ??= `<option value="">all envs</option>` + f.envs.map((e) => `<option value="${esc(e)}">${esc(e)}</option>`).join("");
      replaceOptions(sel, options);
    } else if (sel.selectedIndex === index) continue;
    sel.selectedIndex = index;
    const wrap = sel.closest(".dd-wrap");
    if (wrap && !wrap.querySelector(".dd-menu").hidden) rebuildSelectMenu(wrap);
  }
  for (const button of document.querySelectorAll(".flt-kinds button")) {
    button.classList.toggle("on", !!f.kinds[button.dataset.kind]);
    // note a kind this run never produced, but leave it toggleable: disabling it
    // would strand the toggle off the moment someone turned it off
    const absent = t.runKinds && !t.runKinds.includes(button.dataset.kind);
    button.classList.toggle("absent", !!absent);
    button.title = absent ? `no ${button.dataset.kind} episodes in this run` : "";
  }
  for (const button of document.querySelectorAll(".flt-status button")) button.classList.toggle("on", !!f.status[button.dataset.status]);
  for (const button of document.querySelectorAll(".flt-outcome button")) button.classList.toggle("on", !!f.outcome[button.dataset.outcome]);
  // the overview's copy has no status row, so its count leaves that pair out
  const active = activeFilters();
  const shown = (wrap) => (wrap.id === "overview-filter-wrap" && !(f.status.live && f.status.done) ? active - 1 : active);
  for (const wrap of document.querySelectorAll(".flt-wrap")) {
    const n = shown(wrap);
    wrap.querySelector(".flt-btn").classList.toggle("active", n > 0);
    const badge = wrap.querySelector(".flt-count");
    badge.hidden = !n;
    badge.textContent = n;
  }
  for (const sel of ["#trace-sort", "#tm-sort"]) $(sel).value = traceSort();
  for (const sel of ["#trace-sort", "#tm-sort"])
    $(sel).closest(".dd-wrap")?.querySelector(".dd-btn")?.classList.toggle("active", traceSort() !== DEFAULT_SORTS[t.mode]);
  // the stream is not addressed by step, so its controls go away in that mode
  $("#step-bar").hidden = t.mode !== "step";
  $("#tm-stephead").hidden = t.mode !== "step";
  syncTraceChart();
  $("#trace-clear-bin").hidden = !t.bin;
  setActive("#trace-mode", "mode", t.mode);
  setActive("#tm-mode", "mode", t.mode);
  syncDressedSelects();
}

/* a filter change re-reads whatever is open on it: the chart tab's sections, the
   traces table and histogram, the viewer's list. The status pair only picks rows
   the table already holds, so it never refetches */
async function applyFilter({ reload = true } = {}) {
  savePrefs();
  syncFilterControls();
  if (state.tab === "overview" && state.metrics.loaded) renderMetricsBody();
  if (state.traces.loaded) {
    if (reload) {
      await loadEpisodes();
      await loadHistogram();
    } else {
      renderEpisodeRows(true);
      $("#trace-status").textContent = traceStatusText();
    }
  }
  if (!$("#trace-modal").hidden) {
    if (reload) await refreshModalList();
    else renderRolloutList();
  }
}

// the copies of the filter menu share one set of listeners
document.addEventListener("click", (e) => {
  const button = e.target.closest(".dd-filters .toggle-seg button");
  if (!button) return;
  const pair = button.dataset.status ? state.filter.status : button.dataset.kind ? state.filter.kinds : state.filter.outcome;
  const key = button.dataset.status ?? button.dataset.kind ?? button.dataset.outcome;
  const other = Object.keys(pair).find((k) => k !== key);
  if (pair[key] && !pair[other]) return; // never leave both off
  pair[key] = !pair[key];
  applyFilter({ reload: !button.dataset.status });
});
document.addEventListener("change", (e) => {
  if (!e.target.matches(".flt-env")) return;
  state.filter.env = e.target.value;
  applyFilter();
});

document.querySelectorAll("#tabs button").forEach((b) => b.addEventListener("click", () => activateTab(b.dataset.tab)));

$("#config-format").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-fmt]");
  if (!btn || btn.disabled || btn.dataset.fmt === state.config.fmt) return;
  state.config.fmt = btn.dataset.fmt;
  state.config.file = configFileFor(btn.dataset.fmt);
  renderConfigFormat();
  loadConfig();
});
let configPress;
$("#config-view").addEventListener("pointerdown", (e) => { configPress = [e.clientX, e.clientY]; });
$("#config-view").addEventListener("click", (e) => {
  const summary = e.target.closest("summary.j-line");
  const selection = window.getSelection();
  if (summary && e.detail && configPress && selection && !selection.isCollapsed &&
      summary.contains(selection.anchorNode) && Math.hypot(e.clientX - configPress[0], e.clientY - configPress[1]) > 2) {
    e.preventDefault();
    return;
  }
  if (summary && state.config.pages) {
    e.preventDefault();
    state.config.pages.fold(+summary.parentElement.dataset.configRow, document.activeElement === summary);
    return;
  }
  const retry = e.target.closest("[data-retry-config]")?.dataset.retryConfig;
  if (retry === "attempt") loadConfigAttempt();
  if (retry === "document") loadConfig();
});
$("#config-command-copy").addEventListener("click", (e) => {
  const command = state.config.commandText.trimEnd();
  if (command) copyText(command, e.currentTarget);
});
$("#config-search").addEventListener(
  "input",
  debounce(() => {
    applyConfigSearch();
    savePrefs();
  })
);
document.querySelectorAll("#metrics-layout button").forEach((b) =>
  b.addEventListener("click", () => {
    state.metrics.allLayout = b.dataset.layout;
    setActive("#metrics-layout", "layout", b.dataset.layout);
    renderMetricsBody();
    savePrefs();
  })
);
// A filter edit or a catalog update can leave all visible keys intact.
// Keep the canvases only when a fresh render would show the same view.
// Older blocks of the same catalog can introduce more offscreen keys.
// Other readers must have settled before we reuse a comparison grid.
function canKeepMetricGrid(current) {
  const m = state.metrics, grid = m.grid;
  if (!grid || grid.collapsed.size || m.pendingCatalog || m.rebuildComparison ||
      m.waitCharts || m.remounting || dragCard || smoothQueue.size) return false;
  for (const { store: { reader } } of compareStores())
    if (!reader || reader.failed || reader.reading ||
        (reader !== current && (!reader.complete || reader.advancing))) return false;
  for (const { u } of m.charts) {
    if (!u) continue;
    const xs = u.data[0];
    if (u.cursor.left >= 0 || !xs.length) return false;
    const x = u.scales.x;
    if (xs.length === 1) {
      // A lone step has a padded automatic range, even without a zoom.
      const [min, max] = uPlot.rangeNum(xs[0], xs[0], 0.1, true);
      if (min !== x.min || max !== x.max) return false;
    } else if (xs[0] !== x.min || xs[xs.length - 1] !== x.max) return false;
  }
  return true;
}

function reuseMetricGrid() {
  if (!canKeepMetricGrid()) return false;
  const m = state.metrics, grid = m.grid;
  const filter = makeFilter(m.searches.metrics.trim());
  if (!filter && m.collapsedSections.size) return false;
  for (const key of m.byKey.keys())
    if ((activeFilter?.test(key) ?? true) !== (filter?.test(key) ?? true)) return false;
  activeFilter = filter;
  grid.collapsed = filter ? new Set() : m.collapsedSections;
  $("#metrics-status").textContent = filter ? `${m.matched} / ${m.byKey.size} keys` : "";
  requestChartData(); // A failed series can still need a retry.
  return true;
}

for (const [tab, view] of Object.entries(CHART_VIEWS)) {
  $(view.search).addEventListener(
    "input",
    debounce(() => {
      state.metrics.searches[tab] = $(view.search).value;
      if (state.tab === tab && (tab !== "metrics" || !reuseMetricGrid())) renderMetricsBody();
      savePrefs();
    }, 70)
  );
  $(`#${tab}-collapse`)?.addEventListener("click", () => state.metrics.grid?.toggle(false));
  $(`#${tab}-expand`)?.addEventListener("click", () => state.metrics.grid?.toggle(true));
  $(`#${tab}-smooth`).addEventListener("input", (e) => {
    state.metrics.smooth = +e.target.value;
    syncSmoothControls();
    scheduleSmoothing();
    savePrefs();
  });
}

$("#metrics-body").addEventListener("scroll", () => state.metrics.grid?.paint(), { passive: true });
$("#metrics-body").addEventListener("toggle", (e) => {
  const section = e.target;
  const group = section.__group;
  if (group && section.isConnected && group.open !== section.open)
    state.metrics.grid?.toggle(section.open, group);
}, true);

// drag a pane header to reorder within its section (order persisted by title)
for (const body of chartBodies()) {
  body.addEventListener("dragstart", (e) => {
    const card = e.target.closest(".chart-head")?.closest(".chart-card");
    if (!card) return;
    dragCard = card;
    e.dataTransfer.effectAllowed = "move";
    card.classList.add("dragging");
  });
  body.addEventListener("dragend", () => {
    if (!dragCard) return;
    dragCard.classList.remove("dragging");
    persistPaneOrder(dragCard.parentElement);
    dragCard = null;
    state.metrics.grid?.paint();
  });
}
for (const body of chartBodies()) body.addEventListener("dragover", (e) => {
  if (!dragCard) return;
  const grid = e.target.closest(".chart-grid");
  if (!grid || grid !== dragCard.parentElement) return;
  e.preventDefault();
  const target = e.target.closest(".chart-card");
  if (!target || target === dragCard) return;
  // reorder the moment the cursor enters another pane
  const cards = [...grid.children];
  grid.insertBefore(dragCard, cards.indexOf(dragCard) < cards.indexOf(target) ? target.nextSibling : target);
});

let cancelPaneResize = null, resizeFrame = 0;
/* wandb-style resize handles: resizing one pane resizes all of them */
for (const body of chartBodies()) body.addEventListener("pointerdown", (e) => {
  const grip = e.target.closest("[data-rz]");
  if (!grip || cancelPaneResize) return;
  e.preventDefault();
  const controller = new AbortController();
  const mode = grip.dataset.rz;
  const card = grip.closest(".chart-card");
  const startX = e.clientX;
  const startY = e.clientY;
  const startW = card.clientWidth;
  const startH = state.metrics.paneH;
  document.body.classList.add("resizing");
  document.body.style.cursor = mode === "x" ? "ew-resize" : mode === "y" ? "ns-resize" : "nwse-resize";
  const m = state.metrics, pointer = e.pointerId;
  let paneMin = m.paneMin, paneH = m.paneH, raf = 0;
  const apply = () => {
    raf = 0;
    m.paneMin = paneMin;
    m.paneH = paneH;
    applyPaneSize();
  };
  const { signal } = controller;
  const finish = (ev) => {
    if (ev?.pointerId != null && ev.pointerId !== pointer) return;
    controller.abort();
    document.body.classList.remove("resizing");
    document.body.style.cursor = "";
    if (raf) cancelAnimationFrame(raf);
    if (raf && ev?.type === "pointerup") apply();
    cancelPaneResize = null;
    if (ev) resizeCharts();
    if (m === state.metrics) savePrefs();
  };
  const move = (ev) => {
    if (ev.pointerId !== pointer) return;
    if (ev.pointerType === "mouse" && !ev.buttons) return finish(ev);
    if (mode !== "y") paneMin = Math.round(Math.max(220, Math.min(900, startW + ev.clientX - startX)));
    if (mode !== "x") paneH = Math.round(Math.max(90, Math.min(420, startH + ev.clientY - startY)));
    if (!raf) raf = requestAnimationFrame(apply);
  };
  cancelPaneResize = finish;
  window.addEventListener("pointermove", move, { signal });
  window.addEventListener("pointerup", finish, { signal });
  window.addEventListener("pointercancel", finish, { signal });
  window.addEventListener("blur", finish, { signal });
});

$("#attempt-select").addEventListener("change", async (e) => {
  resetLogs(e.target.value, state.logs.latestAttempt);
  await initLogs();
});
$("#config-attempt-select").addEventListener("change", async (e) => {
  state.config.attempt = e.target.value;
  state.config.file = null;
  await loadConfigAttempt();
});
$("#log-panes").addEventListener("change", async (e) => {
  const select = e.target.closest(".lp-file");
  if (!select) return;
  const comp = select.closest(".log-pane").dataset.comp;
  state.logs.paneFile[comp] = select.value;
  renderAllLogPanes();
  await pollLogs();
});
$("#log-panes").addEventListener("click", (e) => {
  const btn = e.target.closest(".lp-max");
  if (!btn) return;
  const comp = btn.closest(".log-pane").dataset.comp;
  const max = state.logs.maximized = state.logs.maximized === comp ? null : comp;
  const panes = document.querySelectorAll("#log-panes .log-pane");
  for (const pane of panes) {
    const stream = pane.querySelector(".log-pane-stream");
    if (stream.clientHeight) stream.wasPinned = logPinned(stream);
  }
  $("#log-panes").classList.toggle("maxed", !!max);
  for (const pane of panes) {
    const active = pane.dataset.comp === max;
    pane.classList.toggle("maximized", active);
    const button = pane.querySelector(".lp-max");
    button.title = active ? "restore" : "maximize";
    button.textContent = active ? "\u2921" : "\u2922";
  }
  renderAllLogPanes();
  for (const pane of panes) {
    const stream = pane.querySelector(".log-pane-stream");
    if (stream.wasPinned && stream.clientHeight) stream.scrollTop = stream.scrollHeight;
  }
});
$("#log-comp-menu").addEventListener("change", async (e) => {
  const box = e.target.closest("[data-comp]");
  if (!box) return;
  const logs = state.logs;
  logs.components ??= new Set(enabledPanes().map((p) => p.comp));
  if (box.checked) logs.components.add(box.dataset.comp);
  else logs.components.delete(box.dataset.comp);
  renderLogPanes();
  dressLogPaneSelects();
  renderAllLogPanes();
  await pollLogs();
  savePrefs();
});
document.querySelectorAll("#log-view button").forEach((b) =>
  b.addEventListener("click", () => {
    state.logs.view = b.dataset.view;
    setActive("#log-view", "view", b.dataset.view);
    renderLogPanes();
    dressLogPaneSelects();
    renderAllLogPanes();
    savePrefs();
  })
);
const LOG_LEVELS = [
  ["DEBUG", "all"],
  ["INFO", "info+"],
  ["WARNING", "warn+"],
  ["ERROR", "error+"],
];

function renderLogLevel() {
  const idx = LOG_LEVELS.findIndex(([level]) => level === state.logs.level);
  $("#log-level-label").textContent = LOG_LEVELS[idx][1];
  $("#log-level-down").disabled = idx <= 0;
  $("#log-level-up").disabled = idx >= LOG_LEVELS.length - 1;
}

function stepLogLevel(delta) {
  const idx = LOG_LEVELS.findIndex(([level]) => level === state.logs.level);
  const next = LOG_LEVELS[idx + delta];
  if (!next) return;
  state.logs.level = next[0];
  renderLogLevel();
  renderAllLogPanes();
  savePrefs();
}

$("#log-level-down").addEventListener("click", () => stepLogLevel(-1));
$("#log-level-up").addEventListener("click", () => stepLogLevel(1));
$("#log-search").addEventListener("input", () => state.logs.render?.abort());
$("#log-search").addEventListener(
  "input",
  debounce(() => {
    renderAllLogPanes();
    savePrefs();
  })
);
$("#log-older").addEventListener("click", loadOlder);

$("#step-blocks").addEventListener("click", (e) => {
  const cell = e.target.closest(".sb-cell");
  if (cell) selectStepByIndex(+cell.dataset.i);
});
// scrub across blocks with the button held
$("#step-blocks").addEventListener("pointerover", (e) => {
  if (!(e.buttons & 1)) return;
  const cell = e.target.closest(".sb-cell");
  if (cell) selectStepByIndex(+cell.dataset.i);
});
$("#step-prev").addEventListener("click", () => shiftStep(-1));
$("#step-next").addEventListener("click", () => shiftStep(1));
async function setTraceMode(mode, inModal = false) {
  const version = episodeEnrichmentVersion;
  const traces = state.traces;
  traces.mode = mode;
  traces.bin = null;
  clampStep();
  await loadEpisodes();
  if (mode === "stream") await loadHistogram();
  savePrefs();
  if (inModal && state.traces === traces && mode === traces.mode && version === episodeEnrichmentVersion)
    await reopenFirstEpisode();
}

/* filter changes keep the open viewer in sync: hold the current episode when
   it survives the filter, land on the first one otherwise */
async function refreshModalList() {
  if ($("#trace-modal").hidden) return;
  if (filteredRollouts().selected() >= 0) renderRolloutList();
  else await reopenFirstEpisode();
}

/* after a filter change inside the viewer, land on the first episode of the
   new subset (line numbers don't correspond across files) */
async function reopenFirstEpisode(detail = "nothing here for the current filters") {
  renderModalStep();
  const first = filteredRollouts().at(0);
  if (first) return first.live ? openLiveTrace(first.live.trace) : openEpisode(first.line);
  releaseEpisodeView();
  updateHash();
  renderRolloutList();
  resetTranscript(emptyState("no episodes", detail));
}

for (const [sel, inModal] of [["#trace-mode", false], ["#tm-mode", true]])
  document.querySelectorAll(`${sel} button`).forEach((b) =>
    b.addEventListener("click", () => {
      if (b.dataset.mode === state.traces.mode) return;
      setTraceMode(b.dataset.mode, inModal);
    })
  );
$("#trace-clear-bin").addEventListener("click", async () => {
  state.traces.bin = null;
  await loadEpisodes();
  renderHistogram();
});
$("#trace-hist").addEventListener("mousemove", (e) => {
  const bar = e.target.closest(".hbar");
  const tip = $("#hist-tip");
  if (!bar) {
    tip.hidden = true;
    return;
  }
  tip.innerHTML = histTipHtml(+bar.dataset.t, +bar.dataset.count, state.traces.hist?.bin ?? 60);
  tip.hidden = false;
  const host = $("#trace-chart").getBoundingClientRect();
  const left = Math.min(e.clientX - host.left + 12, host.width - tip.offsetWidth - 8);
  tip.style.left = `${Math.max(4, left)}px`;
  tip.style.top = `${e.clientY - host.top + 14}px`;
});
$("#trace-hist").addEventListener("mouseleave", () => {
  $("#hist-tip").hidden = true;
});
// a bar narrows the table to the episodes that finished in it
$("#trace-hist").addEventListener("click", async (e) => {
  const bar = e.target.closest(".hbar");
  if (!bar) return;
  const start = +bar.dataset.t;
  const width = state.traces.hist?.bin ?? 60;
  const bin = [start, start + width];
  state.traces.bin = state.traces.bin && state.traces.bin[0] === start ? null : bin;
  await loadEpisodes();
  renderHistogram();
});
for (const sel of ["#trace-sort", "#tm-sort"])
  $(sel).addEventListener("change", async (e) => {
    state.traces.sorts[state.traces.mode] = e.target.value;
    await loadEpisodes();
    savePrefs();
    await refreshModalList();
  });
$("#episode-table").addEventListener("click", (e) => {
  const live = e.target.closest("tr[data-live]");
  if (live) return openLiveTrace(live.dataset.live);
  const row = e.target.closest("tr[data-line]");
  if (row) openEpisode(+row.dataset.line);
});
function rafThrottle(fn) {
  let pending = false;
  return () => {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => {
      pending = false;
      fn();
    });
  };
}
// the window follows the scroll, and the next page is pulled as the reader nears the end
$("#episode-table-wrap").addEventListener(
  "scroll",
  rafThrottle(() => {
    const wrap = $("#episode-table-wrap");
    if (state.traces.episodes?.length || state.traces.live?.length || state.traces.landing.size) renderEpisodeRows();
    if (wrap.scrollTop + wrap.clientHeight > wrap.scrollHeight - 400) loadMoreEpisodes();
  })
);
$("#tm-list").addEventListener(
  "scroll",
  rafThrottle(() => {
    renderRolloutWindow();
    const list = $("#tm-list");
    if (list.scrollTop + list.clientHeight > list.scrollHeight - 300) loadMoreEpisodes();
  })
);
$("#drawer-close").addEventListener("click", closeDrawer);
$("#tm-back").addEventListener("click", async () => {
  const origin = reportOrigin;
  closeDrawer();
  if (!origin || origin.run === state.run) return activateTab("report");
  await applyViewCommand({ run: origin.run, report: origin.report, tab: "report" });
  if (state.run === origin.run && state.report.file === origin.report) $("#report-wrap").scrollTop = origin.top;
});
$("#drawer-backdrop").addEventListener("click", closeDrawer);
function shiftStep(delta) {
  const idx = state.traces.steps.index(state.traces.step);
  selectStepByIndex(idx < 0 ? 0 : idx + delta);
}

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") return closeDrawer();
  if (
    !$("#trace-modal").hidden &&
    traceView === "replay" &&
    !e.ctrlKey &&
    !e.altKey &&
    !e.metaKey &&
    e.key.toLowerCase() === "t" &&
    !e.target.matches("input[type=text], input[type=search], textarea")
  ) {
    e.preventDefault();
    setReplayThinking(!replay?.showThinking);
    return;
  }
  if (!$("#trace-modal").hidden && traceView === "replay" && e.key === "Home") {
    e.preventDefault();
    setReplayFollow(false);
    return;
  }
  if (!$("#trace-modal").hidden && traceView === "replay" && e.key === "End") {
    e.preventDefault();
    setReplayFollow(true);
    return;
  }
  if (e.target.matches("input, select, textarea")) return;
  if ($("#trace-modal").hidden) {
    // the step bar walks with the arrow keys, like its ‹ › buttons
    if (state.tab !== "traces" || state.traces.mode !== "step") return;
    if (e.key === "ArrowLeft") { e.preventDefault(); shiftStep(-1); }
    if (e.key === "ArrowRight") { e.preventDefault(); shiftStep(1); }
    return;
  }
  if (e.key === "ArrowDown") { e.preventDefault(); stepRollout(1); }
  if (e.key === "ArrowUp") { e.preventDefault(); stepRollout(-1); }
  if (e.key === "ArrowLeft") { e.preventDefault(); modalStep(-1); }
  if (e.key === "ArrowRight") { e.preventDefault(); modalStep(1); }
});
$("#tm-step-prev").addEventListener("click", () => modalStep(-1));
$("#tm-step-next").addEventListener("click", () => modalStep(1));
// instant per-token tooltip (native title is too laggy over thousands of spans)
const tokTip = document.createElement("div");
tokTip.className = "tok-tip";
tokTip.hidden = true;
document.body.appendChild(tokTip);
$("#tm-messages").addEventListener("mouseover", (e) => {
  const tok = e.target.closest("[data-tip]");
  if (!tok) return;
  tokTip.textContent = tok.dataset.tip;
  tokTip.classList.toggle("note", tok.matches("mark.hl-quote")); // citation notes wrap
  tokTip.hidden = false;
  const rect = tok.getBoundingClientRect();
  tokTip.style.left = `${Math.min(rect.left, window.innerWidth - tokTip.offsetWidth - 12)}px`;
  tokTip.style.top = `${rect.top - tokTip.offsetHeight - 6}px`;
});
$("#tm-messages").addEventListener("mouseout", (e) => {
  if (e.target.closest("[data-tip]")) tokTip.hidden = true;
});
$("#token-signal").addEventListener("change", async () => {
  if (currentEpisode) delete currentEpisode._tokenError;
  renderEpisode();
  savePrefs();
});
$("#trace-view-mode").addEventListener("click", async (e) => {
  const btn = e.target.closest("[data-mode]");
  if (!btn || btn.dataset.mode === state.traces.viewMode) return;
  state.traces.viewMode = btn.dataset.mode;
  setActive("#trace-view-mode", "mode", state.traces.viewMode);
  if (currentEpisode) delete currentEpisode._tokenError;
  renderEpisode();
  savePrefs();
});
$("#tm-view").addEventListener("click", (e) => {
  const button = e.target.closest("[data-view]");
  if (button && button.dataset.view !== traceView) {
    setTraceView(button.dataset.view);
  }
});

async function openTimelineNodeInTranscript(traceIndex, node, call) {
  currentTraceIdx = traceIndex;
  if (node != null) {
    const trace = currentEpisode?.traces?.[currentTraceIdx];
    const branches = trace ? traceBranches(trace) : [];
    const branch = branches.first?.[node] ?? -1;
    currentBranchIdx = branch >= 0 ? branch : -1;
    currentEvidenceView = null;
    pendingTimelineNode = node;
    pendingTimelineCall = call;
    state.traces.viewMode = "messages";
  } else {
    currentBranchIdx = 0;
    currentEvidenceView = null;
    pendingTimelineNode = null;
    pendingTimelineCall = call;
    if (call != null) state.traces.viewMode = "messages";
  }
  await setTraceView("transcript", { persist: false });
  showTranscriptTarget($("#tm-messages"), null);
}

document.addEventListener("click", () => clearSemanticTranscriptOrigin());

$("#tm-timeline").addEventListener("click", async (e) => {
  if (e.target.closest("[data-retry-timeline]")) {
    await showTraceView();
    return;
  }
  const runControl = e.target.closest("[data-sg-collapse-run]");
  if (runControl) {
    const key = runControl.dataset.sgCollapseRun;
    if (semanticExpandedRuns.has(key)) semanticExpandedRuns.delete(key);
    else semanticExpandedRuns.add(key);
    renderSemanticGraph();
    return;
  }
  const semanticNode = e.target.closest(".sg-turn");
  if (semanticNode) {
    timelineTip.hidden = true;
    const event = semanticNodeDetails.get(semanticNode.dataset.sgKey);
    if (event) openSemanticCallInspector(event);
    return;
  }
  const semanticScope = e.target.closest("[data-sg-scope]");
  if (semanticScope) {
    timelineTip.hidden = true;
    const scope = semanticScopeDetails.get(semanticScope.dataset.sgScope);
    if (scope) openSemanticScopeInspector(scope);
    return;
  }
  const target = e.target.closest("[data-tl-trace]");
  if (!target) return;
  e.stopPropagation();
  const node = target.dataset.tlNode == null ? null : +target.dataset.tlNode;
  const call = target.dataset.tlCall == null ? null : +target.dataset.tlCall;
  await openTimelineNodeInTranscript(+target.dataset.tlTrace, node, call);
});
let timelineResizeFrame = null;
window.addEventListener("resize", () => {
  if (traceView !== "semantic") return;
  if (timelineResizeFrame != null) cancelAnimationFrame(timelineResizeFrame);
  timelineResizeFrame = requestAnimationFrame(() => {
    timelineResizeFrame = null;
    if (currentTimeline && traceView === "semantic") renderSemanticGraph();
  });
});
$("#tm-episode-prev").addEventListener("click", () => stepRollout(-1));
$("#tm-episode-next").addEventListener("click", () => stepRollout(1));
$("#sg-inspector-close").addEventListener("click", () => {
  const hadSelection = semanticSelection != null;
  semanticSelection = null;
  $("#sg-inspector").hidden = true;
  if (hadSelection && traceView === "semantic") renderSemanticGraph();
});
$("#sg-open-transcript").addEventListener("click", () => {
  if (semanticSelection?.kind !== "call") return;
  openTimelineNodeInTranscript(
    semanticSelection.traceIndex,
    semanticSelection.nodeIndex,
    semanticSelection.callIndex
  );
});
const timelineTip = document.createElement("div");
timelineTip.className = "tl-tooltip";
timelineTip.hidden = true;
document.body.appendChild(timelineTip);
function moveTimelineTip(e) {
  const gap = 12;
  const left = Math.min(e.clientX + gap, window.innerWidth - timelineTip.offsetWidth - 8);
  const top = Math.min(e.clientY + gap, window.innerHeight - timelineTip.offsetHeight - 8);
  timelineTip.style.left = `${Math.max(8, left)}px`;
  timelineTip.style.top = `${Math.max(8, top)}px`;
}
$("#tm-timeline").addEventListener("scroll", () => { timelineTip.hidden = true; }, { passive: true });
function showTimelineTip(target, e) {
  const payload = JSON.parse(target.dataset.timelineTip);
  timelineTip.innerHTML =
    `<div class="tl-tooltip-kind">${esc(payload.kind)}</div><div class="tl-tooltip-title">${esc(payload.title)}</div>` +
    `${payload.snippet ? `<div class="tl-tooltip-snippet">${esc(payload.snippet)}</div>` : ""}` +
    `<dl>${payload.rows.map(([key, value]) => `<dt>${esc(key)}</dt><dd>${esc(value)}</dd>`).join("")}</dl>` +
    `<div class="tl-tooltip-hint">${esc(payload.hint)}</div>`;
  timelineTip.hidden = false;
  moveTimelineTip(e);
}
$("#tm-timeline").addEventListener("mouseover", (e) => {
  const target = e.target.closest("[data-timeline-tip]");
  if (target) showTimelineTip(target, e);
});
$("#tm-timeline").addEventListener("mousemove", (e) => {
  if (!timelineTip.hidden) moveTimelineTip(e);
});
$("#tm-timeline").addEventListener("mouseout", (e) => {
  if (e.target.closest("[data-timeline-tip]") && !e.relatedTarget?.closest?.("[data-timeline-tip]")) timelineTip.hidden = true;
});
$("#tm-trace-tabs").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-trace]");
  if (btn) { currentTraceIdx = +btn.dataset.trace; currentBranchIdx = 0; currentEvidenceView = null; renderEpisode(); }
});
$("#tm-tabs-row").addEventListener("scroll", paintBranchBar, { passive: true });
window.addEventListener("resize", paintBranchBar);
$("#tm-branch-tabs").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-branch]");
  if (btn) { currentBranchIdx = +btn.dataset.branch; currentEvidenceView = null; renderEpisode(); }
});
$("#tm-evidence-tabs").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-evidence]");
  if (btn) { currentEvidenceView = btn.dataset.evidence; renderEpisode(); }
});
$("#tm-list").addEventListener("click", (e) => {
  const live = e.target.closest("[data-live]");
  if (live) return openLiveTrace(live.dataset.live);
  const item = e.target.closest("[data-line]");
  if (item) openEpisode(+item.dataset.line);
});
$("#tm-collapse").addEventListener("click", () => foldTranscript(false));
$("#tm-expand").addEventListener("click", () => foldTranscript(true));
$("#tm-messages").addEventListener("click", (e) => {
  if (e.target.closest("[data-retry-coverage]") && currentEpisode) {
    delete currentEpisode._tokenError;
    return renderEpisode();
  }
  if (tokenView && e.target.closest("[data-text-retry], [data-token-retry]")) return paintTokens(tokenView);
  if (messagePages && e.target.closest("[data-retry-live]")) {
    messagePages.resynced = false;
    return loadMessageBodies(messagePages);
  }
  if (e.target.closest("#replay-top")) {
    setReplayFollow(false);
    return;
  }
  if (e.target.closest("#replay-live")) {
    setReplayFollow(true);
    return;
  }
  if (e.target.closest("#replay-play")) {
    if (replay?.playing) {
      stopReplay();
      paintReplay(true);
    } else playReplay();
    return;
  }
  if (e.target.closest("#replay-restart")) {
    if (!replay) return;
    stopReplay();
    replay.elapsed = 0;
    replay.lastFrame = -1;
    playReplay();
    return;
  }
  const btn = e.target.closest(
    "[data-copy], [data-copy-tool], [data-copy-schema], [data-copy-tools], [data-copy-rendered], [data-copy-task], [data-copy-judge]"
  );
  if (!btn) return;
  e.preventDefault();
  e.stopPropagation();
  const trace = currentEpisode?.traces?.[currentTraceIdx];
  if (!trace) return;
  if (btn.dataset.copy != null) {
    const index = +btn.dataset.copy;
    const node = trace.nodes?.[index];
    if (!node) return;
    const message = node.deferred ? messagePages?.bodies.get(index) : node.message;
    if (!node.deferred || message) return copyText(messageText(message), btn);
    if (!currentLive && messagePages?.tag && navigator.clipboard) {
      const body = episodeBodies(currentLine, currentTraceIdx, messagePages.tag, [index]);
      return copyTextBlob(btn, body.then(data => {
        if (!data[index]) throw new Error("missing message");
        return new Blob([messageText(data[index])]);
      }));
    }
    return;
  }
  if (btn.dataset.copyTask != null) {
    const value = trace.task?.data?.[btn.dataset.copyTask];
    if (value != null) copyText(evidenceText(value), btn);
    return;
  }
  if (btn.dataset.copyJudge != null) {
    const record = trace.info?.judge_calls?.[+btn.dataset.copyJudge];
    if (record !== undefined) copyText(JSON.stringify(record, null, 2), btn);
    return;
  }
  const tools = normalizedTools(trace.tools);
  if (btn.hasAttribute("data-copy-tools")) return copyText(JSON.stringify(tools, null, 2), btn);
  if (btn.dataset.copyTool != null) return copyText(JSON.stringify(tools[+btn.dataset.copyTool], null, 2), btn);
  if (btn.dataset.copySchema != null) {
    const schema = toolParts(tools[+btn.dataset.copySchema], +btn.dataset.copySchema).parameters;
    return copyText(typeof schema === "string" ? schema : JSON.stringify(schema, null, 2), btn);
  }
  if (btn.dataset.copyRendered) {
    const rendered = renderedSelection(currentEpisode);
    if (btn.dataset.copyRendered === "ids" || rendered?.pages) return copyTokenPath(btn, trace);
    if (rendered?.text != null) copyText(rendered.text, btn);
  }
});
$("#tm-messages").addEventListener(
  "scroll",
  (e) => {
    if (!e.target.matches?.("#replay-output") || !replay) return;
    // top and bottom coincide when the output fits; keep the mode Home/End chose
    if (e.target.scrollHeight - e.target.clientHeight < 24) return;
    const atBottom = e.target.scrollHeight - e.target.scrollTop - e.target.clientHeight < 24;
    replay.followOutput = atBottom;
    $("#replay-top")?.classList.toggle("active", !atBottom);
    $("#replay-live")?.classList.toggle("active", atBottom);
  },
  true,
);
$("#tm-messages").addEventListener("input", (e) => {
  if (!e.target.matches("#replay-progress") || !replay) return;
  const wasPlaying = replay.playing;
  stopReplay();
  replay.elapsed = replay.duration * (+e.target.value / 1000);
  replay.lastFrame = -1;
  if (wasPlaying) playReplay();
  else paintReplay(true);
});
$("#tm-messages").addEventListener("change", (e) => {
  if (!replay) return;
  if (e.target.matches("#replay-show-thinking")) {
    setReplayThinking(e.target.checked);
    return;
  }
  if (e.target.matches("#replay-skip-inference")) {
    const wasPlaying = replay.playing;
    stopReplay();
    replay.skipInference = e.target.checked;
    Object.assign(replay, replayEvents(replay.trace, replay.branches, replay.skipInference));
    replay.elapsed = 0;
    replay.lastFrame = -1;
    const badge = $("#replay-timing-badge");
    if (badge)
      badge.textContent = replay.skipInference
        ? "tool timing · inference skipped"
        : replay.hasTiming ? "recorded timing · inferred token cadence" : "untimed trace";
    if (wasPlaying) playReplay();
    else paintReplay(true);
    return;
  }
  if (!e.target.matches("#replay-speed")) return;
  const wasPlaying = replay.playing;
  stopReplay();
  replay.speed = +e.target.value;
  if (wasPlaying) playReplay();
});
$("#tm-meta").addEventListener("click", (e) => {
  if (e.target.closest("[data-retry-info]") && currentEpisode?._infoError && episodeController) {
    finishEpisodeInfo(currentEpisode, currentLine, episodeController.signal);
    e.target.disabled = true;
    return;
  }
  const btn = e.target.closest("[data-copytext]");
  if (btn) copyText(btn.dataset.copytext, btn);
});

function resizeCharts() {
  cancelAnimationFrame(resizeFrame);
  resizeFrame = 0;
  for (const body of chartBodies()) body.style.setProperty("--pane-h", `${chartHeight()}px`);
  state.metrics.grid?.layout();
  if (state.tab === "overview" && state.meta?.type === "eval") {
    drawSwarms();
    drawTiming();
  }
  // Read widths together before changing any canvases. uPlot redraws
  // even when setSize receives its existing dimensions.
  const height = chartHeight();
  const plots = state.metrics.charts.filter(e => e.u);
  if (!cancelPaneResize && plots.some(e => e.u.root.style.transform)) prioritizeVisibleCharts(plots);
  const widths = plots.map(e => chartWidth(e.card));
  let redrawn = 0;
  for (let i = 0; i < plots.length; i++) {
    const { u } = plots[i], width = widths[i];
    const style = u.root.style, host = u.root.parentElement.style;
    const changed = width > 0 && (width !== u.width || height !== u.height);
    // While dragging, scale the last dense frame along with its axes.
    // Redraw visible plots first on release, two canvases per frame.
    if (changed && u.width > 0 && (cancelPaneResize
        ? u.data[0].length >= 1024 : style.transform && redrawn++ >= 2)) {
      if (!cancelPaneResize && !resizeFrame) resizeFrame = requestAnimationFrame(resizeCharts);
      host.height = `${height}px`;
      host.overflow = "clip";
      style.transformOrigin = "top left";
      style.transform = `scale(${width / u.width}, ${height / u.height})`;
      continue;
    }
    if (style.transform) {
      host.height = host.overflow = "";
      style.transform = style.transformOrigin = "";
    }
    if (changed) u.setSize({ width, height });
  }
  for (const { card, series } of state.metrics.charts) {
    if (series.length) continue;
    const empty = card.querySelector(".chart-empty");
    if (empty) empty.style.height = `${height}px`;
  }
}
window.addEventListener("resize", resizeCharts);
// The histogram is an SVG drawn to a measured width, so it has to be redrawn whenever
// that width changes. Observing the host covers every way it can: the first paint
// before the tab is laid out, switching to the traces tab, and resizing the window.
new ResizeObserver(() => {
  if (state.traces.histWidth !== Math.max(320, $("#trace-hist").clientWidth)) renderHistogram();
}).observe($("#trace-hist"));

function savePrefs() {
  try {
    localStorage.setItem("prl-dash", JSON.stringify({
      smooth: state.metrics.smooth,
      allLayout: state.metrics.allLayout,
      paneMin: state.metrics.paneMin,
      paneH: state.metrics.paneH,
      paneOrder: state.metrics.paneOrder,
      overviewSearch: state.metrics.searches.overview,
      metricsSearch: state.metrics.searches.metrics,
      collapsedSections: [...state.metrics.collapsedSections],
      filterStatus: state.filter.status,
      filterOutcome: state.filter.outcome,
      traceMode: state.traces.mode,
      traceSortStream: state.traces.sorts.stream,
      traceSortStep: state.traces.sorts.step,
      traceViewMode: state.traces.viewMode,
      traceView: preferredTraceView,
      logView: state.logs.view,
      logComponents: state.logs.components ? [...state.logs.components] : null,
      logLevel: state.logs.level,
      logSearch: $("#log-search").value,
      configSearch: $("#config-search").value,
      tokenSignal: $("#token-signal").value,
      follow: state.follow,
    }));
  } catch {
    // Storage can be blocked or full. Keep the active settings in memory.
  }
}

function applyPaneSize() {
  for (const body of chartBodies()) body.style.setProperty("--pane-min", `${state.metrics.paneMin}px`);
  resizeCharts();
}

/* one smoothing window, shown on both chart tabs */
function syncSmoothControls() {
  for (const tab of Object.keys(CHART_VIEWS)) {
    $(`#${tab}-smooth`).value = state.metrics.smooth;
    $(`#${tab}-smooth-val`).textContent = state.metrics.smooth > 1 ? String(state.metrics.smooth) : "off";
  }
}

let pickerPoll;
const polling = new WeakSet();
async function pollDashboard() {
  if (!state.live || (initializing && !state.run)) return;
  // A slow directory scan must not gate the next charts or trace poll.
  // Only one scan runs, even if multiple intervals or a tab change pass.
  const runsRefresh = state.run && (pickerPoll ??= loadRuns()
    .catch(err => console.warn("run list refresh failed", err))
    .finally(() => { pickerPoll = null; }));
  if (state.meta?.unavailable) return runsRefresh;
  const view = !state.run ? state : isChartTab() ? state.metrics : state[state.tab];
  if (polling.has(view)) return;
  polling.add(view);
  try {
    if (!state.run) return await loadFirstRun();
    renderOverview(); // keeps the duration field ticking
    syncDressedSelects();
    if (isChartTab() && state.metrics.loaded) {
      // Each metrics reader guards its own request. Keep polling healthy
      // runs even when a different catalog is stalled.
      if (rowsChartHere()) fetchMetrics();
      else await fetchMetrics();
    } else if (state.tab === "logs" && state.logs.loaded) await pollLogs();
    else if (state.tab === "traces" && state.traces.loaded) await refreshTraces();
    else if (state.tab === "report" && state.report.loaded) await refreshReport();
  } catch (err) {
    console.warn("poll failed", err);
  } finally {
    polling.delete(view);
  }
  await runsRefresh;
}

// Leave initial reads, explicit navigation and external view commands
// alone. Only recurring refreshes pause in a background document.
function pollVisible(fn) {
  return () => { if (!document.hidden) return fn(); };
}
setInterval(pollVisible(pollDashboard), POLL_MS);

/* live rollouts change turn by turn; while the traces tab is open their rows
   (and an open live trace) refresh once a second, the rest of the tab at POLL_MS */
const LIVE_POLL_MS = 1000;
async function pollLive() {
  if (!state.live || !state.run || state.meta?.unavailable) return;
  const m = state.metrics;
  // A slow episode index must not freeze the independent live rows.
  if (state.tab === "overview" && m.evalPending && performance.now() - m.evalLiveAt >= POLL_MS) {
    m.evalLiveAt = performance.now();
    return refreshEvalLive();
  }
  if (state.tab !== "traces" || !state.traces.loaded) return;
  if (state.traces.mode !== "stream" || !state.filter.status.live) return;
  await loadLive();
}
setInterval(pollVisible(pollLive), LIVE_POLL_MS);
window.addEventListener("pageshow", (event) => {
  if (event.persisted && !document.hidden) pollDashboard();
});
document.addEventListener("visibilitychange", () => {
  if (currentEpisode?._annotationsPending) retrySignalCoverage();
  if (!document.hidden) pollDashboard();
});
window.addEventListener("hashchange", () => {
  if (location.hash !== renderedHash) location.reload();
});

// Open a linked trace as soon as it appears in a preview, live batch or
// full page. Do not wait for a separate tab (e.g. metrics) to finish loading.
async function restoreLinkedTrace(run, trace) {
  const traces = state.traces;
  if (run === state.run) run = activeRun();
  const tab = state.tab;
  const version = episodeOpenVersion;
  const probe = new AbortController();
  traces.linkProbe = { trace, abort: () => probe.abort() };
  let opening, probing = false;
  const wanted = () => !probe.signal.aborted && state.traces === traces && state.tab === tab && episodeOpenVersion === version;
  const failed = err => toastMsg(`could not open trace ${esc(trace)}: ${esc(err.message)}`);
  traces.followLink = linked => {
    if (!wanted()) return;
    const row = traces.episodes.find(ep => ep.trace_ids?.includes(trace));
    if (row) opening = openEpisode(row.line, { traceId: trace }).catch(failed);
    else if (traces.live.some(r => r.trace === trace)) opening = openLiveTrace(trace).catch(failed);
    else if (linked?.trace === trace && Number.isSafeInteger(linked.line) && linked.line > 0)
      opening = openEpisode(linked.line, { traceId: trace }).catch(failed);
    else if (traces.preview && !probing) {
      // Only a cold first-page miss needs the extra lookup. The regular
      // table and live batches can still win, canceling this request.
      probing = true;
      const path = "/api/runs/" + encodeURIComponent(run) + "/trace-preview?" + new URLSearchParams({ trace, framed: true });
      readViewBody(path, probe.signal, "json").catch(() => null).then(data => {
        if (!wanted()) return;
        if (data?.episode) opening = openEpisode(data.line, { traceId: trace, record: data.episode }).catch(failed);
        else if (data?.live) opening = openLiveTrace(trace).catch(failed);
      });
    }
  };
  try {
    const active = activateTab(tab, true);
    const table = traces.loaded ? active : initTraces();
    await Promise.all([active, table]);
    if (opening) await opening;
    if (!wanted()) return;
    const data = await findCompletedTrace(run, trace, probe.signal).catch(() => null);
    if (!wanted()) return;
    if (data?.episodes.length) await openEpisode(data.episodes[0].line, { traceId: trace });
    else await openLiveTrace(trace);
  } catch (err) {
    if (wanted()) failed(err);
  } finally {
    probe.abort();
    traces.linkProbe = null;
    traces.followLink = null;
  }
}

async function loadFirstRun() {
  const selection = runSelection, tab = state.tab;
  await loadRuns();
  if (selection !== runSelection || state.run) return;
  const params = new URLSearchParams(location.hash.slice(1));
  const wanted = params.get("run");
  const run = state.runs.find((r) => r.name === wanted)?.name ?? state.runs[0]?.name;
  const trace = run && run === wanted && tab === state.tab && params.get("trace");
  if (run) {
    await selectRun(run, !!trace);
    if (trace && state.run === run) await restoreLinkedTrace(run, trace);
  } else $("#overview-body").innerHTML = emptyState("no runs found", `nothing to show in ${state.outputDir ?? "the output directory"}`);
}

(async function init() {
  syncSmoothControls();
  for (const [tab, view] of Object.entries(CHART_VIEWS)) $(view.search).value = state.metrics.searches[tab];
  state.logs.level = LOG_LEVELS.some(([level]) => level === prefs.logLevel) ? prefs.logLevel : "DEBUG";
  renderLogLevel();
  $("#log-search").value = prefs.logSearch ?? "";
  $("#config-search").value = prefs.configSearch ?? "";
  const signal = prefs.tokenSignal ?? "";
  $("#token-signal").value = $(`#token-signal option[value="${CSS.escape(signal)}"]`) ? signal : "";
  $("#follow-toggle").checked = state.follow;
  for (const wrap of document.querySelectorAll(".flt-wrap")) wrap.append($("#filter-tpl").content.cloneNode(true));
  // the status pair picks table rows; the overview has none to pick
  $("#overview-filter-wrap .flt-status-row").hidden = true;
  for (const sel of ["#run-select", "#trace-sort", "#tm-sort", "#config-attempt-select", "#attempt-select", "#token-signal", "#report-select", ...document.querySelectorAll(".flt-env")])
    dressSelect(typeof sel === "string" ? $(sel) : sel);
  syncFilterControls();
  setActive("#metrics-layout", "layout", state.metrics.allLayout);
  setActive("#log-view", "view", state.logs.view);
  applyPaneSize();
  const params = new URLSearchParams(location.hash.slice(1));
  const tab = params.get("tab");
  state.tab = [...document.querySelectorAll("#tabs [data-tab]")].some(b => b.dataset.tab === tab) ? tab : "overview";
  state.report.wanted = params.get("report");
  hadHashRun = !!params.get("run");
  setActive("#tabs", "tab", state.tab);
  document.querySelectorAll("main > section").forEach((s) => (s.hidden = s.id !== `tab-${state.tab}`));
  try {
    await loadFirstRun();
  } catch (err) {
    console.warn("dashboard startup failed", err);
    if (!state.run && state.live) {
      toastMsg("Could not load the run list. Retrying…", 1500);
      setTimeout(() => { if (!state.run) pollDashboard(); }, 400);
    } else toastMsg("Could not open this view. Reload to retry.");
  }
  window.earlyPage?.controller.abort();
  delete window.earlyPage;
  initializing = false;
  connectViewEvents();
})();
