/* prime-rl dashboard frontend: metrics, configs, merged logs, traces, and cited reports.
   This package is fully AI-generated and maintained by agents - it is not meant to be read or edited by humans. Change it by asking an agent, and verify through the browser smoke tests. */

const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const api = async (path) => {
  const res = await fetch(path.replace(/^\//, ""));
  if (!res.ok) throw new Error(`${path}: ${res.status} ${await res.text()}`);
  return res.json();
};

/* accent-first line palette, then the prime-context chart palette */
const PALETTE = ["#b6ff3c", "#b7a6fa", "#78f8a5", "#fcdaa4", "#4a9eff", "#ff6b4a", "#bcbcbc"];
const SINGLE_SERIES = "#b6ff3c";
const POLL_MS = 5000;
const prefs = JSON.parse(localStorage.getItem("prl-dash") || "{}");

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
    loaded: false, offset: 0, byKey: new Map(),
    charts: [], renderedKeys: -1, timeKeys: new Set(), windowKeys: new Set(), timeZero: null, maxStep: null,
    collapsedSections: new Set(prefs.collapsedSections ?? []),
    searches: { overview: prefs.overviewSearch ?? "", metrics: prefs.metricsSearch ?? "" },
    smooth: prefs.smooth ?? 1, paneMin: prefs.paneMin ?? 300, paneH: prefs.paneH ?? 170,
    allLayout: prefs.allLayout ?? "flat",
    paneOrder: prefs.paneOrder ?? {},
  },
  compare: { runs: [], data: new Map() },
  config: {
    loaded: false, attempt: "latest", latestAttempt: null, attempts: [],
    files: [], file: null, fmt: "toml", commandText: "", cache: new Map(),
  },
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
    loaded: false, steps: [], step: null,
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
  report: { loaded: false, files: [], file: null, wanted: null, text: null, mtime: null, citations: {}, order: [], verify: new Map() },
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
/* regex filter with a case-insensitive substring fallback for invalid patterns */
function makeFilter(query) {
  if (!query) return null;
  try {
    return new RegExp(query, "i");
  } catch {
    const needle = query.toLowerCase();
    return { test: (s) => s.toLowerCase().includes(needle) };
  }
}

function debounce(fn, ms = 200) {
  let t = 0;
  return () => {
    clearTimeout(t);
    t = setTimeout(fn, ms);
  };
}

const rewardClass = (v) => (v == null ? "" : v > 0 ? "r-pos" : v < 0 ? "r-neg" : "r-zero");

const preview = (text, n) => esc(text.replace(/\s+/g, " ").slice(0, n));

const setActive = (sel, attr, value) =>
  document.querySelectorAll(`${sel} button`).forEach((b) => b.classList.toggle("active", b.dataset[attr] === value));

const emptyState = (title, detail = "") =>
  `<div class="empty-box"><div class="empty-title">${esc(title)}</div>` +
  (detail ? `<div class="empty-detail">${esc(detail)}</div>` : "") +
  `</div>`;

/* ------------------------------------------------------------------- runs */

async function loadRuns() {
  const data = await api("/api/runs?selected=" + encodeURIComponent(state.metrics.maxStep == null ? state.run || "" : ""));
  state.runs = data.runs;
  state.outputDir = data.output_dir;
  const sel = $("#run-select");
  const current = state.run;
  sel.disabled = !state.runs.length;
  sel.innerHTML = state.runs.length
    ? state.runs.map((r) => `<option value="${esc(r.name)}">${esc(r.name)}</option>`).join("")
    : `<option>no runs found</option>`;
  if (current && state.runs.some((r) => r.name === current)) sel.value = current;
  syncDressedSelects();
  const fresh = state.runs.find((r) => r.name === current);
  if (fresh && state.meta) {
    Object.assign(state.meta, fresh);
    renderOverview();
  }
}

function renderCompareMenu() {
  const menu = $("#compare-menu");
  const others = state.runs.filter((r) => r.name !== state.run);
  menu.innerHTML = others.length
    ? others
        .map(
          (r) =>
            `<label class="file-item"><input type="checkbox" data-compare="${esc(r.name)}"` +
            `${state.compare.runs.includes(r.name) ? " checked" : ""}><span>${esc(r.name)}</span></label>`
        )
        .join("")
    : `<div class="muted" style="padding:6px 8px">no other runs</div>`;
  const btn = $("#compare-btn");
  const n = state.compare.runs.length;
  btn.textContent = n ? `compare (${n})` : "compare";
  btn.classList.toggle("active", n > 0);
}

async function toggleCompare(name, on) {
  const runs = state.compare.runs;
  if (on && !runs.includes(name)) runs.push(name);
  if (!on) {
    state.compare.runs = runs.filter((r) => r !== name);
    state.compare.data.delete(name);
  }
  renderCompareMenu();
  if (on) state.compare.data.set(name, {offset: 0, byKey: new Map(), timeKeys: new Set(), windowKeys: new Set()});
  renderMetricsBody();
  await fetchMetrics();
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

async function selectRun(name, deferTab = false) {
  if (!name) return;
  if (!$("#trace-modal").hidden) closeDrawer();
  state.run = name;
  state.compare = { runs: [], data: new Map() };
  $("#run-select").value = name;
  syncDressedSelects();
  state.meta = state.runs.find((r) => r.name === name) ?? (await api(`/api/runs/${encodeURIComponent(name)}`));
  state.metrics = {
    ...state.metrics, matches: null, version: null, columns: [], active: null, tiles: null,
    loaded: false, fetching: false, offset: 0, byKey: new Map(), charts: [], renderedKeys: -1,
    timeKeys: new Set(), windowKeys: new Set(), timeZero: null, maxStep: null,
    evalEtag: null, evalCount: 0, evalCost: null, evalSeries: null, allStrips: new Set(),
  };
  // the env filter is per run: a name from the last run means nothing in this one
  state.filter = { ...state.filter, env: "", envs: [] };
  state.config = {
    loaded: false, attempt: "latest", latestAttempt: null, attempts: [],
    files: [], file: null, fmt: state.config.fmt, commandText: "", cache: new Map(),
  };
  state.logs = {
    ...state.logs, loaded: false, attempt: "latest", latestAttempt: null,
    files: [], paneFile: {}, maximized: null, buffers: new Map(),
  };
  state.traces = {
    ...state.traces,
    loaded: false, fetching: false, steps: [], step: null, episodes: [], envs: [], etag: null,
    key: null, total: 0, bin: null, hist: null, live: [], liveEtag: null, liveAt: 0, landing: new Map(),
  };
  state.report = {
    ...state.report,
    loaded: false, files: [], file: null, text: null, mtime: null, citations: {}, order: [], verify: new Map(),
  };
  applyRunTypeControls();
  syncFilterControls();
  renderOverview();
  renderCompareMenu();
  updateHash();
  if (state.meta?.type === "eval") fetchEvalSeries(); // populates the overview cost early
  if (!deferTab) await activateTab(state.tab, true);
  if (state.run === name && currentStep() == null) loadRuns().catch(console.warn);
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

/* the top bar's link to the run on the Prime platform, from what the prime monitor left
   in monitors/prime/run.json: one link for a training run or a single uploaded
   evaluation, a menu when several epochs uploaded, a disabled button while none has */
function renderPlatformLink(meta) {
  const wrap = $("#platform-wrap"), link = $("#platform-link"), button = $("#platform-btn"), menu = $("#platform-menu");
  const platform = meta?.platform;
  wrap.hidden = !meta;
  if (!meta) return;
  if (!platform) {
    // no prime monitor on this run: the button stays, and says what would light it up
    link.hidden = false;
    button.hidden = true;
    link.classList.add("disabled");
    link.removeAttribute("href");
    link.title = "the prime monitor was off for this run (enable it with --monitors.prime)";
    return;
  }
  const targets =
    platform.kind === "train"
      ? platform.url ? [["training run", platform.url]] : []
      : Object.entries(platform.evaluations || {}).map(([env, e]) => [env, e.url]).filter(([, url]) => url);
  const single = targets.length <= 1;
  link.hidden = !single;
  button.hidden = single;
  if (single) {
    const url = targets[0]?.[1];
    link.classList.toggle("disabled", !url);
    link.title = url ? "" : "the evaluation uploads when its epoch finishes";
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
  el.innerHTML =
    `<div class="ov-top">` +
    left.map(field).join("") +
    `<div class="spacer"></div>` +
    right.map(field).join("") +
    `</div>`;
}

let renderedHash = location.hash;
let initializing = true;

function updateHash() {
  const parts = [`run=${encodeURIComponent(state.run || "")}`, `tab=${state.tab}`];
  if (state.tab === "report" && state.report.file) parts.push(`report=${encodeURIComponent(state.report.file)}`);
  const trace = currentLive || currentEpisode?.traces?.[currentTraceIdx]?.id;
  if (trace) parts.push(`trace=${encodeURIComponent(trace)}`);
  renderedHash = `#${parts.join("&")}`;
  // Restoring the view on page load must not add navigation history.
  if (initializing) history.replaceState(null, "", renderedHash);
  else location.hash = renderedHash;
}

async function activateTab(tab, force = false) {
  if (tab === state.tab && !force) return;
  state.tab = tab;
  setActive("#tabs", "tab", tab);
  document.querySelectorAll("main > section").forEach((s) => (s.hidden = s.id !== `tab-${tab}`));
  updateHash();
  if (isChartTab(tab)) {
    if (!state.metrics.loaded) await initMetrics();
    else {
      renderMetricsBody();
      if (state.live) await fetchMetrics();
    }
  }
  if (tab === "config" && !state.config.loaded) await initConfig();
  if (tab === "logs" && !state.logs.loaded) await initLogs();
  if (tab === "traces") {
    if (!state.traces.loaded) await initTraces();
    else if (state.live || state.traces.key !== traceKey()) await refreshTraces(); // a filter set elsewhere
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

// Read only the columns needed by the mounted plots and overview tiles.
async function readColumns({run, store}, active) {
  const points = [...active].filter(p => p.run === run).sort((a, b) => a.cursor - b.cursor);
  const cursors = Object.fromEntries(points.slice(0, 128).map(p => [p.slot, p.cursor]));
  const qs = new URLSearchParams({offset: store.offset, version: store.version ?? ""});
  const res = await fetch(`api/runs/${encodeURIComponent(run)}/columns?${qs}`, {
    method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(cursors),
  });
  if (!res.ok) throw new Error("metrics: " + res.status);
  const data = await res.json();
  const reset = data.version !== store.version;
  if (reset) Object.assign(store, {
    version: data.version, columns: [], byKey: new Map(), timeKeys: new Set(), windowKeys: new Set(),
  });
  if (reset || data.columns.length) store.matches = new Map();
  for (const [slot, key, producer, axis] of data.columns) {
    if (!store.columns[slot]) {
      const column = store.columns[slot] = {slot, producer};
      if (store.byKey.has(key)) store.byKey.get(key).push(column);
      else store.byKey.set(key, [column]);
    }
    if (axis & 1) store.timeKeys.add(key);
    if (axis & 2) store.windowKeys.add(key);
  }
  for (const [slot, [cursor, values]] of Object.entries(data.pages)) {
    const p = store.columns[slot].points;
    for (let i = 0; i < values.length; i += 2) p.set(values[i], values[i+1]);
    p.cursor = cursor;
  }
  const more = data.offset < data.size && data.offset > store.offset || !reset && points.some(p => p.cursor < data.offset);
  const rebuild = reset || store.byKey.size > store.renderedKeys * 1.25;
  Object.assign(store, {offset: data.offset, maxStep: data.step});
  const touched = Object.keys(data.pages).filter(id => data.pages[id][1].length).map(id => store.columns[id].points.key);
  return {rebuild, changed: data.columns.length, more, touched};
}

async function fetchMetrics() {
  const m = state.metrics;
  if (m.fetching) return 0;
  m.fetching = true;
  try {
    if (state.meta?.type === "eval") await fetchEvalSeries();
    if (!rowsChartHere()) return;
    if (state.metrics !== m) return 0;
    return await fetchMetricRows(m);
  } finally {
    m.fetching = false;
  }
}

async function fetchMetricRows(m) {
  do {
    m.refresh = false;
    const active = new Set(m.tiles);
    for (const c of m.charts) if (c.u) for (const s of c.series) active.add(s.points);
    for (const p of m.active ?? []) if (!active.has(p)) {
      p.clear();
      p.cursor = 0;
    }
    m.active = active;
    const pages = await Promise.all(compareStores().map(store => readColumns(store, active)));
    if (m !== state.metrics || !rowsChartHere()) return;
    renderOverview();
    m.dirty ||= pages.some(p => p.changed);
    m.refresh ||= pages.some(p => p.more);
    if (pages.some(p => p.rebuild) || m.renderedKeys < 0 || (m.dirty && !m.refresh)) renderMetricsBody();
    else {
      updateCharts(new Set(pages.flatMap(p => p.touched)));
      updateTrainHead();
    }
  } while (m.refresh);
}

/* an eval run's overview reads the episode series: the running distributions
   over the episodes so far */
async function fetchEvalSeries() {
  const m = state.metrics;
  const liveChanged = await loadLive({ render: state.tab === "traces" });
  if (state.metrics !== m) return 0;
  let data;
  try {
    const qs = new URLSearchParams({ after: m.evalCount || 0 });
    if (m.evalEtag) qs.set("etag", m.evalEtag);
    data = await api(`/api/runs/${encodeURIComponent(state.run)}/episodes/series?${qs}`);
  } catch {
    data = { unchanged: true };
  }
  if (data.unchanged) {
    if (liveChanged && m.loaded && state.tab === "overview") renderMetricsBody();
    return 0;
  }
  m.evalEtag = data.etag;
  // merge the increment: keys new to this batch backfill nulls for earlier episodes
  m.evalSeries ??= {};
  for (const [key, values] of Object.entries(data.series)) {
    const existing = m.evalSeries[key] ?? new Array(data.after).fill(null);
    existing.length = data.after;
    existing.push(...values);
    m.evalSeries[key] = existing;
  }
  m.evalCount = data.count;
  const costs = (m.evalSeries.cost || []).filter((v) => v != null); // merged, not just the increment
  m.evalCost = costs.length ? costs.reduce((a, b) => a + b, 0) : null;
  renderOverview();
  if (m.loaded && state.tab === "overview") renderMetricsBody();
  return data.count;
}

/* ------------------------------------------------------------ eval metrics */
/* an eval run's metrics view is per env: a block bar with one cell per expected
   episode, then the distributions of everything the episodes carry (scores, env
   metrics, usage, timing) as swarms with their summary stats */

function evalEnvs() {
  const meta = state.meta || {};
  const streamed = (state.metrics.evalSeries?.env || []).filter(Boolean);
  return [...new Set([...(meta.eval_envs || []), ...Object.keys(meta.eval_plan || {}), ...streamed])];
}

/* the episodes of one env, as indices into the series */
function evalIndices(env) {
  const column = state.metrics.evalSeries?.env || [];
  const out = [];
  for (let i = 0; i < column.length; i++) if (column[i] === env) out.push(i);
  return out;
}

function evalExpected(env) {
  const plan = state.meta?.eval_plan?.[env];
  if (plan) return Object.values(plan).reduce((a, b) => a + b, 0);
  return state.meta?.eval_totals?.[env] ?? null; // no plan yet: what the config promises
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
function evalProgressHtml(env, idx, live) {
  const series = state.metrics.evalSeries || {};
  const total = evalExpected(env);
  const done = idx.map((i) => {
    const mark = outcomeClass(series, i);
    const reward = series.reward?.[i];
    const note = mark === "err" ? " · error" : mark === "timeout" ? " · timeout" : "";
    return { cls: mark, attrs: `data-line="${series.line?.[i]}" title="#${series.line?.[i]} · reward ${reward != null ? fmtReward(reward) : "n/a"}${note}"` };
  });
  const running = live.map((r) => ({ attrs: `${r.trace ? `data-live="${esc(r.trace)}"` : ""} title="${esc(r.stage)} · ${esc(r.task ?? "")}"` }));
  return progressHtml(blockBarHtml(done, running, total), idx.length, total, { name: esc(env) });
}

function quantile(sorted, q) {
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

function distStats(values) {
  const sorted = values.filter((v) => typeof v === "number" && isFinite(v)).sort((a, b) => a - b);
  if (!sorted.length) return null;
  return {
    n: sorted.length,
    sorted,
    min: sorted[0],
    p10: quantile(sorted, 0.1),
    median: quantile(sorted, 0.5),
    mean: sorted.reduce((a, b) => a + b, 0) / sorted.length,
    p90: quantile(sorted, 0.9),
    max: sorted[sorted.length - 1],
  };
}

/* one swarm per card: the values as dots (each an episode, or a task), a faint
   boxplot behind them, and the summary in a tooltip — hover a dot for its episode,
   click it to open that trace; hover the background for the distribution */
const swarmRegistry = new Map();
const SWARM_MAX_POINTS = 1500;

const DOTPLOT_MAX_VALUES = 8;

/* a distribution renders by its shape: one value is a chip, up to eight distinct
   values a counted dot plot, anything wider a beeswarm */
function swarmEntry(key, label, points, fmt, { headline, rows, shape: forced } = {}) {
  const sorted = points.filter((p) => typeof p.v === "number" && isFinite(p.v)).sort((a, b) => a.v - b.v);
  if (!sorted.length) return null;
  const stats = distStats(sorted.map((p) => p.v));
  stats.p25 = quantile(stats.sorted, 0.25);
  stats.p75 = quantile(stats.sorted, 0.75);
  const distinct = [...new Set(sorted.map((p) => p.v))];
  const shape = forced ?? (distinct.length === 1 ? "constant" : distinct.length <= DOTPLOT_MAX_VALUES ? "dots" : "swarm");
  return { key, label, points: sorted, fmt, stats, headline: headline ?? fmt(stats.mean), rows, shape, distinct };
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
  const { points, distinct } = entry;
  const plotH = H - SWARM_AXIS_H - 16; // room for the count labels above
  const slotW = W / distinct.length;
  const counts = new Map(distinct.map((v) => [v, points.filter((p) => p.v === v).length]));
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
  const byValue = new Map(distinct.map((v) => [v, []]));
  points.forEach((p, i) => byValue.get(p.v).push([p, i]));
  const parts = distinct.map((v, k) => {
    const mine = byValue.get(v);
    const step = Math.max(1, mine.length / capacity);
    const shown = [];
    for (let j = 0; j < mine.length; j += step) shown.push(mine[Math.floor(j)]);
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
    const label = `<text class="dp-count" style="text-anchor:middle" x="${(k * slotW + slotW / 2).toFixed(1)}" y="${(blockTop - 4).toFixed(1)}">${fmtCompact(n)} · ${Math.round((n / points.length) * 100)}%</text>`;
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
  const { points, stats } = entry;
  const pad = 10;
  const plotH = H - SWARM_AXIS_H;
  const span = stats.max - stats.min || 1;
  const x = (v) => pad + ((v - stats.min) / span) * (W - 2 * pad);
  const step = Math.max(1, points.length / SWARM_MAX_POINTS);
  const shown = [];
  for (let k = 0; k < points.length; k += step) shown.push(Math.floor(k));
  const r = Math.max(1.5, Math.min(plotH / 28, shown.length > 600 ? 2 : shown.length > 200 ? 2.5 : 3.5));
  const mid = plotH / 2;
  // dots stack in columns one diameter wide, alternating above and below the midline,
  // so placement is one pass whatever the values look like
  const d = 2 * r + 1;
  const stacks = new Map();
  const circles = shown.map((i) => {
    const px = x(points[i].v);
    const column = Math.round(px / d);
    const k = stacks.get(column) || 0;
    stacks.set(column, k + 1);
    const offset = Math.ceil(k / 2) * d * (k % 2 ? -1 : 1);
    const y = Math.max(r, Math.min(plotH - r, mid + offset));
    return `<circle data-i="${i}" class="${markClass(points[i])}" cx="${px.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}"></circle>`;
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

/* swarms are drawn to their host's pixel size, so they redraw with the panes */
function drawSwarms() {
  for (const card of document.querySelectorAll("#overview-body .swarm-card")) {
    const entry = swarmRegistry.get(card.dataset.key);
    const host = card.querySelector(".swarm-host");
    if (!entry || !host?.clientWidth) continue;
    host.innerHTML = (entry.shape === "dots" ? dotPlotSvg : swarmSvg)(entry, host.clientWidth, host.clientHeight);
  }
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
  return `<div class="tip-head">${esc(entry.label)} · ${fmtCompact(entry.stats.n)} ${entry.points[0]?.group ? "tasks" : "episodes"}</div>${rows.map(([k, v]) => row(k, v)).join("")}`;
}

/* unbiased pass@k for one task's binary rewards, k over the powers of two up to n
   (the orchestrator's compute_pass_metrics) */
function passAtK(rewards) {
  const n = rewards.length, c = rewards.filter((r) => r === 1).length;
  const comb = (a, b) => {
    if (b < 0 || b > a) return 0;
    b = Math.min(b, a - b);
    let out = 1;
    for (let i = 1; i <= b; i++) out = (out * (a - b + i)) / i;
    return out;
  };
  const out = {};
  for (let k = 1; k <= n; k *= 2) out[k] = 1 - comb(n - c, k) / comb(n, k);
  return out;
}

function evalScoreEntries(idx, filter, env) {
  const series = state.metrics.evalSeries || {};
  const entries = [];
  const byTask = new Map();
  for (const i of idx) {
    // an errored episode carries no reward; when the filter lets it in, it scores 0
    const reward = series.reward?.[i] ?? (series.ok?.[i] === false ? 0 : null);
    if (reward == null) continue;
    const task = series.group?.[i] ?? String(i);
    if (!byTask.has(task)) byTask.set(task, { group: task, line: series.line?.[i], rewards: [], err: false, timeout: false });
    const t = byTask.get(task);
    t.rewards.push(reward);
    if (series.ok?.[i] === false) t.err = true;
    if (series.timeout?.[i] === true) t.timeout = true;
  }
  const tasks = [...byTask.values()];
  if (!tasks.length) return entries;
  const k = Math.max(...tasks.map((t) => t.rewards.length));
  const taskPoint = (t, v) => ({ v, group: t.group, line: t.line, n: t.rewards.length, err: t.err, timeout: t.timeout });
  if (!filter || filter.test("avg@k"))
    entries.push(swarmEntry(`${env}|avg@k`, `avg@${k}`, tasks.map((t) => taskPoint(t, t.rewards.reduce((a, b) => a + b, 0) / t.rewards.length)), fmtReward));
  if ((!filter || filter.test("pass@k")) && tasks.every((t) => t.rewards.every((r) => r === 0 || r === 1))) {
    const perTask = tasks.map((t) => ({ task: t, pass: passAtK(t.rewards) }));
    const ks = [...new Set(perTask.flatMap((p) => Object.keys(p.pass).map(Number)))].sort((a, b) => a - b);
    const mean = (kk) => {
      const vals = perTask.map((p) => p.pass[kk]).filter((v) => v != null);
      return vals.reduce((a, b) => a + b, 0) / vals.length;
    };
    const top = ks[ks.length - 1];
    entries.push(
      swarmEntry(`${env}|pass@k`, `pass@${top}`, perTask.map((p) => taskPoint(p.task, p.pass[top])), fmtReward, {
        headline: fmtReward(mean(top)),
        rows: ks.map((kk) => [`pass@${kk}`, fmtReward(mean(kk))]),
      })
    );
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
  const names = [...new Set(Object.keys(state.metrics.evalSeries || {}).filter((k) => k.startsWith("timing/")).map((k) => k.split("/").pop()))].sort();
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
  return paths.filter((p) => !paths.some((q) => q.startsWith(`${p}/`)));
}

/* a composition pane's shell: a horizontal legend, then the plots (the section's
   heading names it, the summary tiles carry its mean) */
function compositionPaneHtml(key, parts, color) {
  const legend = parts
    .map((name) => `<span class="tm-node child" data-part="${esc(name)}"><span class="phase-dot" style="background:${color(name)}"></span>${esc(name)}</span>`)
    .join("");
  return `<div class="chart-card comp-pane" data-model="${esc(key)}"><div class="tm-legend">${legend}</div><div class="tm-icicle"></div><div class="tm-strips"></div></div>`;
}

function timingPaneHtml(idx, env) {
  const series = state.metrics.evalSeries || {};
  const leaves = timingLeaves(series);
  if (!leaves.length) return "";
  const names = [...leaves.map((p) => p.split("/").pop()), "other"];
  const rows = idx
    .map((i) => {
      const total = series.duration?.[i];
      if (total == null) return null;
      const parts = leaves.map((p) => ({ name: p.split("/").pop(), v: series[`timing/${p}`]?.[i] ?? 0 }));
      parts.push({ name: "other", v: Math.max(0, total - parts.reduce((a, p) => a + p.v, 0)) });
      return { i, line: series.line?.[i], err: series.ok?.[i] === false, timeout: series.timeout?.[i] === true, total, parts };
    })
    .filter(Boolean)
    .sort((a, b) => b.total - a.total);
  if (!rows.length) return "";
  const meanTotal = rows.reduce((a, r) => a + r.total, 0) / rows.length;
  const segments = names.map((name, k) => {
    const stats = distStats(rows.map((r) => r.parts[k].v));
    return { name, stats, share: meanTotal ? stats.mean / meanTotal : 0, zoomable: false };
  });
  compModels.set(`timing:${env}`, { rows, segments, meanTotal, kids: names });
  return compositionPaneHtml(`timing:${env}`, names, phaseColor);
}

/* usage: the same composition view over an episode's tokens, input beside output */
function tokensPaneHtml(idx, env) {
  const series = state.metrics.evalSeries || {};
  if (!series.input_tokens && !series.output_tokens) return "";
  const rows = idx
    .map((i) => {
      const input = series.input_tokens?.[i] ?? 0, output = series.output_tokens?.[i] ?? 0;
      if (!input && !output) return null;
      return { i, line: series.line?.[i], err: series.ok?.[i] === false, timeout: series.timeout?.[i] === true, total: input + output, parts: [{ name: "input", v: input }, { name: "output", v: output }] };
    })
    .filter(Boolean)
    .sort((a, b) => b.total - a.total);
  if (!rows.length) return "";
  const meanTotal = rows.reduce((a, r) => a + r.total, 0) / rows.length;
  const segments = ["input", "output"].map((name, k) => {
    const stats = distStats(rows.map((r) => r.parts[k].v));
    return { name, path: null, stats, share: meanTotal ? stats.mean / meanTotal : 0, zoomable: false };
  });
  compModels.set(`tokens:${env}`, { rows, segments, meanTotal, kids: ["input", "output"] });
  return compositionPaneHtml(`tokens:${env}`, ["input", "output"], (n) => TOKEN_COLORS[n]);
}

const TM_MAX_STRIPS = 40;

const COMP_KINDS = {
  timing: { fmt: fmtDuration, time: true, color: phaseColor },
  tokens: { fmt: (v) => fmtCompact(Math.round(v)), time: false, color: (n) => TOKEN_COLORS[n] || "#3a3a3a" },
};

function drawTiming() {
  for (const pane of document.querySelectorAll("#overview-body .comp-pane")) {
    const kind = pane.dataset.model.split(":")[0];
    drawComposition(pane, compModels.get(pane.dataset.model), { kind, ...COMP_KINDS[kind] });
  }
}

/* an icicle of the mean composition above one strip per episode; every segment
   carries its part's name so a hover can light one part up across the pane */
function drawComposition(pane, model, { kind, fmt, time, color }) {
  if (!pane || !model) return;
  const { rows, segments, meanTotal, kids } = model;
  const tip = (html) => paneTips.push(html) - 1;
  const rowTip = (k, v) => `<div class="tip-row"><span>${esc(k)}</span><span>${v}</span></div>`;
  const ice = pane.querySelector(".tm-icicle");
  const W = ice.clientWidth, IH = 36;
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
  const all = state.metrics.allStrips.has(kind);
  host.classList.toggle("scroll", all && rows.length > TM_MAX_STRIPS);
  const step = all ? 1 : Math.max(1, rows.length / TM_MAX_STRIPS);
  const shown = [];
  for (let k = 0; k < rows.length; k += step) shown.push(rows[Math.floor(k)]);
  const SH = 14, GAP = 5, PAD_L = 40, AX = 20;
  const H = shown.length * (SH + GAP) + AX;
  const maxTotal = Math.max(...shown.map((r) => r.total), 1e-9);
  const sx = (v) => (v / maxTotal) * (W - PAD_L - 8);
  // a row's hover shows every part of that episode; a hit rect behind the segments
  // catches the gaps and the label too
  const strips = shown
    .map((r, n) => {
      const y = n * (SH + GAP);
      let sxPos = PAD_L;
      const parts = kids.length ? r.parts : [{ name: segments[0].name, v: r.total }];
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
    })
    .join("");
  const ticks = niceTicks(0, maxTotal, W - PAD_L - 8, (v) => tickLabel(v, fmt), time)
    .map((v) => {
      const tx = (PAD_L + sx(v)).toFixed(1);
      return `<line class="sw-grid" x1="${tx}" x2="${tx}" y1="0" y2="${H - AX}"></line><text class="hax" style="text-anchor:middle" x="${tx}" y="${H - 4}">${esc(tickLabel(v, fmt))}</text>`;
    })
    .join("");
  host.innerHTML =
    `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${ticks}<line class="sw-axis" x1="${PAD_L}" x2="${W}" y1="${H - AX + 0.5}" y2="${H - AX + 0.5}"></line>${strips}</svg>` +
    (rows.length > TM_MAX_STRIPS
      ? `<div class="muted tm-note">${all ? `all ${fmtCompact(rows.length)} episodes` : `${shown.length} of ${fmtCompact(rows.length)} episodes, evenly across the range`}` +
        ` · <span class="tm-more" data-kind="${kind}">${all ? `show ${TM_MAX_STRIPS}` : "show all"}</span></div>`
      : "");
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

function summaryTilesHtml(idx, all, scoreEntries) {
  const series = state.metrics.evalSeries || {};
  const tiles = [];
  const tile = (label, value, tipHtml, opts) => tiles.push(tileHtml(label, value, tipHtml, opts));
  for (const entry of scoreEntries.filter(Boolean)) {
    const rows = entry.rows ?? SWARM_STAT_ROWS.map((k) => [k, entry.fmt(entry.stats[k])]);
    tile(entry.label, entry.headline, `<div class="tip-head">${esc(entry.label)} · ${fmtCompact(entry.stats.n)} tasks</div>${rows.map(([k, v]) => rowTip(k, v)).join("")}`, { cls: " score" });
  }
  // failure rates count every landed episode, the errors filter notwithstanding;
  // the timeout rate reads yellow as soon as any episode timed out
  if (all.length) {
    const errored = all.filter((i) => series.ok?.[i] === false).length;
    const truncated = all.filter((i) => series.truncated?.[i] === true).length;
    const timedOut = all.filter((i) => series.timeout?.[i] === true).length;
    for (const [label, n, what, cls] of [
      ["error rate", errored, "errored", rateClass],
      ["truncation rate", truncated, "truncated", rateClass],
      ["timeout rate", timedOut, "timed out", (rate) => (rate > 0 ? " rate-timeout" : "")],
    ]) {
      const rate = n / all.length;
      tile(label, `${Math.round(rate * 100)}%`, `<div class="tip-head">${esc(label)}</div>${rowTip(what, `${n} of ${all.length} episodes`)}`, { cls: cls(rate) });
    }
  }
  const turns = distStats(idx.map((i) => series.turns?.[i]));
  const branches = distStats(idx.map((i) => series.branches?.[i]));
  if (turns || branches) {
    const block = (name, stats) => (stats ? `<div class="tip-head">${name} · ${fmtCompact(stats.n)} episodes</div>${SWARM_STAT_ROWS.map((k) => rowTip(k, fmtNum(stats[k]))).join("")}` : "");
    tile("mean turns / branches", `${turns ? fmtNum(turns.mean) : "–"}/${branches ? fmtNum(branches.mean) : "–"}`, block("turns", turns) + block("branches", branches));
  }
  const duration = distStats(idx.map((i) => series.duration?.[i]));
  if (duration) tile("mean episode time", fmtDuration(duration.mean), `<div class="tip-head">episode time · ${fmtCompact(duration.n)} episodes</div>${SWARM_STAT_ROWS.map((k) => rowTip(k, fmtDuration(duration[k]))).join("")}`);
  const tok = (v) => fmtCompact(Math.round(v));
  const inTok = distStats(idx.map((i) => series.input_tokens?.[i]));
  const outTok = distStats(idx.map((i) => series.output_tokens?.[i]));
  if (inTok || outTok) {
    const block = (name, stats) => (stats ? `<div class="tip-head">${name} tokens · ${fmtCompact(stats.n)} episodes</div>${SWARM_STAT_ROWS.map((k) => rowTip(k, tok(stats[k]))).join("")}` : "");
    tile("mean in / out tokens", `${inTok ? tok(inTok.mean) : "–"}/${outTok ? tok(outTok.mean) : "–"}`, block("input", inTok) + block("output", outTok));
  }
  // cost is spent whether or not an episode errored, so the total covers every landed one
  const costs = all.map((i) => series.cost?.[i]).filter((v) => typeof v === "number" && isFinite(v));
  if (costs.length) {
    const total = costs.reduce((a, b) => a + b, 0);
    tile("total cost", `$${total.toFixed(2)}`, `<div class="tip-head">cost · ${fmtCompact(costs.length)} episodes</div>${rowTip("total", fmtCost(total))}${rowTip("mean per episode", fmtCost(total / costs.length))}`);
  }
  return tiles.length ? `<div class="stat-grid sum-grid">${tiles.join("")}</div>` : "";
}


function renderEvalPane(body) {
  const f = state.filter;
  const filter = makeFilter(state.metrics.searches.overview.trim());
  swarmRegistry.clear();
  compModels.clear();
  const envs = evalEnvs().filter((env) => !f.env || env === f.env);
  if (!envs.length) {
    body.innerHTML = emptyState("no episodes yet", "metrics appear as episodes land");
    $("#overview-status").textContent = "";
    return;
  }
  let done = 0, live = 0;
  for (const env of envs) {
    // several envs follow one another as blocks; the progress head names each
    let host = body;
    if (envs.length > 1) {
      host = document.createElement("div");
      host.className = "eval-env";
      body.appendChild(host);
    }
    const counts = renderEvalEnv(host, env, filter);
    done += counts.done;
    live += counts.live;
  }
  // the toolbar line reads like the traces tab's
  $("#overview-status").textContent = [...(live ? [`${live} live`] : []), `${fmtCompact(done)} completed episode${done === 1 ? "" : "s"}`].join(" · ");
  drawSwarms();
  drawTiming();
}

/* one env's block: its progress, summary tiles and the distributions of everything
   its episodes carry */
function renderEvalEnv(body, env, filter) {
  const series = state.metrics.evalSeries || {};
  const all = evalIndices(env);
  const live = (state.traces.live || []).filter((r) => r.env === env);
  body.insertAdjacentHTML("beforeend", evalProgressHtml(env, all, live));
  // the outcome filter picks the episodes the distributions read; errored ones read red
  const idx = all.filter((i) => (series.ok?.[i] === false ? state.filter.outcome.error : state.filter.outcome.ok));
  const episodeEntry = (key, label, fmt, opts) =>
    swarmEntry(
      `${env}|${key}`,
      label,
      idx.map((i) => ({
        v: series[key]?.[i],
        line: series.line?.[i],
        reward: series.reward?.[i],
        err: series.ok?.[i] === false,
        timeout: series.timeout?.[i] === true,
      })),
      fmt,
      opts
    );
  const keyed = (prefix, fmt) =>
    Object.keys(series)
      .filter((k) => k.startsWith(prefix) && (!filter || filter.test(k)))
      .sort()
      .map((k) => episodeEntry(k, k.slice(prefix.length), fmt));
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
  const scores = evalScoreEntries(idx, filter, env);
  const summary = summaryTilesHtml(idx, all, scores);
  if (summary) {
    evalSection("summary", summary);
    shown += 1;
  }
  shown += section("env metrics", [...keyed("rewards/", fmtReward), ...keyed("metrics/", fmtNum)]);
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

$("#overview-body").addEventListener("mousemove", (e) => {
  const tip = $("#swarm-tip");
  const timed = e.target.closest("[data-tip]");
  const pane = e.target.closest(".comp-pane");
  const rowEl = e.target.closest("[data-row]");
  const part = rowEl ? null : e.target.closest("[data-part]");
  document.querySelectorAll("#overview-body .comp-pane").forEach((p) => {
    if (p === pane && rowEl) highlightRow(p, rowEl.dataset.row);
    else highlightPart(p, p === pane && part ? part.dataset.part : null);
  });
  const svg = e.target.closest(".swarm");
  const entry = svg && swarmRegistry.get(svg.closest(".swarm-card")?.dataset.key);
  if (!entry && !timed) {
    tip.hidden = true;
    return;
  }
  if (timed) tip.innerHTML = paneTips[+timed.dataset.tip] ?? "";
  else {
    const dot = e.target.closest("circle");
    tip.innerHTML = swarmTipHtml(entry, dot ? entry.points[+dot.dataset.i] : null);
  }
  tip.hidden = false;
  const host = $("#tab-overview").getBoundingClientRect();
  const left = Math.min(e.clientX - host.left + 12, host.width - tip.offsetWidth - 8);
  tip.style.left = `${Math.max(4, left)}px`;
  tip.style.top = `${e.clientY - host.top + 14}px`;
});
$("#overview-body").addEventListener("mouseleave", () => {
  $("#swarm-tip").hidden = true;
  document.querySelectorAll("#overview-body .comp-pane").forEach((p) => highlightPart(p, null));
});

$("#overview-body").addEventListener("click", (e) => {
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
    const line = entry?.points[+dot.dataset.i]?.line;
    if (line != null) openEpisode(line);
    return;
  }
  const cell = e.target.closest(".ep-cell[data-line], .ep-cell[data-live], .ep-cell[data-step]");
  if (!cell) return;
  if (cell.dataset.live) openLiveTrace(cell.dataset.live);
  else if (cell.dataset.step) openStep(+cell.dataset.step);
  else openEpisode(+cell.dataset.line);
});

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

/* split panels fan a regex out into one card per matched key */
function splitPanelKeys(panel) {
  const keys = new Set(compareStores().flatMap(({store}) => keysMatching(panel.regex, store)));
  return [...keys].filter(key => !activeFilter || activeFilter.test(key)).sort();
}

// Only displayed columns need a point map and a read cursor.
function columnPoints(column, run, key) {
  return column.points ??= Object.assign(new Map(), {slot: column.slot, run, key, cursor: 0});
}

function resolvePanel(panel) {
  const series = [];
  for (const { run, store } of compareStores()) {
    let keys;
    if (panel.metric) keys = store.byKey.has(panel.metric) ? [panel.metric] : [];
    else if (panel.metrics) keys = panel.metrics.filter((k) => store.byKey.has(k));
    else keys = keysMatching(panel.regex, store);
    if (activeFilter) keys = keys.filter((k) => activeFilter.test(k));
    for (const key of keys)
      for (const column of store.byKey.get(key)) {
        const points = columnPoints(column, run, key);
        series.push({ key, producer: column.producer, points, run, time: store.timeKeys.has(key), window: store.windowKeys.has(key) });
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
  const suffix = key.split("/").at(-1);
  return STAT_SUFFIXES.has(suffix) ? suffix : null;
}

function familyOf(key) {
  return statOf(key) ? key.split("/").slice(0, -1).join("/") : key;
}

function panelGroups(seriesList) {
  const groups = new Map();
  for (const s of seriesList) {
    const groupKey = `${s.run}|${familyOf(s.key)}`;
    if (!groups.has(groupKey)) groups.set(groupKey, { run: s.run, strands: new Map() });
    const group = groups.get(groupKey);
    const producer = s.producer ?? "";
    if (!group.strands.has(producer)) group.strands.set(producer, []);
    group.strands.get(producer).push(s);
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

function singletonPoints(series, color) {
  return {
    show: () => series.points.size === 1,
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
  groups.forEach((g, gi) => g.strands.forEach((strand) => mains.push({ strand, color: colors[gi] })));
  const labels = seriesLabels(mains.map((m) => m.strand.main));
  const cols = []; // parallel to uPlot series[1..]: {s, role: ghost|main|aux}
  const uSeries = [{ label: timeAxis ? "time" : entry.series.every((s) => s.window) ? "rollout window" : "step" }];
  const bands = [];
  const meta = [];
  let mainIdx = 0;
  for (const [gi, group] of groups.entries()) {
    const color = colors[gi];
    for (const [si, strand] of group.strands.entries()) {
      cols.push({ s: strand.main, role: "ghost" });
      uSeries.push({ stroke: hexToRgba(color, 0.25), width: 1, spanGaps: true, points: { show: false } });
      cols.push({ s: strand.main, role: "main" });
      uSeries.push({
        label: labels[mainIdx] || "value",
        stroke: color,
        width: 1.25,
        dash: si > 0 ? [6, 4] : undefined,
        spanGaps: true,
        points: singletonPoints(strand.main, color),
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
          points: singletonPoints(s, auxColor),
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

function layoutData(layout) {
  const stepSet = new Set();
  for (const c of layout.cols) for (const step of c.s.points.keys()) stepSet.add(step);
  const steps = [...stepSet].sort((a, b) => a - b);
  const window = state.metrics.smooth;
  const out = [steps];
  for (const c of layout.cols) {
    const raw = steps.map((st) => c.s.points.get(st) ?? null);
    if (c.role === "ghost") out.push(window > 1 ? raw : raw.map(() => null));
    else out.push(rollingMean(raw, window));
  }
  return out;
}

function seriesLabels(series) {
  const comparing = state.compare.runs.length > 0;
  if (series.length === 1 && !comparing) return [""];
  const keyParts = series.map((s) => s.key.split("/"));
  let start = 0;
  while (keyParts.every((p) => p.length > start + 1 && p[start] === keyParts[0][start])) start++;
  return series.map((s, i) => {
    const tail = keyParts[i].slice(start).join("/");
    const dupKey = series.some((o, j) => j !== i && o.key === s.key && o.run === s.run);
    const label = dupKey ? `${tail} (${s.producer})` : tail;
    if (!comparing) return label;
    const runName = s.run.length > 24 ? `${s.run.slice(0, 22)}…` : s.run;
    const multiKey = series.some((o) => o.key !== s.key);
    return multiKey ? `${runName} · ${label}` : runName;
  });
}


function rollingMean(values, window) {
  if (window <= 1) return values;
  const out = new Array(values.length);
  const inWindow = []; // non-null {i, v} pairs, head-trimmed as the window slides
  let head = 0;
  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (v != null) {
      inWindow.push({ i, v });
      sum += v;
    }
    while (head < inWindow.length && inWindow[head].i <= i - window) {
      sum -= inWindow[head].v;
      head++;
    }
    out[i] = v == null ? null : sum / (inWindow.length - head);
  }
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
        u.over.addEventListener("mouseleave", () => {
          tip.style.display = "none";
          for (const dot of dots) dot.style.display = "none";
        });
      },
      setCursor: (u) => {
        const { left, idx } = u.cursor;
        if (idx == null || left == null || left < 0) {
          tip.style.display = "none";
          for (const dot of dots) dot.style.display = "none";
          return;
        }
        const x = u.data[0][idx];
        let rows = `<div class="u-tip-x">${timeAxis ? fmtTickDur(x) : `${axisLabel} ${x}`}</div>`;
        let any = false;
        meta.forEach((m) => {
          const v = u.data[m.dataIdx][idx]; // the strand's main (smoothed) series
          if (v == null) return;
          any = true;
          const lo = m.lo ? u.data[m.lo.dataIdx][idx] : null;
          const hi = m.hi ? u.data[m.hi.dataIdx][idx] : null;
          const row = (swatch, label, value) =>
            `<div class="u-tip-row"><span class="sw${swatch ? "" : " sw-band"}" style="${
              swatch ? `background:${m.color}` : `border-color:${m.color}`
            }"></span>` +
            `${label ? `<span class="u-tip-l">${esc(label)}</span>` : ""}<span class="u-tip-v">${fmtNum(value)}</span></div>`;
          if (lo != null && hi != null) {
            // banded: three lines, hi over mean over lo
            rows += row(false, m.hi.stat, hi);
            rows += row(true, meta.length > 1 ? m.label : m.stat, v);
            rows += row(false, m.lo.stat, lo);
          } else {
            rows += row(true, meta.length > 1 ? m.label : "", v);
          }
        });
        if (!any) {
          tip.style.display = "none";
          return;
        }
        tip.innerHTML = rows;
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

function makeChart(el, layout, width, timeAxis = false) {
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
      cursor: { points: { show: false }, drag: { x: true, y: false } },
      scales: { x: { time: false } },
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

function mountChart(entry) {
  if (entry.u) return;
  const plotEl = document.createElement("div");
  entry.card.appendChild(plotEl);
  const timeAxis = entry.series.every((s) => s.time);
  entry.layout = buildChartLayout(entry, timeAxis);
  entry.u = makeChart(plotEl, entry.layout, chartWidth(entry.card), timeAxis);
  updateChart(entry);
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

function renderPanelCard(grid, panel, lazy = false) {
  const series = resolvePanel(panel);
  if (!series.length && (panel.regex || panel.metrics || activeFilter)) return; // no matches (yet)
  const card = document.createElement("div");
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
    `<div class="chart-head" draggable="true"><div class="chart-title" title="${esc(title)}">${esc(label)}</div>${info}<div class="chart-last"></div></div>` +
    `<div class="rz rz-e" data-rz="x"></div><div class="rz rz-s" data-rz="y"></div>` +
    `<div class="rz rz-se" data-rz="xy" title="drag to resize all panes"></div>`;
  grid.appendChild(card);
  const head = card.querySelector(".chart-head");
  head.addEventListener("dragstart", (e) => {
    dragCard = card;
    e.dataTransfer.effectAllowed = "move";
    card.classList.add("dragging");
  });
  head.addEventListener("dragend", () => {
    card.classList.remove("dragging");
    persistPaneOrder(card.parentElement);
    dragCard = null;
  });
  const entry = { card, u: null, series };
  state.metrics.charts.push(entry);
  if (!series.length) {
    const empty = document.createElement("div");
    empty.className = "chart-empty";
    empty.style.height = `${chartHeight()}px`;
    empty.textContent = "no data yet";
    card.append(empty);
    return;
  }
  if (lazy || state.metrics.charts.filter(c => c.u).length >= 5) {
    card.style.minHeight = `${chartHeight() + 40}px`;
    card.__entry = entry;
    lazyObserver.observe(card);
  } else {
    mountChart(entry);
  }
}

function paneOrderKey(sectionName) {
  return `${metricsMode()}:${sectionName ?? ""}`;
}

function persistPaneOrder(grid) {
  const sectionName = grid?.closest(".section")?.dataset?.name;
  if (!sectionName) return;
  state.metrics.paneOrder[paneOrderKey(sectionName)] = [...grid.querySelectorAll(".chart-card")].map(
    (c) => c.dataset.title
  );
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

function updateChart(entry) {
  if (!entry.u) return;
  entry.u.setData(layoutData(entry.layout));
  const last = entry.series[0]?.points;
  if (last?.size) {
    let maxX = -Infinity;
    for (const x of last.keys()) if (x > maxX) maxX = x;
    entry.card.querySelector(".chart-last").textContent = fmtNum(last.get(maxX));
  }
}

function updateCharts(touched = null) {
  for (const entry of state.metrics.charts) {
    if (touched && !entry.series.some((s) => touched.has(s.key))) continue;
    updateChart(entry);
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

/* all-mode: fully recursive sections along family path segments (train → agg →
   all → agent → …). Every logged key gets its own pane — stats are never
   overlaid, so min/p10/median/... show as raw separate plots. */
/* one section per path prefix: the keys right under it are its panes, the deeper
   ones nest as sections of their own */
function renderKeyTree(parent, name, keys, depth) {
  const part = Object.assign(document.createElement("div"), { className: "metric-part", count: keys.length });
  part.classList.toggle("closed", !activeFilter && state.metrics.collapsedSections.has(name));
  part.dataset.name = name;
  part.indent = Math.max(0, depth - 1) * 14;
  part.keys = depth ? [] : keys;
  lazyObserver.observe(parent.appendChild(part));
  if (!depth) return;
  const children = new Map();
  for (const key of keys) {
    const segments = key.split("/");
    // a bare key (no path) is a pane of its own top-level section
    if (segments.length <= depth + 1) part.keys.push(key);
    else {
      const segment = segments[depth];
      if (!children.has(segment)) children.set(segment, []);
      children.get(segment).push(key);
    }
  }
  if (!children.size) return;
  const div = parent.appendChild(document.createElement("div"));
  div.className = "metric-children";
  for (const [segment, childKeys] of children) renderKeyTree(div, `${name}/${segment}`, childKeys, depth + 1);
}

function renderMetricsBody() {
  const m = state.metrics;
  for (const entry of m.charts) entry.u?.destroy();
  m.charts = [];
  m.tiles = new Set();
  m.dirty = false;
  m.refresh ||= state.tab === "overview";
  if (!isChartTab()) {
    m.renderedKeys = -1; // nothing on screen: the next chart tab renders afresh
    return;
  }
  m.renderedKeys = m.byKey.size;
  const view = chartView();
  const body = $(view.body);
  // a re-render (new episodes, new keys) keeps the reader where they were
  const scrollTop = body.scrollTop;
  for (const other of chartBodies()) other.innerHTML = ""; // the other tab's panes lost their charts above
  paneTips = [];
  lazyObserver?.disconnect();
  lazyObserver = new IntersectionObserver(
    (entries, observer) => {
      if (observer !== lazyObserver) return;
      for (const en of entries) {
        const part = en.target, c = part.__entry;
        if (!part.isConnected) continue;
        if (!c && en.isIntersecting) {
          const name = part.dataset.name;
          const {div, grid} = addSection(part, name, part.count, part.indent ? name.split("/").pop() : name);
          div.open = !part.classList.contains("closed");
          for (const key of part.keys) renderPanelCard(grid, {metric: key}, true);
          if (part.keys.length) applyPaneOrder(grid);
          else grid.remove();
        } else if (!c && part.firstChild) {
          for (const card of part.querySelectorAll(".chart-card")) {
            observer.unobserve(card);
            card.__entry?.u?.destroy();
          }
          m.charts = m.charts.filter(c => !part.contains(c.card));
          part.replaceChildren();
        } else if (en.isIntersecting) mountChart(c);
        else if (c?.u) {
          c.u.root.parentElement.remove();
          c.u.destroy();
          c.u = null;
          m.refresh ||= !m.charts.some(chart => chart.u);
        }
      }
      m.refresh ||= entries.some(en => en.isIntersecting && en.target.__entry);
      if (m.refresh && !m.fetching && rowsChartHere()) fetchMetrics();
    },
    { root: body, rootMargin: "120px" }
  );
  if (state.tab === "overview" && state.meta?.type === "eval") {
    renderEvalPane(body);
    body.scrollTop = scrollTop;
    return;
  }
  activeFilter = makeFilter(m.searches[state.tab].trim());
  if (!state.meta?.has_metrics && !m.byKey.size) {
    body.innerHTML = emptyState("no metrics yet");
    $(view.status).textContent = "";
    return;
  }
  if (view.mode === "overview") {
    $(view.status).textContent = "";
    const f = state.filter;
    if (!activeFilter) body.insertAdjacentHTML("beforeend", `<div class="ov-head">${trainProgressHtml() + trainTilesHtml()}</div>`);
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
    if (!m.fetching) queueMicrotask(fetchMetrics);
    if (activeFilter && !body.children.length)
      body.innerHTML = emptyState("no keys match", "no overview panels match the filter");
    body.scrollTop = scrollTop;
    return;
  }
  // all: one pane per key - flat lists a section per parent path, nested walks
  // the path segments as a tree of sections
  const keys = [...m.byKey.keys()].filter((key) => !activeFilter || activeFilter.test(key)).sort();
  $(view.status).textContent = activeFilter ? `${keys.length} / ${m.byKey.size} keys` : "";
  if (!keys.length) {
    body.innerHTML = emptyState("no keys match", `0 of ${m.byKey.size} keys match the filter`);
    return;
  }
  const bySegment = (keys, at) => {
    const groups = new Map();
    for (const key of keys) {
      const segments = key.split("/");
      const group = at(segments);
      if (!groups.has(group)) groups.set(group, []);
      groups.get(group).push(key);
    }
    return groups;
  };
  if (m.allLayout === "flat") {
    // a bare key with no path is its own section
    const sections = [...bySegment(keys, (segments) => segments.slice(0, -1).join("/") || segments[0])].sort(([a], [b]) => a.localeCompare(b));
    for (const [parent, group] of sections) renderKeyTree(body, parent, group, 0);
  } else {
    for (const [group, groupKeys] of bySegment(keys, (segments) => segments[0])) renderKeyTree(body, group, groupKeys, 1);
  }
  resizeCharts();
}

/* the latest value of a key with the first logged one as the base to read its change from */
function keyTrend(key) {
  const producers = state.metrics.byKey.get(key);
  if (!producers?.length) return null;
  const points = columnPoints(producers[0], state.run, key);
  state.metrics.tiles.add(points);
  if (!points.size) return null;
  let minX = Infinity, maxX = -Infinity;
  for (const x of points.keys()) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
  }
  return { key, x: maxX, v: points.get(maxX), baseX: minX, base: points.get(minX) };
}

function keysMatching(regex, store = state.metrics) {
  if (store.matches?.has(regex)) return store.matches.get(regex);
  const re = new RegExp(`^(?:${regex})$`);
  const keys = [...store.byKey.keys()].filter(k => re.test(k)).sort();
  store.matches?.set(regex, keys);
  return keys;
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
  const done = Array.from({ length: shown ?? 0 }, (_, i) => ({ attrs: `data-step="${i + 1}" title="step ${i + 1} · click for its batch"` }));
  return progressHtml(blockBarHtml(done, [], total), shown ?? 0, total);
}

/* the headline tiles of a training run: the scores the filter keeps (reward per train
   env, avg@k per eval env, each against its base value), the failure rates of the
   shown scope, and the run's pace: the step time, or for SFT the samples and tokens processed, throughput and MFU */
function trainTilesHtml() {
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
  return tiles.length ? `<div class="eval-sec"><div class="eval-sec-title">summary</div><div class="stat-grid sum-grid">${tiles.join("")}</div></div>` : "";
}

/* new rows for known keys only redraw the charts; the step bar and tiles read the
   latest values, so they are rebuilt on their own (their hover cards join paneTips) */
function updateTrainHead() {
  const head = document.querySelector("#overview-body .ov-head");
  if (!head) return;
  head.tipStart ??= paneTips.length;
  paneTips.length = head.tipStart;
  head.innerHTML = trainProgressHtml() + trainTilesHtml();
}

/* a step cell on the overview opens the batch shipped at that step */
async function openStep(step) {
  const t = state.traces;
  t.mode = "step";
  t.step = step;
  t.bin = null;
  savePrefs();
  await activateTab("traces", true);
  if (t.loaded && !state.live) await refreshTraces();
}

async function initMetrics() {
  state.metrics.loaded = true;
  await fetchMetrics();
  if (state.metrics.renderedKeys < 0) renderMetricsBody();
}

/* ----------------------------------------------------------------- config */


/* config artifacts are fetched once per attempt, so format changes never wait
   on the network */
async function fetchConfigText(file) {
  const cache = state.config.cache;
  const key = `${state.config.attempt}:${file}`;
  if (cache.has(key)) return cache.get(key);
  const data = await api(
    `/api/runs/${encodeURIComponent(state.run)}/config?file=${encodeURIComponent(file)}` +
    `&attempt=${encodeURIComponent(state.config.attempt)}`
  );
  let text = data.content;
  try {
    if (file !== "resolved") text = JSON.stringify(JSON.parse(text), null, 2);
  } catch {
    /* show raw content if not valid JSON */
  }
  cache.set(key, text);
  return text;
}

async function loadConfig() {
  state.config.text = await fetchConfigText(state.config.file);
  applyConfigSearch();
}

/* prune the config to matching subtrees: a matching key keeps its whole
   subtree, a nested match keeps its ancestors for context */
function pruneConfig(node, re) {
  if (typeof node !== "object" || node === null) {
    return re.test(String(node)) ? node : undefined;
  }
  if (Array.isArray(node)) {
    const kept = node.map((v) => pruneConfig(v, re)).filter((v) => v !== undefined);
    return kept.length ? kept : undefined;
  }
  const out = {};
  for (const [key, value] of Object.entries(node)) {
    if (re.test(key)) {
      out[key] = value;
      continue;
    }
    const kept = pruneConfig(value, re);
    if (kept !== undefined) out[key] = kept;
  }
  return Object.keys(out).length ? out : undefined;
}

/* collapsible JSON tree: object/array lines fold on click */
function jsonLeafHtml(value) {
  if (typeof value === "string") return `<span class="j-str">${esc(JSON.stringify(value))}</span>`;
  if (typeof value === "number") return `<span class="j-num">${value}</span>`;
  return `<span class="j-lit">${value === null ? "null" : value}</span>`;
}

function renderJsonNode(key, value, indent, isLast) {
  const pad = "  ".repeat(indent);
  const keyHtml = key != null ? `<span class="j-key">${esc(JSON.stringify(key))}</span><span class="j-punc">: </span>` : "";
  const comma = isLast ? "" : ",";
  if (value !== null && typeof value === "object") {
    const isArray = Array.isArray(value);
    const entries = isArray ? value.map((v) => [null, v]) : Object.entries(value);
    const close = isArray ? "]" : "}";
    if (!entries.length)
      return `<div class="j-line">${pad}${keyHtml}<span class="j-punc">${isArray ? "[]" : "{}"}${comma}</span></div>`;
    const children = entries
      .map(([k, v], i) => renderJsonNode(k, v, indent + 1, i === entries.length - 1))
      .join("");
    return (
      `<details class="j-fold" open><summary class="j-line">${pad}${keyHtml}<span class="j-punc">${isArray ? "[" : "{"}</span>` +
      `<span class="j-ellip"> … ${entries.length} <span class="j-punc">${close}${comma}</span></span></summary>` +
      children +
      `<div class="j-line">${pad}<span class="j-punc">${close}${comma}</span></div></details>`
    );
  }
  return `<div class="j-line">${pad}${keyHtml}${jsonLeafHtml(value)}<span class="j-punc">${comma}</span></div>`;
}

/* minimal TOML highlighting in the same palette as the JSON tree */
function tomlValueHtml(value) {
  const re = /("(?:[^"\\]|\\.)*"|'[^']*')|(#.*$)|(\btrue\b|\bfalse\b)|(-?\b\d[\d_]*(?:\.[\d_]+)?(?:[eE][+-]?\d+)?\b)/g;
  let out = "";
  let last = 0;
  let m;
  while ((m = re.exec(value))) {
    out += esc(value.slice(last, m.index));
    const cls = m[1] ? "j-str" : m[2] ? "j-punc" : m[3] ? "j-lit" : "j-num";
    out += `<span class="${cls}">${esc(m[0])}</span>`;
    last = m.index + m[0].length;
  }
  return out + esc(value.slice(last));
}

function tomlLineHtml(line) {
  if (/^\s*#/.test(line)) return `<span class="j-punc">${esc(line)}</span>`;
  if (/^\s*\[/.test(line)) return `<span class="t-section">${esc(line)}</span>`;
  const kv = line.match(/^(\s*[\w."'-]+\s*)=([\s\S]*)$/);
  if (kv) return `<span class="j-key">${esc(kv[1])}</span><span class="j-punc">=</span>${tomlValueHtml(kv[2])}`;
  return tomlValueHtml(line);
}

function renderToml(text) {
  return text
    .split("\n")
    .map((line) => `<div class="t-line">${tomlLineHtml(line)}</div>`)
    .join("");
}

/* filter the config to matched subtrees, render the collapsible tree, then
   mark every hit by walking text nodes (keeps syntax spans intact) */
function applyConfigSearch() {
  const view = $("#config-view");
  const query = $("#config-search").value.trim();
  const hitsEl = $("#config-hits");
  hitsEl.textContent = "";
  let parsed;
  try {
    parsed = JSON.parse(state.config.text ?? "");
  } catch {
    parsed = undefined; // not valid JSON: plain highlighted text, no folding
  }
  if (!query) {
    if (parsed !== undefined) view.innerHTML = renderJsonNode(null, parsed, 0, true);
    else view.innerHTML = renderToml(state.config.text ?? "");
    return;
  }
  let re;
  try {
    re = new RegExp(query, "gi");
  } catch {
    re = new RegExp(escRe(query), "gi");
  }
  const test = (line) => {
    re.lastIndex = 0;
    return re.test(line);
  };
  const noHits = () => {
    view.innerHTML = emptyState("no hits", "nothing in this config matches the filter");
    hitsEl.textContent = "no hits";
  };
  if (parsed !== undefined) {
    const pruned = pruneConfig(parsed, new RegExp(re.source, "i"));
    if (pruned === undefined) return noHits();
    view.innerHTML = renderJsonNode(null, pruned, 0, true);
  } else {
    // TOML (launch config): a matching line keeps itself (plus its [section]
    // header for context); a matching [section] header keeps the whole section
    const lines = (state.config.text ?? "").split("\n");
    const kept = [];
    let header = null;
    let headerKept = false;
    let sectionMatched = false;
    for (const line of lines) {
      if (/^\s*\[/.test(line)) {
        header = line;
        headerKept = false;
        sectionMatched = test(line);
        if (sectionMatched) {
          kept.push(line);
          headerKept = true;
        }
        continue;
      }
      if (sectionMatched || test(line)) {
        if (header !== null && !headerKept) {
          kept.push(header);
          headerKept = true;
        }
        kept.push(line);
      }
    }
    if (!kept.length) return noHits();
    view.innerHTML = renderToml(kept.join("\n"));
  }
  const walker = document.createTreeWalker(view, NodeFilter.SHOW_TEXT);
  const nodes = [];
  while (walker.nextNode()) nodes.push(walker.currentNode);
  let hits = 0;
  for (const node of nodes) {
    const text = node.nodeValue;
    re.lastIndex = 0;
    if (!re.test(text)) continue;
    re.lastIndex = 0;
    const frag = document.createDocumentFragment();
    let last = 0;
    let match;
    while ((match = re.exec(text))) {
      if (match[0] === "") {
        re.lastIndex++;
        continue;
      }
      frag.append(text.slice(last, match.index));
      const mark = document.createElement("mark");
      mark.className = "hit";
      mark.textContent = match[0];
      frag.append(mark);
      hits++;
      last = match.index + match[0].length;
    }
    frag.append(text.slice(last));
    node.replaceWith(frag);
  }
  hitsEl.textContent = hits ? `${hits} hit${hits === 1 ? "" : "s"}` : "no hits";
  view.querySelector("mark.hit")?.scrollIntoView({ block: "center" });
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
  $("#config-attempt-select").innerHTML =
    `<option value="latest" ${config.attempt === "latest" ? "selected" : ""}>${latest}</option>` +
    config.attempts
      .map((a) => `<option value="${a}" ${String(a) === String(config.attempt) ? "selected" : ""}>attempt ${a}</option>`)
      .join("");
  syncDressedSelects();
}

function renderConfigCommand() {
  const command = state.config.commandText.trimEnd();
  $("#config-command").classList.toggle("empty", !command);
  $("#config-command-text").textContent = command || "command unavailable for this attempt";
  $("#config-command-copy").disabled = !command;
}

async function loadConfigAttempt() {
  const data = await api(
    `/api/runs/${encodeURIComponent(state.run)}/configs?attempt=${encodeURIComponent(state.config.attempt)}`
  );
  state.config.latestAttempt = state.config.attempt === "latest" ? data.attempt : state.config.latestAttempt;
  state.config.attempts = data.attempts;
  state.config.files = data.files;
  renderConfigAttempts();
  const commandFile = configFileFor("command");
  const current = configFileFor(state.config.fmt) || configFileFor("toml") || configFileFor("json");
  const command = commandFile ? fetchConfigText(commandFile) : "";
  [state.config.commandText] = await Promise.all([command, current && fetchConfigText(current)]);
  renderConfigCommand();
  if (!configFileFor("toml") && !configFileFor("json")) {
    renderConfigFormat();
    $("#config-view").innerHTML = emptyState("no configs", "this attempt has no config files");
    return;
  }
  if (!configFileFor(state.config.fmt)) {
    state.config.fmt = ["toml", "json"].find((fmt) => configFileFor(fmt));
  }
  state.config.file = configFileFor(state.config.fmt);
  renderConfigFormat();
  await loadConfig();
  for (const fmt of ["toml", "json"]) {
    const file = configFileFor(fmt);
    if (file && file !== state.config.file) fetchConfigText(file);
  }
}

async function initConfig() {
  state.config.loaded = true;
  await loadConfigAttempt();
}

/* ------------------------------------------------------------------- logs */

const ANSI_RE = /\x1b\[[0-9;]*m/g;
const TEE_RE = /^\[[A-Za-z]+\d*\]:\s?/;
const LEVEL_RANK = { DEBUG: 0, INFO: 1, SUCCESS: 1, WARNING: 2, ERROR: 3, CRITICAL: 3 };
const TAIL_BYTES = 262144;

function ansiToHtml(raw) {
  let out = "", bold = false, dim = false, fg = null, idx = 0, match;
  const re = /\x1b\[([0-9;]*)m/g;
  const flush = (text) => {
    if (!text) return;
    const cls = [bold && "a-bold", dim && "a-dim", fg && `fg${fg}`].filter(Boolean).join(" ");
    out += cls ? `<span class="${cls}">${esc(text)}</span>` : esc(text);
  };
  while ((match = re.exec(raw))) {
    flush(raw.slice(idx, match.index));
    idx = re.lastIndex;
    for (const code of (match[1] || "0").split(";").map(Number)) {
      if (code === 0) { bold = dim = false; fg = null; }
      else if (code === 1) bold = true;
      else if (code === 2) dim = true;
      else if (code === 22) bold = dim = false;
      else if ((code >= 30 && code <= 37) || (code >= 90 && code <= 97)) fg = code;
      else if (code === 39) fg = null;
    }
  }
  flush(raw.slice(idx));
  return out;
}

const logDecoder = new TextDecoder("utf-8", {ignoreBOM: true});
const logChunks = new Map();
function logText({bytes, index}) {
  if (!logChunks.size) queueMicrotask(() => logChunks.clear());
  else if (logChunks.size > 32) logChunks.clear();
  if (!logChunks.has(bytes)) logChunks.set(bytes, logDecoder.decode(bytes).split("\n"));
  return logChunks.get(bytes)[index].replace(TEE_RE, "");
}

function parseLines(text, file) {
  const entries = [];
  const rows = text.split("\n");
  let bytes;
  for (const [i, rawLine] of rows.entries()) {
    if (i % 512 === 0) bytes = new TextEncoder().encode(rows.slice(i, i + 512).join("\n"));
    if (rawLine === "") continue;
    const plain = rawLine.replace(TEE_RE, "").replace(ANSI_RE, "");
    const timeMatch = plain.match(/^(?:\d{4}-\d{2}-\d{2} )?(\d\d):(\d\d):(\d\d)\b/);
    const levelMatch = plain.match(/^(?:\d{4}-\d{2}-\d{2} )?\d\d:\d\d:\d\d\s+(DEBUG|INFO|SUCCESS|WARNING|ERROR|CRITICAL)\b/);
    entries.push({
      rawTime: timeMatch ? +timeMatch[1] * 3600 + +timeMatch[2] * 60 + +timeMatch[3] : null,
      ownLevel: levelMatch ? levelMatch[1] : null,
      router: plain.includes("vllm_router_rs"),
      bytes, index: i % 512,
      component: file.component,
      gseq: state.logs.gseq++,
      t: 0,
      level: null,
    });
  }
  return entries;
}

function retime(buffer, from = 0) {
  const s = from > 0 && buffer.tstate ? buffer.tstate : { lastSec: null, dayOffset: 0, lastLevel: null };
  for (let i = from; i < buffer.lines.length; i++) {
    const line = buffer.lines[i];
    if (line.rawTime != null) {
      if (s.lastSec != null && line.rawTime < s.lastSec - 12 * 3600) s.dayOffset++;
      s.lastSec = line.rawTime;
    }
    line.t = s.dayOffset * 86400 + (line.rawTime ?? s.lastSec ?? 0);
    if (line.ownLevel) s.lastLevel = line.ownLevel;
    line.level = line.ownLevel ?? s.lastLevel; // continuation lines (tracebacks, noise) inherit
  }
  buffer.tstate = s;
}

async function fetchLogChunk(file, params) {
  const qs = new URLSearchParams({ file: file.id, ...params });
  return api(`/api/runs/${encodeURIComponent(state.run)}/log?${qs}`);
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
  const envs = new Map();
  for (const f of state.logs.files || [])
    if (f.component.startsWith("env:") && !envs.has(f.component))
      envs.set(f.component, { comp: f.component, title: f.label ?? f.component.slice(4), env: true, match: (g) => g.component === f.component });
  return [...BASE_LOG_PANES, ...envs.values()];
}

function paneEnabled(pane) {
  const components = state.logs.components;
  if (components) return components.has(pane.comp);
  return !pane.env; // per-env panes are opt-in
}

function paneFiles(pane) {
  return state.logs.files.filter(pane.match);
}

function paneSelectedIds(pane) {
  if (pane.merged) return paneFiles(pane).map((f) => f.id);
  const id = state.logs.paneFile[pane.comp];
  if (pane.comp === "infer" && id === "__router__") {
    // virtual selection: router lines live inside the single-node inference.log
    const master = paneFiles(pane).find((f) => f.master);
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
  return logPanes().filter((p) => paneFiles(p).length && paneEnabled(p));
}

function renderLogCompMenu() {
  const available = logPanes().filter((p) => paneFiles(p).length);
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
  for (const stream of container.querySelectorAll(".log-pane-stream")) stream.observer?.disconnect();
  container.innerHTML = "";
  const panes = enabledPanes();
  // pick default files for every enabled component (used by both views)
  for (const pane of panes) {
    const files = paneFiles(pane);
    const isVirtual = pane.comp === "infer" && logs.paneFile[pane.comp] === "__router__";
    if (!pane.merged && !isVirtual && !files.some((f) => f.id === logs.paneFile[pane.comp]))
      logs.paneFile[pane.comp] = (files.find((f) => f.master) ?? files[0]).id;
  }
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
      `<div class="log-pane-head"><span class="lp-title">${panes.map((p) => p.title).join(" \u00b7 ")}</span>` +
      `<span class="lp-count"></span><div class="spacer"></div></div>` +
      `<div class="log-pane-stream"></div>`;
    container.appendChild(el);
    return;
  }
  container.classList.toggle("maxed", !!logs.maximized);
  for (const pane of panes) {
    const files = paneFiles(pane);
    const el = document.createElement("div");
    el.className = `log-pane${logs.maximized === pane.comp ? " maximized" : ""}`;
    el.dataset.comp = pane.comp;
    el.innerHTML =
      `<div class="log-pane-head"><span class="lp-title">${pane.title}</span>` +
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

/* filtered lines for one component, honoring its file selection and the
   engine/router split of the single-node inference.log */
function paneLines(pane, minRank, filter) {
  const ids = paneSelectedIds(pane);
  const selected = state.logs.paneFile[pane.comp];
  const routerOnly = pane.comp === "infer" && selected === "__router__";
  const engineOnly = pane.comp === "infer" && !routerOnly && /(^|\/)inference\.log$/.test(selected ?? "");
  const lines = [];
  for (const id of ids) {
    const buffer = state.logs.buffers.get(id);
    if (!buffer) continue;
    for (const line of buffer.lines) {
      if (engineOnly && line.router) continue;
      if (routerOnly && !line.router) continue;
      if (minRank && (LEVEL_RANK[line.level] ?? minRank) < minRank) continue;
      if (filter && !filter.test(logText(line).replace(ANSI_RE, ""))) continue;
      lines.push(line);
    }
  }
  return lines;
}

function compName(component) {
  if (component.startsWith("env:")) return component.slice(4);
  return BASE_LOG_PANES.find((p) => p.comp === component)?.title ?? component;
}

function renderLogPane(el) {
  const stream = el.querySelector(".log-pane-stream");
  const minRank = LEVEL_RANK[state.logs.level] ?? 0;
  const filter = makeFilter($("#log-search").value.trim());
  let lines;
  let multi;
  if (el.dataset.comp === "__merged__") {
    lines = enabledPanes().flatMap((pane) => paneLines(pane, minRank, filter));
    multi = true;
  } else {
    const pane = logPanes().find((p) => p.comp === el.dataset.comp);
    if (!pane) return;
    lines = paneLines(pane, minRank, filter);
    multi = paneSelectedIds(pane).length > 1;
  }
  if (multi) lines.sort((a, b) => a.t - b.t || a.gseq - b.gseq);
  const shown = lines.slice(-3000);
  const badge = el.dataset.comp === "__merged__"; // merge view: minimal component prefix
  // always follow: stick to the bottom unless the user scrolled up to read
  const pinned = !stream.childElementCount || stream.scrollTop + stream.clientHeight >= stream.scrollHeight - 40;
  const old = stream.shown ?? [];
  stream.shown = shown;
  const drop = old.indexOf(shown[0]);
  const keep = drop >= 0 && drop <= 512 && old.slice(drop).every((line, i) => shown[i] === line) ? old.length - drop : 0;
  const row = (line) =>
    `<div class="ll">${badge ? `<span class="lgb"><span class="lgb-badge">${esc(compName(line.component))}</span></span>` : ""}` +
    `<span class="ltext">${ansiToHtml(logText(line))}</span></div>`;
  // Keep offscreen text selectable and searchable without building every ANSI span.
  const paint = (block, visible) => {
    if (visible) block.innerHTML = block.lines.map(row).join("");
    else block.textContent = block.lines.map(l => logText(l).replace(ANSI_RE, "")).join("\n");
  };
  stream.observer ??= new IntersectionObserver(entries => {
    for (const {target, isIntersecting} of entries)
      if (target.isConnected && target.nextElementSibling?.nextElementSibling && !!target.firstElementChild !== isIntersecting)
        paint(target, isIntersecting);
  }, {root: stream, rootMargin: "180px"});
  for (let left = keep ? drop : old.length; left > 0;) {
    const block = stream.firstElementChild;
    left -= block.lines.splice(0, left).length;
    if (block.lines.length) paint(block, !!block.firstElementChild);
    else {
      stream.observer.unobserve(block);
      block.remove();
    }
  }
  for (let i = keep; i < shown.length; i += 32) {
    const lines = shown.slice(i, i + 32);
    let block = stream.lastElementChild;
    if (!block || block.lines.length + lines.length > 32) {
      block = document.createElement("div");
      block.className = "log-block";
      block.lines = [];
      stream.appendChild(block);
      stream.observer.observe(block);
    }
    block.lines.push(...lines);
    if (block.firstElementChild) block.insertAdjacentHTML("beforeend", lines.map(row).join(""));
    else paint(block, i + 64 >= shown.length);
  }
  el.querySelector(".lp-count").textContent = `${fmtCompact(lines.length)} lines`;
  if (pinned) stream.scrollTop = stream.scrollHeight;
}

function renderAllLogPanes() {
  document.querySelectorAll("#log-panes .log-pane").forEach(renderLogPane);
}

async function pollLogs(render = true) {
  const logs = state.logs;
  const changed = new Set();
  await Promise.all(
    [...allSelectedIds()].map(async (id) => {
      const file = logs.files.find((f) => f.id === id);
      if (!file) return;
      let buffer = logs.buffers.get(id);
      if (!buffer) {
        const chunk = await fetchLogChunk(file, { tail: TAIL_BYTES });
        buffer = { file, lines: parseLines(chunk.text, file), headStart: chunk.start, end: chunk.end };
        retime(buffer);
        logs.buffers.set(id, buffer);
        changed.add(id);
      } else {
        const chunk = await fetchLogChunk(file, { start: buffer.end });
        if (chunk.end > buffer.end) {
          const appended = parseLines(chunk.text, file);
          buffer.lines.push(...appended);
          buffer.end = chunk.end;
          if (buffer.lines.length > 20000) {
            buffer.lines.splice(0, buffer.lines.length - 20000);
            buffer.headStart = Math.max(buffer.headStart, 1); // older data no longer contiguous
          }
          retime(buffer, buffer.lines.length - appended.length);
          changed.add(id);
        }
      }
    })
  );
  if (changed.size && render) renderChangedLogPanes(changed);
}

/* only re-render the panes whose files actually grew */
function renderChangedLogPanes(ids) {
  document.querySelectorAll("#log-panes .log-pane").forEach((el) => {
    const pane = logPanes().find((p) => p.comp === el.dataset.comp);
    const paneIds = el.dataset.comp === "__merged__" ? [...allSelectedIds()] : pane ? paneSelectedIds(pane) : [];
    if (paneIds.some((id) => ids.has(id))) renderLogPane(el);
  });
}

async function loadOlder() {
  await Promise.all(
    [...state.logs.buffers.values()].map(async (buffer) => {
      if (buffer.headStart <= 0) return;
      const start = Math.max(0, buffer.headStart - TAIL_BYTES);
      const chunk = await fetchLogChunk(buffer.file, { start, end: buffer.headStart });
      buffer.lines.unshift(...parseLines(chunk.text, buffer.file));
      buffer.headStart = start;
      retime(buffer);
    })
  );
  renderAllLogPanes();
}

async function loadLogfiles() {
  const logs = state.logs;
  const data = await api(`/api/runs/${encodeURIComponent(state.run)}/logfiles?attempt=${logs.attempt}`);
  logs.attempts = data.attempts;
  if (logs.attempt === "latest") logs.latestAttempt = data.attempt;
  logs.files = data.files;
  renderLogPanes();
  dressLogPaneSelects();
}

async function initLogs() {
  state.logs.loaded = true;
  await loadLogfiles();
  await pollLogs();
}

/* ----------------------------------------------------------------- traces */

async function loadRollouts() {
  const traces = state.traces;
  const previousTarget = traces.steps.at(-1);
  const wasFollowing = traces.step == null || traces.step === previousTarget?.step;
  const data = await api(`/api/runs/${encodeURIComponent(state.run)}/rollouts`);
  if (traces !== state.traces) return;
  if (JSON.stringify(data.steps) !== JSON.stringify(traces.steps)) traces.steps = data.steps;
  const target = data.steps.at(-1);
  // Follow new work while the user is on the latest preferred step. Keep a
  // manually selected historical step stable, especially while its modal is open.
  if (target && wasFollowing && $("#trace-modal").hidden) traces.step = target.step;
  clampStep();
  renderStepControl();
}

function stepInfo(step) {
  return state.traces.steps.find((s) => s.step === step);
}

/* a step is only meaningful once a cohort shipped at it; the latest stands in for
   one that has not */
function clampStep() {
  const traces = state.traces;
  const steps = traces.steps.map((s) => s.step);
  if (traces.mode === "step" && !steps.includes(traces.step)) traces.step = steps.at(-1) ?? null;
}

function renderStepControl() {
  const traces = state.traces;
  const steps = traces.steps;
  const idx = steps.findIndex((s) => s.step === traces.step);
  // over thousands of steps one block per step floods the DOM — cap the bar and
  // let each block stand for a bucket of steps (click selects the bucket's last)
  const perCell = Math.max(1, Math.ceil(steps.length / 240));
  const bar = $("#step-blocks");
  if (bar.steps === steps && bar.selected === idx) return;
  const cells = [];
  for (let b = 0; bar.steps !== steps && b * perCell < steps.length; b++) {
    const slice = steps.slice(b * perCell, (b + 1) * perCell);
    const hasEval = slice.some((s) => s.kinds.includes("eval"));
    const last = b * perCell + slice.length - 1;
    const title = slice.length === 1 ? `step ${slice[0].step}` : `steps ${slice[0].step}–${slice[slice.length - 1].step}`;
    cells.push(
      `<span class="sb-cell${idx >= 0 && b * perCell <= idx ? " on" : ""}${hasEval ? " eval" : ""}" data-i="${last}"` +
        ` title="${title}${hasEval ? " · eval" : ""}"></span>`
    );
  }
  if (!cells.length) cells.push(`<span class="sb-cell placeholder"></span>`);
  if (bar.steps !== steps) {
    bar.innerHTML = cells.join("");
    bar.steps = steps;
  } else {
    for (let b = 0; b < bar.children.length; b++) bar.children[b].classList.toggle("on", b * perCell <= idx);
  }
  bar.selected = idx;
  $("#step-prev").disabled = idx <= 0;
  $("#step-next").disabled = idx < 0 || idx >= steps.length - 1;
  const info = stepInfo(traces.step);
  const hasEval = info?.kinds.includes("eval");
  $("#step-label").innerHTML =
    traces.step == null
      ? `<span class="muted">no steps yet</span>`
      : `step ${traces.step}${steps.length > 1 ? `<span class="muted">/${steps[steps.length - 1].step}</span>` : ""}` +
        (hasEval ? ' <span class="eval-dot" title="eval rollouts"></span>' : "");
}

function selectStepByIndex(index) {
  const step = state.traces.steps[index];
  if (!step || step.step === state.traces.step) return;
  state.traces.step = step.step;
  clampStep();
  renderStepControl();
  loadEpisodes();
}

// the table chrome stays in place; the message renders as a spanning row so
// arriving traces cause no layout shift
function showTraceEmpty(title, detail) {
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
  return (state.traces.live || []).filter(liveMatches);
}

function traceStatusText(total) {
  const live = liveRows().length;
  const parts = [];
  if (live && state.filter.status.live) parts.push(`${live} live`);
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
  return `${state.run}|${state.traces.mode}|${traceQuery()}`;
}

/* the table holds one page at a time and grows as the reader scrolls, so a run of
   any length costs the same to open */
async function loadEpisodes({ append = false, poll = false } = {}) {
  const traces = state.traces;
  syncFilterControls();
  if (traces.mode === "step" && traces.step == null) {
    $("#trace-status").textContent = "";
    showTraceEmpty("no shipped batches yet");
    return;
  }
  const key = traceKey();
  const fresh = !append || traces.key !== key;
  const offset = fresh ? 0 : traces.episodes.length;
  if (!fresh && offset >= traces.total) return;
  // a later page is pinned to the stream length the first page saw, so a live run
  // growing at the head cannot shift what the offset addresses
  const qs = traceQuery(fresh ? { offset, limit: PAGE } : { offset, limit: PAGE, upto: traces.lines });
  // etag = the stream size the client last saw: an unchanged run answers a poll
  // with {unchanged} instead of a page
  if (fresh && traces.key === key && traces.etag && !append) qs.set("etag", traces.etag);
  let data;
  try {
    data = await api(`/api/runs/${encodeURIComponent(state.run)}/episodes?${qs}`);
  } catch {
    if (state.traces !== traces || key !== traceKey()) return;
    // no finished stream yet: the live rollouts (if any) are the whole table
    traces.etag = null;
    traces.episodes = [];
    traces.total = 0;
    $("#trace-status").textContent = traceStatusText(0);
    renderEpisodeRows(fresh);
    syncTraceChart();
    return;
  }
  if (state.traces !== traces || key !== traceKey() || data.unchanged) return;
  // A live run answers every poll with a new first page. Rebuilding from it would
  // drop the pages a reader has scrolled through and send them back to the top, so
  // while they are scrolled only the count moves. The etag is deliberately left
  // behind: the next poll after they return to the top refreshes for real.
  if (poll && !append && traces.key === key && $("#episode-table-wrap").scrollTop > 0) {
    $("#trace-status").textContent = traceStatusText(data.total);
    return;
  }
  const indexChanged = traces.etag !== data.etag;
  traces.etag = data.etag;
  traces.key = key;
  traces.total = data.total;
  traces.runKinds = data.kinds;
  traces.envs = data.envs;
  if (fresh) traces.lines = data.lines;
  traces.episodes = fresh ? data.episodes : traces.episodes.concat(data.episodes);
  if (indexChanged) syncFilterControls();
  if (!data.total) {
    $("#trace-status").textContent = traceStatusText(0);
    renderEpisodeRows(fresh); // live rollouts, or the empty state
    return;
  }
  renderEpisodeRows(fresh);
  if (!$("#trace-modal").hidden) renderRolloutWindow();
  // the count is the run's, not the page's: a later page reports the pinned snapshot
  if (fresh) $("#trace-status").textContent = traceStatusText(data.total);
}

function episodeCount(n) {
  return `${fmtCompact(n)} episode${n === 1 ? "" : "s"}`;
}

async function loadMoreEpisodes() {
  const traces = state.traces;
  if (traces.paging || traces.episodes.length >= traces.total) return;
  traces.paging = true;
  try {
    await loadEpisodes({ append: true });
  } finally {
    traces.paging = false;
  }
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
    data = await api(`/api/runs/${encodeURIComponent(state.run)}/episodes/histogram?${qs}`);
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
  const signature = JSON.stringify([data, width, state.traces.bin]);
  if (host.signature === signature) return;
  host.signature = signature;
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

const shortTime = {hour: "2-digit", minute: "2-digit"};
const clock = (options) => {
  let formatter;
  return t => (formatter ??= new Intl.DateTimeFormat([], options)).format(t * 1000);
};
const minuteClock = clock(shortTime);
const secondClock = clock({...shortTime, second: "2-digit"});
const fmtDay = clock({month: "short", day: "numeric"});
const fmtClock = (t, seconds = true) => (seconds ? secondClock : minuteClock)(t);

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
  return `<tr data-line="${ep.line}" class="${episodeRowClass(ep)}" title="${esc(episodeRowTitle(ep))}">
        <td class="muted">${ep.line}</td>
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
        <td>${ep.turns ?? ""}</td>
        <td>${ep.branches ?? ""}</td>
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
        <td>${r.turns ?? ""}</td>
        <td>${r.branches ?? ""}</td>
        <td class="muted">${esc(r.stop_condition ?? "")}</td>
        <td></td>
      </tr>`;
}

/* the table's rows: live rollouts first (stream mode, newest dispatch on top),
   then the finished episodes, as the status filter allows */
function traceRows() {
  const t = state.traces;
  const streaming = state.filter.status.live && t.mode === "stream";
  // an episode already in the table hides its live row (the done event may trail it)
  const loaded = streaming && (t.live.length || t.landing.size) ? new Set(t.episodes.flatMap(ep => ep.trace_ids || [])) : null;
  const live = loaded ? [...liveRows(), ...landingRows(loaded).filter(liveMatches)].filter((r) => !loaded.has(r.trace)).sort((a, b) => (b.started ?? 0) - (a.started ?? 0)) : [];
  const episodes = state.filter.status.done ? t.episodes || [] : [];
  return {live, episodes, length: live.length + episodes.length};
}

function traceRowHtml(rows, i) {
  return i < rows.live.length ? liveRowHtml(rows.live[i]) : episodeRowHtml(rows.episodes[i - rows.live.length]);
}

/* windowed table: only rows in (and around) the viewport exist in the DOM, spacer
   rows stand in for the rest, and the page itself grows as the reader scrolls */
let episodeRowH = 0;

function renderEpisodeRows(reset = false) {
  const wrap = $("#episode-table-wrap");
  const tbody = $("#episode-table tbody");
  const rows = traceRows();
  if (reset) {
    wrap.scrollTop = 0;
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
  wrap.lastRender = wrap.scrollTop;
  const start = Math.max(0, Math.floor(wrap.scrollTop / episodeRowH) - 4);
  const end = Math.min(rows.length, start + Math.ceil(wrap.clientHeight / episodeRowH) + 8);
  const pad = (h) => (h > 0 ? `<tr class="vpad"><td colspan="11" style="height:${h}px"></td></tr>` : "");
  const html = pad(start * episodeRowH) + Array.from({length: end - start}, (_, i) => traceRowHtml(rows, start + i)).join("") + pad((rows.length - end) * episodeRowH);
  if (tbody.rendered !== html || !tbody.querySelector("tr:not(.empty)")) {
    tbody.innerHTML = html;
    tbody.rendered = html;
  }
}

async function initTraces() {
  state.traces.loaded = true;
  const traces = state.traces;
  const key = traceKey();
  if (traces.mode === "stream" && traceSort() === "arrival:desc" && !traceFiltered()) {
    const tail = `/api/runs/${encodeURIComponent(state.run)}/log?file=monitors/file/traces/stream.index.jsonl&tail=64000`;
    const rows = await api(tail).then(r => r.text.split("\n").slice(-129, -1).reverse().map(JSON.parse)).catch(() => []);
    if (state.traces !== traces) return;
    if (rows.length && key === traceKey() && !traces.key) {
      traces.episodes = rows;
      renderEpisodeRows(true);
    }
  }
  await refreshTraces();
}

/* ------------------------------------------------------------ live traces */

/* the env worker pools stream every live rollout turn by turn; the run's file
   monitor keeps one file of deltas per live trace and drops it when the episode
   lands in the stream, so this table is exactly what is running right now */
let liveInflight = false;
async function loadLive({ render = true } = {}) {
  const traces = state.traces;
  if (liveInflight) return false; // one poll at a time: answers never land out of order
  liveInflight = true;
  let data;
  try {
    const qs = traces.liveEtag ? `?etag=${encodeURIComponent(traces.liveEtag)}` : "";
    data = await api(`/api/runs/${encodeURIComponent(state.run)}/live${qs}`);
  } catch {
    return false; // a failed poll keeps the rows it had; the next one refreshes them
  } finally {
    liveInflight = false;
  }
  if (state.traces !== traces) return false;
  if (!data.unchanged) {
    // a live row that vanished has finished: it stays in place as "landing" until its
    // episode is in the table, and the table is refreshed now rather than at the next poll
    const rows = data.rows || [];
    const still = new Set(rows.map((r) => r.trace));
    let landed = false;
    for (const r of traces.live || []) {
      if (r.trace && !still.has(r.trace)) {
        traces.landing.set(r.trace, { ...r, stage: "done", landedAt: Date.now() });
        landed = true;
      }
    }
    traces.live = rows;
    traces.liveEtag = data.etag;
    traces.liveAt = Date.now();
    if (landed && render && !traces.fetching) loadEpisodes({ poll: true });
  }
  if (render && (!data.unchanged || traces.live.length || traces.landing.size || currentLive)) renderLiveRows(); // an unchanged set still ticks its elapsed times
  return !data.unchanged;
}

const LANDING_MS = 15000;

/* live rows whose episode has not reached the table yet; a row whose episode is
   loaded, or that waited too long, is dropped */
function landingRows(loaded) {
  const t = state.traces;
  const now = Date.now();
  for (const [trace, row] of t.landing) if (loaded.has(trace) || now - row.landedAt > LANDING_MS) t.landing.delete(trace);
  return [...t.landing.values()];
}

/* the server stamps elapsed at the last full answer; the row keeps counting from there */
function liveElapsed(r) {
  return r.elapsed == null ? null : r.elapsed + (Date.now() - state.traces.liveAt) / 1000;
}

function renderLiveRows() {
  renderEpisodeRows();
  $("#trace-status").textContent = traceStatusText();
  if (!$("#trace-modal").hidden) renderRolloutList(); // the sidebar lists the live rollouts too
  // a live trace open in the viewer follows its stream, and once its episode is in
  // the table the viewer moves over to the finished record
  if (currentLive && !$("#trace-modal").hidden) {
    if ((state.traces.live || []).some((r) => r.trace === currentLive)) openLiveTrace(currentLive, { refresh: true });
    else {
      const landed = (state.traces.episodes || []).find((ep) => (ep.trace_ids || []).includes(currentLive));
      if (landed) openEpisode(landed.line, { traceId: currentLive });
      else $("#tm-live-label").textContent = "finished · now in the stream";
    }
  }
}

let currentLive = null;
let currentLiveEtag = null;

async function openLiveTrace(traceId, { refresh = false } = {}) {
  if (!refresh) {
    currentLiveEtag = null;
    traceView = "transcript"; // the timeline and token views read the finished stream
    stopReplay();
    episodeEnrichmentVersion++;
    $("#trace-modal").hidden = false;
    $("#drawer-backdrop").hidden = false;
    currentLine = null;
    currentEpisode = null;
    currentTraceIdx = 0;
    currentBranchIdx = 0;
    currentEvidenceView = null;
    currentTimeline = null;
    pendingTimelineNode = null;
    pendingTimelineCall = null;
    semanticSelection = null;
    semanticExpandedRuns.clear();
    clearSemanticTranscriptOrigin();
    $("#sg-inspector").hidden = true;
    resetTranscript(`<div class="chart-empty">loading live trace…</div>`);
    $("#tm-timeline").innerHTML = "";
    $("#tm-meta").innerHTML = "";
  }
  currentLive = traceId;
  if (!refresh) updateHash();
  const requestVersion = ++episodeOpenVersion;
  let episode;
  try {
    const qs = "?compact=true" + (refresh && currentLiveEtag ? `&etag=${encodeURIComponent(currentLiveEtag)}` : "");
    episode = await api(`/api/runs/${encodeURIComponent(state.run)}/live/${encodeURIComponent(traceId)}${qs}`);
  } catch {
    if (currentLive === traceId) $("#tm-live-label").textContent = "finished · now in the stream";
    return;
  }
  if (currentLive !== traceId || requestVersion !== episodeOpenVersion || episode.unchanged) return;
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

async function refreshTraces() {
  const traces = state.traces;
  if (traces.fetching) return;
  traces.fetching = true;
  try {
    await loadLive();
    if (state.traces !== traces) return;
    await loadRollouts();
    if (state.traces !== traces) return;
    await Promise.all([loadEpisodes({ poll: true }), loadHistogram()]);
  } finally {
    traces.fetching = false;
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
let currentTimeline = null;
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
  const live = t.mode === "stream" && state.filter.status.live ? liveRows().filter((r) => r.trace).sort((a, b) => (b.started ?? 0) - (a.started ?? 0)) : [];
  const episodes = state.filter.status.done ? t.episodes || [] : [];
  return [...live.map((r) => ({ live: r })), ...episodes];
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

function renderRolloutWindow() {
  const list = $("#tm-list");
  const episodes = filteredRollouts();
  const live = episodes.filter((item) => item.live).length;
  $("#tm-count").textContent = (live ? `${live} live + ` : "") + fmtCompact(state.traces.total || episodes.length - live);
  if (!episodes.length) {
    list.innerHTML = "";
    return;
  }
  if (!tmItemH) {
    list.innerHTML = tmItemHtml(episodes[0]);
    tmItemH = list.firstElementChild?.offsetHeight || 33;
  }
  const start = Math.max(0, Math.floor(list.scrollTop / tmItemH) - 20);
  const end = Math.min(episodes.length, start + Math.ceil(list.clientHeight / tmItemH) + 40);
  list.innerHTML =
    `<div style="height:${start * tmItemH}px"></div>` +
    episodes.slice(start, end).map(tmItemHtml).join("") +
    `<div style="height:${(episodes.length - end) * tmItemH}px"></div>`;
}

function renderRolloutList() {
  const list = $("#tm-list");
  const episodes = filteredRollouts();
  const activeIdx = episodes.findIndex(rolloutActive);
  if (activeIdx >= 0 && tmItemH) {
    const top = activeIdx * tmItemH;
    if (top < list.scrollTop || top + tmItemH > list.scrollTop + list.clientHeight)
      list.scrollTop = Math.max(0, top - list.clientHeight / 2);
  }
  renderRolloutWindow();
}

function renderSemanticEpisodeNav() {
  const episodes = filteredRollouts();
  const index = episodes.findIndex(rolloutActive);
  const episode = episodes[index];
  $("#tm-episode-label").textContent = episode
    ? episode.live
      ? `live · ${episode.live.task ?? episode.live.env ?? ""}`
      : `#${episode.line}${episode.env ? ` · ${episode.env}` : ""}`
    : "episode";
  $("#tm-episode-prev").disabled = index <= 0;
  const hasLoadedNext = index >= 0 && index < episodes.length - 1;
  const hasUnloadedNext = index >= 0 && episodes.length < state.traces.total;
  $("#tm-episode-next").disabled = !hasLoadedNext && !hasUnloadedNext;
}

async function stepRollout(delta) {
  let episodes = filteredRollouts();
  const idx = episodes.findIndex(rolloutActive);
  if (delta > 0 && idx + delta >= episodes.length) {
    await loadMoreEpisodes();
    episodes = filteredRollouts();
  }
  const next = episodes[idx + delta];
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
  const idx = traces.steps.findIndex((s) => s.step === traces.step);
  const last = traces.steps[traces.steps.length - 1]?.step;
  $("#tm-step-label").textContent = `step ${traces.step}${traces.steps.length > 1 ? `/${last}` : ""}`;
  $("#tm-step-prev").disabled = idx <= 0;
  $("#tm-step-next").disabled = idx < 0 || idx >= traces.steps.length - 1;
}

async function modalStep(delta) {
  const traces = state.traces;
  if (traces.mode !== "step") return; // the stream has no step to move to
  const idx = traces.steps.findIndex((s) => s.step === traces.step);
  const target = traces.steps[idx + delta];
  if (!target) return;
  traces.step = target.step;
  clampStep();
  renderStepControl();
  await loadEpisodes();
  renderModalStep();
  const first = filteredRollouts()[0];
  if (first) {
    openEpisode(first.line);
  } else {
    currentLine = null;
    currentEpisode = null;
    updateHash();
    renderRolloutList();
    resetTranscript(emptyState("no episodes", "this step has no rollouts for the current filters"));
    $("#tm-meta").innerHTML = "";
  }
}

async function fetchEpisode(line, withTokens, withRendered = false) {
  if (!withTokens && !withRendered) {
    const traces = state.traces;
    const previous = traces.lastTranscript;
    const episode = await api(`/api/runs/${encodeURIComponent(state.run)}/episodes/${line}/transcript?previous=${previous?._compact || ""}`);
    if (episode?.traces && state.traces === traces) traces.lastTranscript = episode;
    return episode ?? previous;
  }
  const params = new URLSearchParams();
  if (withTokens) params.set("tokens", "true");
  if (withRendered) params.set("rendered", "true");
  const qs = params.size ? `?${params}` : "";
  return api(`/api/runs/${encodeURIComponent(state.run)}/episodes/${line}${qs}`);
}

function fetchEpisodeTimeline(line) {
  return api(`/api/runs/${encodeURIComponent(state.run)}/episodes/${line}/timeline`);
}

function timelineHasSemantic(timeline = currentTimeline) {
  return (timeline?.semantic_lanes || []).some((lane) => lane.context);
}

async function ensureTimeline() {
  if (currentTimeline || currentLine == null) return;
  const line = currentLine;
  const requestVersion = episodeOpenVersion;
  const timeline = await fetchEpisodeTimeline(line);
  if (line !== currentLine || requestVersion !== episodeOpenVersion) return;
  currentTimeline = timeline;
}

async function ensureTokens(menu = false) {
  if (!currentEpisode || currentLive) return; // token enrichments come from the stream
  const wantsPieces = menu || !!$("#token-signal").value;
  const wantsRendered = state.traces.viewMode === "rendered";
  if ((!wantsPieces || currentEpisode._hasTokens) && (!wantsRendered || currentEpisode._hasRendered)) return;
  const line = currentLine;
  const withTokens = wantsPieces || !!currentEpisode._hasTokens;
  const withRendered = wantsRendered || !!currentEpisode._hasRendered;
  const requestVersion = ++episodeEnrichmentVersion;
  const episode = await fetchEpisode(line, withTokens, withRendered);
  if (line !== currentLine || requestVersion !== episodeEnrichmentVersion) return;
  episode._hasTokens = withTokens;
  episode._hasRendered = withRendered;
  currentEpisode = episode;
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
  currentLive = null;
  $("#tm-live-label").textContent = "";
  stopReplay();
  const requestVersion = ++episodeOpenVersion;
  episodeEnrichmentVersion++;
  $("#trace-modal").hidden = false;
  $("#drawer-backdrop").hidden = false;
  currentLine = line;
  currentEpisode = null;
  renderModalStep();
  renderRolloutList();
  resetTranscript(`<div class="chart-empty">loading episode…</div>`);
  const timelineTarget = $("#tm-timeline");
  timelineTarget.classList.remove("semantic-canvas");
  delete timelineTarget.dataset.semanticEpisode;
  timelineTarget.innerHTML = `<div class="chart-empty">loading timeline…</div>`;
  $("#tm-meta").innerHTML = "";
  currentTimeline = null;
  pendingTimelineNode = null;
  pendingTimelineCall = null;
  semanticSelection = null;
  semanticExpandedRuns.clear();
  clearSemanticTranscriptOrigin();
  $("#sg-inspector").hidden = true;
  const withTokens = !!$("#token-signal").value;
  const withRendered = state.traces.viewMode === "rendered";
  const episode = await fetchEpisode(line, withTokens, withRendered);
  if (line !== currentLine || requestVersion !== episodeOpenVersion) return;
  episode._hasTokens = withTokens;
  episode._hasRendered = withRendered;
  currentEpisode = episode;
  currentTraceIdx = target.traceId
    ? episode.traces.findIndex((trace) => trace.id === target.traceId)
    : target.trace ?? traceOrder(episode.traces)[0] ?? 0;
  currentBranchIdx = target.branch ?? 0;
  currentEvidenceView = target.evidence ?? null;
  traceView = currentEvidenceView == null ? preferredTraceView : "transcript";
  if (traceView === "timeline" || traceView === "semantic") await ensureTimeline();
  if (line !== currentLine || requestVersion !== episodeOpenVersion) return;
  if (traceView === "semantic" && !timelineHasSemantic()) traceView = "transcript";
  await ensureTokens();
  if (line === currentLine && requestVersion === episodeOpenVersion) renderEpisode();
}

function closeDrawer() {
  currentLive = null;
  $("#tm-live-label").textContent = "";
  stopReplay();
  episodeOpenVersion++;
  episodeEnrichmentVersion++;
  $("#trace-modal").hidden = true;
  $("#drawer-backdrop").hidden = true;
  $("#tm-back").hidden = true;
  entriesObserver?.disconnect();
  entriesObserver = replay = null;
  for (const id of ["tm-messages", "tm-timeline", "tm-meta", "sg-inspector-body"]) $(`#${id}`).replaceChildren();
  currentEpisode = null;
  currentTimeline = null;
  pendingTimelineNode = null;
  pendingTimelineCall = null;
  semanticSelection = null;
  semanticExpandedRuns.clear();
  clearSemanticTranscriptOrigin();
  $("#sg-inspector").hidden = true;
  currentLine = null;
  pendingHighlight = null;
  updateHash();
}

function traceBranches(trace) {
  const nodes = trace.nodes || [];
  const hasChild = new Set();
  nodes.forEach((n) => { if ("parent" in n) hasChild.add(n.parent); });
  const leaves = nodes.map((_, i) => i).filter((i) => !hasChild.has(i));
  const paths = leaves.map((leaf) => {
    const path = [];
    for (let i = leaf; i != null; i = "parent" in nodes[i] ? nodes[i].parent : null) path.push(i);
    return path.reverse();
  });
  // in fork order rather than leaf order, so a branch keeps its number while the
  // trace is still growing (a sub-agent's leaf can land before the root's)
  return paths.sort((a, b) => {
    for (let i = 0; i < Math.min(a.length, b.length); i++) if (a[i] !== b[i]) return a[i] - b[i];
    return a.length - b.length;
  });
}

/* branch -1 = the concatenated conversation view: every node once, top to bottom
   in write order, so shared prefixes never repeat */
function currentPath(trace, branches) {
  if (currentBranchIdx === -1) return (trace.nodes || []).map((_, i) => i);
  return branches[Math.min(currentBranchIdx, branches.length - 1)] || [];
}

function messageText(message) {
  const content = message?.content;
  if (typeof content === "string") return content;
  if (Array.isArray(content))
    return content.map((part) => (part.type === "text" ? part.text : `[${part.type}]`)).join("");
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
const signalScales = new WeakMap();
function episodeSignalScales(trace) {
  if (signalScales.has(trace)) return signalScales.get(trace);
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
  const scales = { maxAbsAdv, maxEntropy, maxKl, eps: trace.train_annotations?.eps ?? 0.1 };
  signalScales.set(trace, scales);
  return scales;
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
function paintedCount(node, signal, scales, limit = Infinity) {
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

/* Why the selected signal coloured nothing, or null when it coloured something. An
   overlay that paints nothing is indistinguishable from a broken one, so each way of
   coming up empty names itself rather than leaving the reader to guess. */
function signalNote(trace, path, signal, scales) {
  if (!signal) return null;
  const nodes = path.map((index) => trace.nodes[index]).filter(Boolean);
  const tokens = nodes.reduce((total, node) => total + (node.token_ids?.length || 0), 0);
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
    if (signal !== "entropy" && nodes.some((node) => paintedCount(node, "stable_mask", scales)))
      return ["no mismatch", "The trainer's logprobs match the sampling logprobs exactly on every token here."];
    return [
      "not covered on this branch",
      `The trainer annotated this episode, but its streams reach none of this branch's tokens, so ${label.toLowerCase()} has nothing to colour.`,
    ];
  }
  if (signal === "advantage")
    return nodes.some((node) => node.advantages?.length)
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
  let unavailable = 0;
  for (const option of select.options) {
    const note = option.value && !currentEpisode?._compact ? signalNote(trace, path, option.value, scales) : null;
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
  return select.selectedOptions[0]?.disabled ? "" : select.value;
}

function renderTokenNode(node, signal, scales) {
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
    let tip = `#${i} id=${id}`;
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

function toolCallHtml(toolCall, results = "") {
  return `<div class="tool-call">${esc(toolCallText(toolCall))}${results}</div>`;
}

function toolCallText(toolCall) {
  const name = toolCall.function?.name ?? toolCall.name ?? "?";
  const raw = toolCall.function?.arguments ?? toolCall.arguments;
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

function reasoningBlock(content, marks = null) {
  const text = reasoningText(content);
  // a highlight whose quote lives in the reasoning marks it and opens the block
  const marked = (marks || []).some((h) => h.quote && findQuote(text, h.quote, h.prefix, h.suffix));
  return (
    `<details class="sub"${marked ? " open" : ""}><summary><span class="sub-name">Reasoning</span>` +
    `<span class="entry-preview">${preview(text, 140)}</span>` +
    `<span class="entry-chev">›</span></summary>` +
    `<div class="entry-body">${marked ? quoteMarkedHtml(text, marks) : esc(text)}</div></details>`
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
      `<div class="tool-description">${esc(parts.description)}</div>` +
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

function taskEvidenceHtml(trace) {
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
        `<pre>${esc(evidenceText(value))}</pre></section>`
    )
    .join("");
  return (
    `<details class="task-evidence standalone" open><summary><span class="context-label">Task data</span>` +
    `<span class="entry-preview">${esc(previewKeys)}</span><span class="entry-chev">›</span></summary>` +
    `<div class="evidence-fields">${body}</div></details>`
  );
}

function judgeEvidenceHtml(trace) {
  const records = Array.isArray(trace.info?.judge_calls) ? trace.info.judge_calls : [];
  if (!records.length) return "";
  const calls = records
    .map((record, index) => {
      const request = record.request;
      const response = record.response;
      const messages = request.messages;
      const responseText = messageText(response.message);
      const { input, cached, output } = normalizedCallUsage(response.usage);
      const chips = [];
      if (request.model) chips.push(request.model);
      if (input != null) chips.push(`${fmtCompact(input)} in`);
      if (cached != null) chips.push(`${fmtCompact(cached)} cache`);
      if (output != null) chips.push(`${fmtCompact(output)} out`);
      const prompt = messages
        .map(
          (message, messageIndex) =>
            `<section class="judge-message"><header><span>${String(messageIndex + 1).padStart(2, "0")}</span>` +
            `<strong>${esc(message.role || "message")}</strong></header>` +
            `<div>${esc(messageText(message))}</div></section>`
        )
        .join("");
      const parsed = response.parsed == null
        ? ""
        : `<section class="judge-result parsed"><header>Parsed verdict</header><pre>${esc(evidenceText(response.parsed))}</pre></section>`;
      return (
        `<details class="entry judge-entry" open><summary><span class="entry-num">J${String(index + 1).padStart(2, "0")}</span>` +
        `<span class="entry-role">${esc(record.name)}</span>` +
        `<span class="entry-preview">${preview(responseText, 180)}</span>` +
        chips.map((chip) => `<span class="chip">${esc(chip)}</span>`).join("") +
        `<button class="icon-btn" data-copy-judge="${index}" title="copy judge call">${COPY_SVG}</button>` +
        `<span class="entry-chev">›</span></summary>` +
        `<div class="judge-call-grid"><section class="judge-request"><header>Judge prompt</header>${prompt}</section>` +
        `<section class="judge-result"><header>Judge response</header><pre>${esc(responseText)}</pre></section>${parsed}</div>` +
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
  const rendered = trace.rendered_tokens;
  const errors = scopedErrorsHtml("trace", scopedErrors(currentEpisode, trace).trace);
  if (!rendered) return errors + emptyState("rendered text not loaded", "select this view again to load recorded token IDs");
  const path = currentPath(trace, branches);
  const tokenCount = path.reduce((count, index) => count + (trace.nodes[index]?.token_ids?.length || 0), 0);
  const unavailable = {
    missing_token_ids: ["no recorded token IDs", "This trace cannot provide post-renderer text because its nodes have no token_ids."],
    missing_model: ["tokenizer model unavailable", "Neither renderer_model_name nor the run model was recorded."],
    tokenizer_unavailable: ["tokenizer unavailable", `Could not load the recorded renderer tokenizer${rendered.model ? ` (${rendered.model})` : ""}. Token IDs remain authoritative.`],
    decode_error: ["recorded tokens could not be decoded", "The tokenizer was found, but it could not decode this recorded sequence."],
  };
  const selected = currentBranchIdx === -1 ? rendered.all_nodes : rendered.paths?.[currentBranchIdx];
  const scales = episodeSignalScales(trace);
  const signal = resolveSignal(trace, path, scales);
  if (signal && tokenCount) {
    const body = path.map((index) => renderTokenNode(trace.nodes[index], signal, scales)).join("");
    return errors + renderedBoxHtml(tokenCount, body, selected?.text != null);
  }
  if (selected?.text == null) {
    const [title, detail] = unavailable[rendered.status] ?? ["rendered text unavailable", "The recorded token sequence could not be decoded."];
    return errors + emptyState(title, detail);
  }
  return errors + renderedBoxHtml(selected.token_count, esc(selected.text), true);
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
  return (
    `<div class="trace-error-message"><span class="trace-error-scope">${scope} error</span><span class="trace-error-type">${esc(type)}</span> ${esc(message)}</div>` +
    (traceback
      ? `<details class="trace-error-tb"><summary><span>traceback</span><span class="entry-chev">›</span></summary><pre>${esc(traceback)}</pre></details>`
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


function normalizedCallUsage(usage = {}) {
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

function renderMessages(ep, trace, branches) {
  const container = $("#tm-messages");
  entriesObserver?.disconnect();
  const errorsHtml = scopedErrorsHtml("trace", scopedErrors(ep, trace).trace);
  if (!trace) {
    container.innerHTML = errorsHtml + emptyState("no traces", "this episode carries no trace data");
    return;
  }
  if (currentEvidenceView === "task") {
    container.innerHTML = errorsHtml + (taskEvidenceHtml(trace) || emptyState("no task data", "this trace carries no task-specific evidence"));
    return;
  }
  if (currentEvidenceView === "judge") {
    const judgesHtml = judgeEvidenceHtml(trace);
    container.innerHTML = errorsHtml + (judgesHtml ? `<div class="judging-view">${judgesHtml}</div>` : emptyState("no judge calls", "this trace has no recorded judge evidence"));
    return;
  }
  if (state.traces.viewMode === "rendered") {
    container.innerHTML = renderedTokensHtml(trace, branches);
    return;
  }
  const path = currentPath(trace, branches);
  const concatenated = currentBranchIdx === -1;
  const pending = currentLive ? trace.pending || [] : [];
  const nodes = [...trace.nodes, ...pending.map((message, i) => ({
    message, parent: i ? trace.nodes.length + i - 1 : path.at(-1),
  }))];
  const messagePath = [...path, ...pending.map((_, i) => trace.nodes.length + i)];
  const positions = new Map(messagePath.map((idx, i) => [idx, i]));
  const toolResults = new Map();
  const resultOwners = new Map();
  for (const idx of messagePath) {
    const node = nodes[idx];
    if (node.message?.role !== "tool" || !node.message.tool_call_id) continue;
    // Follow parents so repeated call IDs in sibling branches cannot share results.
    for (let parent = node.parent; parent != null; parent = nodes[parent].parent) {
      const call = nodes[parent].message?.tool_calls?.find((call) => call.id === node.message.tool_call_id);
      if (!call) continue;
      if (!toolResults.has(call)) toolResults.set(call, []);
      toolResults.get(call).push(idx);
      resultOwners.set(idx, parent);
      break;
    }
  }
  const entryPath = messagePath.filter((idx) => !resultOwners.has(idx));
  const toolsHtml = toolDefinitionsHtml(trace);
  const systemPosition = path.findIndex((idx) => trace.nodes[idx]?.message?.role === "system");
  const scales = episodeSignalScales(trace);
  const signal = resolveSignal(trace, path, scales);
  const indexedCalls = (trace.calls || []).map((call, index) => ({ call, index }));
  const callsByNode = new Map();
  for (const item of indexedCalls) {
    const calls = callsByNode.get(item.call.node) || [];
    calls.push(item);
    callsByNode.set(item.call.node, calls);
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
    if (!hlByNode.has(h.node)) hlByNode.set(h.node, []);
    hlByNode.get(h.node).push(h);
  }
  const entryHtml = (idx) => {
    const node = nodes[idx];
    const i = positions.get(idx);
    const isPending = idx >= trace.nodes.length;
    const role = node.message?.role ?? "?";
    const marks = hlByNode.get(idx) || [];
    const chips = [];
    if (isPending) chips.push("awaiting model");
    if (concatenated && node.parent != null && node.parent !== idx - 1) chips.push(`↳ branches from ${node.parent + 1}`);
    if (node.sampled) chips.push("sampled");
    const nodeCalls = callsByNode.get(idx) || [];
    const tokenCount = node.token_count ?? node.token_ids?.length;
    if (!nodeCalls.length && tokenCount) chips.push(`${tokenCount} tok`);
    const text = messageText(node.message);
    const contentMarks = marks.filter((h) => !h.field || h.field === "content");
    const contentMarked = contentMarks.some((h) => h.quote && findQuote(text, h.quote, h.prefix, h.suffix));
    const reasoningMarks = marks.filter((h) => !h.field || h.field === "reasoning");
    const reasoning = node.message?.reasoning_content ?? node.message?.reasoning;
    const reasoningMarked = reasoningMarks.some(
      (h) => h.quote && findQuote(reasoningText(reasoning), h.quote, h.prefix, h.suffix)
    );
    const marked = contentMarked || reasoningMarked;
    // a node with no recorded token ids carries nothing to colour - it still shows its
    // message, whole, and says why it is uncoloured
    const overlayable = !!node.token_ids?.length;
    const showingTokens = !contentMarked && signal && overlayable;
    // mark the entries a signal skipped. A prompt entry carries no sampled token, so
    // leaving it uncoloured is the expected result, not a gap.
    if (signal) {
      if (!overlayable) chips.push("no tokens to overlay");
      else if (node.sampled && !paintedCount(node, signal, scales, 1)) chips.push("not covered");
    }
    const whole = reasoning ? `${reasoningText(reasoning)}\n\n${text}`.trim() : text;
    const body = contentMarked
      ? quoteMarkedHtml(text, contentMarks)
      : showingTokens ? renderTokenNode(node, signal, scales) : esc(signal ? whole : text);
    const subs = [];
    subs.push(...nodeCalls.map(({ call }) => modelCallErrorHtml(call)));
    // Reasoning is parsed into its own box only in the text view; under a signal the
    // recorded sequence is what is being read, so it stays inline with the message.
    if (reasoning && !signal) subs.push(reasoningBlock(reasoning, reasoningMarks));
    const toolCalls = (node.message?.tool_calls || []).map((call) =>
      toolCallHtml(call, (toolResults.get(call) || []).map(entryHtml).join(""))
    );
    const copyButton = isPending ? "" : `<button class="icon-btn" data-copy="${idx}" title="copy message">${COPY_SVG}</button>`;
    if (resultOwners.has(idx)) {
      return `<details class="tool-result${isPending ? " pending" : ""}${marked ? " hl-entry" : ""}" data-node="${idx}"${marked || pendingTimelineNode === idx ? " open" : ""}>` +
        `<summary class="tool-result-meta"><span class="entry-num">${String(i + 1).padStart(2, "0")}</span><span>result</span>` +
        chips.map((c) => `<span class="chip">${esc(c)}</span>`).join("") + nodeCalls.map(callChipHtml).join("") + copyButton + `<span class="entry-chev">›</span></summary>` +
        subs.join("") + `<div class="entry-body">${body}</div></details>`;
    }
    const messageHtml =
      `<details class="entry ${esc(role)}${isPending ? " pending" : ""}${marked ? " hl-entry" : ""}" data-node="${idx}"${(role === "system" || role === "tool") && !marked ? "" : " open"}>` +
      `<summary><span class="entry-num">${String(i + 1).padStart(2, "0")}</span>` +
      `<span class="entry-role">${esc(role)}</span>` +
      `<span class="entry-preview">${preview(text, 180)}</span>` +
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
  const CHUNK = Math.max(12, Math.ceil(window.innerHeight / 40) - 6);
  const lastMark = Math.max(-1, ...[...hlByNode.keys()].map((n) => entryPath.indexOf(resultOwners.get(n) ?? n)));
  const targetPosition = pendingTimelineNode == null ? -1 : entryPath.indexOf(resultOwners.get(pendingTimelineNode) ?? pendingTimelineNode);
  // A live view follows the newest turns. Keep all entries already read across refreshes.
  const previous = currentLive && container.querySelector("details.entry[data-node]");
  const anchor = previous ? entryPath.indexOf(+previous.dataset.node) : entryPath.length;
  let start = currentLive ? Math.max(0, Math.min(anchor, entryPath.length - 12)) : 0;
  let rendered = currentLive ? entryPath.length : Math.min(entryPath.length, Math.max(signal ? 6 : 12, lastMark + 3, targetPosition + 1));
  const unlinkedCallsHtml = indexedCalls
    .filter(({ call }) => !Number.isInteger(call.node) || call.node < 0 || call.node >= (trace.nodes || []).length)
    .map((item) => {
      const error = modelCallError(item.call);
      const description = error ? `${error.type || "Error"}: ${error.message || "No error message"}` : item.call.model || "unlinked call";
      return (
        `<details class="entry model-call${error ? " failed" : ""}" data-call-index="${item.index}">` +
        `<summary><span class="entry-num">C${String(item.index + 1).padStart(2, "0")}</span>` +
        `<span class="entry-role">${error ? "failed model call" : "model call"}</span><span class="entry-preview">${esc(description)}</span>` +
        `${callChipHtml(item)}<span class="entry-chev">›</span></summary>` +
        modelCallErrorHtml(item.call) +
        `<pre class="entry-body">${esc(JSON.stringify(item.call, null, 2))}</pre></details>`
      );
    })
    .join("");
  container.innerHTML =
    errorsHtml +
    (systemPosition === -1 ? toolsHtml : "") +
    (start ? '<div id="tm-earlier" class="chart-empty">scroll for earlier turns</div>' : "") +
    entryPath.slice(start, rendered).map(entryHtml).join("") +
    (rendered < entryPath.length ? `<div id="tm-more" class="chart-empty">scroll for ${entryPath.length - rendered} more entries</div>` : "") +
    unlinkedCallsHtml;
  if (hl && !hl.scrolled) {
    const first = container.querySelector(".hl-entry");
    // consume the one-shot flag only when the scroll lands: openEpisode renders
    // twice (enrichment re-render), which detaches the first render's node
    // before its scheduled scroll fires
    if (first)
      requestAnimationFrame(() => {
        if (!first.isConnected) return;
        hl.scrolled = true;
        first.scrollIntoView({ block: "start", behavior: "smooth" });
      });
  }
  if (start) {
    const earlier = container.querySelector("#tm-earlier");
    entriesObserver = new IntersectionObserver((hits) => {
      if (!earlier.isConnected || !hits.some(h => h.isIntersecting)) return;
      const next = Math.max(0, start - CHUNK);
      const offset = container.scrollHeight - container.scrollTop;
      earlier.insertAdjacentHTML("afterend", entryPath.slice(next, start).map(entryHtml).join(""));
      start = next;
      if (!start) earlier.remove();
      container.scrollTop = container.scrollHeight - offset;
    }, {root: container});
    entriesObserver.observe(earlier);
  }
  if (rendered < entryPath.length) {
    const sentinel = container.querySelector("#tm-more");
    entriesObserver = new IntersectionObserver((hits) => {
      if (!sentinel.isConnected || !hits.some((h) => h.isIntersecting)) return;
      const next = entryPath.slice(rendered, rendered + CHUNK).map(entryHtml).join("");
      rendered += CHUNK;
      sentinel.insertAdjacentHTML("beforebegin", next);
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
  for (const call of trace.calls || []) {
    if (!onPath.has(call.node) || !call.usage) continue;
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
  parts.push(headline("advantage", trace?.info?.advantage ?? null));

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
      const path = branches[branchIdx] || [];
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
  aggregate.max_context_tokens = contextLengths.length ? Math.max(...contextLengths) : null;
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
  const partial = span.started_at == null || span.ended_at == null;
  const left = span.started_at == null ? 0 : Math.max(0, Math.min(100, ((span.started_at - start) / total) * 100));
  const width = partial ? 0.35 : Math.max(0.35, Math.min(100 - left, ((span.ended_at - span.started_at) / total) * 100));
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

function timelineLaneHtml(lane, start, total) {
  const grids = [25, 50, 75].map((left) => `<i class="tl-gridline" style="left:${left}%"></i>`).join("");
  const spans = (lane.spans || []).map((span) => timelineSpanHtml(lane, span, start, total)).join("");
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
  const starts = lanes.map((lane) => lane.started_at).filter((value) => value != null);
  const ends = lanes.map((lane) => lane.ended_at ?? lane.started_at).filter((value) => value != null);
  const start = starts.length ? Math.min(...starts) : 0;
  const end = ends.length ? Math.max(...ends) : start + 1;
  const total = Math.max(1, end - start);
  const axis = [0, 0.25, 0.5, 0.75, 1]
    .map((fraction) => `<span style="left:${fraction * 100}%">${fraction ? fmtDuration(total * fraction) : "0"}</span>`)
    .join("");
  target.innerHTML =
    `<div class="tl-shell physical">` +
    `<div class="tl-head"><span>branches</span><div class="tl-axis">${axis}</div><span>duration / end</span><span>state / outcome</span></div>` +
    lanes.map((lane) => timelineLaneHtml(lane, start, total)).join("") +
    `</div>`;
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
  for (const agent of agents) {
    agent.segments.sort((left, right) => left.contextIndex - right.contextIndex);
    agent.contextSegments = agent.segments.filter((segment) => !segment.compactionAttempt);
    agent.usage = aggregateTimelineUsage(agent.segments.map((segment) => segment.lane.usage));
    agent.contextUsage = new Map();
    const segmentsByContext = new Map();
    for (const segment of agent.segments) {
      if (!segmentsByContext.has(segment.contextIndex)) {
        segmentsByContext.set(segment.contextIndex, []);
      }
      segmentsByContext.get(segment.contextIndex).push(segment);
    }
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
  const hasCausalPath = (sourceKey, targetKey) => {
    const pending = [sourceKey];
    const visited = new Set();
    while (pending.length) {
      const key = pending.pop();
      if (key === targetKey) return true;
      if (visited.has(key)) continue;
      visited.add(key);
      pending.push(...outgoing.get(key));
    }
    return false;
  };
  edges.forEach((edge) => {
    addCausalLink(
      semanticNodeKey(edge.trace_index, edge.source_node),
      semanticNodeKey(edge.trace_index, edge.target_node)
    );
  });
  for (const agent of agents) {
    const agentEvents = events
      .filter((event) => event.agent === agent && !event.compactionAttempt)
      .sort(
        (left, right) =>
          (left.span.started_at ?? Infinity) - (right.span.started_at ?? Infinity) ||
          left.nodeIndex - right.nodeIndex
      );
    for (let index = 1; index < agentEvents.length; index++) {
      const sourceKey = agentEvents[index - 1].key;
      const targetKey = agentEvents[index].key;
      if (!hasCausalPath(sourceKey, targetKey) && !hasCausalPath(targetKey, sourceKey)) {
        addCausalLink(sourceKey, targetKey);
      }
    }
  }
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
  const ready = events
    .filter((event) => indegree.get(event.key) === 0)
    .map((event) => event.key)
    .sort(eventOrder);
  const ranked = new Set();
  while (ready.length) {
    const sourceKey = ready.shift();
    ranked.add(sourceKey);
    for (const targetKey of outgoing.get(sourceKey)) {
      ranks.set(targetKey, Math.max(ranks.get(targetKey), ranks.get(sourceKey) + 1));
      indegree.set(targetKey, indegree.get(targetKey) - 1);
      if (indegree.get(targetKey) === 0) {
        ready.push(targetKey);
        ready.sort(eventOrder);
      }
    }
  }
  let fallbackRank = Math.max(0, ...ranks.values()) + 1;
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

  // The earliest, shallowest agent owns the centered execution spine. Other
  // agents occupy symmetric, reusable fan-out slots around it.
  for (const agent of agents) {
    const agentEvents = events.filter((event) => event.agent === agent);
    agent.firstRow = Math.min(...agentEvents.map((event) => event.row));
    agent.lastRow = Math.max(...agentEvents.map((event) => event.row));
  }
  const rootAgent = agents[0];
  for (const agent of agents) {
    agent.displayLabel = agent === rootAgent
      ? agent.label === "agent" ? "root agent" : `root · ${agent.label}`
      : agent.label;
  }
  rootAgent.offset = 0;
  const assignedAgents = [];
  const fanOffset = (slot) => (slot % 2 === 0 ? -(slot / 2 + 1) : (slot + 1) / 2);
  for (const agent of agents
    .filter((candidate) => candidate !== rootAgent)
    .sort((left, right) => left.firstRow - right.firstRow || left.depth - right.depth)) {
    let slot = 0;
    let offset = fanOffset(slot);
    while (
      assignedAgents.some(
        (other) =>
          other.offset === offset &&
          other.firstRow <= agent.lastRow &&
          agent.firstRow <= other.lastRow
      )
    ) {
      offset = fanOffset(++slot);
    }
    agent.offset = offset;
    assignedAgents.push(agent);
  }

  const sidePadding = 44;
  const laneMinWidth = 340;
  const laneMaxWidth = 400;
  const turnMarkWidth = 64;
  const turnMarkHeight = 10;
  const turnLabelOffset = turnMarkWidth / 2 + 9;
  const turnHitWidth = 124;
  const turnHitHeight = 40;
  const radius = Math.max(...agents.map((agent) => Math.abs(agent.offset)), 0);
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
    if (!attemptsBySource.has(sourceKey)) attemptsBySource.set(sourceKey, []);
    attemptsBySource.get(sourceKey).push(targetKey);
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
  const paths = edges
    .map((edge) => {
      if (edge.type === "continuation") return "";
      const source = positions.get(semanticNodeKey(edge.trace_index, edge.source_node));
      const destination = positions.get(semanticNodeKey(edge.trace_index, edge.target_node));
      if (!source || !destination) return "";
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
      return `<path class="sg-edge ${kind}" d="${path}" marker-end="url(#sg-arrow-${kind})"></path>`;
    })
    .join("");
  const collapsedRunsBySegment = new Map(segments.map((segment) => [segment.key, []]));
  for (const run of collapseRuns) {
    if (!run.expanded) collapsedRunsBySegment.get(run.segment.key).push(run);
  }
  const lifelines = segments
    .map((segment) => {
      if (segment.compactionAttempt || !segment.firstEvent || !segment.lastEvent) return "";
      const first = positions.get(segment.firstEvent.key);
      const last = positions.get(segment.lastEvent.key);
      const color = PALETTE[agents.indexOf(segment.agent) % PALETTE.length];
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
      return `<path class="sg-lifeline" d="${path}" style="--lane-color:${color}"></path>`;
    })
    .join("");
  const laneBands = Array.from({ length: slotCount }, (_, index) => {
    const offset = index - radius;
    return (
      `<div class="sg-lane-band ${offset === 0 ? "root" : ""}" ` +
      `style="left:${graphLeft + index * laneWidth}px;width:${laneWidth}px"></div>`
    );
  })
    .join("");
  const agentLabels = segments
    .filter((segment) => !segment.compactionAttempt)
    .map((segment) => {
      if (!segment.firstEvent) return "";
      const position = positions.get(segment.firstEvent.key);
      const color = PALETTE[agents.indexOf(segment.agent) % PALETTE.length];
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
  const turns = events
    .filter((event) => !collapsedEventKeys.has(event.key))
    .map((event) => {
      const position = positions.get(event.key);
      const color = PALETTE[agents.indexOf(event.agent) % PALETTE.length];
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
  const runControls = collapseRuns
    .map((run) => {
      const color = PALETTE[agents.indexOf(run.segment.agent) % PALETTE.length];
      const position = positions.get(run.firstEvent.key) || {
        x: rootX + run.segment.agent.offset * laneWidth,
        y: rows[run.firstEvent.row].y,
      };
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

  target.innerHTML =
    timelineLegendHtml(edges) +
    `<div class="sg-shell" style="width:${width}px;height:${height}px">` +
    laneBands +
    `<svg class="sg-edge-layer" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" aria-hidden="true"><defs>${markers}</defs>${lifelines}${paths}</svg>` +
    agentLabels +
    turns +
    runControls +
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

function replayClock(seconds) {
  const safe = Math.max(0, seconds || 0);
  const minutes = Math.floor(safe / 60);
  return `${minutes}:${(safe % 60).toFixed(1).padStart(4, "0")}`;
}

function replayEvents(trace, branches, skipInference = false) {
  const path = currentPath(trace, branches);
  const callsByNode = new Map();
  (trace.calls || []).forEach((call) => {
    if (Number.isInteger(call.node) && !callsByNode.has(call.node)) callsByNode.set(call.node, call);
  });
  const raw = path.map((nodeIndex) => {
    const node = trace.nodes[nodeIndex];
    const linked = callsByNode.get(nodeIndex);
    const callStart = linked?.time?.start;
    const callEnd = linked?.time?.end;
    const timestamp = node.timestamp;
    const start = callStart > 0 ? callStart : timestamp > 0 ? timestamp : null;
    const end = callEnd > 0 ? callEnd : start;
    return { node, linked, start, end, timed: start != null };
  });
  // Prompt nodes can be committed at response time even though the model saw
  // them before the request. Place that context no later than its call start.
  let previousCall = -1;
  for (let i = 0; i < raw.length; i++) {
    const callStart = raw[i].linked?.time?.start;
    if (!(callStart > 0)) continue;
    for (let j = previousCall + 1; j < i; j++) {
      if (raw[j].start == null || raw[j].start > callStart) raw[j].start = raw[j].end = callStart;
    }
    previousCall = i;
  }
  const timestamps = raw.flatMap((event) => [event.start, event.end]).filter((value) => value != null);
  const origin = timestamps.length ? Math.min(...timestamps) : 0;
  let cursor = 0;
  let events = raw.map((event) => {
    const at = event.start == null ? cursor : Math.max(cursor, event.start - origin);
    const end = event.end == null ? at : Math.max(at, event.end - origin);
    cursor = end;
    return { ...event, at, end };
  });
  if (skipInference) {
    let virtualClock = 0;
    let previous = null;
    events = events.map((event) => {
      const role = event.node.message?.role;
      if (role === "tool" && previous) virtualClock += Math.max(0, event.at - previous.end);
      previous = event;
      return { ...event, at: virtualClock, end: virtualClock };
    });
  }
  return {
    events,
    duration: events.reduce((maximum, event) => Math.max(maximum, event.end), 0),
    hasTiming: events.some((event) => event.timed),
  };
}

function replayNodeHtml(event, elapsed, pendingTools) {
  const message = event.node.message || {};
  const role = message.role || "unknown";
  const complete = elapsed >= event.end;
  const duration = event.end - event.at;
  const progress = complete || duration <= 0 ? 1 : Math.max(0, Math.min(1, (elapsed - event.at) / duration));
  const content = messageText(message);
  const reasoning = replay?.showThinking ? reasoningText(message.reasoning_content ?? message.reasoning) : "";
  const streamed = reasoning ? `thinking\n${reasoning}\n\n${content}` : content;
  const visible = event.linked && !complete ? streamed.slice(0, Math.floor(streamed.length * progress)) : streamed;
  const stamp = event.timed ? `+${replayClock(event.at)}` : "untimed";
  const callDuration = event.end - event.at;
  let body = "";
  if (role === "system") body = `<span class="replay-system"># system\n${esc(visible)}</span>`;
  else if (role === "user") body = `<span class="replay-user">❯ ${esc(visible)}</span>`;
  else if (role === "tool") body = `<span class="replay-output">${esc(visible)}</span>`;
  else body = `<span class="replay-assistant">${esc(visible)}</span>`;
  if (event.linked && !complete) {
    const usage = normalizedCallUsage(event.linked.usage);
    const details = [event.linked.model, usage.output == null ? null : `${fmtCompact(usage.output)} output tok`]
      .filter(Boolean)
      .join(" · ");
    body =
      `<div class="replay-model-wait"><span>model responding${details ? ` · ${esc(details)}` : ""}</span>` +
      `<span>${fmtDuration(elapsed - event.at)} / ${fmtDuration(callDuration)}</span>` +
      `<i><b style="width:${(progress * 100).toFixed(2)}%"></b></i></div>` +
      body;
  }
  if (complete) {
    for (const call of message.tool_calls || []) {
      const id = call.id ?? call.tool_call_id;
      if (id) pendingTools.set(id, toolCallText(call));
      body += `<span class="replay-command">$ ${esc(toolCallText(call))}</span>`;
    }
    const resultId = message.tool_call_id;
    if (resultId) pendingTools.delete(resultId);
    else if (role === "tool" && pendingTools.size) pendingTools.delete(pendingTools.keys().next().value);
  }
  return `<div class="replay-event ${esc(role)}"><span class="replay-stamp">${stamp}</span><div>${body}</div></div>`;
}

function paintReplay(force = false) {
  if (!replay) return;
  const output = $("#replay-output");
  if (!output) return;
  const frame = Math.floor(replay.elapsed * 20);
  if (!force && frame === replay.lastFrame) return;
  replay.lastFrame = frame;
  const previousScrollTop = output.scrollTop;
  let cursor = replay.cursor;
  if (!cursor || cursor.events !== replay.events || cursor.at > replay.elapsed)
    cursor = replay.cursor = { events: replay.events, count: 0, tools: new Map() };
  cursor.at = replay.elapsed;
  const pendingTools = cursor.tools;
  while (output.childElementCount > cursor.count) output.lastElementChild.remove();
  let html = "";
  for (let i = cursor.count; i < replay.events.length; i++) {
    const event = replay.events[i];
    if (event.at > replay.elapsed) break;
    html += replayNodeHtml(event, replay.elapsed, pendingTools);
    if (i === cursor.count && event.end <= replay.elapsed) cursor.count++;
  }
  if (pendingTools.size)
    html += [...pendingTools.values()]
      .map((command) => `<div class="replay-running"><span class="replay-spinner"></span>${esc(command)} running</div>`)
      .join("");
  if (html) output.insertAdjacentHTML("beforeend", html);
  else if (!cursor.count) output.innerHTML = `<div class="replay-wait">waiting for the first recorded event…</div>`;
  const progress = $("#replay-progress");
  if (progress) progress.value = replay.duration ? String((replay.elapsed / replay.duration) * 1000) : "1000";
  const time = $("#replay-time");
  if (time) time.textContent = `${replayClock(replay.elapsed)} / ${replayClock(replay.duration)}`;
  const play = $("#replay-play");
  if (play) play.textContent = replay.playing ? "pause" : replay.elapsed >= replay.duration ? "replay" : "play";
  output.scrollTop = replay.followOutput ? output.scrollHeight : previousScrollTop;
}

function stopReplay() {
  if (!replay) return;
  replay.playing = false;
  if (replay.raf) cancelAnimationFrame(replay.raf);
  replay.raf = null;
}

function setReplayThinking(show) {
  if (!replay) return;
  replay.showThinking = show;
  const control = $("#replay-show-thinking");
  if (control) control.checked = show;
  if (!replay.events.some(({ node }) => node.message?.reasoning_content != null || node.message?.reasoning != null)) return;
  replay.cursor = null;
  replay.lastFrame = -1;
  paintReplay(true);
}

function setReplayFollow(follow) {
  if (!replay) return;
  replay.followOutput = follow;
  const output = $("#replay-output");
  if (output) output.scrollTop = follow ? output.scrollHeight : 0;
  $("#replay-top")?.classList.toggle("active", !follow);
  $("#replay-live")?.classList.toggle("active", follow);
}

function replayTick(now) {
  if (!replay?.playing) return;
  replay.elapsed = Math.min(replay.duration, ((now - replay.wallStarted) / 1000) * replay.speed);
  if (replay.elapsed >= replay.duration) stopReplay();
  paintReplay();
  if (replay?.playing) replay.raf = requestAnimationFrame(replayTick);
}

function playReplay() {
  if (!replay) return;
  if (replay.elapsed >= replay.duration) replay.elapsed = 0;
  replay.playing = true;
  replay.wallStarted = performance.now() - (replay.elapsed / replay.speed) * 1000;
  replay.raf = requestAnimationFrame(replayTick);
  paintReplay(true);
}

function renderReplay(trace, branches) {
  const container = $("#tm-messages");
  entriesObserver?.disconnect();
  if (!trace) {
    container.innerHTML = emptyState("no trace to replay", "this episode carries no trace data");
    return;
  }
  stopReplay();
  const timing = replayEvents(trace, branches);
  replay = {
    ...timing,
    trace,
    branches,
    skipInference: false,
    showThinking: true,
    followOutput: true,
    elapsed: 0,
    speed: 8,
    playing: false,
    raf: null,
    lastFrame: -1,
    wallStarted: 0,
  };
  container.innerHTML =
    `<div class="replay-shell"><div class="replay-bar"><span class="replay-lights">● ● ●</span>` +
    `<span class="replay-title">${esc(trace.agent?.name || "agent")} · terminal replay</span>` +
    `<span id="replay-timing-badge" class="chip">${timing.hasTiming ? "recorded timing · inferred token cadence" : "untimed trace"}</span></div>` +
    `<div class="replay-controls"><button id="replay-restart" class="btn">↺</button><button id="replay-play" class="btn">play</button>` +
    `<button id="replay-top" class="btn" title="scroll to the beginning (Home)">↑ top</button>` +
    `<button id="replay-live" class="btn active" title="follow new output (End)">↓ live</button>` +
    `<input id="replay-progress" type="range" min="0" max="1000" value="0" aria-label="replay position">` +
    `<span id="replay-time">${replayClock(0)} / ${replayClock(timing.duration)}</span>` +
    `<label class="replay-skip"><input id="replay-skip-inference" type="checkbox"> skip inference</label>` +
    `<label class="replay-skip" title="Press T"><input id="replay-show-thinking" type="checkbox" checked> thinking <kbd>T</kbd></label>` +
    `<span class="replay-control-label">speed</span>` +
    `<select id="replay-speed" aria-label="replay speed"><option value="0.5">0.5×</option><option value="1">1×</option>` +
    `<option value="2">2×</option><option value="4">4×</option><option value="8" selected>8×</option>` +
    `<option value="16">16×</option><option value="32">32×</option></select></div>` +
    `<div id="replay-output" class="replay-output-pane"></div></div>`;
  playReplay();
}

async function setTraceView(view, { persist = true } = {}) {
  if (persist && view !== "replay") preferredTraceView = view;
  stopReplay();
  traceView = view;
  setActive("#tm-view", "view", view);
  if (view === "timeline" || view === "semantic") await ensureTimeline();
  renderEpisode();
  savePrefs();
}

/* trace indices in the order their agents started */
function traceOrder(traces) {
  const start = (trace) => trace.timing?.start ?? Infinity;
  return traces.map((_, i) => i).sort((a, b) => start(traces[a]) - start(traces[b]));
}

function renderEpisode() {
  const ep = currentEpisode;
  if (!ep) return;
  const traces = ep.traces || [];
  if (currentTraceIdx >= traces.length) currentTraceIdx = traceOrder(traces)[0] ?? 0;
  const trace = traces[currentTraceIdx];
  updateHash();
  const branches = trace ? traceBranches(trace) : [];
  if (currentBranchIdx >= branches.length) currentBranchIdx = 0;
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
  const branchTabs = $("#tm-branch-tabs");
  const taskFields = Object.entries(trace?.task?.data || {}).filter(([key, value]) => !TASK_SCAFFOLD_FIELDS.has(key) && value != null);
  const judgeCalls = Array.isArray(trace?.info?.judge_calls) ? trace.info.judge_calls : [];
  const hasEvidence = taskFields.length > 0 || judgeCalls.length > 0;
  branchTabs.hidden = branches.length <= 1 && !hasEvidence;
  branchTabs.innerHTML =
    !branchTabs.hidden
      ? branches
          .map((_, i) => `<button data-branch="${i}" class="${currentEvidenceView == null && i === currentBranchIdx ? "active" : ""}">branch ${i}</button>`)
          .join("") +
        (branches.length > 1
          ? `<button data-branch="-1" class="${currentEvidenceView == null && currentBranchIdx === -1 ? "active" : ""}" title="all branches concatenated top to bottom">all</button>`
          : "")
      : "";
  const evidenceTabs = $("#tm-evidence-tabs");
  evidenceTabs.hidden = !hasEvidence;
  evidenceTabs.innerHTML =
    (taskFields.length
      ? `<button data-evidence="task" class="${currentEvidenceView === "task" ? "active" : ""}">task data</button>`
      : "") +
    (judgeCalls.length
      ? `<button data-evidence="judge" class="${currentEvidenceView === "judge" ? "active" : ""}">judging · ${judgeCalls.length}</button>`
      : "");
  setActive("#trace-view-mode", "mode", state.traces.viewMode);
  renderRolloutList();
  const timeline = traceView === "timeline";
  const semantic = traceView === "semantic";
  const replaying = traceView === "replay";
  if (!replaying) replay = null;
  const graph = timeline || semantic;
  const evidence = currentEvidenceView != null;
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
  $("#tm-tabs-row").hidden = graph || (traceTabs.hidden && branchTabs.hidden && evidenceTabs.hidden);
  $("#tm-messages").hidden = graph;
  $("#tm-timeline").hidden = !graph;
  $("#trace-view-mode").hidden = graph || evidence || replaying || live;
  $("#token-signal").closest(".dd-select").hidden = graph || evidence || replaying || live;
  $("#tm-collapse").hidden = graph || evidence || replaying;
  $("#tm-expand").hidden = graph || evidence || replaying;
  if (!semantic) {
    semanticSelection = null;
    $("#sg-inspector").hidden = true;
  }
  setActive("#tm-view", "view", traceView);
  if (timeline) renderTimeline();
  else if (semantic) renderSemanticGraph();
  else if (replaying) renderReplay(trace, branches);
  else renderMessages(ep, trace, branches);
  renderMeta(ep, trace, branches);
}

/* ----------------------------------------------------------------- report */
/* Markdown from <run>/reports/*.md. Prose is free; claims are
   addressed: [^id] markers reference JSON citation lines, each one a trace
   address plus a verbatim quote the frontend re-checks against the files. */

async function initReport() {
  state.report.loaded = true;
  await refreshReport();
}

async function refreshReport() {
  const rep = state.report;
  const data = await api(`/api/runs/${encodeURIComponent(state.run)}/reports`);
  if (state.report !== rep) return;
  rep.files = data.reports;
  if (!rep.files.length) {
    rep.file = null;
    rep.text = null;
    renderReportSelect();
    $("#report-verify").textContent = "";
    $("#report-status").textContent = "";
    $("#report-body").innerHTML = emptyState("no reports yet", "markdown files in <run>/reports/ appear here");
    return;
  }
  const wanted = rep.wanted && rep.files.find((f) => f.file === rep.wanted)?.file;
  rep.wanted = null;
  const target = wanted || (rep.file && rep.files.find((f) => f.file === rep.file)?.file) || rep.files[0].file;
  const entry = rep.files.find((f) => f.file === target);
  const changed = target !== rep.file || entry.mtime !== rep.mtime;
  rep.file = target;
  renderReportSelect();
  if (changed) await loadReport();
}

async function loadReport() {
  const rep = state.report;
  const file = rep.file;
  const data = await api(`/api/runs/${encodeURIComponent(state.run)}/report?file=${encodeURIComponent(file)}`);
  if (state.report !== rep || rep.file !== file) return;
  rep.text = data.text;
  rep.mtime = data.mtime;
  renderReport();
  if (state.tab === "report") updateHash();
}

function renderReportSelect() {
  const rep = state.report;
  const sel = $("#report-select");
  sel.disabled = !rep.files.length;
  sel.innerHTML = rep.files.length
    ? rep.files
        .map((f) => `<option value="${esc(f.file)}" ${f.file === rep.file ? "selected" : ""}>${esc(f.title || f.file)}</option>`)
        .join("")
    : `<option>no reports</option>`;
  syncDressedSelects();
}

function renderReport() {
  const rep = state.report;
  const { title, body, citations } = parseReport(rep.text || "");
  rep.citations = citations;
  rep.verify = new Map();
  rep.lookup = { summaries: new Map(), episodes: new Map() };
  const ctx = { citations, order: [] };
  const html = mdToHtml(body, ctx);
  rep.order = ctx.order;
  $("#report-body").innerHTML =
    (title ? `<h1 class="report-title">${esc(title)}</h1>` : "") +
    (html || emptyState("empty report", "this report has no content yet"));
  const entry = rep.files.find((f) => f.file === rep.file);
  $("#report-status").textContent = entry ? `${rep.file} · ${fmtAgo(entry.mtime)}` : (rep.file ?? "");
  $("#report-verify").textContent = rep.order.length ? "verifying citations…" : "";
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
  const citations = {};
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
  const lines = src.split("\n");
  const out = [];
  let para = [];
  const flush = () => {
    if (para.length) out.push(`<p>${renderInline(para.join(" "), ctx)}</p>`);
    para = [];
  };
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const fence = /^(```|~~~)\s*(\S*)\s*$/.exec(line);
    if (fence) {
      flush();
      const buf = [];
      for (i++; i < lines.length && !lines[i].startsWith(fence[1]); i++) buf.push(lines[i]);
      out.push(`<pre class="md-code"${fence[2] ? ` data-lang="${esc(fence[2])}"` : ""}><code>${esc(buf.join("\n"))}</code></pre>`);
      continue;
    }
    const heading = /^(#{1,6})\s+(.*)$/.exec(line);
    if (heading) {
      flush();
      const level = heading[1].length;
      out.push(`<h${level}>${renderInline(heading[2], ctx)}</h${level}>`);
      continue;
    }
    if (/^\s*(-{3,}|\*{3,}|_{3,})\s*$/.test(line) && !para.length) {
      out.push("<hr>");
      continue;
    }
    if (/^\s*>/.test(line)) {
      flush();
      const buf = [];
      for (; i < lines.length && /^\s*>/.test(lines[i]); i++) buf.push(lines[i].replace(/^\s*>\s?/, ""));
      i--;
      out.push(`<blockquote>${mdToHtml(buf.join("\n"), ctx)}</blockquote>`);
      continue;
    }
    if (line.includes("|") && /^\s*\|?[\s:|-]+\|?\s*$/.test(lines[i + 1] || "") && (lines[i + 1] || "").includes("-")) {
      flush();
      const cells = (row) => row.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
      const head = cells(line);
      const rows = [];
      for (i += 2; i < lines.length && lines[i].includes("|"); i++) rows.push(cells(lines[i]));
      i--;
      out.push(
        `<div class="md-table-wrap"><table class="md-table"><thead><tr>` +
          head.map((h) => `<th>${renderInline(h, ctx)}</th>`).join("") +
          `</tr></thead><tbody>` +
          rows.map((r) => `<tr>${head.map((_, j) => `<td>${renderInline(r[j] ?? "", ctx)}</td>`).join("")}</tr>`).join("") +
          `</tbody></table></div>`
      );
      continue;
    }
    const li = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/.exec(line);
    if (li) {
      flush();
      const ordered = /\d/.test(li[2][0]);
      const items = [];
      for (; i < lines.length; i++) {
        const m = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/.exec(lines[i]);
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
      out.push(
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
      flush();
      continue;
    }
    para.push(line.trim());
  }
  flush();
  return out.join("\n");
}

function renderInline(text, ctx) {
  let s = esc(text);
  const codes = [];
  s = s.replace(/`([^`]+)`/g, (_, c) => {
    codes.push(c);
    return `\x00${codes.length - 1}\x00`;
  });
  s = s.replace(/\[\^([\w-]+)\]/g, (_, id) => citeChipHtml(id, ctx));
  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+|#[^)\s]*)\)/g, `<a href="$2" target="_blank" rel="noopener">$1</a>`);
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/(^|[\s(])\*([^*\n]+)\*/g, "$1<em>$2</em>");
  s = s.replace(/(^|[\s(])_([^_\n]+)_/g, "$1<em>$2</em>");
  s = s.replace(/\x00(\d+)\x00/g, (_, i) => `<code>${codes[+i]}</code>`);
  return s;
}

function citeChipHtml(id, ctx) {
  let n = ctx.order.indexOf(id) + 1;
  if (!n) n = ctx.order.push(id);
  if (!ctx.citations[id])
    return `<sup class="cite-chip missing" data-cite="${esc(id)}" title="[^${esc(id)}] has no citation definition">?</sup>`;
  return `<sup class="cite-chip" data-cite="${esc(id)}" title="citation ${esc(id)}">${n}</sup>`;
}

/* Whitespace-insensitive exact quote search; returns [start, end) ranges in
   the original text so highlights survive reflowed whitespace. When the quote
   repeats inside the text, optional prefix/suffix (verbatim adjacent text) pick
   the right occurrence. */
function findQuotes(text, quote, prefix = "", suffix = "") {
  const normed = text.replace(/\s\s+|[^\S ]/g, " ");
  const norm = (s) => String(s ?? "").replace(/\s+/g, " ").trim();
  const q = norm(quote);
  if (!q) return [];
  const pre = norm(prefix);
  const post = norm(suffix);
  const ranges = [];
  for (let at = normed.indexOf(q); at >= 0; at = normed.indexOf(q, at + 1)) {
    if (pre && !normed.slice(0, at).trimEnd().endsWith(pre)) continue;
    if (post && !normed.slice(at + q.length).trimStart().startsWith(post)) continue;
    ranges.push([at, at + q.length]);
  }
  if (!ranges.length || normed.length === text.length) return ranges;
  // Recover source offsets only for matches where whitespace collapsed.
  const map = new Uint32Array(normed.length);
  for (let i = 0, j = 0; i < text.length; i++) {
    if (i && /\s/.test(text[i]) && /\s/.test(text[i - 1])) continue;
    map[j++] = i;
  }
  return ranges.map(([lo, hi]) => [map[lo], map[hi - 1] + 1]);
}

const findQuote = (...args) => findQuotes(...args)[0] || null;

function quoteMarkedHtml(text, marks) {
  const ranges = [];
  for (const h of marks) {
    const r = h.quote ? findQuote(text, h.quote, h.prefix, h.suffix) : null;
    if (r) ranges.push([...r, h.reason]);
  }
  if (!ranges.length) return esc(text);
  ranges.sort((a, b) => a[0] - b[0]);
  const merged = [];
  for (const r of ranges) {
    const last = merged[merged.length - 1];
    if (last && r[0] <= last[1]) last[1] = Math.max(last[1], r[1]);
    else merged.push([...r]);
  }
  let out = "";
  let pos = 0;
  for (const [s, e, tip] of merged) {
    out += esc(text.slice(pos, s)) + `<mark class="hl-quote"${tip ? ` data-tip="${esc(tip)}"` : ""}>${esc(text.slice(s, e))}</mark>`;
    pos = e;
  }
  return out + esc(text.slice(pos));
}

/* Citation resolution uses the same read endpoints as the trace viewer. Lookup
   promises live only for the current report render: duplicate references share
   work, while a changed report or rewritten trace never inherits stale evidence. */
const CITATION_KEYS = new Set([
  "run", "step", "kind", "subset", "episode", "trace", "branch",
  "node", "field", "quote", "prefix", "suffix", "note",
]);

async function resolveCitation(c, cache) {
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
  const base = `/api/runs/${encodeURIComponent(run)}/episodes`;
  const summaryKey = `${base}?episode=${encodeURIComponent(c.episode)}&limit=2`;
  if (!cache.summaries.has(summaryKey))
    cache.summaries.set(
      summaryKey,
      api(summaryKey).catch((err) => {
        cache.summaries.delete(summaryKey);
        throw err;
      })
    );
  const list = await cache.summaries.get(summaryKey);
  if (!list.total) return { matched: false, reason: `episode ${c.episode} not found` };
  if (list.total > 1) return { matched: false, reason: `episode ${c.episode} is not unique` };
  const line = list.episodes[0].line;
  const epKey = `${base}/${line}/transcript`;
  if (!cache.episodes.has(epKey))
    cache.episodes.set(
      epKey,
      api(epKey).catch((err) => {
        cache.episodes.delete(epKey);
        throw err;
      })
    );
  const ep = await cache.episodes.get(epKey);
  const trace = (ep.traces || [])[c.trace ?? 0];
  if (!trace) return { matched: false, reason: "trace not found", line };
  let nodes = c.node != null ? [[c.node, (trace.nodes || [])[c.node]]] : (trace.nodes || []).map((n, i) => [i, n]);
  nodes = nodes.filter(([, n]) => n);
  if (c.branch != null && c.branch !== -1) {
    const branch = traceBranches(trace)[c.branch];
    if (!branch) return { matched: false, reason: "branch not found", line };
    nodes = nodes.filter(([i]) => branch.includes(i));
  }
  if (!nodes.length) return { matched: false, reason: `node ${c.node} not found`, line };
  const matches = [];
  for (const [i, node] of nodes) {
    const fields = [
      ["content", messageText(node.message)],
      ["reasoning", reasoningText(node.message?.reasoning_content ?? node.message?.reasoning)],
    ].filter(([field]) => !c.field || c.field === field);
    for (const [field, text] of fields) {
      for (const _ of findQuotes(text, c.quote, c.prefix, c.suffix)) matches.push({ nodeIdx: i, field });
    }
  }
  if (!matches.length)
    return { matched: false, reason: c.node != null ? "quote not found in node" : "quote not found in any node", line };
  if (matches.length > 1) return { matched: false, reason: "quote is ambiguous — add node and prefix or suffix", line };
  return { matched: true, line, ...matches[0] };
}

function paintCitation(id, res) {
  document.querySelectorAll(`.cite-chip[data-cite="${CSS.escape(id)}"]`).forEach((el) => {
    el.classList.toggle("ok", !!res.matched);
    el.classList.toggle("bad", !res.matched);
    el.title = res.matched ? "quote verified against the trace" : `⚠ ${res.reason || "quote not found"}`;
  });
}

async function verifyCitations() {
  const rep = state.report;
  const citations = rep.citations;
  const cache = rep.lookup;
  const ids = rep.order;
  if (!ids.length) return;
  let verified = 0;
  let broken = 0;
  for (const id of ids) {
    let res;
    try {
      res = await resolveCitation(citations[id], cache);
    } catch (err) {
      res = { matched: false, reason: String(err) };
    }
    if (state.report !== rep || rep.lookup !== cache) return;
    rep.verify.set(id, res);
    if (res.matched) verified++;
    else broken++;
    paintCitation(id, res);
    $("#report-verify").textContent = `${verified}/${ids.length} verified${broken ? ` · ${broken} broken` : ""}`;
  }
}

/* ------------------------------------------------------ citation click */
/* a chip is a link: clicking jumps straight to the trace with the quote
   highlighted; the citation's note surfaces on hover over the mark */

async function openCitation(id) {
  const c = state.report.citations[id];
  const rep = state.report;
  const cache = rep.lookup;
  let res = rep.verify.get(id);
  if (!res) {
    try {
      res = await resolveCitation(c, cache);
    } catch (err) {
      res = { matched: false, reason: String(err) };
    }
    if (state.report !== rep || rep.lookup !== cache) return;
    rep.verify.set(id, res);
    paintCitation(id, res);
  }
  if (!res.matched) return toastMsg(`[^${esc(id)}] is broken: ${esc(res.reason || "quote not found")}`);
  await applyViewCommand({
    run: c.run || state.run,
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
  $("#tm-back").hidden = $("#trace-modal").hidden; // way back to the report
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
  if (cmd.run && cmd.run !== state.run) {
    if (!state.runs.some((r) => r.name === cmd.run)) await loadRuns();
    if (!state.runs.some((r) => r.name === cmd.run)) return toastMsg(`unknown run ${esc(cmd.run)}`);
    await selectRun(cmd.run, true);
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
  if (cmd.tab && (cmd.tab !== state.tab || cmd.report || runChanged)) await activateTab(cmd.tab, true);
  else if (cmd.report && state.tab === "report") await initReport();
  else if (runChanged) await activateTab(state.tab, true);
  if (traceCommand) await applyTraceCommand(cmd);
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
  if (!traces.loaded) await initTraces();
  clampStep();
  renderStepControl();
  await loadEpisodes();
  if (cmd.line == null && cmd.episode == null) return;
  const episodes = traces.episodes || [];
  const target = cmd.episode != null ? episodes.find((e) => e.id === cmd.episode) : episodes.find((e) => e.line === cmd.line);
  const line = target?.line ?? cmd.line;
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
  await openEpisode(line, { trace: cmd.trace, branch: cmd.branch });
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
  source.onmessage = (e) => {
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
  state.report.file = e.target.value;
  await loadReport();
});
$("#report-body").addEventListener("click", (e) => {
  const chip = e.target.closest(".cite-chip");
  if (chip) openCitation(chip.dataset.cite);
});

/* ---------------------------------------------------------------- wiring */

$("#run-select").addEventListener("change", (e) => selectRun(e.target.value));
$("#live-toggle").addEventListener("change", async (e) => {
  state.live = e.target.checked;
  if (state.live) await pollDashboard();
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
    if (!wrap || !(wrap.contains(menu) || menu.contains(wrap))) menu.hidden = true;
  });
  const btn = clickedBtn;
  if (btn && wrap) {
    const menu = wrap.querySelector(".dd-menu");
    if (wrap.classList.contains("dd-select")) rebuildSelectMenu(wrap);
    menu.hidden = !menu.hidden;
    if (!menu.hidden && wrap.querySelector("#token-signal") && currentEpisode?._compact) {
      menu.textContent = "loading token signals…";
      ensureTokens(true).then(() => {
        const trace = currentEpisode?.traces?.[currentTraceIdx];
        if (trace) resolveSignal(trace, currentPath(trace, traceBranches(trace)), episodeSignalScales(trace));
        rebuildSelectMenu(wrap);
      }).catch(() => { menu.textContent = "failed to load signals · reopen to retry"; });
    }
    if (!menu.hidden && menu.id === "compare-menu") renderCompareMenu();
  }
});

/* native selects wear the compare-dropdown look: the hidden <select> stays the
   source of truth (existing change listeners keep working), the .dd-menu lists
   its live options each time it opens */
const dressedSelects = new Set();

function rebuildSelectMenu(wrap) {
  const select = wrap.querySelector("select");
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
    const chosen = select.selectedOptions[0]?.textContent ?? "";
    // a labelled select reads like the filter button: an icon, its name, its value
    const label = select.dataset.label;
    const span = wrap.querySelector(".dd-btn span");
    // a labelled select names itself and leaves its value to the menu, where the
    // active option is already marked - the same as the filter button
    if (label && span.textContent !== label) span.innerHTML = `<b class="dd-label">${esc(label)}</b>`;
    if (!label && span.textContent !== chosen) span.textContent = chosen;
    const btn = wrap.querySelector(".dd-btn");
    btn.disabled = select.disabled;
    // a chosen option with nothing to offer greys the trigger too, and hovering it
    // gives the reason without opening the menu
    const chosenOption = select.selectedOptions[0];
    btn.classList.toggle("unavailable", !!chosenOption?.dataset.reason);
    btn.title = chosenOption?.dataset.reason ? chosenOption.title : "";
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
    menu.hidden = true;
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
  const streamed = (state.metrics.evalSeries?.env || []).filter(Boolean);
  return [...new Set([...(meta.train_envs || []), ...(meta.eval_envs || []), ...Object.keys(meta.eval_plan || {}), ...streamed, ...(state.traces.envs || [])])];
}

/* the overview, the traces table and the trace viewer each carry a copy of the
   filter menu over one shared state: a change in any of them shows up in all */
function syncFilterControls() {
  const f = state.filter;
  const t = state.traces;
  const envs = runEnvs();
  const changed = envs.length !== f.envs.length || envs.some((e, i) => e !== f.envs[i]);
  f.envs = envs;
  if (f.env && !f.envs.includes(f.env)) f.env = "";
  for (const sel of document.querySelectorAll(".flt-env")) {
    if (changed || sel.options.length !== envs.length + 1) sel.innerHTML = `<option value="">all envs</option>` + envs.map(e => `<option value="${esc(e)}">${esc(e)}</option>`).join("");
    if (sel.value !== f.env) sel.value = f.env;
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
      await Promise.all([loadEpisodes(), loadHistogram()]);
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
for (const [tab, view] of Object.entries(CHART_VIEWS)) {
  $(view.search).addEventListener(
    "input",
    debounce(() => {
      state.metrics.searches[tab] = $(view.search).value;
      renderMetricsBody();
      savePrefs();
    }, 50)
  );
  for (const action of ["collapse", "expand"]) $(`#${tab}-${action}`)?.addEventListener("click", () => {
    const closed = action === "collapse";
    for (const part of document.querySelectorAll(`${view.body} .metric-part`)) {
      part.classList.toggle("closed", closed);
      if (part.firstChild) part.firstChild.open = !closed;
      if (!activeFilter) state.metrics.collapsedSections[closed ? "add" : "delete"](part.dataset.name);
    }
    savePrefs();
  });
  $(`#${tab}-smooth`).addEventListener("input", (e) => {
    state.metrics.smooth = +e.target.value;
    syncSmoothControls();
    updateCharts();
    savePrefs();
  });
}

// remember collapsed sections across re-renders; charts created while hidden
// have zero width, so resize on expand ("toggle" doesn't bubble → capture)
for (const body of chartBodies())
  body.addEventListener(
    "toggle",
    (e) => {
      const section = e.target;
      if (!section.isConnected || !section.matches?.("details.section")) return;
      section.parentElement.classList.toggle("closed", !section.open);
      if (activeFilter || section.open !== state.metrics.collapsedSections.has(section.dataset.name)) return;
      if (section.open) state.metrics.collapsedSections.delete(section.dataset.name);
      else state.metrics.collapsedSections.add(section.dataset.name);
      savePrefs();
    },
    true
  );

// drag a pane header to reorder within its section (order persisted by title)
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

/* wandb-style resize handles: resizing one pane resizes all of them */
for (const body of chartBodies()) body.addEventListener("pointerdown", (e) => {
  const grip = e.target.closest("[data-rz]");
  if (!grip) return;
  e.preventDefault();
  const mode = grip.dataset.rz;
  const card = grip.closest(".chart-card");
  const startX = e.clientX;
  const startY = e.clientY;
  const startW = card.clientWidth;
  const startH = state.metrics.paneH;
  document.body.classList.add("resizing");
  document.body.style.cursor = mode === "x" ? "ew-resize" : mode === "y" ? "ns-resize" : "nwse-resize";
  let raf = 0;
  const move = (ev) => {
    if (mode !== "y") state.metrics.paneMin = Math.round(Math.max(220, Math.min(900, startW + ev.clientX - startX)));
    if (mode !== "x") state.metrics.paneH = Math.round(Math.max(90, Math.min(420, startH + ev.clientY - startY)));
    if (!raf)
      raf = requestAnimationFrame(() => {
        raf = 0;
        applyPaneSize();
      });
  };
  const up = () => {
    window.removeEventListener("pointermove", move);
    window.removeEventListener("pointerup", up);
    document.body.classList.remove("resizing");
    document.body.style.cursor = "";
    applyPaneSize();
    savePrefs();
  };
  window.addEventListener("pointermove", move);
  window.addEventListener("pointerup", up);
});

$("#attempt-select").addEventListener("change", async (e) => {
  state.logs.attempt = e.target.value;
  state.logs.buffers = new Map();
  state.logs.paneFile = {};
  await loadLogfiles();
  await pollLogs();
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
  await pollLogs(false);
  renderAllLogPanes();
});
$("#log-panes").addEventListener("click", (e) => {
  const btn = e.target.closest(".lp-max");
  if (!btn) return;
  const comp = btn.closest(".log-pane").dataset.comp;
  state.logs.maximized = state.logs.maximized === comp ? null : comp;
  $("#log-panes").classList.toggle("maxed", !!state.logs.maximized);
  btn.closest(".log-pane").classList.toggle("maximized", !!state.logs.maximized);
  btn.title = state.logs.maximized ? "restore" : "maximize";
  btn.textContent = state.logs.maximized ? "⤡" : "⤢";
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
  await pollLogs(false);
  renderAllLogPanes();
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
  const traces = state.traces;
  traces.mode = mode;
  traces.bin = null;
  clampStep();
  await Promise.all([loadEpisodes(), loadHistogram()]);
  savePrefs();
  if (inModal) await reopenFirstEpisode();
}

/* filter changes keep the open viewer in sync: hold the current episode when
   it survives the filter, land on the first one otherwise */
async function refreshModalList() {
  if ($("#trace-modal").hidden) return;
  if (filteredRollouts().some(rolloutActive)) renderRolloutList();
  else await reopenFirstEpisode();
}

/* after a filter change inside the viewer, land on the first episode of the
   new subset (line numbers don't correspond across files) */
async function reopenFirstEpisode() {
  renderModalStep();
  const first = filteredRollouts()[0];
  if (first) return first.live ? openLiveTrace(first.live.trace) : openEpisode(first.line);
  currentLive = null;
  currentLine = null;
  currentEpisode = null;
  updateHash();
  renderRolloutList();
  resetTranscript(emptyState("no episodes", "nothing here for the current filters"));
  $("#tm-meta").innerHTML = "";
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
    if (Math.abs(wrap.scrollTop - wrap.lastRender) >= episodeRowH * 3) renderEpisodeRows();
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
$("#tm-back").addEventListener("click", () => {
  closeDrawer();
  activateTab("report");
});
$("#drawer-backdrop").addEventListener("click", closeDrawer);
function shiftStep(delta) {
  const idx = state.traces.steps.findIndex((s) => s.step === state.traces.step);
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
  await ensureTokens();
  renderEpisode();
  savePrefs();
});
$("#trace-view-mode").addEventListener("click", async (e) => {
  const btn = e.target.closest("[data-mode]");
  if (!btn || btn.dataset.mode === state.traces.viewMode) return;
  state.traces.viewMode = btn.dataset.mode;
  setActive("#trace-view-mode", "mode", state.traces.viewMode);
  await ensureTokens();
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
    const branch = branches.findIndex((path) => path.includes(node));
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
  requestAnimationFrame(() => {
    const entry =
      pendingTimelineCall == null
        ? pendingTimelineNode == null
          ? null
          : $(`#tm-messages [data-node="${pendingTimelineNode}"]`)
        : $(`#tm-messages [data-call-index="${pendingTimelineCall}"]`);
    entry?.scrollIntoView({ block: "center" });
    const details = entry?.closest("details");
    if (details) {
      details.open = true;
      clearSemanticTranscriptOrigin();
      details.classList.add("semantic-origin");
      semanticTranscriptOrigin = details;
    }
    pendingTimelineNode = null;
    pendingTimelineCall = null;
  });
}

document.addEventListener("click", () => clearSemanticTranscriptOrigin());

$("#tm-timeline").addEventListener("click", async (e) => {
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
    renderSemanticGraph();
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
$("#tm-timeline").addEventListener("mouseover", (e) => {
  const target = e.target.closest("[data-timeline-tip]");
  if (!target) return;
  const payload = JSON.parse(target.dataset.timelineTip);
  timelineTip.innerHTML =
    `<div class="tl-tooltip-kind">${esc(payload.kind)}</div><div class="tl-tooltip-title">${esc(payload.title)}</div>` +
    `${payload.snippet ? `<div class="tl-tooltip-snippet">${esc(payload.snippet)}</div>` : ""}` +
    `<dl>${payload.rows.map(([key, value]) => `<dt>${esc(key)}</dt><dd>${esc(value)}</dd>`).join("")}</dl>` +
    `<div class="tl-tooltip-hint">${esc(payload.hint)}</div>`;
  timelineTip.hidden = false;
  moveTimelineTip(e);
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
$("#tm-collapse").addEventListener("click", () =>
  document.querySelectorAll("#tm-messages details").forEach((d) => (d.open = false))
);
$("#tm-expand").addEventListener("click", () =>
  document.querySelectorAll("#tm-messages details").forEach((d) => (d.open = true))
);
$("#tm-messages").addEventListener("click", (e) => {
  if (e.target.closest("#replay-top")) {
    setReplayFollow(false);
    return;
  }
  if (e.target.closest("#replay-live")) {
    setReplayFollow(true);
    return;
  }
  if (e.target.closest("#replay-play")) {
    replay?.playing ? stopReplay() : playReplay();
    paintReplay(true);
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
    const node = trace.nodes?.[+btn.dataset.copy];
    if (node) copyText(messageText(node.message), btn);
    return;
  }
  if (btn.dataset.copyTask != null) {
    const value = trace.task?.data?.[btn.dataset.copyTask];
    if (value != null) copyText(evidenceText(value), btn);
    return;
  }
  if (btn.dataset.copyJudge != null) {
    const record = trace.info?.judge_calls?.[+btn.dataset.copyJudge];
    if (record) copyText(JSON.stringify(record, null, 2), btn);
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
    const rendered = trace.rendered_tokens;
    const selected = currentBranchIdx === -1 ? rendered?.all_nodes : rendered?.paths?.[currentBranchIdx];
    if (btn.dataset.copyRendered === "text") {
      if (selected?.text != null) copyText(selected.text, btn);
      return;
    }
    const path = currentPath(trace, traceBranches(trace));
    const ids = path.flatMap((index) => trace.nodes?.[index]?.token_ids || []);
    return copyText(JSON.stringify(ids), btn);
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
  paintReplay(true);
  if (wasPlaying) playReplay();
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
    paintReplay(true);
    if (wasPlaying) playReplay();
    return;
  }
  if (!e.target.matches("#replay-speed")) return;
  const wasPlaying = replay.playing;
  stopReplay();
  replay.speed = +e.target.value;
  if (wasPlaying) playReplay();
});
$("#tm-meta").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-copytext]");
  if (btn) copyText(btn.dataset.copytext, btn);
});

function resizeCharts() {
  // Keep offscreen sections as tall as their grids.
  const body = $("#metrics-body"), width = body.clientWidth - 10;
  for (const part of body.querySelectorAll(".metric-part")) {
    const cols = Math.max(1, Math.floor((width - part.indent + 12) / (state.metrics.paneMin + 12)));
    part.style.setProperty("--rows", Math.ceil(part.keys.length / cols));
  }
  for (const body of chartBodies()) body.style.setProperty("--pane-h", `${chartHeight()}px`);
  drawSwarms();
  drawTiming();
  for (const entry of state.metrics.charts) {
    if (entry.u) entry.u.setSize({ width: chartWidth(entry.card), height: chartHeight() });
    // unmounted (lazy) and no-data cards track the pane height too
    if (entry.card.style.minHeight) entry.card.style.minHeight = `${chartHeight() + 40}px`;
    const empty = entry.card.querySelector(".chart-empty");
    if (empty) empty.style.height = `${chartHeight()}px`;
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
  localStorage.setItem(
    "prl-dash",
    JSON.stringify({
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
    })
  );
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

let ticking = false;
async function pollDashboard() {
  if (!state.live || ticking) return;
  ticking = true;
  try {
    // keep the run list fresh so new runs register without a page refresh;
    // it runs concurrently with the tab poll (they're independent requests)
    const runsRefresh = loadRuns();
    if (!state.run) {
      await runsRefresh;
      const first = state.runs[0]?.name;
      if (first) await selectRun(first);
      return;
    }
    renderOverview(); // keeps the duration field ticking
    syncDressedSelects();
    if (isChartTab() && state.metrics.loaded) await fetchMetrics();
    else if (state.tab === "logs" && state.logs.loaded) await pollLogs();
    else if (state.tab === "traces" && state.traces.loaded) await refreshTraces();
    else if (state.tab === "report" && state.report.loaded) await refreshReport();
    await runsRefresh;
  } catch (err) {
    console.warn("poll failed", err);
  } finally {
    ticking = false;
  }
}

setInterval(pollDashboard, POLL_MS);

/* live rollouts change turn by turn; while the traces tab is open their rows
   (and an open live trace) refresh once a second, the rest of the tab at POLL_MS */
const LIVE_POLL_MS = 1000;
async function pollLive() {
  if (!state.live || !state.run || state.tab !== "traces" || !state.traces.loaded) return;
  if (state.traces.mode !== "stream" || !state.filter.status.live) return;
  await loadLive();
}
setInterval(pollLive, LIVE_POLL_MS);
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) pollDashboard();
});
window.addEventListener("hashchange", () => {
  if (location.hash !== renderedHash) location.reload();
});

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
  state.tab = params.get("tab") || "overview";
  state.report.wanted = params.get("report");
  hadHashRun = !!params.get("run");
  setActive("#tabs", "tab", state.tab);
  document.querySelectorAll("main > section").forEach((s) => (s.hidden = s.id !== `tab-${state.tab}`));
  await loadRuns();
  const wanted = params.get("run");
  const run = state.runs.find((r) => r.name === wanted)?.name ?? state.runs[0]?.name;
  if (run) await selectRun(run);
  else $("#overview-body").innerHTML = emptyState("no runs found", `nothing to show in ${state.outputDir ?? "the output directory"}`);
  const trace = params.get("trace");
  if (run === wanted && trace) {
    try {
      if (!state.traces.loaded) await initTraces();
      if (state.traces.live.some((row) => row.trace === trace)) await openLiveTrace(trace);
      else {
        const data = await api(`/api/runs/${encodeURIComponent(run)}/episodes?trace=${encodeURIComponent(trace)}&limit=1`);
        const episode = data.episodes[0];
        if (episode) await openEpisode(episode.line, { traceId: trace });
        else toastMsg(`trace ${esc(trace)} not found in this run`);
      }
    } catch (err) {
      toastMsg(`could not open trace ${esc(trace)}: ${esc(err.message)}`);
    }
  }
  initializing = false;
  connectViewEvents();
})();
