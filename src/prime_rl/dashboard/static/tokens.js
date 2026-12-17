// Keeping a multi-megabyte sequence in a single inline formatting context
// can spend seconds in text shaping. Split at line endings and let the
// browser skip layout outside the viewport. Text stays searchable and the
// copy button always uses the untouched sequence.
function setRenderedText(pre, text) {
  if (text.length <= 16384) {
    pre.textContent = text;
    return;
  }
  const pages = document.createDocumentFragment();
  for (let start = 0; start < text.length;) {
    const target = start + 4096;
    const next = text.slice(target, target + 65536).indexOf("\n");
    let end = next >= 0 ? target + next + 1 : text.length;
    if (next < 0 && end > target + 65536) {
      // Cap the shaping cost even for a multi-megabyte line. Allow a
      // visual wrap here, without adding to the text or splitting an emoji.
      end = textWrapAt(text, start, start + 32768);
    }
    const chunk = text.slice(start, end);
    const page = document.createElement("span");
    page.className = "rendered-page";
    appendTextRuns(page, chunk);
    const lines = Math.ceil(chunk.length / 90) + (chunk.match(/\n/g)?.length ?? 0);
    page.style.containIntrinsicBlockSize = `auto ${lines * 17}px`;
    pages.appendChild(page);
    start = end;
  }
  pre.replaceChildren(pages);
}

function renderedSelection(episode) {
  const result = episode._rendered;
  if (result?.trace === currentTraceIdx && result.branch === currentBranchIdx &&
      result.version === episode._signalVersion) return result;
  return null;
}

// Preserve every candidate near a KL tie. Math.exp(d) - d - 1 may be
// larger inside the interval than at either endpoint after rounding.
const packedDeltas = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

// A native binary read exposes progress without copying every chunk
// into JS. Keep large clipboard downloads in the browser's Blob store.
function readTokenBytes(path, options, type) {
  return readView(path, options.signal, null, async (request, _, pinned) => {
    const xhr = new XMLHttpRequest();
    xhr.open(options.method ?? "GET", pinned.replace(/^\//, ""));
    xhr.responseType = type;
    for (const [name, value] of Object.entries(options.headers ?? {})) xhr.setRequestHeader(name, value);
    await new Promise((resolve, reject) => {
      xhr.onprogress = () => request.progress();
      xhr.onload = resolve;
      xhr.onerror = () => reject(new Error("token download failed"));
      xhr.onabort = () => reject(new DOMException("Cancelled", "AbortError"));
      request.controller.signal.addEventListener("abort", () => xhr.abort(), {once: true});
      xhr.send(options.body);
    });
    const data = xhr.response;
    if (xhr.status < 200 || xhr.status >= 300) {
      const text = type === "blob" ? await data.text() : new TextDecoder().decode(data);
      throw Object.assign(new Error(`${path}: ${xhr.status} ${text}`), {status: xhr.status});
    }
    if (type === "blob" || xhr.getResponseHeader("Content-Type")?.startsWith("application/x-prime-rl-signals")) return data;
    return JSON.parse(new TextDecoder().decode(data));
  });
}

async function signalApi(path, options) {
  const response = await readTokenBytes(path, options, "arraybuffer");
  if (!(response instanceof ArrayBuffer)) return response;
  // The metadata line is padded to an 8-byte boundary. Each integer
  // count replaces a large array whose values follow in the same order.
  const bytes = new Uint8Array(response);
  let cursor = bytes.indexOf(10) + 1;
  if (!cursor || cursor % 8) throw new Error("invalid signal metadata");
  const body = JSON.parse(new TextDecoder().decode(bytes.subarray(0, cursor - 1)));
  for (const item of body.traces ?? body) {
    if (typeof item.deltas !== "number") continue;
    const end = cursor + 8 * item.deltas;
    if (!Number.isSafeInteger(item.deltas) || item.deltas < 0 || end > bytes.length) throw new Error("invalid signal array");
    item.deltas = new Float64Array(bytes.buffer, cursor, item.deltas);
    cursor = end;
  }
  if (cursor !== bytes.length) throw new Error("unexpected signal bytes");
  return body;
}

function mismatchScale(deltas) {
  let maxKl = 0;
  for (let i = 0; i < deltas.length; i++) {
    const d = deltas[i];
    maxKl = Math.max(maxKl, Math.exp(d) - d - 1);
  }
  return maxKl;
}

async function tokenRequest(episode, line, endpoint, parameters, body, signal) {
  const options = postJSON(body, signal);
  const load = () => {
    const url = `/api/runs/${encodeURIComponent(state.run)}/episodes/${line}/${endpoint}`;
    const path = url + "?" + new URLSearchParams({ ...parameters, version: episode._signalVersion });
    if (parameters.packed) return signalApi(path, options);
    if (parameters.download) return readTokenBytes(path, options, "blob");
    return readViewBody(path, signal, "json", options);
  };
  try {
    return await load();
  } catch (err) {
    if (err.status !== 409 || episode !== currentEpisode || signal?.aborted) throw err;
    await signalCoverage(episode, line, true, episode._signalVersion);
    if (episode !== currentEpisode || signal?.aborted) throw err;
    return load();
  }
}

function tokenTarget() {
  if (currentLive || traceView !== "transcript" || currentEvidenceView != null) return null;
  if (state.traces.viewMode === "rendered") return `${currentTraceIdx}:${currentBranchIdx}`;
  return $("#token-signal").value ? "overlay" : null;
}

function cancelStaleTokens(episode) {
  const pending = episode._tokensPending;
  if (pending && pending.key !== tokenTarget()) {
    pending.controller.abort();
    delete episode._tokensPending;
  }
}

function ensureTokens() {
  const episode = currentEpisode, line = currentLine;
  const trace = currentTraceIdx, branch = currentBranchIdx;
  const key = tokenTarget();
  if (!episode || !key) return;
  const rendered = state.traces.viewMode === "rendered";
  if (!rendered && episode._signalVersion) return;
  const target = episode.traces[trace];
  if (!target?.nodes?.some(n => n.token_count) || (rendered && renderedSelection(episode))) return;
  if (episode._tokensPending?.key === key) return episode._tokensPending.promise;
  episode._tokensPending?.controller.abort();
  const controller = new AbortController();
  const current = () => episode === currentEpisode && !controller.signal.aborted && tokenTarget() === key;
  const pending = { key, controller };
  episode._tokensPending = pending;
  return pending.promise = (async () => {
    try {
      await signalCoverage(episode, line);
      if (!current()) return;
      if (rendered && trace === currentTraceIdx && branch === currentBranchIdx) {
        const path = currentPath(target, traceBranches(target));
        const data = await tokenRequest(episode, line, "rendered", { trace, paged: true }, path, controller.signal);
        if (!current()) return;
        episode._rendered = { ...data, version: episode._signalVersion, trace, branch };
      }
    } catch (err) {
      if (!current()) return;
      episode._tokenError = { key, message: err.message };
    } finally {
      if (episode._tokensPending === pending) delete episode._tokensPending;
    }
    return true;
  })();
}

function loadTranscriptTokens(episode, container) {
  const rendered = state.traces.viewMode === "rendered";
  const key = tokenTarget();
  if (key && episode._tokenError?.key === key) {
    container.innerHTML = emptyState("could not load tokens", episode._tokenError.message) +
      '<button class="chip" data-retry-coverage>retry</button>';
    return true;
  }
  const pending = ensureTokens();
  if (!pending) return false;
  const version = ++episodeEnrichmentVersion;
  pending.then((changed) => {
    if (changed && episode === currentEpisode && version === episodeEnrichmentVersion && traceView === "transcript") renderEpisode();
  });
  if (rendered) container.innerHTML = '<div class="chart-empty">loading rendered text…</div>';
  return rendered;
}

async function copyTokenPath(button, trace) {
  const episode = currentEpisode;
  const path = currentPath(trace, traceBranches(trace));
  const options = { trace: currentTraceIdx, ids: button.dataset.copyRendered === "ids", download: true };
  return copyTextBlob(button, tokenRequest(episode, currentLine, "rendered", options, path));
}

async function copyTextBlob(button, blob) {
  button.disabled = true;
  clearTimeout(button.copyTimer);
  button.classList.remove("copied");
  const original = button.dataset.copyTitle ?? button.title;
  try {
    if (navigator.clipboard?.write && typeof ClipboardItem === "function") {
      // Keep the user gesture while the offscreen pages are still arriving.
      const data = blob.then(b => b.slice(0, b.size, "text/plain"));
      // Clipboard permission checks may defer subscription to the blob.
      // Observe a failed fetch immediately, even when the write is pending.
      const write = async () => navigator.clipboard.write([new ClipboardItem({ "text/plain": data })]);
      await Promise.all([data, write()]);
    } else {
      const text = await (await blob).text();
      await navigator.clipboard.writeText(text);
    }
    button.classList.add("copied");
    button.copyTimer = setTimeout(() => button.classList.remove("copied"), 700);
    button.title = original;
    delete button.dataset.copyTitle;
  } catch (err) {
    button.dataset.copyTitle = original;
    button.title = `copy failed, click to retry (${err.message})`;
  } finally {
    button.disabled = false;
  }
}

// Closed tool results and distant messages keep their transcript entries
// without a per-token DOM. A rendered page and a signal overlay share the
// same viewport queue, but rendered text loads one larger page at a time.
let tokenView = null;

function releaseTokenView() {
  if (!tokenView) return;
  tokenView.observer.disconnect();
  tokenView.near.clear();
  tokenView.held.clear();
  tokenView.controller.abort();
  tokenView = null;
  tokTip.hidden = true;
}

function tokenPages(container, episode, options) {
  const text = !!options.rendered;
  const ready = text ? "ready" : "painted";
  const view = tokenView = {
    container, episode, trace: currentTraceIdx, line: currentLine, version: episode._signalVersion,
    controller: new AbortController(), near: new Set(), held: new Set(), ready, ...options,
  };
  view.observer = new IntersectionObserver(entries => {
    if (view !== tokenView) return;
    const retired = [];
    for (const {target, isIntersecting, boundingClientRect: box} of entries) {
      view.held.delete(target);
      if (isIntersecting && (text || box.width)) view.near.add(target);
      else {
        view.near.delete(target);
        if (!target.dataset[ready] || !target.isConnected) continue;
        if (!text && holdsMessagePage(target)) view.held.add(target);
        else retired.push([target, box.height]);
      }
    }
    for (const [host, height] of retired) {
      delete host.dataset[ready];
      host.style.minHeight = Math.max(18, height) + "px";
      host.replaceChildren();
    }
    paintTokens(view);
  }, {root: container, rootMargin: text ? "900px 0px" : "400px 0px"});
  return view;
}

function showRenderedText(pre, container, episode) {
  const rendered = renderedSelection(episode);
  if (!rendered.pages) return setRenderedText(pre, rendered.text);
  const trace = episode.traces[currentTraceIdx];
  const view = tokenPages(container, episode, {rendered, path: currentPath(trace, traceBranches(trace))});
  const fragment = document.createDocumentFragment();
  const height = Math.min(Math.ceil(rendered.pageSize * 0.8), Math.floor(16000000 / rendered.pages));
  for (let i = 0; i < rendered.pages; i++) {
    const page = document.createElement("span");
    page.className = "text-portion";
    page.dataset.part = i;
    if (!i) {
      page.dataset.ready = "1";
      setRenderedText(page, rendered.text);
      view.near.add(page);
    } else page.style.minHeight = height + "px";
    fragment.appendChild(page);
    view.observer.observe(page);
  }
  pre.replaceChildren(fragment);
}

function visibleTextPage(view, pages) {
  // scrollIntoView can leave a fraction of a pixel of the preceding
  // placeholder visible. Anchor on the largest visible portion.
  const frame = view.container.getBoundingClientRect();
  let best, height = 0;
  for (const page of pages) {
    const box = page.getBoundingClientRect();
    const overlap = Math.min(frame.bottom, box.bottom) - Math.max(frame.top, box.top);
    if (overlap > height) { best = page; height = overlap; }
  }
  return best;
}

const TOKEN_PARTS_LIMIT = 64;

// Rendered text is a single sequence. Nearby short nodes can share a
// placeholder and be painted together, with each one's token offsets intact.
function renderedTokenHosts(trace, path) {
  let html = "", count = 0;
  const group = [];
  const flush = () => {
    html += tokenHost(group.join(","), count);
    count = 0;
    group.length = 0;
  };
  for (const index of path) {
    const length = Number(trace.nodes[index]?.token_count);
    if (!(length > 0)) continue;
    if (group.length && (group.length === TOKEN_PARTS_LIMIT || count + length > currentEpisode._pageSize)) flush();
    group.push(index);
    count += length;
  }
  if (group.length) flush();
  return html;
}

function tokenHost(index, count) {
  const size = currentEpisode._pageSize;
  let html = "";
  for (let start = 0; start < count; start += size) {
    const length = Math.min(count - start, size);
    const height = Math.max(18, Math.round(length * 0.75));
    html += `<span class="token-host muted" data-tokens="${index}" data-part="${start / size}" data-count="${length}" style="min-height:${height}px">loading tokens…</span>`;
  }
  return html;
}

function observeTokenHosts(container, episode, signal, scales) {
  if (!signal || !episode._signalVersion) return;
  if (!tokenView) tokenPages(container, episode, {signal, scales});
  for (const host of container.querySelectorAll("[data-tokens]:not([data-observed])")) {
    host.dataset.observed = "1";
    tokenView.observer.observe(host);
  }
}

async function paintTokens(view) {
  if (view.loading) return;
  view.loading = true;
  let page;
  try {
    while (view === tokenView) {
      const {episode, line, rendered, signal, trace, scales, near} = view;
      const waiting = [...near].filter(host => !host.dataset[view.ready]);
      if (!waiting.length) return;
      // A jump can leave a small piece of the previous page visible.
      // Prefer the page occupying the largest part of the viewport.
      page = waiting.length === 1 ? waiting[0] : visibleTextPage(view, waiting) || waiting[0];
      if (rendered) {
        const part = +page.dataset.part;
        const params = {trace, part, paged: true};
        const data = part ? await tokenRequest(episode, line, "rendered", params, view.path, view.controller.signal) : rendered;
        if (view !== tokenView) return;
        if (episode._signalVersion !== view.version) return renderEpisode();
        if (!near.has(page)) continue;
        if (data.text == null || data.pages !== rendered.pages) throw new Error("could not read this text page");
        const anchor = visibleTextPage(view, near);
        const restore = messageAnchor(view, anchor ? [anchor] : []);
        setRenderedText(page, data.text);
        page.style.minHeight = "";
        page.dataset.ready = "1";
        restore();
        continue;
      }
      if (page !== waiting[0]) {
        waiting.splice(waiting.indexOf(page), 1);
        waiting.unshift(page);
      }
      const hosts = [], parts = [];
      let tokens = 0, short = episode._shortParts > TOKEN_PARTS_LIMIT;
      for (const host of waiting) {
        const indices = host.dataset.tokens.split(",");
        const count = +host.dataset.count;
        short &&= +host.dataset.part === 0 && tokens + count <= episode._pageSize;
        const limit = short ? episode._shortParts : TOKEN_PARTS_LIMIT;
        if (parts.length + indices.length > limit) break;
        hosts.push({host, start: parts.length, count: indices.length});
        for (const index of indices) parts.push([+index, +host.dataset.part]);
        tokens += count;
        if (tokens >= 8192 || parts.length >= limit) break;
      }
      if (!hosts.length) return;
      const parameters = { trace, signal };
      if (signal === "mismatch_kl" && scales.deferred) {
        parameters.normalize = true;
        if (packedDeltas) parameters.packed = true;
      }
      if (parts.length > TOKEN_PARTS_LIMIT) parameters.short = true;
      let data;
      try {
        data = await tokenRequest(episode, line, "tokens", parameters, parts, view.controller.signal);
      } catch (err) {
        if (!parameters.short || ![400, 413].includes(err.status)) throw err;
        delete episode._shortParts;
        continue;
      }
      if (view !== tokenView) return;
      if (episode._signalVersion !== view.version) return renderEpisode();
      if (parameters.normalize) {
        scales.maxKl = mismatchScale(data[0].deltas);
        delete scales.deferred;
      }
      for (const {host, start, count} of hosts) {
        if (view !== tokenView) return;
        if (!near.has(host) || !host.isConnected) continue;
        let html = "";
        for (let i = start; i < start + count; i++)
          html += renderTokenNode(data[i], signal, scales, parts[i][1] * episode._pageSize);
        host.innerHTML = html;
        host.style.minHeight = "";
        host.classList.remove("muted");
        host.dataset.painted = "1";
        if (+host.dataset.count > 512) await new Promise(requestAnimationFrame);
      }
    }
  } catch (err) {
    if (view !== tokenView) return;
    if (view.rendered && page)
      page.innerHTML = `<button class="chip" data-text-retry>retry loading text</button> ${esc(err.message)}`;
    else for (const host of view.near) if (!host.dataset.painted)
      host.innerHTML = `<button class="chip" data-token-retry>retry loading tokens</button> ${esc(err.message)}`;
  } finally {
    view.loading = false;
  }
}
