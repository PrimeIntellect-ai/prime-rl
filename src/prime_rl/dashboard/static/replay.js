// Terminal replay over the current branch of a finished trace.

function replayClock(seconds) {
  const safe = Math.max(0, seconds || 0);
  const minutes = Math.floor(safe / 60);
  return `${minutes}:${(safe % 60).toFixed(1).padStart(4, "0")}`;
}

function replayEvents(trace, branches, skipInference = false) {
  const path = currentPath(trace, branches);
  const nodes = trace.nodes || [];
  const calls = callList(trace.calls);
  // Most long traces have a call for each turn. An array avoids a
  // second large hash table. Keep sparse branches proportional to calls.
  const dense = calls.length * 6 >= nodes.length ? new Array(nodes.length) : null;
  const sparse = dense ? null : new Map();
  for (const call of calls) {
    const i = call?.node;
    if (!Number.isInteger(i) || i < 0 || i >= nodes.length) continue;
    if (dense) dense[i] ??= call;
    else if (!sparse.has(i)) sparse.set(i, call);
  }
  // Prompt nodes can be committed at response time even though the model
  // saw them before the request. Walking backwards lets us clamp each
  // prompt to the next call start as we build the event list.
  const events = new Array(path.length);
  let origin = Infinity, nextCall = null, hasTiming = false;
  for (let i = path.length - 1; i >= 0; i--) {
    const index = path[i], node = nodes[index];
    const linked = dense ? dense[index] : sparse.get(index);
    const time = linked?.time;
    let start = time?.start > 0 ? time.start : node.timestamp > 0 ? node.timestamp : null;
    let end = time?.end > 0 ? time.end : start;
    const timed = start != null;
    hasTiming ||= timed;
    if (time?.start > 0) nextCall = start;
    else if (nextCall != null && (!timed || start > nextCall)) start = end = nextCall;
    origin = Math.min(origin, start ?? Infinity, end ?? Infinity);
    events[i] = { node, linked, start, end, timed, at: 0 };
  }
  if (origin === Infinity) origin = 0;
  // Normalize this private event list in place. Keep the previous
  // unskipped end for tool gaps even when replay skips inference.
  let cursor = 0, virtualClock = 0;
  for (let i = 0; i < events.length; i++) {
    const event = events[i];
    const at = event.start == null ? cursor : Math.max(cursor, event.start - origin);
    if (skipInference && i && event.node.message?.role === "tool")
      virtualClock += Math.max(0, at - cursor);
    cursor = event.end == null ? at : Math.max(at, event.end - origin);
    event.at = skipInference ? virtualClock : at;
    event.end = skipInference ? virtualClock : cursor;
  }
  return { events, duration: skipInference ? virtualClock : cursor, hasTiming };
}

// Keep laid-out text while revealing a response. The HTML renderer
// separates mixed-script runs with comments. Rebuild at run and section
// boundaries so Find, selection and the page layout budget stay intact.
function extendReplayText(slot, text, blocks, limit) {
  if (text.length >= limit) {
    // Only the pinned tail has a measured height guaranteed to survive a
    // rebuild. Offscreen sections must drop remembered intrinsic sizes.
    if (!replay.followOutput || !slot.firstElementChild ||
        slot.hasAttribute("data-revealing") !== (limit === REPLAY_TEXT_LIMIT)) return false;
    const next = slot.cloneNode(false);
    const marker = document.createElement("span");
    marker.dataset.entryText = blocks.push({ text, ranges: [] }) - 1;
    next.append(marker);
    fillEntryText(next, blocks, true);
    for (const [i, section] of [...next.children].entries()) {
      const old = slot.children[i];
      if (!old) slot.append(section);
      else if (old.style.contentVisibility !== "visible" || !old.isEqualNode(section)) old.replaceWith(section);
    }
    return true;
  }
  const last = slot.lastChild;
  if (last?.nodeType !== Node.TEXT_NODE) return false;
  slot.runCount ??= (slot.childNodes.length + 1) / 2;
  if (slot.runCount !== (textRuns(text)?.length || 1)) return false;
  const plain = text.replace(/\r\n?/g, "\n").replaceAll("\0", "");
  const previous = slot.textContent;
  if (!plain.startsWith(previous)) return false;
  if (plain.length === previous.length) return true;
  const more = plain.slice(previous.length);
  // Bound repeated shaping of the tail without splitting a word or grapheme.
  if (last.length >= 512 && /[ \t\n]$/.test(previous) && more.charCodeAt(0) < 128) slot.append(more);
  else last.appendData(more);
  return true;
}

function replayNodeHtml(event, elapsed, pendingTools, blocks, row) {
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
  const style = role === "system" ? "system" : role === "user" ? "user" : role === "tool" ? "output" : "assistant";
  const prefix = role === "system" ? "# system\n" : role === "user" ? "❯ " : "";
  // A growing response can require frequent layout. Keep the two
  // measured tail sections small while following mixed scripts. Removing
  // this marker restores the normal sections on pause or completion.
  const revealing = !complete && replay?.playing && replay.followOutput && visible.length >= REPLAY_TEXT_LIMIT &&
    /[^\x00-\xff]/.test(visible);
  const text = prefix + visible;
  const limit = revealing ? REPLAY_TEXT_LIMIT : ENTRY_TEXT_LIMIT;
  let body = "";
  if (event.linked && !complete) {
    const elapsedLabel = `${fmtDuration(elapsed - event.at)} / ${fmtDuration(duration)}`;
    const width = `width:${(progress * 100).toFixed(2)}%`;
    const status = row?.querySelector(".replay-model-wait");
    if (status && extendReplayText(status.nextElementSibling, text, blocks, limit)) {
      status.querySelector("span + span").textContent = elapsedLabel;
      status.querySelector("b").setAttribute("style", width);
      return null;
    }
    const usage = normalizedCallUsage(event.linked.usage);
    const details = [event.linked.model, usage.output == null ? null : `${fmtCompact(usage.output)} output tok`]
      .filter(Boolean)
      .join(" · ");
    body =
      `<div class="replay-model-wait"><span>model responding${details ? ` · ${esc(details)}` : ""}</span>` +
      `<span>${elapsedLabel}</span>` +
      `<i><b style="${width}"></b></i></div>`;
  }
  const output = entryText(text, blocks, [], limit);
  body += `<span class="replay-${style}"${revealing ? " data-revealing" : ""}>${output}</span>`;
  if (complete) {
    for (const call of callList(message.tool_calls)) {
      const id = call?.id ?? call?.tool_call_id;
      const command = toolCallText(call);
      if (id) pendingTools?.set(id, command);
      body += `<span class="replay-command">${entryText("$ " + command, blocks)}</span>`;
    }
    if (pendingTools) settleReplayTools(pendingTools, message);
  }
  return `<div class="replay-event ${esc(role)}"><span class="replay-stamp">${stamp}</span><div>${body}</div></div>`;
}

function replayIndicators(commands, blocks) {
  return commands.map(command => {
    const text = command + " running";
    const body = blocks && text.length >= ENTRY_TEXT_LIMIT
      ? `<span>${entryText(text, blocks)}</span>` : esc(text);
    return `<div class="replay-running"><span class="replay-spinner"></span>${body}</div>`;
  }).join("");
}

function settleReplayTools(tools, message) {
  const resultId = message.tool_call_id;
  if (resultId) tools.delete(resultId);
  else if (message.role === "tool" && tools.size) tools.delete(tools.keys().next().value);
}

// During playback, a new row can appear faster than one round trip.
// Fetch through the next page separately. A failure or slow read must
// never delay the request for the visible rows.
async function preloadReplayPage(cursor, size) {
  const view = messagePages;
  const end = Math.ceil(size / view.size) * view.size;
  if (view.ahead?.end === end) return;
  view.ahead?.controller.abort();
  const ahead = view.ahead = { end, ids: new Set(), controller: new AbortController() };
  let budget = MESSAGE_PAGE_BYTES;
  const limit = Math.min(cursor.events.length, end + view.size);
  for (let i = size; i < limit; i++) {
    const { deferred, messageBytes } = cursor.events[i].node;
    if (!deferred) continue;
    if (!(messageBytes <= budget)) break;
    ahead.ids.add(cursor.indices[i]);
    budget -= messageBytes;
  }
  const ids = [...ahead.ids].filter(i => !view.bodies.has(i));
  if (!ids.length) return;
  const { signal } = ahead.controller;
  // Let the coalesced foreground request start first.
  await Promise.resolve();
  if (signal.aborted) return;
  try {
    const bodies = await episodeBodies(view.line, view.trace, view.tag, ids, signal);
    if (signal.aborted) return;
    for (const i of ids) if (bodies[i] && !view.bodies.has(i)) view.bodies.set(i, bodies[i]);
  } catch {
    // Uncached rows still use the normal loading and retry path.
  }
}

// Completed events are monotone in time. Keep tool *locations* across
// pages, so a seek needs just the visible bodies and any running commands.
function paintPagedReplay(output, growing) {
  const { events, elapsed } = replay;
  let cursor = replay.pages;
  if (!cursor || cursor.events !== events) {
    releaseMessagePages();
    const indices = currentPath(replay.trace, replay.branches);
    const layout = transcriptPageSize(replay.trace.nodes, indices, output.clientWidth);
    cursor = replay.pages = {
      events, indices, layout, count: 0, tools: new Map(), elapsed: -1,
    };
  }
  if (cursor.elapsed > elapsed) {
    cursor.tools.clear();
    cursor.count = 0;
  }
  cursor.elapsed = elapsed;
  while (cursor.count < events.length && events[cursor.count].end <= elapsed) {
    const i = cursor.count++;
    const message = events[i].node.message || {};
    const calls = callList(message.tool_calls);
    for (let j = 0; j < calls.length; j++) {
      const id = calls[j]?.id ?? calls[j]?.tool_call_id;
      if (id) cursor.tools.set(id, [i, j]);
    }
    settleReplayTools(cursor.tools, message);
  }
  const size = cursor.count + (events[cursor.count]?.at <= elapsed ? 1 : 0);
  const indices = cursor.indices;
  const required = (positions) => {
    const need = positions.slice();
    if (positions.at(-1) === size - 1) for (const [i] of cursor.tools.values()) need.push(i);
    return need.filter(i => events[i].node.deferred).map(i => indices[i]);
  };
  const body = i => {
    const event = events[i];
    if (!event.node.deferred) return event;
    const message = messagePages.bodies.get(indices[i]);
    return { ...event, node: { ...event.node, message } };
  };
  // Only the last response changes while streaming. Preserve earlier
  // entries and running commands, including any selection in them.
  if (growing) {
    const page = messagePages.pages.at(-1);
    const cached = messagePages.mounted.get(page);
    const row = cached && page.children[cursor.count - Number(page.dataset.start)];
    // If other rows own every section, their shared budget stays fixed.
    // A change of follow mode can pin different sections, so rebuild then.
    const fixed = replay.followOutput && cached?.blocks.length && !row?.querySelector(".entry-text-section")
      ? [...page.querySelectorAll(".entry-text-section")] : null;
    const stable = replay.followOutput && (fixed ? fixed.at(-1)?.style.contentVisibility : cached?.blocks.length === 1);
    if (row?.matches(".replay-event") && (!cached.blocks.length || stable)) {
      const blocks = [];
      const html = replayNodeHtml(body(cursor.count), elapsed, null, blocks, row);
      if (!blocks.length || html === null) {
        if (html !== null) row.outerHTML = html;
        if (!fixed) cached.blocks = blocks;
        else for (const section of fixed) {
          if (!section.style.contentVisibility) section.replaceWith(section.cloneNode(true));
        }
        cached.html = null;
        return;
      }
    }
  }
  const entry = (i, blocks) => {
    let html = replayNodeHtml(body(i), cursor.elapsed, null, blocks);
    if (i === size - 1 && cursor.tools.size)
      html += replayIndicators([...cursor.tools.values()].map(([owner, call]) =>
        toolCallText(body(owner).node.message.tool_calls[call])), blocks);
    return html;
  };
  const empty = size ? "" : '<div class="replay-wait">waiting for the first recorded event…</div>';
  renderMessagePages(output, indices, entry, required, "", empty, { replaying: true, visible: size, ...cursor.layout });
  if (messagePages.tag && replay.playing && replay.followOutput) preloadReplayPage(cursor, size);
}

function paintReplay(force = false) {
  if (!replay) return;
  const output = $("#replay-output");
  if (!output) return;
  const frame = Math.floor(replay.elapsed * 20);
  if (!force && frame === replay.lastFrame) return;
  replay.lastFrame = frame;
  const cursor = replay.pages;
  const event = cursor && replay.events[cursor.count];
  // A failed append can leave the previous rows visible while a body
  // is missing. Keep those pages on the normal loading and retry path.
  const reuse = !force && event && cursor.elapsed <= replay.elapsed && messagePages &&
    (!messagePages.tag || !wantedBodies(messagePages).length);
  if (reuse && !replay.followOutput && event.at > replay.elapsed) {
    cursor.elapsed = replay.elapsed;
    return paintReplayControls();
  }
  const previousScrollTop = replay.followOutput ? 0 : output.scrollTop;
  if (currentEpisode?.bodyTag || replay.events.length > 256) {
    const growing = reuse && event.at <= cursor.elapsed && replay.elapsed < event.end;
    paintPagedReplay(output, growing);
  } else paintShortReplay(output, force);
  paintReplayControls(output, previousScrollTop);
}

function paintShortReplay(output, force) {
  // Events are sequential. During forward playback only the unfinished
  // response and the pending tool indicators can change.
  let cursor = replay.cursor;
  if (!cursor || cursor.events !== replay.events || cursor.thinking !== replay.showThinking || cursor.at > replay.elapsed) {
    cursor = replay.cursor = { events: replay.events, thinking: replay.showThinking, count: 0, tools: new Map() };
    output.replaceChildren();
  }
  cursor.at = replay.elapsed;
  // Waiting for a tool can take many frames. The clock updates outside
  // this function. Keep its command, spinner and user selection in place.
  if (cursor.count && replay.events[cursor.count]?.at > cursor.at) return;
  const start = cursor.count;
  let html = "";
  const blocks = [];
  for (let i = start; i < replay.events.length; i++) {
    const event = replay.events[i];
    if (event.at > replay.elapsed) break;
    const row = i === start && !force && !cursor.segmented ? output.children[i] : null;
    const body = replayNodeHtml(event, replay.elapsed, cursor.tools, blocks, row);
    if (body === null) return;
    html += body;
    if (event.end <= replay.elapsed) cursor.count++;
  }
  if (cursor.tools.size) html += replayIndicators([...cursor.tools.values()], blocks);
  while (output.childElementCount > start) output.lastElementChild.remove();
  cursor.segmented = blocks.length > 0;
  if (html) {
    output.insertAdjacentHTML("beforeend", html);
    fillEntryText(output, blocks, replay.followOutput);
  } else if (!cursor.count) output.innerHTML = `<div class="replay-wait">waiting for the first recorded event…</div>`;
}

function paintReplayControls(output, previousScrollTop) {
  const progress = $("#replay-progress");
  if (progress) progress.value = replay.duration ? String((replay.elapsed / replay.duration) * 1000) : "1000";
  const time = $("#replay-time");
  if (time) time.textContent = `${replayClock(replay.elapsed)} / ${replayClock(replay.duration)}`;
  const play = $("#replay-play");
  const label = replay.playing ? "pause" : replay.elapsed >= replay.duration ? "replay" : "play";
  if (play && play.textContent !== label) play.textContent = label;
  if (output) output.scrollTop = replay.followOutput ? output.scrollHeight : previousScrollTop;
}

function stopReplay() {
  if (!replay) return;
  replay.playing = false;
  if (replay.raf) cancelAnimationFrame(replay.raf);
  if (replay.pin) cancelAnimationFrame(replay.pin);
  replay.raf = replay.pin = null;
}

function setReplayThinking(show) {
  if (!replay) return;
  replay.showThinking = show;
  const control = $("#replay-show-thinking");
  if (control) control.checked = show;
  replay.lastFrame = -1;
  paintReplay(true);
}

function setReplayFollow(follow) {
  if (!replay) return;
  replay.followOutput = follow;
  const output = $("#replay-output");
  if (replay.pin) cancelAnimationFrame(replay.pin);
  replay.pin = null;
  if (output) output.scrollTop = follow ? output.scrollHeight : 0;
  if (follow && output?.querySelector(".entry-text-section")) {
    // Returning from Home reveals new sections, replacing estimated heights.
    // Re-pin as the browser lays out the final viewport, even when paused.
    const session = replay;
    let frames = 4;
    const pin = () => {
      session.pin = null;
      if (session !== replay || !session.followOutput || !output.isConnected) return;
      output.scrollTop = output.scrollHeight;
      if (--frames) session.pin = requestAnimationFrame(pin);
    };
    session.pin = requestAnimationFrame(pin);
  }
  $("#replay-top")?.classList.toggle("active", !follow);
  $("#replay-live")?.classList.toggle("active", follow);
}

function replayTick(now) {
  if (!replay?.playing) return;
  // A frame timestamp can precede the click that restarted playback.
  const position = Math.max(replay.elapsed, ((now - replay.wallStarted) / 1000) * replay.speed);
  replay.elapsed = Math.min(replay.duration, position);
  const ended = replay.elapsed >= replay.duration;
  if (ended) stopReplay();
  // The final tokens and button can change within the last 50 ms bucket.
  paintReplay(ended);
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
