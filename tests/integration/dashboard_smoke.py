"""Browser smoke test for the run dashboard, run against real integration-run artifacts.

Launched at the end of each integration test so that any change to the on-disk
artifacts (metrics.jsonl rows, Episode records, config JSONs, log layout) that
breaks the dashboard fails the same CI run that produced them.
"""

import socket
import subprocess
import sys
import time
from pathlib import Path

from prime_rl.utils.utils import get_free_port

DASHBOARD_STARTUP_TIMEOUT_S = 30
PAGE_SETTLE_MS = 4000


def _wait_until(page, predicate: str, arg=None) -> None:
    # Playwright's wait_for_function calls eval inside the page, blocked by the dashboard's CSP.
    deadline = time.monotonic() + 30
    while not page.evaluate(predicate, arg):
        assert time.monotonic() < deadline, f"timed out waiting for {predicate}"
        page.wait_for_timeout(25)


def _check_eval_overview(page) -> None:
    """A hidden training search cannot drop scores. Live updates preserve mounted cards."""
    assert page.locator("#overview-search").is_hidden()
    result = page.evaluate("""() => {
        const searches = state.metrics.searches, search = searches.overview, live = state.traces.live;
        const visible = () => [swarmRegistry.size, document.querySelectorAll('#overview-body .sum-tile.score').length];
        const before = visible();
        try {
            searches.overview = '(?!)';
            renderMetricsBody();
            const after = visible();
            const tile = document.querySelector('#overview-body .sum-tile');
            state.traces.live = [{env: evalEnvs()[0], trace: 'smoke', stage: 'running'}];
            updateEvalLive(live);
            const cell = document.querySelector('#overview-body [data-live="smoke"]');
            const previous = state.traces.live;
            state.traces.live = [{...previous[0], stage: 'running', task: 'updated <&>'}];
            updateEvalLive(previous);
            return {
                // Aggregate bars have no per-trace cells.
                tooltip: !cell || (cell.isConnected && cell.title === 'running · updated <&>'),
                unfiltered: before.every((v, i) => v === after[i]),
                mounted: !!tile?.isConnected,
                progress: document.querySelector('#overview-status').textContent.startsWith('1 live'),
            };
        } finally {
            state.traces.live = live;
            searches.overview = search;
            renderMetricsBody();
        }
    }""")
    assert all(result.values()), result

    # Exercise stable rank-to-episode links above the small-array sort threshold.
    page.evaluate("""() => {
        const ids = Array.from({length: 10000}, (_, i) => i);
        const check = (values, shape) => {
            const entry = episodeEntry('test', 'test', {line: ids}, values, ids, fmtNum);
            const ranks = ids.filter(i => Number.isFinite(values[i])).sort((a, b) => values[a] - values[b]);
            if (entry.shape !== shape || entry.stats.n !== ranks.length) throw Error('incorrect distribution');
            for (const [rank, line] of ranks.entries()) {
                const point = entry.point(rank);
                if (point.line !== line || !Object.is(point.v, values[line])) throw Error('wrong episode at rank ' + rank);
            }
            return entry;
        };
        const entry = check(ids.map(i => i % 4), 'dots');
        if (entry.stats.median !== 1.5 || entry.counts.get(2) !== 2500) throw Error('incorrect discrete summary');
        check(ids.map(i => [0, -0, null, NaN, 2][i % 5]), 'dots');
        check(ids.map(i => i % 13), 'swarm');
        // A tick step smaller than one representable increment must still terminate.
        let calls = 0;
        niceTicks(1e16, 1e16 + 18, 2048, v => {
            if (++calls > 100) throw Error('tick generation stalled');
            return fmtNum(v);
        });
    }""")


def _check_metric_smoothing(page) -> None:
    """Replay a slider change on known values even if this run logged only one step."""
    page.evaluate("""async () => {
        const slider = document.querySelector('#metrics-smooth'), original = slider.value;
        const points = new MetricPoints(0);
        points.x = Float64Array.of(1, 2, 3, 4);
        points.y = Float64Array.of(2, 8, 5, 17);
        const layout = {cols: [{role: 'main', s: {points}}]};
        const change = width => {
            slider.value = width;
            slider.dispatchEvent(new Event('input', {bubbles: true}));
        };
        // Two dense plots force separate draws. Drop a third before it paints,
        // and zoom the second while the newest slider value is pending.
        const dense = new MetricPoints(0);
        dense.x = Float64Array.from({length: 1 << 18}, (_, i) => i);
        dense.y = new Float64Array(dense.size);
        dense.y.set(points.y);
        const series = [{key: 'loss/mean', producer: 'trainer', run: state.run, points: dense}];
        const plots = Array.from({length: 3}, () => ({series, card: document.createElement('div')}));
        const mounted = state.metrics.charts;
        try {
            const two = [2, 5, 6.5, 11];
            for (const [width, expected] of [[2, two], [3, [2, 5, 5, 10]], [2, two], [1, points.y]]) {
                change(width);
                const values = layoutData(layout)[1];
                if (!expected.every((v, i) => v === values[i])) throw Error('incorrect smoothing window ' + width);
                if (document.querySelector('#overview-smooth').value !== slider.value) throw Error('sliders diverged');
            }
            // A remount with loaded comparisons should draw the first
            // visible plot and release the others if the layout is replaced.
            const runs = state.compare.runs, batch = [];
            const overlay = [state.run, 'peer-a', 'peer-b'].map(run => ({...series[0], run}));
            const preview = Array.from({length: 2}, () => ({series: overlay, card: document.createElement('div')}));
            try {
                state.compare.runs = ['peer-a', 'peer-b'];
                const labels = seriesLabels([
                    {run: 'peer-a', key: 'eval/a', producer: 'x'}, {run: 'peer-a', key: 'eval/a', producer: 'y'},
                    {run: 'peer-b', key: 'eval/a'}, {run: 'peer-b', key: 'eval/ab'}]);
                if (labels.join('/') !== 'peer-a · a (x)/peer-a · a (y)/peer-b · a/peer-b · ab')
                    throw Error('incorrect comparison series labels');
                for (const entry of preview) {
                    entry.card.innerHTML = '<span class="chart-last"></span>';
                    mountChart(entry, 240, batch);
                }
                redrawMountedCharts(batch);
                if (preview[0].u.data[0].length !== dense.size || !smoothQueue.has(preview[1]))
                    throw Error('comparison remount blocked on all plots');
            } finally {
                state.compare.runs = runs;
                for (const entry of preview) unmountChart(entry);
            }
            if (preview.some(e => smoothQueue.has(e))) throw Error('abandoned remount still queued');
            for (const entry of plots) {
                entry.card.innerHTML = '<span class="chart-last"></span>';
                mountChart(entry, 240);
            }
            state.metrics.charts = plots;
            change(2);
            change(3);
            state.metrics.charts = mounted;
            if (plots.some(e => e.u.data[2][3] !== 17)) throw Error('dense draws blocked slider input');
            // The smoothing window counts positions on the union grid, but
            // missing positions have no sample and no hover value.
            const grid = new MetricPoints(0), partial = new MetricPoints(1);
            const chart = {cols: [partial, grid].map(points => ({role: 'main', s: {points}}))};
            for (const stride of [2, 16]) {
                grid.clear();
                partial.clear();
                for (const count of [32768, 32784]) {
                    grid.x = Float64Array.from({length: count}, (_, i) => i);
                    grid.y = grid.x;
                    partial.x = Float64Array.from({length: count / stride}, (_, i) => i * stride);
                    partial.y = partial.x;
                    const cols = layoutData(chart, true);
                    if (cols[1][1] != null || cols[1][count - 1] != null || cols[1][0] !== 0 ||
                        cols[1][count - stride] !== count - stride - (stride === 2 ? 1 : 0))
                        throw Error("misaligned gapped history");
                }
                const [, sparse, full] = layoutData(chart);
                if (metricExtrema(sparse).pairs[1] !== (stride === 2 ? 125 : 112) ||
                    metricExtrema(full).pairs[2] !== 127)
                    throw Error('incorrect extrema across smoothing blocks');
            }
            // The next point after a long gap must use only this column's
            // partial window, even when adjacent columns share the same axis.
            const pair = [new MetricPoints(2), new MetricPoints(3)];
            const gaps = {cols: [grid, ...pair].map(points => ({role: 'main', s: {points}}))};
            for (const length of [1, 2]) {
                for (const [i, p] of pair.entries()) {
                    p.x = Float64Array.of(81, grid.size).slice(0, length);
                    p.y = Float64Array.of(1.25 - i, 1.5).slice(0, length);
                }
                const [, , a, b] = layoutData(gaps, true);
                if (length === 2 && (a.at(-1) !== 1.5 || b.at(-1) !== 1.5)) throw Error('shared sparse sum');
            }
            // The dense line is flat at y = 10 across the middle of the canvas.
            // The high edge fills below it and the low edge clips above it.
            const chartBand = {data: [dense.x, dense.y], bbox: {width: 256}, scales: {y: {min: -1, max: 1}},
                series: [{}, {pxRound: Math.round}], posToVal: x => x * 1024,
                valToPos: (v, axis) => axis === 'x' ? v / 1024 : 10 - v * 5};
            const {fill} = upperMetricPath(chartBand, 1, 0, dense.size - 1);
            const {band} = lowerMetricPath(chartBand, 1, 0, dense.size - 1);
            const ctx = document.createElement('canvas').getContext('2d');
            if (!ctx.isPointInPath(fill, 128, 12) || ctx.isPointInPath(fill, 128, 8) ||
                !ctx.isPointInPath(band, 128, 8) || ctx.isPointInPath(band, 128, 12))
                throw Error('incorrect dense band clipping');
            // Sparse bands can leave just the main value or no point at all.
            const {hooks} = tooltipPlugin([{color: '#abc', dataIdx: 1, stat: 'mean',
                lo: {dataIdx: 2, stat: 'p10'}, hi: {dataIdx: 3, stat: 'p90'}}], false);
            const u = {over: document.createElement('div'), cursor: {left: 0, idx: 0}, valToPos: v => v,
                data: [[0, 1, 2, 3], [5, 7, null, 6], [3, 4, 1, null], [8, 9, 2, null]]};
            hooks.init(u);
            hooks.setCursor(u);
            const tip = u.over.querySelector('.u-tip'), first = tip.querySelector('.u-tip-row');
            u.cursor.idx = 1;
            hooks.setCursor(u);
            if (tip.querySelector('.u-tip-row') !== first || first.querySelector('.u-tip-v').textContent !== '9')
                throw Error('stale band tooltip');
            u.cursor.idx = 2;
            hooks.setCursor(u);
            if (tip.style.display !== 'none' || u.over.querySelector('.u-dot').style.display !== 'none')
                throw Error('stale marker in band gap');
            u.cursor.idx = 3;
            hooks.setCursor(u);
            if (tip.querySelectorAll('.u-tip-row').length !== 1 || tip.querySelector('.u-tip-l') ||
                tip.querySelector('.u-tip-v').textContent !== '6') throw Error('stale band labels');
            const removed = plots.pop(), plot = removed.u, cols = removed.layout.cols;
            unmountChart(removed);
            if (cols.length || plot.data.some(column => column.length)) throw Error('detached plot kept its series');
            plots[1].u.setScale('x', {min: 10, max: 100});
            const deadline = performance.now() + 5000;
            while (plots.some(e => e.u.data[2][3] !== 10)) {
                if (performance.now() > deadline) throw Error('smoothing did not finish');
                await new Promise(resolve => setTimeout(resolve, 20));
            }
            const {min, max} = plots[1].u.scales.x;
            if (min !== 10 || max !== 100) throw Error('smoothing reset a later zoom');
            // A correction between streamed pages must not change the
            // displayed hover values until the next draw.
            const frame = new DataView(new ArrayBuffer(16));
            frame.setFloat64(0, 128, true);
            const replay = (value, older, commit = false) => {
                frame.setFloat64(8, value, true);
                dense.read(frame, 0, 1, older, null, {commit});
            };
            replay(-6, false);
            replay(100, true);
            if (plots[0].u.data[1][128] !== 0 || metricExtrema(dense.y).pairs[2] !== -6)
                throw Error('correction changed the old plot or lost to older history');
            replay(-9, false, true);
            updateChart(plots[0]);
            if (plots[0].u.data[2][128] !== -3 || metricExtrema(dense.y).pairs[2] !== -9 ||
                metricExtrema(plots[0].u.data[2]).pairs[2] !== -3)
                throw Error('correction left stale smoothing or scale');
        } finally {
            if (state.metrics.charts === plots) state.metrics.charts = mounted;
            for (const entry of plots) unmountChart(entry);
            change(original);
        }
    }""")


def _check_metric_pages(page) -> None:
    """Both native and fallback readers must resume at the last complete page."""
    page.evaluate("""async () => {
        // Non-paged requests also need to renew the idle timer as bytes arrive.
        const res = new Response(Uint8Array.of(1, 2, 3, 4, 5, 6, 7, 8),
            {headers: {"X-Metrics-Bytes": "8", "X-Metrics-Offset": "19"}});
        let ticks = 0;
        for await (const [cursor, frame] of metricBatches(res, {progress() {ticks++}, stop() {}})) {
            if (!ticks || cursor !== 19 || frame.getUint8(7) !== 8) throw Error("incorrect single metric page");
        }
        if (!ticks) throw Error("single metric page lost progress");
        const size = 131104;
        const body = new Uint8Array(12 + size + 12 + 8 + 12);
        const view = new DataView(body.buffer);
        view.setUint32(0, size, true);
        view.setUint32(4, 13, true);
        for (let i = 0; i < size; i++) body[12 + i] = i & 255;
        view.setUint32(12 + size, 8, true);
        view.setUint32(16 + size, 27, true);
        body[24 + size] = 9;
        for (const type of [undefined, "bytes"]) {
            for (const length of [body.length, body.length - 13]) {
                let sent = 0, received = 0;
                const stream = new ReadableStream({type, pull(controller) {
                    const end = Math.min(length, sent < 12 ? sent + 5 : sent + 4093);
                    controller.enqueue(body.slice(sent, end));
                    sent = end;
                    if (sent === length) controller.close();
                }});
                // A size hint applies only to a single page. A proxy or
                // older server may attach one to framed streams as well.
                const headers = {"X-Metrics-Pages": "1"};
                if (type === "bytes") headers["X-Metrics-Bytes"] = "8";
                const res = new Response(stream, {headers});
                try {
                    for await (const [cursor, data] of metricBatches(res)) {
                        const n = received ? 8 : size;
                        if (cursor !== (received ? 27 : 13) || data.byteLength !== n)
                            throw Error("wrong page or cursor");
                        for (let i = 0; i < n; i++)
                            if (data.getUint8(i) !== body[(received ? 24 + size : 12) + i])
                                throw Error("corrupted streamed bytes");
                        received++;
                    }
                    if (received !== 2 || length < body.length) throw Error("truncation ignored");
                } catch (err) {
                    if (length === body.length || err.message !== "incomplete metric page" || received !== 1) throw err;
                }
            }
        }
    }""")
    page.evaluate("""() => {
        // History grows left while the same step grid feeds two plots.
        const left = new MetricPoints(0), right = new MetricPoints(1);
        const decode = {scratch: NO_POINTS, maxSpare: 1 << 20};
        function pair(start, stop, remaining, shift = 0) {
            const axes = new Map(), view = new DataView(new ArrayBuffer((stop - start) * 16));
            decode.remaining = remaining;
            for (const p of [left, right]) {
                for (let j = 0; j < stop - start; j++) {
                    view.setFloat64(16 * j, start + j + (p === right ? shift : 0), true);
                    view.setFloat64(16 * j + 8, start + j + p.slot, true);
                }
                p.read(view, 0, stop - start, true, axes, decode);
            }
        }
        pair(114688, 131072, 7);
        pair(98304, 114688, 3);
        const reserved = left.y.buffer;
        if (left.x !== right.x || left.y.byteOffset !== 98304 * 8) throw Error("missing dense reserve");
        // A separate run can share this axis, then grow in its own direction.
        const peer = new MetricPoints(2);
        peer.x = left.x.slice();
        peer.y = left.y.slice();
        layoutData({cols: [left, peer].map(points => ({role: 'main', s: {points}}))}, true);
        if (peer.x !== left.x) throw Error("equal comparison axes stayed duplicated");
        pair(0, 98304, 0, -0.5);
        // Endpoints and length alone can hide a fractional interior coordinate.
        const fractional = new MetricPoints(3), data = new DataView(new ArrayBuffer(1024 * 16));
        for (let i = 0; i < 1024; i++) data.setFloat64(16 * i, i === 300 ? 300.5 : i, true);
        fractional.read(data, 0, 1024, false);
        if (mergeSteps(left.x, fractional.x).length !== left.size + 1) throw Error("lost fractional coordinate");
        const sparse = new MetricPoints(4), rows = new DataView(new ArrayBuffer(32768 * 16));
        for (let i = 0; i < 32768; i++) {
            rows.setFloat64(16 * i, 65536 + 2 * i, true);
            rows.setFloat64(16 * i + 8, i, true);
        }
        sparse.read(rows, 0, 32768, false);
        const mixed = alignPoints(left.x, sparse, true);
        if (mergeSteps(left.x, sparse.x) !== left.x || mixed.length !== 131071 || 65535 in mixed ||
            mixed[65536] !== 0 || 65537 in mixed || mixed[131070] !== 32767)
            throw Error("wrong gaps or values in mixed-cadence comparison");
        // The peer has just the newest suffix. A shared first step
        // alone does not guarantee that later points agree.
        const suffix = alignPoints(left.x, peer, true);
        if (0 in suffix || 98303 in suffix || suffix[111111] !== 111111)
            throw Error("partial history changed gaps or reversed values");
        const split = mergeSteps(Float64Array.of(1, 2, 3, 4), Float64Array.of(3, 3.5));
        if (mergeSteps(left.x, peer.x) !== left.x || suffix[98303] != null || suffix[98304] !== 98304 ||
            suffix.at(-1) !== 131071 || split.length !== 5 || split[3] !== 3.5 || split[4] !== 4)
            throw Error("partial comparison lost a step");
        const extra = new DataView(new ArrayBuffer(16));
        extra.setFloat64(0, 5, true);
        peer.read(extra, 0, 1, true);
        if (peer.x[0] !== 5 || peer.x[1] !== 98304 || left.x[98303] !== 98303)
            throw Error("comparison prepend overwrote another run");
        if (left.x === right.x || left.y.buffer !== reserved || left.x[0] !== 0 ||
            right.x[0] !== -0.5 || left.y[0] !== 0 || right.y[0] !== 1 || left.x[131071] !== 131071)
            throw Error("divergent history corrupted a plot");
    }""")


def _check_metric_resume(page) -> None:
    """Cancel a pending catalog, resume it, then release its active point buffers."""
    page.evaluate("""async () => {
        // Cancelling a drag must also discard its queued animation frame.
        const grip = document.querySelector('#metrics-body [data-rz="xy"]');
        const height = state.metrics.paneH;
        const pointer = (target, type, pointerId, clientY = 0) => target.dispatchEvent(
            new PointerEvent(type, {pointerId, clientY, bubbles: true, buttons: 1}));
        pointer(grip, 'pointerdown', 7);
        pointer(window, 'pointerup', 8);
        if (!document.body.classList.contains('resizing')) throw Error('other pointer ended resize');
        pointer(window, 'pointermove', 7, 25);
        pointer(window, 'pointercancel', 7);
        await new Promise(requestAnimationFrame);
        if (document.body.classList.contains('resizing') || state.metrics.paneH !== height)
            throw Error('cancelled resize still active');
        // A waiting comparison draw reads the latest append. A correction
        // to an already visible value must still draw synchronously.
        const plot = state.metrics.charts.find(e => e.u);
        const touched = new Set(plot.series.map(s => s.key));
        queueChartUpdates([plot]);
        const token = smoothQueue.get(plot);
        queueChartUpdates([plot]);
        if (!token || smoothQueue.get(plot) !== token) throw Error('append displaced a pending draw');
        const timeout = performance.now() + 5000;
        while (smoothQueue.has(plot)) {
            if (performance.now() > timeout) throw Error('pending draw did not finish');
            await new Promise(requestAnimationFrame);
        }
        queueChartUpdates([plot]);
        updateCharts(touched, undefined, true);
        if (smoothQueue.has(plot)) throw Error('delayed in-place correction');
        const store = {}, reader = new MetricReader('test', store);
        const catalog = Promise.resolve({
            generation: 'g', complete: true, size: 1, offset: 1, order: [],
            series: [[0, 'loss/mean', 'trainer', 0]],
        });
        store.initial = {catalog};
        const pending = reader.advance();
        // A stalled comparison gets one waiter, even after repeated polls.
        const compare = state.compare;
        let extra = 0;
        const held = {reader: {advancing: pending, advance: () => { extra++; return pending; }}};
        try {
            state.compare = {runs: ['held'], data: new Map([['held', held]])};
            for (let i = 0; i < 10; i++) fetchCompares();
            if (extra) throw Error('repeated polls joined a stalled reader');
            // A catch-up pass skips a complete peer and a reader still
            // receiving its first visible points. A regular poll still runs.
            const busy = new MetricReader('busy', {});
            busy.generation = 'g';
            busy.advance = held.reader.advance;
            state.compare.runs.push('busy');
            state.compare.data.set('busy', {reader: busy});
            fetchCompares(undefined, true);
            busy.complete = false;
            busy.page = {batch: [{offset: 0}]};
            fetchCompares(undefined, true);
            if (extra) throw Error('busy comparison was polled');
            fetchCompares();
            if (extra !== 1) throw Error('normal poll ignored an incomplete comparison');
        } finally {
            state.compare = compare;
        }
        reader.pause();
        await pending;
        if (reader.complete || store.byKey.size) throw Error('hidden catalog was applied');
        // A stalled early catalog must fall back to a normal read. Expire
        // the idle timer immediately, without sleeping through a real deadline.
        const initial = new AbortController(), previous = window.fetch;
        store.initial = {controller: initial, catalog: new Promise(resolve => {
            initial.signal.addEventListener('abort', () => resolve(null), {once: true});
        })};
        let retries = 0;
        try {
            window.fetch = async (path, options) => {
                if (!String(path).startsWith(reader.base + '/catalog?')) return previous(path, options);
                retries++;
                return new Response(JSON.stringify(await catalog));
            };
            const resumed = reader.advance();
            reader.catalog.progress(0);
            await resumed;
        } finally {
            window.fetch = previous;
        }
        if (!initial.signal.aborted || retries !== 1 || !reader.complete || !store.byKey.has('loss/mean'))
            throw Error('catalog did not resume');
        // A paused grid can widen its demand while the last retry waits
        // for bytes, or while the page is painting with its timer stopped.
        const request = window.requestChartData;
        for (const phase of ['headers', 'retry', 'paint']) {
            const m = {initial: {catalog: Promise.resolve({...await catalog,
                series: [[0, 'a', 'trainer', 0], [1, 'b', 'trainer', 0]]})}};
            const r = new MetricReader('retry', m);
            await r.advance();
            const [a, b] = r.columns;
            r.active.add(a);
            let queued = 0;
            try {
                window.requestChartData = () => queued++;
                window.fetch = async (path, opts) => {
                    if (!String(path).startsWith(r.base + '/series?')) return previous(path, opts);
                    throw new TypeError('disconnected');
                };
                const pending = r.load(phase === 'headers');
                if (phase === 'headers') {
                    r.page.prioritize();
                    r.page.progress();
                }
                if (phase === 'paint') r.page.stop();
                r.demand(new Set([a.points, b.points]), false);
                if (phase === 'retry') r.page.progress();
                const prompt = phase === 'paint' || r.page.deadline - performance.now() <= 1800;
                if (phase === 'headers') r.pause();
                await pending;
                if (!prompt || queued !== (phase === 'headers' ? 0 : 1) || r.reading || r.page)
                    throw Error('new metrics stranded behind a failed retry');
            } finally {
                window.requestChartData = request;
                window.fetch = previous;
                r.destroy();
            }
        }
        // The grid may add nearby slots to an actual first read. It must
        // never start a separate read or keep them after scrolling stops.
        const ahead = {initial: {catalog: Promise.resolve({...await catalog, snapshot: true,
            series: [[0, 'shown', 'trainer', 0], [1, 'next', 'trainer', 0]]})}};
        const gridReader = new MetricReader('scroll', ahead);
        await gridReader.advance();
        const [shown, next] = gridReader.columns;
        ahead.grid = {nextColumns: [next]};
        const batches = [];
        try {
            window.fetch = async (path, options) => {
                if (!String(path).startsWith(gridReader.base + '/series?')) return previous(path, options);
                batches.push(new URL(path, location.href).searchParams.get('slots'));
                return new Response(null, {headers: {'X-Metrics-Offset': '1'}});
            };
            await gridReader.load();
            if (batches.length) throw Error('standalone lookahead request');
            gridReader.active.add(shown);
            await gridReader.load();
            if (batches.length !== 1 || batches[0] !== '0,1' || next.offset !== 1)
                throw Error('adjacent slots did not share a request');
            ahead.grid.nextColumns = null;
            gridReader.demand(new Set([shown.points]), false);
            if (gridReader.active.has(next) || next.offset) throw Error('lookahead not released');
        } finally {
            window.fetch = previous;
            gridReader.destroy();
        }
        // Comparison removal can leave a shared axis on screen. Only
        // release it eagerly once all charts have been disposed.
        for (const chartsDisposed of [false, true]) {
            const reader = new MetricReader('disposed', {});
            const x = new Float64Array(65536);
            const first = new MetricPoints(0), second = new MetricPoints(1);
            first.x = second.x = x;
            first.y = new Float64Array(x.length);
            const y = first.y;
            reader.active = new Set([{points:first}, {points:second}]);
            reader.destroy({chartsDisposed});
            const released = chartsDisposed && typeof ArrayBuffer.prototype.transfer === 'function';
            if (x.length !== (released ? 0 : 65536) || y.length !== x.length ||
                reader.active.size || new Float64Array(NO_POINTS.buffer).length !== 0)
                throw Error('incorrect axis lifetime');
        }
        // The next two catalogs can arrive while the chart request
        // for the first is still in flight. Cross only a proven gap.
        for (const producers of [['infer'], ['trainer'], null]) {
            const delayed = {initial: {catalog}}, slow = new MetricReader('slow-chart', delayed);
            await slow.advance();
            const c = slow.columns[0];
            slow.active.add(c);
            const ranges = [];
            try {
                window.fetch = async (path, options) => {
                    if (!String(path).startsWith(slow.base + '/series?')) return previous(path, options);
                    const query = new URL(path, location.href).searchParams;
                    const end = Number(query.get("end"));
                    ranges.push([Number(query.get("after")), end]);
                    if (ranges.length === 1) {
                        for (const offset of [2, 3]) {
                            delayed.initial = {catalog: Promise.resolve({
                                ...await catalog, offset, size: offset, series: [],
                                producers: offset === 2 ? producers : ['infer'],
                            })};
                            await slow.advance();
                        }
                    }
                    return new Response(null, {headers: {'X-Metrics-Offset': end}});
                };
                await slow.load();
                const expected = producers?.[0] === 'infer' ? [[0,1]] : [[0,1],[1,3]];
                if (JSON.stringify(ranges) !== JSON.stringify(expected) || c.offset !== 3)
                    throw Error('missed a producer update or reloaded an unchanged metric');
            } finally {
                window.fetch = previous;
                slow.destroy();
            }
        }
        // An appended chart page in a backfill catalog is useful only for
        // the original range and selection. A truncated reply retries as JSON.
        for (const mode of ['inline', 'changed', 'truncated', 'legacy']) {
            const start = {...await catalog, complete:false, series:[[0,'p','infer',1],[1,'q','infer',1]]};
            const m = {initial:{catalog:Promise.resolve(start)}};
            const r = new MetricReader('preview-' + mode, m);
            await r.advance();
            const [p, q] = r.columns;
            p.offset = q.offset = 1;
            r.active.add(p);
            let catalogs = 0, downloads = 0;
            try {
                window.fetch = async (path, options) => {
                    if (!String(path).startsWith(r.base + '/')) return previous(path, options);
                    if (String(path).includes('/series?')) {
                        downloads++;
                        return new Response(null, {headers:{'X-Metrics-Offset':'2'}});
                    }
                    const requested = new URL(path, location.href).searchParams.get('visible');
                    if (requested !== (++catalogs === 1 ? '0' : null)) throw Error('incorrect preview slots');
                    const meta = JSON.stringify({...start, series:[], size:2, offset:2, complete:true, producers:['infer']});
                    if (!requested || mode === 'legacy') return new Response(meta);
                    if (mode === 'changed') {
                        r.active.delete(p);
                        r.active.add(q);
                    }
                    const body = new Uint8Array(24), frame = new DataView(body.buffer);
                    frame.setUint32(4, 1, true);
                    frame.setFloat64(8, 10, true);
                    frame.setFloat64(16, 42, true);
                    frame.setUint32(20, frame.getUint32(20, true) - 1, true);
                    return new Response(new Blob([meta, body.slice(0, mode === 'truncated' ? 16 : 24)]),
                        {headers:{'X-Metrics-Preview':'24'}});
                };
                await r.advance();
                await r.load();
                if (catalogs !== (mode === 'truncated' ? 2 : 1) || downloads !== (mode === 'inline' ? 0 : 1) ||
                    (mode === 'changed' ? q : p).offset !== 2 || (mode === 'inline' ?
                        p.points.x[0] !== 10 || p.points.y[0] !== 42 : p.points.size || q.points.size))
                    throw Error("incorrect bundled chart update in " + mode);
            } finally {
                window.fetch = previous;
                r.destroy();
            }
        }
        // A quoted environment narrows the catalog scan. A real
        // alternative outside that namespace must still be considered.
        const scope = 'eval/🚀.v2|a+b';
        const pattern = escRe(scope) + '/all/[^/]+/avg@.*';
        const score = scope + '/all/agent/avg@4';
        const lookup = {byKey: new Map([['loss/mean', 1], [score, 2]]), matches: new Map()};
        if (metricPatternPrefix(pattern) !== scope + '/all/' || matchingKeys(lookup, pattern)[0] !== score ||
            !matchingKeys(lookup, pattern + '|loss/mean').includes('loss/mean'))
            throw Error('lost environment scope or alternate key');
        // A bare key and its family can straddle another root. Flat
        // groups can also be split by their own nested families.
        const keys = ['a/z', 'a/b/y', 'a/b/c/x', 'a/b/zz', 'a!', 'a/b', 'a'].sort();
        for (const nested of [true, false]) {
            const sections = metricSections(keys, nested);
            const root = sections.find(s => s.name === 'a');
            const groups = nested ? [...root.children.values()] : sections;
            const child = groups.find(s => s.name === 'a/b');
            if (root.count !== (nested ? 6 : 3) || root.keys.join() !== 'a,a/b,a/z' ||
                child.count !== (nested ? 3 : 2) || child.keys.join() !== 'a/b/y,a/b/zz')
                throw Error('interleaved metric sections changed order or lost keys');
        }
        // A new key outside the active filter updates the catalog without replacing the plots.
        const previousMetrics = state.metrics, previousFilter = activeFilter;
        try {
            state.metrics = Object.assign(store, {reader, charts: [], grid: {collapsed: new Set()}, sortedKeys: ['loss/mean']});
            state.compare = {runs: [], data: new Map()};
            activeFilter = /^loss/;
            // uPlot pads a single step, but the user can still zoom in.
            const x = {min: 0, max: 2};
            store.charts.push({u: {data: [[1]], scales: {x}, cursor: {left: -1}}});
            const add = async (slot, key) => {
                store.initial = {catalog: Promise.resolve({...await catalog, size: slot + 1, offset: slot + 1,
                    series: [[slot, key, 'trainer', 0]]})};
                return reader.advance();
            };
            if (await add(1, 'debug') || store.renderedKeys !== 2 || store.sortedKeys[0] !== 'debug')
                throw Error('unrelated key rebuilt the grid or missed the catalog');
            if (!await add(2, 'loss/new')) throw Error('matching key did not refresh the grid');
            reader.complete = false;
            if (canKeepMetricGrid() || !canKeepMetricGrid(reader))
                throw Error("only the reader applying its own catalog may extend an unfinished grid");
            reader.complete = true;
            x.max = 1.25;
            if (canKeepMetricGrid()) throw Error('zoomed singleton treated as autoscaled');
            activeFilter = null;
            await add(3, '');
            if (resolvePanel({metric: ''})[0]?.points.slot !== 3)
                throw Error('empty metric name did not resolve to its column');
        } finally {
            state.metrics = previousMetrics;
            state.compare = compare;
            activeFilter = previousFilter;
        }
        // Stalled direct links should fall back to a regular first-page
        // request. Explicit cancellation must never trigger that fallback.
        const originalProgress = ReadDeadline.prototype.progress;
        const first = new AbortController(), trace = {};
        const initialPage = {controller: first, data: new Promise(resolve => {
            first.signal.addEventListener('abort', () => resolve(null), {once: true});
        })};
        let requests = 0;
        try {
            ReadDeadline.prototype.progress = function (ms) {
                originalProgress.call(this, this.controller === first ? 0 : ms);
            };
            window.fetch = (path, options) => {
                if (path !== 'api/test-stalled-page') return previous(path, options);
                requests++;
                if (requests === 1) return Promise.resolve(Response.json({total: 123}));
                return new Promise((resolve, reject) => options.signal.addEventListener("abort", () => {
                    reject(new DOMException('Cancelled', 'AbortError'));
                }, {once: true}));
            };
            window.earlyPage = {...initialPage, path: 'api/test-stalled-page'};
            const result = await readTracePage(trace, '/api/test-stalled-page');
            if (result.total !== 123 || window.earlyPage || !first.signal.aborted || trace.reads.size)
                throw Error('stalled trace preview did not recover');
            const cancel = new AbortController();
            const reading = readView('api/test-stalled-page', cancel.signal).catch(e => e.name);
            cancel.abort();
            if (await reading !== 'AbortError' || requests !== 2) throw Error('unexpected trace retry');
            // A late run selection must not keep its read alive or reset
            // a newer selection, even when both endpoints are unavailable.
            let superseded;
            const pending = [], selected = state.run, value = $("#run-select").value;
            window.fetch = (path, options) => {
                if (!path.startsWith("api/runs/test-metadata-")) return previous(path, options);
                pending.push(path);
                if (pending.length === 1) {
                    superseded = options.signal;
                    return new Promise((resolve, reject) => superseded.addEventListener("abort", () =>
                        reject(new DOMException("Cancelled", "AbortError"))));
                }
                return Promise.resolve(new Response("not found", {status: 404}));
            };
            const old = selectRun("test-metadata-1");
            const missing = await selectRun("test-metadata-2").catch(err => err.status);
            if (!superseded?.aborted || missing !== 404) throw Error("run selection stayed pending");
            await old;
            if (pending.length !== 2 || state.run !== selected || $("#run-select").value !== value)
                throw Error("failed selection changed the current run");
        } finally {
            ReadDeadline.prototype.progress = originalProgress;
            window.fetch = previous;
        }
        const column = reader.columns[0], points = column.points;
        points.x = Float64Array.of(1);
        points.y = Float64Array.of(2);
        reader.active.add(column);
        reader.destroy();
        if (points.x.length || points.y.length || reader.active.size) throw Error('reader kept old points');
    }""")


def _check_config_pages(page) -> None:
    """Exercise scrolling and filtering without depending on the run's config size."""
    assert page.evaluate("""() => {
        const original = state.config, select = $("#config-attempt-select");
        const wrap = select.closest(".dd-wrap"), menu = wrap.querySelector(".dd-menu");
        try {
            const attempts = Array.from({length: 250}, (_, i) => i);
            state.config = {...original, attempts, attempt: "latest", latestAttempt: 249};
            renderConfigAttempts();
            const old = select.options[1];
            state.config.attempt = "0";
            state.config.attempts = [...attempts, 250];
            state.config.latestAttempt = 250;
            renderConfigAttempts();
            menu.hidden = false;
            rebuildSelectMenu(wrap);
            if (select.value !== "0" || select.options[1] !== old || select.length !== 252 ||
                menu.querySelector(".dd-opt.active")?.textContent !== "attempt 0" ||
                menu.querySelector('[data-i="251"]')?.textContent !== "attempt 250") return false;
            state.config.attempts = [42];
            state.config.latestAttempt = 42;
            renderConfigAttempts();
            return select.value === "latest" && select.length === 2 &&
                menu.querySelector(".dd-opt.active")?.textContent === "latest (attempt 42)";
        } finally {
            closeDropdown(menu);
            state.config = original;
            renderConfigAttempts();
        }
    }""")
    assert page.evaluate(r"""() => {
        const partial = '"' + '\\"'.repeat(2048) + '\\\u2028';
        const quoted = '"a\\"#b"', hashes = '#'.repeat(2048) + '\u2029';
        const parts = [];
        configTomlParts(partial + quoted + hashes + "false # yes", (part, kind = "") => parts.push([part, kind]));
        return JSON.stringify(parts) === JSON.stringify([
            [partial, ""], [quoted, "j-str"], [hashes, ""], ["false", "j-lit"], [" ", ""], ["# yes", "j-punc"],
        ]);
    }""")
    assert page.evaluate(r"""() => {
        // Firefox can miss a repeated prefix crossing a text node
        // boundary. Keep small trailing fields on the preceding run.
        const pre = document.createElement("pre"), sel = getSelection();
        pre.style.cssText = "position:fixed;inset:0;overflow:auto";
        document.body.append(pre);
        try {
            for (const suffix of ["finish", "🚀"]) {
                const text = "abcd".repeat(16385) + suffix, term = "abcd".repeat(5) + suffix;
                pre.innerHTML = configText(text);
                sel.removeAllRanges();
                if (pre.textContent !== text || textBlockEnd(text, 0) !== text.length ||
                    !window.find(term, true, false, true) || String(sel) !== term) return false;
            }
            return true;
        } finally {
            sel.removeAllRanges();
            pre.remove();
        }
    }""")
    assert page.evaluate(r"""() => {
        // The encoded newline contains "noise", but its decoded key and value do not.
        const escaped = "\n" + "oise";
        const text = JSON.stringify({rows: [escaped, {[escaped]: true}, "NOISEnoise"]});
        const doc = selectedConfig(prepareConfig(text, ""), "noise");
        return doc.hits === 2 && doc.first === 2 && doc.text === JSON.stringify({rows: ["NOISEnoise"]}, null, 2);
    }""")
    page.evaluate("""async () => {
        const items = Array.from({length: 5000}, (_, i) => ({name: 'row-' + i, settings: {weight: i}}));
        items[2500].name = 'dashboard   spacing';
        window.dashboardSmokeConfig = state.config;
        disposeConfigPages(state.config);
        state.config = {text: JSON.stringify({items})};
        await applyConfigSearch();
    }""")
    try:
        assert 0 < page.locator("#config-view .j-line").count() < 1000
        page.locator("#config-view summary").first.click()
        assert page.locator("#config-view details").first.get_attribute("open") is None
        page.locator("#config-view summary").first.press("Enter")
        page.eval_on_selector("#config-view", "el => { el.scrollTop = el.scrollHeight; }")
        _wait_until(
            page,
            """() => [...document.querySelectorAll('#config-view .j-line')].some(
            el => el.innerText.includes('row-4999') && el.getBoundingClientRect().bottom < window.innerHeight)""",
        )
        page.evaluate("""async () => {
            document.querySelector('#config-search').value = 'row-4999';
            await applyConfigSearch();
        }""")
        assert page.locator("#config-hits").inner_text() == "1 hit"
        assert page.locator("#config-view mark.hit").inner_text() == "row-4999"
        assert "weight" not in page.locator("#config-view").inner_text()
        page.evaluate("""async () => {
            const search = document.querySelector('#config-search');
            search.value = 'settings';
            const pending = applyConfigSearch();
            search.value = '';
            await applyConfigSearch();
            await pending;
        }""")
        assert page.locator("#config-hits").inner_text() == ""
        assert page.locator("#config-view").text_content().count("weight") == 5000
        # Exercise an offscreen compact block without a 600,000-row fixture.
        assert page.evaluate("""async () => {
            const phrase = 'dashboard   spacing';
            const block = [...document.querySelectorAll('#config-view .cfg-plain')]
                .find(el => el.textContent.includes(phrase));
            block.classList.add('cfg-compact');
            block.style.setProperty('--cfg-step', '4px');
            const selection = getSelection();
            selection.removeAllRanges();
            if (!window.find(phrase, true, false, true)) return false;
            // An offscreen range exists immediately, but Firefox can take a
            // frame to expose the selection's rendered text.
            if (selection.getRangeAt(0).toString() !== phrase) return false;
            await new Promise(requestAnimationFrame);
            await new Promise(requestAnimationFrame);
            const matches = String(selection) === phrase;
            selection.removeAllRanges();
            return matches;
        }""")
        assert page.evaluate(r"""async () => {
            const view = document.querySelector("#config-view"), selection = getSelection();
            const settle = async () => { for (let i = 0; i < 4; ++i) await new Promise(requestAnimationFrame); };
            stopConfigView(state.config);
            const row = 'row = 2\n';
            state.config = {text: 'value = "' + 'q'.repeat(6000) + 'configFarEnd"\n' +
                row.repeat(2 * CONFIG_ROWS - 2) + '\n' + row.repeat(310)};
            await applyConfigSearch();
            // The blank line at the end of a plain page still needs a full row.
            const [, blank, full] = state.config.pages.blocks;
            blank.style.contentVisibility = full.style.contentVisibility = "visible";
            if (blank.offsetHeight !== full.offsetHeight) return false;
            if (!window.find("configFarEnd", true, false, true)) return false;
            await settle();
            const match = selection.getRangeAt(0).getBoundingClientRect();
            selection.removeAllRanges();
            if (!view.scrollLeft || match.right > view.getBoundingClientRect().right) return false;

            // A native match can span adjacent inline runs in an unpaged document.
            stopConfigView(state.config);
            const wide = "x".repeat(16380) + "configSeam" + "y".repeat(50000);
            state.config = {text: JSON.stringify({wide})};
            await applyConfigSearch();
            view.scrollLeft = 0;
            if (!window.find("configSeam", true, false, true)) return false;
            await settle();
            if (!view.scrollLeft || selection.anchorNode === selection.focusNode) return false;
            view.scrollLeft = 0;
            await settle();
            if (view.scrollLeft || String(selection) !== "configSeam") return false;
            selection.removeAllRanges();

            // A long TOML list can contain more tokens than a whole JSON document.
            if (globalThis.CSS?.highlights && globalThis.Highlight && globalThis.StaticRange) {
                stopConfigView(state.config);
                const list = "tokens = [" + Array.from({length: 13000}, (_, i) => i).join(", ") + "]";
                state.config = {text: list};
                document.querySelector("#config-search").value = "1";
                await applyConfigSearch();
                await settle();
                if (view.querySelector("mark.hit")?.textContent !== "1" ||
                    document.querySelector("#config-hits").textContent !== (list.split("1").length - 1) + " hits" ||
                    view.textContent !== list || view.querySelectorAll(".j-num").length > 1000) return false;
                const height = view.scrollHeight;
                view.scrollTop = height;
                await settle();
                const highlights = CSS.highlights.get("config-hit");
                if (height !== view.scrollHeight || !highlights?.size || ![...highlights].every(
                    r => r.startContainer.data.slice(r.startOffset, r.endOffset) === "1")) return false;
                document.querySelector("#config-search").value = "1299";
                await applyConfigSearch();
                if (CSS.highlights.has("config-hit") ||
                    view.querySelectorAll("mark.hit").length !== list.split("1299").length - 1) return false;
            }

            // Each match ends before the character required by the lookahead.
            // Scrolling must not split the pattern or replace a selected node.
            stopConfigView(state.config);
            const value = "qz".repeat(13000);
            state.config = {text: JSON.stringify({value})};
            document.querySelector("#config-search").value = "q(?=z)";
            await applyConfigSearch();
            await settle();
            const last = [...view.querySelectorAll("[data-cfg-hits]")].at(-1);
            if (!last || last.rich || document.querySelector("#config-hits").textContent !== "13000 hits") return false;
            const saved = last.firstChild;
            selection.setBaseAndExtent(saved, 0, saved, 3);
            last.scrollIntoView({inline: "center"});
            await settle();
            if (selection.anchorNode !== saved || String(selection) !== saved.data.slice(0, 3)) return false;
            selection.removeAllRanges();
            await settle();
            const marks = last.querySelectorAll("mark.hit");
            return marks.length === last.textContent.split("q").length - 1 &&
                [...marks].every(mark => mark.textContent === "q") &&
                view.querySelectorAll("mark.hit").length < 1200 &&
                view.querySelector(".j-str").textContent === JSON.stringify(value);
        }""")
    finally:
        page.evaluate("""async () => {
            stopConfigView(state.config);
            state.config = window.dashboardSmokeConfig;
            delete window.dashboardSmokeConfig;
            document.querySelector('#config-search').value = '';
            await applyConfigSearch();
        }""")


def _check_rollout_steps(page) -> None:
    """A backfilled eval can change the selected step inside an existing eval bucket."""
    assert page.evaluate("""async () => {
        const previous = state.traces, read = window.readTracePage, header = window.setHeaderStep;
        const open = window.openEpisode, opened = [], pending = [];
        const poll = async (data, etag) => {
            window.readTracePage = async (_, path) => {
                if (!path.includes("compact=true") || (etag && !path.includes("etag=" + etag))) throw Error("stale step");
                return data;
            };
            await loadRollouts();
        };
        try {
            window.setHeaderStep = () => {};
            state.traces = {mode:"step", step:0, steps:rolloutSteps()};
            const train = ["train"], both = ["eval","train"];
            await poll({ranges:[[0,1,train],[1,1,both],[2,479,train]], etag:"first"});
            const steps = state.traces.steps;
            if (steps.length !== 481 || steps.last.step !== 480 || $("#step-label .eval-dot")) return false;
            await poll({unchanged:true}, "first");
            if (state.traces.steps !== steps) return false;
            await poll({ranges:[[0,2,both],[2,479,train]], etag:"second"}, "first");
            if (!$("#step-label .eval-dot") || state.traces.step !== 0) return false;
            const ranges = rolloutSteps({ranges:[[-5,3,train], [20,10000000,both], [1e9,-1,train]]});
            if (ranges.length !== 10000003 || ranges.get(2).step !== -3 || ranges.index(0) !== -1 ||
                ranges.get(3).step !== 20 || ranges.index(20) !== 3 || ranges.index(10000019) !== 10000002 ||
                ranges.get(NaN) !== undefined || ranges.get(ranges.length) !== undefined) return false;
            const malformed = rolloutSteps({steps:[null, {step:"<unsafe>", kinds:train}]});
            if (malformed.length || malformed.blocks.includes("unsafe")) return false;
            await poll({steps:[{step:5, kinds:train}]}, "second");
            if (state.traces.step !== 5 || state.traces.stepEtag) return false;

            // Left, Left, Right revisits a target before its first request completes.
            state.traces = {...previous, mode:"step", steps, step:2};
            setTracePage(state.traces, [{line:3, ok:true}]);
            window.openEpisode = line => opened.push(line);
            window.readTracePage = () => new Promise((resolve, reject) => pending.push({resolve, reject}));
            const moves = [modalStep(-1), modalStep(-1), modalStep(1)];
            for (const [i, line] of [[1, 1], [0, 2], [2, 2]]) {
                pending[i].resolve({episodes:[{line, ok:true}], total:1, envs:previous.envs});
                await moves[i];
            }
            if (opened.length !== 1 || opened[0] !== 2) return false;
            const failed = modalStep(-1), polling = loadEpisodes({poll:true});
            if (pending.length !== 4) return false;
            pending[3].reject(Object.assign(new Error("failed step"), {status:500}));
            await Promise.all([failed, polling]);
            return state.traces.step === 1 && opened.length === 1;
        } finally {
            window.openEpisode = open;
            if (toastEl) toastEl.hidden = true;
            window.readTracePage = read;
            window.setHeaderStep = header;
            state.traces = previous;
            previous.stepControlSignature = null;
            previous.stepBlocks = null;
            renderStepControl();
            syncFilterControls();
            renderEpisodeRows(true);
            $("#trace-status").textContent = traceStatusText();
        }
    }""")


def _check_live_rows(page) -> None:
    """Replay a pending dispatch, its first turn, and a later turn alongside a finished page."""
    assert page.evaluate("""async () => {
        const prior = [currentLive, landingRequest, episodeController, state.traces.episodes];
        const find = window.findCompletedTrace, open = window.openEpisode, label = document.querySelector("#tm-live-label");
        const text = label.innerHTML, opened = [];
        try {
            currentLive = "published-late";
            landingRequest = null;
            episodeController = new AbortController();
            state.traces.episodes = [];
            let calls = 0;
            window.findCompletedTrace = async () => {
                if (++calls === 1) throw {status: 404};
                return {episodes: calls < 4 ? [] : [{line: 87}]};
            };
            window.openEpisode = async (line, target) => opened.push([line, target.traceId]);
            for (let i = 1; i <= 3; i++) {
                const before = performance.now();
                await finishLiveTrace(currentLive);
                await finishLiveTrace(currentLive);
                if (calls !== i || opened.length) return false;
                if (i < 3 ? landingRequest.retryAt > performance.now() + LIVE_POLL_MS :
                    landingRequest.retryAt < before + POLL_MS) return false;
                landingRequest.retryAt = 0;
            }
            await finishLiveTrace(currentLive);
            landingRequest = null;
            const stale = finishLiveTrace(currentLive);
            currentLive = "other";
            await stale;
            return JSON.stringify(opened) === '[[87,"published-late"]]';
        } finally {
            [currentLive, landingRequest, episodeController, state.traces.episodes] = prior;
            window.findCompletedTrace = find;
            window.openEpisode = open;
            label.innerHTML = text;
        }
    }""")
    assert page.evaluate("""async () => {
        const previous = state.traces, filter = state.filter, read = window.readTracePage, now = Date.now;
        try {
            state.filter = {kinds:{train:true,eval:true}, outcome:{ok:true,error:true}, status:{live:true,done:true}};
            state.traces = {mode:"stream", episodes:[{line:7, ok:true}], total:1, live:[], liveCursor:"",
                liveSlots:new Map(), landing:new Map()};
            const first = {started:100, elapsed:20, env:"left", kind:"train"};
            const other = {...first, env:"right", trace:"b", stage:"running"};
            const turn = {...first, trace:"a", stage:"generating", last:"old"};
            let clock = 120;
            Date.now = () => clock * 1000;
            const poll = data => {
                window.readTracePage = async () => ({...data, time:clock, cursor:String(clock++)});
                return loadLive();
            };
            await poll({order:[1,2], slots:[1,2], rows:[{...first,stage:"pending"},other]});
            await poll({slots:[1], rows:[turn]});
            const row = document.querySelector('#episode-table tr[data-live="b"]');
            const sidebar = filteredRollouts();
            await poll({slots:[1], rows:[{...first,trace:"a",stage:"tool",turns:2}]});
            const table = document.querySelector("#episode-table tbody");
            if (table.rows[0].dataset.live !== "a" || table.rows[0].title.includes("old") ||
                !table.rows[0].classList.contains("stage-tool") || table.rows[1] !== row ||
                !row.textContent.includes("(22s)") || table.rows[2].dataset.line !== "7" ||
                filteredRollouts().at(0).live.stage !== "tool" || sidebar.at(0).live.trace !== "a" ||
                sidebar.at(2).line !== 7 || sidebar.at(3) != null) return false;
            state.filter.env = "right";
            renderEpisodeRows(true);
            if (table.rows[0].dataset.live !== "b" || table.rows.length !== 2) return false;

            // Extending the pinned page updates the live deduplication lookup
            // and the sidebar. Replacing the snapshot forgets old trace IDs.
            state.filter.env = "";
            const t = state.traces, firstRows = traceRows(), loaded = t.loadedTraces;
            setTracePage(t, [{line:8, ok:true, trace_ids:["a"]}], true);
            const more = traceRows();
            if (firstRows.live.length !== 2 || more.live.length !== 1 || more.live[0].trace !== "b" ||
                t.loadedTraces !== loaded || filteredRollouts().at(3).line !== 8) return false;
            t.landing.set("finishing", {trace:"finishing", landedAt:Date.now()});
            t.tableRows = null;
            traceRows();
            setTracePage(t, [{line:10, ok:true, trace_ids:["finishing"]}], true);
            if (traceRows().live.length !== 1 || t.landing.size) return false;
            setTracePage(t, [{line:9, ok:true, trace_ids:["b"]}]);
            if (traceRows().live[0]?.trace !== "a" || filteredRollouts().at(2).line !== 9) return false;

            // A short scroll should retain overlapping rows. Replacing
            // the page at the same scroll position must invalidate them.
            state.filter.status.live = false;
            const wrap = document.querySelector("#episode-table-wrap");
            // At the end of a short page there is no existing bottom spacer.
            setTracePage(t, [{line:0, ok:true}]);
            renderEpisodeRows(true);
            const top = table.firstElementChild;
            setTracePage(t, [{line:1, ok:true}], true);
            renderEpisodeRows();
            if (table.firstElementChild !== top || table.lastElementChild.dataset.line !== "1") return false;
            const entries = Array.from({length: 500}, (_, i) => ({line: i, ok: true}));
            setTracePage(state.traces, entries);
            renderEpisodeRows(true);
            const keep = table.querySelector('[data-line="30"]');
            wrap.scrollTop = episodeRowH * 24;
            renderEpisodeRows();
            if (!keep || table.querySelector('[data-line="30"]') !== keep ||
                table.querySelector("[data-line]").dataset.line !== "4") return false;
            setTracePage(state.traces, entries.slice().reverse());
            renderEpisodeRows();
            if (keep.isConnected || table.querySelector("[data-line]").dataset.line !== "495") return false;
            wrap.scrollTop = 0;
            renderEpisodeRows();
            return table.firstElementChild.dataset.line === "499";
        } finally {
            window.readTracePage = read;
            Date.now = now;
            state.filter = filter;
            state.traces = previous;
            renderEpisodeRows(true);
            document.querySelector("#trace-status").textContent = traceStatusText();
        }
    }""")


def _check_link_rotation(page) -> None:
    """Never show a replacement episode under a stale trace bookmark."""
    assert page.evaluate("""async () => {
        const read = window.fetch, live = state.live;
        let probes = 0, reads = 0;
        try {
            state.live = false;
            window.fetch = async (path, options) => {
                const url = new URL(path, location.href);
                if (url.pathname.endsWith("/episodes") && url.searchParams.get("trace") === "wanted") {
                    probes++;
                    return Response.json({episodes:[{line:19}]});
                }
                if (url.pathname.endsWith("/episodes/19")) {
                    reads++;
                    return Response.json({traces:[{id:"unrelated", nodes:[]}]});
                }
                return read(path, options);
            };
            await openEpisode(17, {traceId:"wanted", record:{traces:[{id:"other", nodes:[]}]}});
            return !currentEpisode && probes === 1 && reads === 1 &&
                $("#tm-messages").textContent.includes("linked trace is no longer");
        } finally {
            closeDrawer();
            state.live = live;
            window.fetch = read;
        }
    }""")


def _check_trace_resume(page) -> None:
    """Hold an episode request open while leaving and re-entering a paused table."""
    assert page.evaluate("""async () => {
        const previous = window.fetch, live = state.live;
        let calls = 0, aborted = false;
        try {
            state.live = false;
            window.fetch = (path, options) => {
                if (!String(path).includes("/episodes?") || ++calls !== 1) return previous(path, options);
                return new Promise((resolve, reject) => {
                    options?.signal?.addEventListener("abort", () => {
                        aborted = true;
                        reject(new DOMException("Cancelled", "AbortError"));
                    }, {once:true});
                });
            };
            const held = refreshTraces(true);
            if (calls !== 1) throw new Error("trace request did not start");
            await activateTab("config");
            if (!aborted) throw new Error("inactive trace request was not cancelled");
            await activateTab("traces");
            await held;
            return calls >= 2 && !state.traces.fetching && state.traces.episodes.length > 0;
        } finally {
            window.fetch = previous;
            state.live = live;
        }
    }""")


def _check_trace_reopen(page) -> None:
    """Revalidate the pinned URL and decode a fresh copy even after local mutations."""
    assert page.evaluate("""async () => {
        const read = window.fetch, traces = state.traces, previous = traces.manifest;
        const first = 'W/"episode-1"', second = 'W/"episode-2"';
        const signal = new AbortController().signal, seen = [];
        let tag = first;
        try {
            traces.manifest = null;
            window.fetch = (path, options) => {
                const sent = new Headers(options.headers).get("If-None-Match");
                seen.push(sent);
                const headers = {etag: tag};
                return sent === tag ? new Response(null, {status: 304, headers}) :
                    new Response(JSON.stringify({tag, traces:[{id:"fresh"}]}), {headers});
            };
            const a = await fetchEpisode(1, signal);
            a.traces[0].id = "local";
            for (let i = 0; i < 100 && !traces.manifest?.buffer; i++) await new Promise(requestAnimationFrame);
            const b = await fetchEpisode(1, signal);
            tag = second;
            const c = await fetchEpisode(1, signal);
            const d = await fetchEpisode(2, signal);
            return b.traces[0].id === "fresh" && b.tag === first && c.tag === second && d.tag === second &&
                JSON.stringify(seen) === JSON.stringify([null, first, first, null]);
        } finally {
            window.fetch = read;
            traces.manifest = previous;
        }
    }""")


def _check_semantic_links(page) -> None:
    """Infer chronological links only between calls still unrelated in either direction."""
    result = page.evaluate("""() => {
        const connect = (order, edges) => {
            const events = order.map(key => ({key}));
            const byKey = new Map(events.map(event => [event.key, event]));
            const outgoing = new Map(order.map(key => [key, new Set()]));
            for (const [a, b] of edges) outgoing.get(a).add(b);
            const added = [];
            connectAgentEvents([{events}], events, byKey, outgoing, (a, b) => {
                outgoing.get(a).add(b);
                added.push([a, b]);
            });
            return added;
        };
        const order = Array.from({length: 4097}, (_, i) => i);
        const links = order.slice(1).map(i => [Math.max(0, i - 2), i]);
        const forward = connect(order, links);
        const reverse = connect(order, links.map(([a, b]) => [b, a]));
        return {
            forward: [forward.length, forward[0], forward.at(-1)],
            reverse: [reverse.length, reverse[0], reverse.at(-1)],
            cycle: connect([0, 1, 2, 3, 4, 5], [[0, 2], [2, 4], [4, 0], [0, 1], [1, 3], [3, 5]]),
            duplicate: connect([0, 1, 0, 2], []),
        };
    }""")
    assert result == {
        "forward": [4095, [1, 2], [4095, 4096]],
        "reverse": [2048, [1, 2], [4095, 4096]],
        "cycle": [],
        "duplicate": [[0, 1], [0, 2]],
    }


def _check_model_call_errors(page) -> None:
    call_index = page.evaluate(
        """() => {
            const trace = currentEpisode.traces[currentTraceIdx];
            window.dashboardSmokeCalls = trace.calls;
            const index = (trace.calls || []).length;
            const node = currentPath(trace, traceBranches(trace)).find(i => trace.nodes[i].message?.role === 'assistant');
            trace.calls = [...(trace.calls || []),
                {model: 'test-model', usage: null, error: {type: 'ProviderError', status_code: 429,
                    message: 'Too many <requests>', traceback: ['provider traceback']}},
                {model: 'test-model', finish_reason: 'stop'},
                {error: 'Disconnected <script>window.dashboardSmokeInjected = true</script>'},
                {node, usage: null, error: {type: 'ProviderError', status_code: 503, message: 'Service unavailable'}},
            ];
            renderMessages(currentEpisode, trace, traceBranches(trace));
            return index;
        }"""
    )
    try:
        failed = page.locator(f'details.model-call[data-call-index="{call_index}"]')
        assert failed.locator(".entry-role").inner_text().lower() == "failed model call"
        assert "HTTP 429" in failed.locator("summary").first.inner_text()
        assert "Too many <requests>" in failed.locator(".entry-preview").inner_text()
        assert failed.get_attribute("open") is None
        failed.locator("summary").first.click()
        assert failed.locator(".trace-error-message").is_visible()
        assert "ProviderError" in failed.locator(".trace-error-message").inner_text()
        failed.locator(".trace-error-tb summary").click()
        assert failed.locator(".trace-error-tb pre").inner_text() == "provider traceback"
        assert '"model": "test-model"' in failed.locator("pre.entry-body").inner_text()

        successful = page.locator(f'details.model-call[data-call-index="{call_index + 1}"]')
        assert "failed" not in successful.get_attribute("class")
        assert successful.locator(".entry-role").inner_text().lower() == "model call"
        assert successful.locator(".chip.call-failed").count() == 0
        assert failed.locator(".entry-role").evaluate("e => getComputedStyle(e).color") != successful.locator(
            ".entry-role"
        ).evaluate("e => getComputedStyle(e).color")

        legacy = page.locator(f'details.model-call[data-call-index="{call_index + 2}"]')
        legacy.locator("summary").first.click()
        assert "Disconnected <script>" in legacy.locator(".trace-error-message").inner_text()
        assert legacy.locator("script, requests").count() == 0
        assert page.evaluate("window.dashboardSmokeInjected") is None

        linked = page.locator(f'.chip.call-failed[data-call-index="{call_index + 3}"]')
        assert "HTTP 503" in linked.inner_text()
        assert page.locator(".model-call-error").filter(has_text="Service unavailable").count() == 1
    finally:
        page.evaluate(
            """() => {
                const trace = currentEpisode.traces[currentTraceIdx];
                trace.calls = window.dashboardSmokeCalls;
                delete window.dashboardSmokeCalls;
                renderMessages(currentEpisode, trace, traceBranches(trace));
            }"""
        )


def _check_log_search_rows(page) -> None:
    """Reuse a sparse worker result without changing the styled text or skipping valid regex hits."""
    assert page.evaluate(r"""async () => {
        const bytes = new TextEncoder().encode(
            "[Rank1]: \x1b[32m Kettle1\x1b[0m\nKettle1\nſnake\nSNAKE\nkettle2\n\n");
        const block = new LogBlock(bytes, {gseq: 0});
        const sample = {left: 2048, rows: []};
        const query = "^\\s*Kettle[12]$";
        const hits = logMatches(bytes, block.length, makeFilter(query), sample);
        if (hits[0] !== 17 || makeFilter("snake").test("ſnake")) return false;
        const rows = [0, 4].map(i => ({block, i}));
        block.read = () => { throw new Error("redundant inflate"); };
        await readLogRows(rows, () => true, new Map([[block, new Map(sample.rows)]]));
        if (!rows.every(row => row.raw === block.raw(row.i))) return false;
        const limit = {left: 2, rows: []};
        if (logMatches(bytes, block.length, makeFilter(query), limit)[0] !== 17 || limit.rows) return false;
        // Prepending older history can carry a new day all the way to the tail.
        const history = new LogBuffer({}), logs = {gseq: 0};
        const add = text => history.apply(logs, {op: history.length ? "older" : "tail"}, new TextEncoder().encode(text));
        add(" continued\n00:00:02 INFO tail\n");
        const tail = history.blocks[0];
        add("00:00:01 WARNING before\n");
        const prior = tail.after;
        add("00:00:00 ERROR earlier\n");
        if (tail.after !== prior || tail.time[0] !== 1 || tail.level[0] !== LEVEL_RANK.WARNING) return false;
        add("23:59:59 ERROR midnight\n");
        if (tail.time[0] !== 86401 || tail.time[1] !== 86402 || tail.level[0] !== LEVEL_RANK.WARNING) return false;
        // Count every hit across an empty search word but cache just the visible rows.
        const many = "x\n".repeat(LOG_VISIBLE + 1) + "y\n".repeat(65) + "x\n";
        const large = new LogBlock(new TextEncoder().encode(many), {gseq: 0});
        const selected = large.matches("x", makeFilter("x"), 0, -1, false);
        if (selected.count !== LOG_VISIBLE + 2 || selected.indices.length !== LOG_VISIBLE ||
            selected.indices[0] !== 2 || selected.indices.at(-1) !== LOG_VISIBLE + 66) return false;
        // Simulate one failed post while another worker still owns a batch.
        const worker = window.Worker, warn = console.warn, id = Symbol();
        const blocks = Array.from({length: 12}, () => new LogBlock(bytes, {gseq: 0}));
        const buffers = state.logs.buffers;
        let started = 0, stopped = 0;
        try {
            buffers.set(id, {blocks});
            window.Worker = class {
                constructor() { started++; }
                terminate() { stopped++; }
                postMessage() {
                    if (started === 2 || navigator.hardwareConcurrency < 2) throw Error("failed post");
                }
            };
            console.warn = () => {};
            await searchLogBlocks([{merged: true, files: [{id}]}], query, new AbortController().signal);
            if (!started || started !== stopped || !blocks.every(b => b.search?.hits[0] === 17)) return false;
        } finally {
            buffers.delete(id);
            window.Worker = worker;
            console.warn = warn;
        }
        return possibleLogTerms(query)?.[0] === "Kettle" &&
            ["Kettle?", "Kettle[", "(?:Kettle)?dog", "^Kettle|dog", "Kettle\\$", "ſnake", "Kettle"]
                .every(pattern => !possibleLogTerms(pattern));
    }""")


def _check_file_resume(page) -> None:
    """Resume a paused log poll and retry a config body that stalled after headers."""
    assert page.evaluate("""async () => {
        const original = window.fetch, progress = ReadDeadline.prototype.progress, live = state.live;
        let held, stalled, reads = 0, armed = false;
        const urls = [];
        try {
            state.live = false;
            await state.logs.task;
            window.fetch = (path, options) => {
                if (String(path).includes("/logs?") && ++reads === 1) {
                    held = options.signal;
                    return new Promise((resolve, reject) => held.addEventListener("abort", () =>
                        reject(new DOMException("Cancelled", "AbortError"))));
                }
                if (armed && String(path).includes("/config/content?")) {
                    urls.push(path);
                    if (urls.length === 1) {
                        stalled = options.signal;
                        return Promise.resolve(new Response(new ReadableStream({start(controller) {
                            stalled.addEventListener("abort", () => controller.error(new DOMException("Timed out", "AbortError")));
                        }})));
                    }
                }
                return original(path, options);
            };
            const pending = pollLogs();
            for (let i = 0; i < 8 && !held; i++) await new Promise(requestAnimationFrame);
            if (!held) return false;
            await activateTab("config");
            if (!held.aborted) return false;
            await pending;
            ReadDeadline.prototype.progress = function (ms) {
                progress.call(this, this.controller.signal === stalled ? 0 : ms);
            };
            armed = true;
            state.config.cache.delete(state.config.file);
            await loadConfig();
            if (!stalled?.aborted || urls.length !== 2 || urls[0] !== urls[1]) return false;
            if (!state.config.text && !state.config.base) return false;
            await activateTab("logs");
            return reads >= 2 && document.querySelectorAll(".log-pane.merged .ll").length > 10;
        } finally {
            ReadDeadline.prototype.progress = progress;
            window.fetch = original;
            state.live = live;
        }
    }""")


def _check_token_reads(page) -> None:
    """Both token encodings and native clipboard downloads must survive binary reads."""
    assert page.evaluate(r"""async () => {
        const line = '[{"deltas":2}]';
        const header = line.padEnd(Math.ceil((line.length + 1) / 8) * 8 - 1) + "\n";
        const packed = URL.createObjectURL(new Blob([header, Float64Array.of(1.25, -0.5)],
            {type: "application/x-prime-rl-signals"}));
        const plain = URL.createObjectURL(new Blob(['[{"deltas":[1.25,-0.5]}]'], {type: "application/json"}));
        try {
            const [legacy] = await signalApi(plain, {});
            const [values] = await signalApi(packed, {});
            const copy = await readTokenBytes(plain, {}, "blob");
            const ctrl = new AbortController();
            const pending = signalApi(plain, {signal: ctrl.signal}).catch(err => err.name);
            ctrl.abort();
            return await pending === "AbortError" && copy instanceof Blob && (await copy.text()).includes("-0.5") &&
                values.deltas instanceof Float64Array && values.deltas.length === 2 &&
                legacy.deltas.every((v, i) => v === values.deltas[i]);
        } finally {
            URL.revokeObjectURL(plain);
            URL.revokeObjectURL(packed);
        }
    }""")

    # A 409 can mean either an evicted token page or a new episode at this line.
    assert page.evaluate("""async () => {
        const original = readTokenBytes, episode = currentEpisode;
        try {
            for (const replaced of [false, true]) {
                currentEpisode = {_signalVersion: "previous", traces: []};
                let pages = 0;
                readTokenBytes = async path => {
                    const url = new URL(path, location.href);
                    if (url.pathname.endsWith("/signals")) {
                        if (url.searchParams.get("previous") !== "previous") throw Error("unguarded snapshot retry");
                        if (!replaced) return {unchanged: true};
                    } else if (++pages === 2) return "recovered";
                    throw Object.assign(Error("expired"), {status: 409});
                };
                const value = await tokenRequest(currentEpisode, 1, "rendered", {download:true}, [0]).catch(e => e.status);
                if (replaced ? pages !== 1 || value !== 409 : pages !== 2 || value !== "recovered") return false;
            }
            return true;
        } finally {
            readTokenBytes = original;
            currentEpisode = episode;
        }
    }""")


def _check_growing_log_line(page) -> None:
    """A split scalar, router marker and late level must match a full scan and paint."""
    assert page.evaluate(r"""async () => {
        const encode = text => new TextEncoder().encode(text);
        const logs = {gseq:0}, buffer = new LogBuffer({});
        const stream = document.createElement("div");
        // A literal BOM starts the second section, where a suffix repaint resumes.
        const line = "23:59:01 INFO ".padEnd(32768, "x") + "\ufeff".padEnd(3 * 32768, "x") + "🚀 vllm_router_rs\n";
        const bytes = encode(line);
        let start = 0, first;
        for (const end of [bytes.length - 20, bytes.length - 18, bytes.length - 6, bytes.length]) {
            buffer.apply(logs, {op:start ? "append" : "tail", start, end}, bytes.slice(start, end));
            const block = buffer.blocks.at(-1);
            const full = new LogBlock(bytes.slice(0, end), {gseq:0});
            if (block.header[0] !== full.header[0] || block.raw(0) !== full.raw(0)) return false;
            if (full.grams.some((bits, i) => bits & ~block.grams[i])) return false;
            await paintLogRows(stream, [{block, i:0, id:block.id(0)}], false, () => true);
            if (!start) first = stream.querySelector(".log-text-section");
            if (!stream.contains(first)) return false;
            if (stream.textContent !== full.raw(0)) return false;
            start = end;
        }
        // The last glyph can be a real U+FFFD, an incomplete scalar, or
        // invalid bytes. An earlier replacement requires a fresh paint.
        for (const [tail, expected] of [
            [[0xef, 0xbf, 0xbd], 6], [[0xf0, 0x9f], 5], [[0xff], 4], [[0xff, 0xff], 0],
        ]) {
            const raw = Uint8Array.of(97, 98, 99, ...tail);
            if (logSuffixBytes(logDecoder.decode(raw), raw) !== expected) return false;
        }
        const late = "23:59:01 " + " ".repeat(65536);
        const pending = new LogBlock(encode(late), logs);
        const done = new LogBlock(encode(late + "ERROR\n"), logs, pending);
        return buffer.length === 1 && !!(buffer.blocks[0].header[0] & 8) && (done.header[0] & 7) === LEVEL_RANK.ERROR;
    }""")


def _check_log_backlog(page) -> None:
    """Resume partial appends from the committed position and yield after a bounded burst."""
    assert page.evaluate(r"""async () => {
        const logs = state.logs, live = state.live, read = readViewBody, paint = renderLogGroup;
        await logs.task;
        const id = [...allSelectedIds()][0], buffer = new LogBuffer(logs.byId.get(id));
        buffer.headStart = buffer.end = 0;
        const starts = [];
        let paints = 0;
        try {
            state.logs = {...logs, loaded:false, buffers:new Map([[id, buffer]]), gseq:0};
            readViewBody = (path, signal, format, options) => {
                if (!path.includes("/logs?")) return read(path, signal, format, options);
                const cursors = JSON.parse(options.body);
                const index = cursors.findIndex(item => item.id === id);
                const start = cursors[index].end;
                starts.push(start);
                const meta = {index, op:"append", start, end:start + 2, more:starts.length < 7};
                const page = JSON.stringify({count:cursors.length, chunks:[meta]});
                return new TextEncoder().encode(page + "\n" + starts.length + "\n");
            };
            renderLogGroup = async () => { if (++paints === 1) state.live = false; };
            state.live = true;
            await pollLogs();
            if (starts.length !== 1) return false;
            state.live = true;
            await pollLogs();
            if (starts.length <= 2 || starts.length >= 7) return false;
            await pollLogs();
            return paints === 7 && starts.join() === "0,2,4,6,8,10,12" && buffer.length === 7;
        } finally {
            state.logs = logs;
            state.live = live;
            readViewBody = read;
            renderLogGroup = paint;
        }
    }""")


def _check_idle_resume(page) -> None:
    """Hidden timers pause, but explicit work and visible restores remain live."""
    assert page.evaluate("""() => {
        const descriptor = Object.getOwnPropertyDescriptor(document, "hidden");
        const original = pollDashboard, now = Date.now;
        let hidden = true, count = 0;
        try {
            Object.defineProperty(document, "hidden", {configurable:true, get:() => hidden});
            pollDashboard = () => count++;
            const tick = pollVisible(pollDashboard);
            const show = () => window.dispatchEvent(new PageTransitionEvent("pageshow", {persisted:true}));
            tick();
            show();
            document.dispatchEvent(new Event("visibilitychange"));
            if (count !== 0) return false;
            pollDashboard();
            if (count !== 1) return false;
            hidden = false;
            tick();
            show();
            document.dispatchEvent(new Event("visibilitychange"));
            if (count !== 4) return false;
            const time = now();
            Date.now = () => time;
            renderOverview();
            const header = document.querySelector("#run-overview .ov-top");
            renderOverview();
            return header?.isConnected;
        } finally {
            Date.now = now;
            pollDashboard = original;
            if (descriptor) Object.defineProperty(document, "hidden", descriptor);
            else delete document.hidden;
        }
    }""")


def _check_message_resume(page) -> None:
    """A stalled POST can retry, and repeated snapshot conflicts must stop."""
    assert page.evaluate("""async () => {
        const original = window.fetch, progress = ReadDeadline.prototype.progress;
        const live = state.live, mode = state.traces.viewMode;
        // Linked results all belong to the assistant's page, spanning two POSTs.
        const calls = Array.from({length:129}, (_, i) => ({id:String(i + 1), function:{name:"calc"}}));
        const nodes = [{message:{role:"assistant", tool_calls:calls}}, ...calls.map(({id}, i) => ({
            parent:i, message:{role:"tool", tool_call_id:id}, deferred:true, messageBytes:100,
        }))];
        const record = version => ({id:"example", bodyTag:version, traces:[{id:"example-trace", nodes}]});
        const requests = [];
        let stalled, streaming, renewals;
        try {
            state.live = false;
            state.traces.viewMode = "messages";
            ReadDeadline.prototype.progress = function(ms) {
                if (this.controller.signal === streaming) renewals++;
                progress.call(this, this.controller.signal === stalled ? 0 : ms);
            };
            // A large timeline or transcript may arrive slowly without
            // stalling. Renew the deadline as the UTF-8 pieces arrive.
            window.fetch = async (path, options) => {
                if (!String(path).includes("/episodes/701")) return original(path, options);
                streaming = options.signal;
                const bytes = new TextEncoder().encode('{"id":"🌍"}');
                return new Response(new ReadableStream({start(c) {
                    c.enqueue(bytes.slice(0, -4));
                    c.enqueue(bytes.slice(-4));
                    c.close();
                }}));
            };
            for (const load of [fetchEpisode, fetchEpisodeTimeline]) {
                renewals = 0;
                if ((await load(701)).id !== "🌍" || renewals < 2 || streaming.aborted) return false;
            }
            window.fetch = async (path, options) => {
                if (String(path).includes("/episodes/1?")) return Response.json(record("new"));
                if (!String(path).includes("/episodes/1/messages?")) return original(path, options);
                requests.push([path, options.method, options.body]);
                if (requests.length === 1) {
                    stalled = options.signal;
                    return new Response(new ReadableStream({start(controller) {
                        stalled.addEventListener("abort", () => controller.error(new DOMException("Timed out", "AbortError")));
                    }}));
                }
                const ids = JSON.parse(options.body);
                if (ids.length === 1 && requests.length <= 5) return new Response("expired", {status:409});
                return Response.json(Object.fromEntries(ids.map(i => [i, {
                    role:"tool", tool_call_id:String(i), content:"message recovered " + i,
                }])));
            };
            await openEpisode(1, {record:record("old"), highlight:true});
            const frame = () => new Promise(requestAnimationFrame);
            for (let i = 0; i < 20 && !$("#tm-messages [data-retry-live]"); i++) await frame();
            const retry = $("#tm-messages [data-retry-live]");
            if (!retry || !stalled?.aborted || requests.length !== 5 ||
                requests[0][0] !== requests[1][0] || requests[2][0] === requests[3][0] ||
                requests[0][2] !== requests[1][2] || requests[1][2] !== requests[3][2] ||
                requests[2][2] !== "[129]" || requests[4][2] !== "[129]" ||
                requests.some(([, method]) => method !== "POST")) return false;
            retry.click();
            for (let i = 0; i < 10 && messagePages?.loading; i++) await frame();
            return requests.length === 6 && $("#tm-messages").textContent.includes("message recovered 129");
        } finally {
            closeDrawer();
            ReadDeadline.prototype.progress = progress;
            window.fetch = original;
            state.traces.viewMode = mode;
            state.live = live;
        }
    }""")


def _check_long_finished_pages(page) -> None:
    """A deep link must stay visible as neighboring estimates shrink."""
    assert page.evaluate("""async () => {
        const original = window.fetch, live = state.live, mode = state.traces.viewMode;
        // The page above a jump can still overlap by a fraction of a
        // pixel. As it grows, keep the pending page at the same position.
        let y = 0.25;
        const container = {scrollHeight:9000, clientHeight:800, scrollTop:2000,
            getBoundingClientRect:() => ({top:0, bottom:800})};
        const above = {getBoundingClientRect:() => ({top:-2000, bottom:y})};
        const jump = {getBoundingClientRect:() => ({top:y, bottom:y+4000})};
        const restore = messageAnchor({container, jump}, [above, jump]);
        y += 1800;
        restore();
        if (container.scrollTop !== 3800) return false;
        const nodes = Array.from({length:4200}, (_, i) => ({
            parent:i ? i - 1 : null, message:{role:"assistant"}, deferred:true, messageBytes:120000,
        }));
        const calls = [3301, null, 3301, "3301", 3301].map(node => ({node, model:"retry"}));
        const record = {id:"long", bodyTag:"deep", traces:[{id:"trace", nodes, calls}]};
        const settle = async () => { for (let i = 0; i < 8; i++) await new Promise(requestAnimationFrame); };
        try {
            state.live = false;
            state.traces.viewMode = "messages";
            window.fetch = async (path, options) => {
                if (!String(path).includes("/episodes/1/messages?")) return original(path, options);
                return Response.json(Object.fromEntries(JSON.parse(options.body).map(i => [i, {
                    role:"assistant", content:"message " + i,
                }])));
            };
            await openEpisode(1, {record, highlight:true});
            await openTimelineNodeInTranscript(0, 3301, 4);
            await settle();
            const panel = $("#tm-messages"), node = panel.querySelector('[data-node="3301"]');
            const frame = panel.getBoundingClientRect(), box = node?.getBoundingClientRect();
            const indexes = el => [...el.querySelectorAll("[data-call-index]")].map(c => c.dataset.callIndex).join();
            if (!node?.open || box.top >= frame.bottom || box.bottom <= frame.top ||
                !node.textContent.includes("message 3301") || indexes(node) !== "0,2,4" ||
                [...panel.querySelectorAll("details.model-call")].map(c => c.dataset.callIndex).join() !== "1,3" ||
                panel.querySelectorAll(".live-page").length > 512)
                return false;
            const button = node.querySelector("[data-copy]");
            button.focus({preventScroll:true});
            panel.scrollTop = 0;
            await settle();
            if (!node.isConnected || document.activeElement !== button) return false;
            button.blur();
            await settle();
            if (node.isConnected || messagePages.bodies.has(3301) || !panel.querySelector('[data-node="0"]')) return false;

            // Unlinked calls stay in the DOM for native search and copy.
            calls.push(...Array.from({length:260}, (_, i) => ({model:"retry-" + i, data:"</pre><b>&"})));
            await openTimelineNodeInTranscript(0, null, 5);
            await settle();
            const call = panel.querySelector('details.model-call[data-call-index="5"]');
            const last = panel.querySelector('details.model-call[data-call-index="264"]');
            const rect = call?.getBoundingClientRect();
            if (!call?.open || rect.top >= frame.bottom || rect.bottom <= frame.top ||
                call.querySelector("b") || call.querySelector("pre").textContent !== JSON.stringify(calls[5], null, 2))
                return false;
            foldTranscript(true);
            if (!last?.open || !window.find("retry-259", true, false, true)) return false;
            getSelection().removeAllRanges();
            foldTranscript(false);
            return !call.open && !last.open;
        } finally {
            closeDrawer();
            window.fetch = original;
            state.traces.viewMode = mode;
            state.live = live;
        }
    }""")


def _check_rendered_token_hosts(page) -> None:
    """Check grouped offsets and offscreen selections without a tokenizer."""
    assert page.evaluate("""async () => {
        const original = tokenRequest, live = state.live, mode = state.traces.viewMode;
        const menu = $("#token-signal"), signal = menu.value, selection = getSelection();
        const nodes = Array.from({length:320}, (_, i) => ({
            parent:i ? i - 1 : null, message:{role:"assistant"}, _flags:1, token_count:[2, 0, 3, 65][i] ?? 64,
        }));
        const record = {
            id:"tokens", traces:[{id:"agent", nodes, _scales:{}}], _signalVersion:"group", _pageSize:64,
            _rendered:{trace:0, branch:0, version:"group", text:"example"},
        };
        const settle = async () => { for (let i = 0; i < 6; i++) await new Promise(requestAnimationFrame); };
        try {
            state.live = false;
            state.traces.viewMode = "rendered";
            const annotated = {
                nodes:[{token_count:0}, {token_count:2, _flags:33}, {token_count:1, _flags:24},
                       {token_count:1, _flags:4}, {token_ids:[5], advantages:[1]}],
                _scales:{maxAbsAdv:1, maxEntropy:2, maxKl:0}, train_annotations:{nodes:2},
            };
            const notes = path => {
                resolveSignal(annotated, path, annotated._scales);
                return Object.fromEntries([...menu.options].map(o => [o.value, o.dataset.reason]));
            };
            const first = notes([0, 1]), both = notes([1, 2, 3]);
            if (first.mask || first.advantage !== "every advantage is 0" || !first.stable_mask ||
                both.stable_mask || both.entropy || both.advantage || both.mismatch_kl !== "no mismatch" ||
                notes([0]).advantage !== "no tokens to colour" || notes([1, 4]).advantage) return false;
            menu.value = "mask";
            window.tokenRequest = async (ep, line, endpoint, params, parts) => {
                if (endpoint !== "tokens" || parts.length > 64) throw new Error("bad token batch");
                return parts.map(([i, p]) => {
                    const n = Math.min(64, nodes[i].token_count - 64 * p);
                    return {token_ids:Array.from({length:n}, (_, j) => i * 100 + p * 64 + j),
                            token_strs:Array(n).fill("part"), mask:Array(n).fill(1)};
                });
            };
            // Painting a sole host must not move it across its observer's edge.
            state.traces.viewMode = "messages";
            await openEpisode(1, {record, highlight:true});
            await settle();
            const one = $("#tm-messages .token-host[data-painted]:only-child");
            const y = one.getBoundingClientRect().top;
            delete one.dataset.painted;
            if (one.getBoundingClientRect().top !== y) return false;
            state.traces.viewMode = "rendered";
            await openEpisode(1, {record, highlight:true});
            await settle();
            const panel = $("#tm-messages"), tokens = panel.querySelectorAll(".tok");
            if (tokens[2]?.dataset.tip !== "#0 id=200 mask=1" || tokens[69]?.dataset.tip !== "#64 id=364 mask=1" ||
                tokens[0].closest(".token-host") !== tokens[2].closest(".token-host")) return false;
            selection.setBaseAndExtent(tokens[0].firstChild, 0, tokens[0].firstChild, 4);
            panel.scrollTop = panel.scrollHeight / 2;
            await settle();
            if (String(selection) !== "part" || !tokens[0].isConnected) return false;
            selection.removeAllRanges();
            await settle();
            if (tokens[0].isConnected || panel.querySelector("[data-token-retry]")) return false;

            // An older server can take over mid-episode. Retry a refused
            // short-node batch once using its original 64-part limit.
            const attempts = [];
            const small = nodes.slice(0, 65).map(n => ({...n, token_count:1}));
            const newer = {...record, _shortParts:512, _pageSize:2048, traces:[{nodes:small, _scales:{}}]};
            window.tokenRequest = async (ep, line, endpoint, params, parts) => {
                attempts.push(parts.length);
                if (params.short) throw Object.assign(new Error("old server"), {status:400});
                return parts.map(([i]) => ({token_ids:[i], mask:[1]}));
            };
            await openEpisode(1, {record:newer, highlight:true});
            await settle();
            return attempts.join() === "65,64,1" && panel.querySelectorAll(".tok").length === 65;
        } finally {
            selection.removeAllRanges();
            closeDrawer();
            window.tokenRequest = original;
            menu.value = signal;
            state.traces.viewMode = mode;
            state.live = live;
        }
    }""")


def _check_long_replay(page) -> None:
    """Seek into grouped history, rewind, and keep tool wait time in skip mode."""
    assert page.evaluate("""async () => {
        const live = state.live;
        try {
            state.live = false;
            const nodes = Array.from({length:6400}, (_, i) => ({
                parent:i ? i - 1 : null, timestamp:100+i,
                message:{role:i === 3 ? "tool" : "assistant", content:"recorded line " + i},
            }));
            nodes[0].message.reasoning_content = "hidden thought";
            const answer = "☃".padEnd(9000, "x ") + "<img>".padEnd(9000, " y");
            nodes[2].message.content = [{type:"text", text:"start"}, null, {type:"text", text:"end" + answer}];
            const trace = {id:"recording", nodes, calls:[{node:2, usage:null, time:{start:102, end:102.5}}]};
            await openEpisode(1, {record:{id:"sample", traces:[trace]}, highlight:true});
            const skipped = replayEvents(trace, traceBranches(trace), true);
            const event = replayEvents(trace, traceBranches(trace)).events[2];
            if (!replayNodeHtml(event, event.at + 0.25).includes("model responding") ||
                !replayNodeHtml(event, event.end).includes("start[null]end")) return false;
            if (skipped.duration !== 0.5 || skipped.events[2].end !== 0 || skipped.events[3].at !== 0.5) return false;
            await setTraceView("replay", {persist:false});
            stopReplay();
            // A completed page becomes mutable again when seeking backwards.
            replay.elapsed = 36;
            paintReplay(true);
            const firstPage = messagePages.pages[0];
            paintMessagePage(messagePages, firstPage);
            if (!firstPage.textContent.includes("hidden thought")) return false;
            setReplayThinking(false);
            if (firstPage.textContent.includes("hidden thought")) return false;
            setReplayThinking(true);
            if (!firstPage.textContent.includes("hidden thought")) return false;
            // Stream across a whitespace boundary while a completed row is selected.
            replay.elapsed = 2.25;
            paintReplay(true);
            const body = $("#replay-output .replay-model-wait + span"), prefix = body.firstChild;
            getSelection().selectAllChildren(body.closest(".replay-event").previousElementSibling);
            replay.elapsed = 2.3125;
            paintReplay();
            const text = "start[null]end" + answer;
            if (!prefix.isConnected || !String(getSelection()).includes("recorded line 1") ||
                body.querySelector("img") || body.textContent !== text.slice(0, text.length * .625)) return false;
            getSelection().removeAllRanges();
            replay.elapsed = 1;
            paintReplay(true);
            if (firstPage.querySelectorAll(".replay-event").length !== 2) return false;
            replay.elapsed = 36;
            paintReplay(true);
            if (firstPage.querySelectorAll(".replay-event").length !== firstPage.messageCount) return false;
            // A clock tick between paged events should preserve the reader's selection.
            const entry = messagePages.pages.at(-1).querySelector(".replay-event:last-child");
            getSelection().selectAllChildren(entry);
            replay.followOutput = false;
            replay.elapsed = 36.5;
            paintReplay();
            if (!entry.isConnected || !String(getSelection()).includes("recorded line 36")) return false;
            getSelection().removeAllRanges();
            replay.followOutput = true;
            for (const i of [6399, 4873, 232, 14, 0, 6398]) {
                replay.elapsed = i;
                paintReplay(true);
                const view = messagePages, tail = view.pages.at(-1);
                if (tail.pageCount || view.pages.length > 128 || view.length !== i+1 ||
                    !tail.querySelector(".replay-event:last-child")?.textContent.endsWith("recorded line " + i))
                    return false;
            }
            // A slow lookahead must neither hide a required row nor fetch an oversized body.
            const read = episodeBodies;
            let ahead, release;
            try {
                episodeBodies = async (line, trace, version, ids, signal) => {
                    if (ids.includes(26)) {
                        ahead = {ids, signal};
                        await new Promise(done => { release = done; });
                    }
                    return Object.fromEntries(ids.map(i => [i, nodes[i].message]));
                };
                const paged = nodes.slice(0, 96).map((node, i) => i < 24 ? node :
                    {...node, deferred:true, message:{role:"assistant"}, messageBytes:i === 29 ? 120000 : 1024});
                await openEpisode(1, {record:{bodyTag:"test", traces:[{nodes:paged}]}, highlight:true});
                await setTraceView("replay", {persist:false});
                cancelAnimationFrame(replay.raf);
                for (const i of [24, 25]) {
                    replay.elapsed = i;
                    paintReplay(true);
                    await new Promise(requestAnimationFrame);
                    if (!messagePages.pages.at(-1).textContent.endsWith("recorded line " + i)) return false;
                }
                closeDrawer();
                if (!ahead?.signal.aborted || !ahead.ids.includes(25) || ahead.ids.includes(29)) return false;
            } finally {
                release?.();
                episodeBodies = read;
            }
            // Waiting for a result changes only the clock. Keep the pending command selected.
            const command = {id:"a", function:{name:"test", arguments:"{}"}};
            const tool = {id:"tool", nodes:[
                {timestamp:10, message:{role:"assistant", tool_calls:[null, command]}},
                {timestamp:12, parent:0, message:{role:"tool", tool_call_id:"a", content:"ready"}},
            ]};
            tool.calls = [null, {node:0, model:"test"}];
            await openEpisode(1, {record:{id:"tool", traces:[tool]}, highlight:true});
            if ($('#tm-messages [data-call-index="0"] pre')?.textContent !== "null" ||
                !$('#tm-messages [data-call-index="1"]') || !$("#tm-messages .tool-result")) return false;
            await setTraceView("replay", {persist:false});
            stopReplay();
            const pending = $("#replay-output .replay-running");
            getSelection().selectAllChildren(pending);
            replay.elapsed = 1;
            paintReplay(true);
            if (!pending.isConnected || !String(getSelection()).includes("test()")) return false;
            replay.elapsed = 2;
            paintReplay(true);
            if (pending.isConnected || !$("#replay-output").textContent.includes("ready")) return false;
            // The first and last frames can land in the same 50 ms interval.
            for (const duration of [0, .025]) {
                const short = {id:"short", nodes:[{message:{role:"assistant", content:"complete final answer"},
                    timestamp:10}], calls:[{node:0, time:{start:10,end:10+duration}, usage:{output_tokens:4}}]};
                await openEpisode(1, {record:{id:"last", traces:[short]}, highlight:true});
                await setTraceView("replay", {persist:false});
                cancelAnimationFrame(replay.raf);
                replayTick(replay.wallStarted + 1000);
                if (replay.playing || $("#replay-play").textContent !== "replay" ||
                    !$("#replay-output").textContent.includes("complete final answer")) return false;
                playReplay();
                cancelAnimationFrame(replay.raf);
                replayTick(replay.wallStarted - 10);
                if (replay.elapsed < 0) return false;
                stopReplay();
            }
            return true;
        } finally {
            closeDrawer();
            state.live = live;
        }
    }""")


def _check_large_evidence(page) -> None:
    """Task fields and judge output preserve whitespace, selection and the original copy payload."""
    assert page.evaluate(r"""async () => {
        const live = state.live, copy = window.copyText;
        const value = "\r\n\n" + "illustration 🪴 <a> & text\r\n".repeat(4096);
        const prompt = value + "prompt end", verdict = value + "verdict end";
        const call = {name:"check", request:{messages:[{role:"user", content:prompt}]},
            response:{message:{role:"assistant", content:verdict}, parsed:value}};
        const partial = {name:"partial", request:{messages:[null]}, error:"<a>failure</a>"};
        const record = {id:"evidence", traces:[{id:"trial", nodes:[],
            task:{data:{question:value}}, info:{judge_calls:[call, partial, null]}}]};
        const panel = $("#tm-messages");
        const matches = (selector, text, skip = 1) => {
            const body = panel.querySelector(selector);
            return body?.querySelector(".entry-text-section") && !body.querySelector("a") &&
                body.textContent === text.replaceAll("\r\n", "\n").slice(skip);
        };
        try {
            state.live = false;
            let copied;
            window.copyText = text => { copied = text; };
            await openEpisode(1, {record, evidence:"task"});
            panel.querySelector("[data-copy-task]").click();
            if (copied !== value || !matches(".evidence-field pre", value)) return false;
            await openEpisode(1, {record, evidence:"judge"});
            panel.querySelector("[data-copy-judge]").click();
            if (copied !== JSON.stringify(call, null, 2) || !matches(".judge-message > div", prompt, 0) ||
                !matches(".judge-result pre", verdict) || !matches(".judge-result.parsed pre", value)) return false;
            const judges = panel.querySelectorAll(".judge-entry");
            if (judges.length !== 3 || judges[1].querySelector("a") ||
                judges[1].querySelector("pre").textContent !== JSON.stringify(partial, null, 2)) return false;
            judges[1].querySelector("[data-copy-judge]").click();
            if (copied !== JSON.stringify(partial, null, 2)) return false;
            getSelection().removeAllRanges();
            if (!window.find("verdict end", true, false, true)) return false;
            for (let i = 0; i < 6; i++) await new Promise(requestAnimationFrame);
            if (String(getSelection()) !== "verdict end") return false;
            // A long judge prompt can also repeat many short turns.
            getSelection().removeAllRanges();
            const messages = Array.from({length:180}, (_, i) => ({role:"user",
                content:i === 90 ? "match in middle" : "mixed length ".repeat(i % 7 ? 1 : 130)}));
            record.traces[0].info.judge_calls = [{name:"test", request:{messages}, response:{}}];
            await openEpisode(1, {record, evidence:"judge"});
            if (!window.find("match in middle", true, false, true)) return false;
            for (let i = 0; i < 6; i++) await new Promise(requestAnimationFrame);
            if (String(getSelection()) !== "match in middle") return false;
            getSelection().removeAllRanges();
            const tool = {name:"test", description:value};
            const detail = {model:"sample", output:value + "call end"};
            await openEpisode(1, {highlight:true, record:{id:"details", traces:[{id:"trial", nodes:[],
                calls:[detail], tools:[tool], errors:[{message:value, traceback:[value]}]}]}});
            if (!matches(".tool-description", value, 0) || !matches(".trace-error-tb pre", value) ||
                !matches(".model-call pre", JSON.stringify(detail, null, 2), 0)) return false;
            panel.querySelector("[data-copy-tool]").click();
            if (copied !== JSON.stringify(tool, null, 2)) return false;
            const entry = panel.querySelector(".model-call");
            entry.open = true;
            getSelection().selectAllChildren(entry.querySelector("pre"));
            for (let i = 0; i < 6; i++) await new Promise(requestAnimationFrame);
            return String(getSelection()) === JSON.stringify(detail, null, 2);
        } finally {
            getSelection().removeAllRanges();
            window.copyText = copy;
            closeDrawer();
            state.live = live;
        }
    }""")


def _check_live_message_split(page) -> None:
    """A partial success followed by a stale split must reload the whole selection."""
    assert page.evaluate("""async () => {
        const original = window.fetch, live = state.live, mode = state.traces.viewMode;
        const nodes = Array.from({length:8}, (_, i) => ({
            parent:i ? i - 1 : null, message:{role:"assistant"}, deferred:true, messageBytes:100,
        }));
        const calls = [];
        let opens = 0;
        try {
            state.live = false;
            state.traces.viewMode = "messages";
            window.fetch = async (path, options) => {
                if (String(path).includes("/live/split?")) {
                    const version = ++opens === 1 ? "old" : "fresh";
                    return Response.json({bodyTag:version, etag:version, live:{stage:"running"}, traces:[{id:"split", nodes}]});
                }
                if (!String(path).includes("/live/split/messages?")) return original(path, options);
                const ids = JSON.parse(options.body), old = String(path).includes("version=old");
                calls.push(ids.length);
                if (ids.length > 4) return new Response("split", {status:413});
                if (old && calls.length === 3) return new Response("expired", {status:409});
                return Response.json(Object.fromEntries(ids.map(i => [i, {
                    role:"assistant", content:(old ? "stale" : "fresh") + " message " + i,
                }])));
            };
            await openLiveTrace("split");
            for (let i = 0; i < 20 && messagePages?.bodies.size !== 8; i++) await new Promise(requestAnimationFrame);
            const text = $("#tm-messages").textContent;
            return opens === 2 && calls.join() === "8,4,4,8,4,4" && !text.includes("stale message") &&
                nodes.every((_, i) => text.includes("fresh message " + i));
        } finally {
            closeDrawer();
            window.fetch = original;
            state.traces.viewMode = mode;
            state.live = live;
        }
    }""")


def _check_transcript_pages(page) -> None:
    """Exercise long linked transcripts independently of the supplied run."""
    assert page.evaluate(r"""async () => {
        // Force the indexed fallback, then exercise shadowing across branches.
        const nodes = Array.from({length: 96}, (_, i) => ({
            parent: i ? i - 1 : null, message: {role: "tool", tool_call_id: "missing"}
        }));
        const outer = {id: "same"}, inner = {id: "same"};
        nodes[0].message = {role: "assistant", tool_calls: [outer]};
        nodes[92].message = {role: "assistant", tool_calls: [inner, {id: "same"}]};
        nodes[93].message.tool_call_id = nodes[94].message.tool_call_id = "same";
        nodes[94].parent = 91;
        const {toolResults, resultOwners} = linkToolResults(nodes, nodes.map((_, i) => i));
        if (resultOwners.size !== 2 || toolResults.get(inner)?.[0] !== 93 || toolResults.get(outer)?.[0] !== 94)
            return false;
        const ranges = quoteRanges("a b c", [{quote:"a b", reason:"first"}, {quote:"b c"},
            {quote:"c", field:"reasoning"}], "content");
        if (JSON.stringify(ranges) !== '[[0,5,"first"]]') return false;

        const view = document.createElement("div"), selection = getSelection();
        const saved = currentEpisode, savedReplay = replay;
        view.style.cssText = "position:fixed;top:0;left:0;height:450px;width:500px;overflow:auto;white-space:pre-wrap";
        document.body.append(view);
        const settle = async () => { for (let i = 0; i < 5; ++i) await new Promise(requestAnimationFrame); };
        try {
            // Native Find stops at independent layout sections. Keep fields
            // intact at the nominal cut, including spans with ANSI styling.
            const needle = "qkBoundary7RT", inline = "qmMixed7RT";
            const prefix = "👩🏾‍💻".padEnd(4091, "a") + inline;
            for (const kind of ["message", "short", "rendered", "log"]) {
                const limit = kind === "message" ? ENTRY_TEXT_LIMIT : 32768;
                const sample = prefix.padEnd(limit - 6, "a") + "," + needle + "b".repeat(kind === "short" ? 10000 : 40000);
                if (kind === "log") {
                    view.innerHTML = '<span data-log-text="0"></span>';
                    fillLogText(view, [sample.replace("ndary", "n\x1b[34mdary\x1b[0m")]);
                } else if (kind === "rendered") setRenderedText(view, sample);
                else {
                    const blocks = [];
                    view.innerHTML = entryText(sample, blocks);
                    fillEntryText(view, blocks);
                }
                selection.removeAllRanges();
                if (view.textContent !== sample || !window.find(needle, true, false, true) ||
                    selection.getRangeAt(0).toString() !== needle) return false;
                await settle();
                if (String(selection) !== needle || !view.contains(selection.anchorNode)) return false;
                // The additional cut inside mixed-script sections must stay searchable.
                selection.removeAllRanges();
                if (!window.find(inline, true, false, true) || selection.getRangeAt(0).toString() !== inline)
                    return false;
                await settle();
                if (String(selection) !== inline || !view.contains(selection.anchorNode)) return false;
                if (typeof Intl.Segmenter === "function" && selection.anchorNode === selection.focusNode) return false;
            }
            selection.removeAllRanges();
            if (typeof Intl.Segmenter === "function" && textWrapAt("x👩🏾‍💻", 0, 5) !== 1) return false;

            currentEpisode = {};
            const text = "a\n".repeat(510000) + "END";
            const entry = (i, blocks) => i ? '<button style="height:2500px">page</button>' :
                '<div class="entry-body">' + entryText(text, blocks) + '</div><div class="entry-body">' +
                entryText(text, blocks, [[text.length - 3, text.length]]) + '</div>';
            renderMessagePages(view, Array.from({length: 10}, (_, i) => i), entry, () => [], "", "",
                {size: 1, height: 2500, target: -1});
            const mark = view.querySelector("mark"), pages = messagePages.pages;
            await new Promise(requestAnimationFrame);
            mark.scrollIntoView({block:"center"});
            await settle();
            const rect = mark.getBoundingClientRect();
            if (!mark.isConnected || rect.top < 0 || rect.bottom > view.clientHeight) return false;
            selection.setBaseAndExtent(mark.firstChild, 0, mark.firstChild, 3);
            pages[4].scrollIntoView();
            await settle();
            if (!mark.isConnected || String(selection) !== "END") return false;
            selection.removeAllRanges();
            pages[4].querySelector("button").focus({preventScroll:true});
            pages[8].scrollIntoView();
            await settle();
            if (!pages[4].contains(document.activeElement)) return false;
            pages[8].querySelector("button").focus({preventScroll:true});
            await settle();
            if (pages[0].hasChildNodes() || pages[4].hasChildNodes() || !pages[8].contains(document.activeElement))
                return false;

            // A long live conversation can switch to smaller pages, then
            // drop enough pending messages to end inside an earlier group.
            releaseMessagePages();
            const showLive = (length, size) => renderMessagePages(view, Array.from({length}, (_, i) => i),
                i => `<div data-index="${i}" tabindex="-1" style="height:60px">turn ${i}</div>`, () => [], "", "",
                {live:"stream", size, height:size * 60});
            showLive(8100, 12);
            view.scrollTop = view.scrollHeight;
            await settle();
            if (view.querySelectorAll(".live-page").length > 256 || !view.querySelector('[data-index="8099"]'))
                return false;
            showLive(8102, 1);
            view.scrollTop = 0;
            await settle();
            if (!view.querySelector('[data-index="0"]') || !view.querySelector('[data-index="11"]')) return false;
            view.scrollTop = 4080 * 60;
            await settle();
            const held = view.querySelector('[data-index="4080"]');
            held.focus({preventScroll:true});
            selection.selectAllChildren(held);
            showLive(4100, 1);
            if (document.activeElement !== held || String(selection) !== "turn 4080") return false;
            selection.removeAllRanges();
            held.blur();
            view.scrollTop = view.scrollHeight;
            await settle();
            if (!view.querySelector('[data-index="4099"]') || view.querySelector('[data-index="4100"]')) return false;

            releaseMessagePages();
            showLive(90, 1);
            view.scrollTop = 0;
            await settle();
            for (let n = 91; n <= 380; n++) showLive(n, 1);
            if (view.querySelectorAll(".live-page").length > 300) return false;
            view.scrollTop = 204 * 60;
            await settle();
            if (!view.querySelector('[data-index="204"]')) return false;

            // A partial replay can gain a character while its timestamps and
            // placeholder markup stay identical. Test both rendering paths.
            releaseMessagePages();
            const content = "☃" + "x".repeat(199999), node = {message: {role: "assistant", content}};
            const event = {node, at: 0, end: 1, linked: {}};
            const trace = {nodes: [node]};
            for (const paint of [paintShortReplay, paintPagedReplay]) {
                let pinned;
                view.replaceChildren();
                replay = {events: [event], trace, branches: traceBranches(trace), showThinking: true, followOutput: true};
                // Pausing at the same frame should restore the full-size sections.
                for (const [elapsed, playing] of [[0.3,true], [0.8,true], [0.80001,true], [0.80001,false], [1,false]]) {
                    replay.elapsed = elapsed;
                    replay.playing = playing;
                    const growing = paint === paintPagedReplay && elapsed === 0.80001 && playing;
                    paint(view, growing);
                    const body = view.querySelector(".replay-assistant");
                    if (growing && !pinned?.isConnected) return false;
                    pinned = body?.lastElementChild?.previousElementSibling;
                    if (!body?.querySelector(".entry-text-section") || (body.childElementCount > 5) !== playing ||
                        body.textContent !== content.slice(0, Math.floor(elapsed * content.length))) return false;
                }
            }
            return true;
        } finally {
            selection.removeAllRanges();
            releaseMessagePages();
            replay = savedReplay;
            currentEpisode = saved;
            view.remove();
        }
    }""")


def _check_report_pages(page) -> None:
    """Layout and quote matching independent of user-authored report files."""
    from playwright.sync_api import expect

    page.evaluate(r"""async () => {
        state.live = false;
        state.report.loaded = true;
        await activateTab("report");
        const blocks = Array.from({length: 1100}, (_, i) => "Evidence **number " + i + "** [^missing].");
        await renderReport(blocks.join("\n\n"));
    }""")
    _wait_until(page, """() => state.report.verify.size === 1""")
    assert page.locator("#report-body .cite-chip.bad").count() == 1100
    last = page.locator("#report-body p").last
    last.scroll_into_view_if_needed()
    # Chrome activates offscreen content after receiving the scroll.
    expect(last).to_contain_text("number 1099", use_inner_text=True)
    assert page.evaluate(r"""findQuote("x 🚀\r\nok y 🚀\u00a0 ok z", "🚀 ok", "y", "z")""") == [11, 17]
    assert page.evaluate("""findQuotes("aaaa", "aaa")""") == [[0, 3], [1, 4]]
    # After several overlapping candidates, a long search term must keep
    # the same UTF-16 offsets, including an already consumed whitespace run.
    assert page.evaluate(r"""() => {
        const lead = "x\n\t", field = lead + "a".repeat(8192) + "!", term = "a".repeat(1024);
        if (findQuote(field, "a", term + "b")) return false;
        const late = findQuote(field, "a", "", term + "!");
        if (late?.[0] !== lead.length + 7167 || late[1] !== lead.length + 7168) return false;
        const phrase = "🚀a".repeat(32);
        const hits = findQuotes(lead + phrase.repeat(5), phrase, phrase, phrase, 8);
        return hits.length === 8 && hits.every(([start, end], i) =>
            start === lead.length + phrase.length + 3 * i && end === start + phrase.length);
    }""")
    assert page.evaluate(r"""() => {
        const ctx = {citations: {}, order: []};
        const failed = "[a](https://".repeat(4096) + " ";
        const link = '<a href="#proof" target="_blank" rel="noopener">ok</a>';
        const markers = "\x000\x00".repeat(100), sample = "log".repeat(2048);
        if (renderInline("\x60" + sample + "\x60" + markers + "\x60next\x60", ctx) !==
            "<code>" + sample + "</code>" + markers + "<code>next</code>") return false;
        const pad = " ".repeat(16384);
        for (const line of ["~~~" + pad + "a b", "#" + pad + "a\u2028b", "-" + pad + "a\u2028b"]) {
            if (mdToHtml(line, ctx) !== "<p>" + line + "</p>") return false;
        }
        const nested = ">".repeat(4096);
        return mdToHtml(failed + "[ok](#proof)", ctx) === "<p>" + failed + link + "</p>" &&
            mdToHtml(nested + "one\n" + nested + "two", ctx) ===
                "<blockquote>".repeat(4096) + "<p>one two</p>" + "</blockquote>".repeat(4096);
    }""")
    assert page.evaluate(r"""async () => {
        const batch = window.citationBatch, calls = [];
        try {
            const quote = "q".repeat(17000);
            const base = {run: "case", step: 1, kind: "train", subset: "all", episode: "left", quote, note: "sample"};
            const sources = [base, {...base, episode: "right"}, {...base, trace: 1},
                {...base, note: "alias"}, {...base, quote: quote.slice(1) + "r"}, {...base, node: 0}];
            window.citationBatch = async (run, queries) => {
                calls.push(queries);
                return queries.map((q, line) => ({matched: true, line}));
            };
            const defs = sources.map((c, i) => "[^c" + i + "]: " + JSON.stringify(c));
            await renderReport("[^c0] [^c1] [^c2] [^c0] [^c3] [^c4] [^c5]\n\n" + defs.join("\n"));
            for (let i = 0; i < 2; i++) await new Promise(requestAnimationFrame);
            // Quote aliases share one lookup, preserving first occurrence per episode.
            return calls.length === 1 && calls[0].length === 5 &&
                document.querySelectorAll("#report-body .cite-chip.ok").length === 7 &&
                [0, 4, 1, 0, 2, 3].every((line, i) => state.report.verify.get("c" + i)?.line === line);
        } finally {
            window.citationBatch = batch;
        }
    }""")
    assert page.evaluate(r"""async () => {
        const batch = window.citationBatch, view = window.applyViewCommand, opened = [];
        try {
            const c = {step: 1, kind: "train", subset: "all", episode: "example", quote: "here", note: "detail"};
            const text = "[^a] [^b]\n\n[^a]: " + JSON.stringify(c) + "\n[^b]: " + JSON.stringify(c);
            window.applyViewCommand = async cmd => opened.push(cmd.line);
            let calls = 0, release;
            window.citationBatch = async () => {
                if (++calls > 1) return [{matched: true, line: 22}];
                return new Promise(resolve => { release = resolve; });
            };
            for (const cancel of [false, true]) {
                calls = 0;
                await renderReport(text);
                const click = openCitation("b");
                if (cancel) await renderReport("changed");
                release([{matched: true, line: 11}]);
                await click;
                if (calls !== 1) return false;
            }
            return String(opened) === "11";
        } finally {
            window.citationBatch = batch;
            window.applyViewCommand = view;
        }
    }""")
    assert page.evaluate("""async () => {
        const fetch = window.fetch, report = state.report, pages = [];
        const nodes = Array.from({length: 310}, (_, i) => ({parent: i - 1, deferred: true,
            messageBytes: i === 14 ? 1e7 : i === 210 ? undefined : 4096}));
        try {
            window.fetch = async (path, options) => {
                if (!String(path).startsWith("api/runs/citation-check/")) return fetch(path, options);
                if (path.endsWith("/citations")) return Response.json([null, null, null]);
                if (path.includes("/episodes?episode=")) return Response.json({total: 1, episodes: [{line: 5}]});
                if (path.includes("/episodes/5?")) return Response.json({bodyTag: "v1", traces: [{nodes}]});
                if (!path.endsWith("/5/messages?trace=0&version=v1&framed=true")) throw Error("unexpected citation URL");
                const indices = JSON.parse(options.body);
                pages.push(indices);
                return Response.json(Object.fromEntries(indices.map(i =>
                    [i, {content: i === 2 ? [null] : "found result",
                        reasoning_content: [{summary: i === 309 ? "found result" : "work"}]}])));
            };
            const cache = {controller: new AbortController(), summaries: new Map(), episodes: new Map()};
            const query = {run: "citation-check", step: 0, kind: "train", subset: "all",
                episode: "example", branch: 0, quote: "found result", note: "structured"};
            for (const node of ["1", true, -1, 1.5]) {
                const invalid = await resolveCitation({...query, node}, cache);
                if (invalid.reason !== "node must be a non-negative integer") return false;
            }
            const single = await resolveFormattedCitation({...query, node: 1, quote: "work"}, cache);
            if (single.nodeIdx !== 1 || JSON.stringify(pages) !== "[[1]]") return false;
            pages.length = 0;
            // Unselected content can be malformed or include a duplicate of the requested reasoning.
            const filtered = {...query, field: "reasoning", quote: "found    result"};
            // Different structured quotes should share a single pass, with independent outcomes.
            const citations = {many: {...filtered, quote: "work"}, one: filtered, none: {...filtered, quote: "absent"}};
            cache.chips = new Map();
            state.report = {lookup: cache, order: Object.keys(citations), citations, verify: new Map()};
            await verifyCitations();
            const [many, verdict, none] = state.report.verify.values();
            if (!many.reason?.includes("ambiguous") || !none.reason?.includes("not found")) return false;
            const seen = pages.flat();
            return verdict.matched && verdict.field === "reasoning" && verdict.nodeIdx === 309 &&
                seen.length === nodes.length && seen.every((v, i) => v === i) && pages.length <= 12 &&
                pages.every(p => p.length === 1 || (p.length <= 128 &&
                    p.reduce((n, i) => n + (nodes[i].messageBytes ?? Infinity), 0) <= 256 * 1024));
        } finally {
            state.report = report;
            window.fetch = fetch;
        }
    }""")
    assert page.evaluate(r"""async () => {
        const sparse = "|head".repeat(100) + "|\n-\n" + "x|\n".repeat(100);
        await renderReport("|a|b|\n---\ny|\n\n" + sparse);
        const [ordinary, table] = document.querySelectorAll("#report-body table");
        if (ordinary.querySelectorAll("td").length !== 2 || table.querySelectorAll("td").length !== 100 ||
            table.getAttribute("aria-colcount") !== "100") return false;
        const selection = getSelection(), rows = table.tBodies[0].rows;
        selection.setBaseAndExtent(rows[0].cells[0].firstChild, 0, rows[1].cells[0].firstChild, 1);
        document.dispatchEvent(new Event("copy"));
        const text = String(selection);
        selection.removeAllRanges();
        await new Promise(resolve => setTimeout(resolve, 0));
        if (text !== "x" + "\t".repeat(99) + "\nx" || table.querySelector(".md-pad")) return false;
        // A backwards range can start and end between entire rows.
        const body = table.tBodies[0];
        selection.setBaseAndExtent(body, 63, body, 61);
        document.dispatchEvent(new Event("copy"));
        const pads = [...table.querySelectorAll(".md-pad")].map(pad => pad.closest("tr").sectionRowIndex);
        selection.removeAllRanges();
        await new Promise(resolve => setTimeout(resolve, 0));
        return pads.join() === "61,62" && !table.querySelector(".md-pad");
    }""")
    assert page.evaluate(r"""async () => {
        // Gecko and Blink copy blank rows differently. Match an ordinary
        // table in this browser without changing the blank rows' height.
        async function copy(extra, fromBlank) {
            await renderReport("h|".repeat(100) + "\n-\nx|\n|\n|\x60 \x60|\nx|\n" + "x|\n".repeat(extra));
            const table = document.querySelector("#report-body table"), rows = table.tBodies[0].rows;
            const selection = getSelection(), height = table.offsetHeight;
            const start = fromBlank ? rows[2].cells[0] : rows[0].cells[0].firstChild;
            selection.setBaseAndExtent(start, 0, rows[3].cells[0].firstChild, 1);
            document.dispatchEvent(new Event("copy"));
            const text = String(selection);
            selection.removeAllRanges();
            if (table.offsetHeight !== height) throw Error("table moved during copy");
            await new Promise(resolve => setTimeout(resolve, 0));
            return text;
        }
        return (await copy(0, false)) === (await copy(80, false)) &&
            (await copy(0, true)) === (await copy(80, true));
    }""")
    assert page.evaluate(r"""async () => {
        // Above one million implied cells the copy handler emits plain
        // text. An authored noncharacter must survive alongside the tabs.
        const n = 1025, token = "\ufdd00\ufdd0";
        await renderReport("|h".repeat(n + 1) + "|\n-\n" + token + "\u00a0unit|\n" + "x|\n".repeat(n - 1));
        const table = document.querySelector("#report-body table"), rows = table.tBodies[0].rows;
        const event = new ClipboardEvent("copy", {clipboardData: new DataTransfer(), cancelable: true});
        const selection = getSelection();
        selection.setBaseAndExtent(rows[0].cells[0].firstChild, 0, rows[n - 1].cells[0].firstChild, 1);
        document.dispatchEvent(event);
        selection.removeAllRanges();
        return event.clipboardData.getData("text/plain") === token + " unit" + ("\t".repeat(n) + "\nx").repeat(n - 1) &&
            !table.querySelector(".md-pad");
    }""")
    assert page.evaluate(r"""async () => {
        const src = "run|step|model|loss\n---\n" + Array.from({length: 1024},
            (_, i) => "sample-" + i + "|" + i + "|train|0.25").join("\n");
        await renderReport(src);
        const table = document.querySelector("#report-body table");
        if (table.tBodies.length < 2 || table.getAttribute("aria-rowcount") !== "1025") return false;
        // Wait for the outer report page to enter the viewport before
        // scrolling to a row inside its contained table.
        for (let i = 0; i < 3; i++) await new Promise(requestAnimationFrame);
        const last = table.rows[1024];
        last.scrollIntoView({block: "center"});
        for (let i = 0; i < 5; i++) await new Promise(requestAnimationFrame);
        const first = table.rows[0], sized = last.parentElement.rows[0];
        const edge = parseFloat(getComputedStyle(first.cells[0]).borderLeftWidth) * (table.currentCSSZoom || 1);
        const prior = table.rows[sized.rowIndex - 1].getBoundingClientRect();
        const bounds = sized.getBoundingClientRect();
        return Math.abs(bounds.left - table.getBoundingClientRect().left - edge / 2) < 0.1 &&
            Math.abs(prior.bottom - bounds.top) < 0.1 &&
            last.getAttribute("aria-rowindex") === "1025" && last.cells[0].innerText === "sample-1023" &&
            table.querySelectorAll("tbody td[style]").length === table.tBodies.length * first.cells.length &&
            [sized, last].every(row => [...first.cells].every(
                (cell, i) => Math.abs(cell.offsetWidth - row.cells[i].offsetWidth) <= 1)) &&
            !mdToHtml(src.replace("train", "**train**"), {citations: {}, order: []}).includes("md-paged");
    }""")
    assert page.evaluate(r"""async () => {
        const wrap = document.querySelector("#report-wrap");
        wrap.scrollTop = 0;
        const src = "run|step|model|loss\n---\n" +
            ("note|0|**test** " + "long text ".repeat(16) + "|0.25\n").repeat(380);
        await renderReport([src, src, src, "end of report"].join("\n\n"));
        for (let i = 0; i < 4; i++) await new Promise(requestAnimationFrame);
        const tables = document.querySelectorAll("#report-body table");
        if (tables.length !== 3 || tables[0].closest(".report-page") === tables[2].closest(".report-page"))
            return false;
        wrap.scrollTop = wrap.scrollHeight;
        for (let i = 0; i < 6; i++) await new Promise(requestAnimationFrame);
        return wrap.scrollHeight - wrap.clientHeight - wrap.scrollTop <= 1;
    }""")
    assert page.evaluate(r"""async () => {
        const block = "~~~logs\n" + "an entry with more detail 🚀\n".repeat(1024);
        await renderReport(block + "first\n~~~\n\nmiddle\n\n" + block + "final\n~~~");
        for (let i = 0; i < 3; i++) await new Promise(requestAnimationFrame);
        const [first, last] = document.querySelectorAll("#report-body .md-code");
        if (first.closest(".report-page") === last.closest(".report-page")) return false;
        const selection = getSelection();
        selection.removeAllRanges();
        const found = window.find("detail 🚀\nfinal", true, false, true);
        for (let i = 0; i < 4; i++) await new Promise(requestAnimationFrame);
        const exact = found && String(selection) === "detail 🚀\nfinal";
        selection.removeAllRanges();
        return exact;
    }""")
    assert page.evaluate(r"""async () => {
        const word = "x".repeat(6100) + "tail";
        const list = "1. step\n".repeat(128) + "1. " + word;
        await renderReport(["## " + word, word, list, "\x60" + word + "\x60"].join("\n\n"));
        for (let i = 0; i < 3; i++) await new Promise(requestAnimationFrame);
        const page = document.querySelector("#report-body .report-page");
        const css = getComputedStyle(page);
        if (css.contentVisibility === "auto" && !(parseFloat(css.overflowClipMargin) > 22)) return false;
        return page.scrollWidth === page.clientWidth && page.querySelector("code").innerText === word;
    }""")
    assert page.evaluate(r"""async () => {
        const token = "x".repeat(32764) + "AcrossInline" + "y".repeat(104000);
        const tabs = "abc\t".repeat(5000) + "<img src=x>  ";
        const text = token + "\n\n" + tabs + "\nend";
        await renderReport("~~~logs\n" + text + "\n~~~");
        const pre = document.querySelector("#report-body .md-code");
        if (pre.textContent !== text || pre.querySelector("img") || pre.querySelectorAll(".md-wide").length < 3)
            return false;
        const selection = getSelection();
        selection.removeAllRanges();
        const found = window.find("AcrossInline", true, false, true);
        for (let i = 0; i < 3; i++) await new Promise(requestAnimationFrame);
        if (!pre.scrollLeft || String(selection) !== "AcrossInline") return false;
        pre.scrollLeft = 0;
        for (let i = 0; i < 2; i++) await new Promise(requestAnimationFrame);
        if (pre.scrollLeft || String(selection) !== "AcrossInline") return false;
        selection.selectAllChildren(pre);
        // Firefox lays out the rest of the selected sections on the next frame.
        for (let i = 0; i < 2; i++) await new Promise(requestAnimationFrame);
        const selected = String(selection);
        selection.removeAllRanges();
        return found && selected === text && pre.scrollWidth > pre.clientWidth &&
            !reportCode([token + "🚀"], "logs").includes("md-wide");
    }""")
    assert page.evaluate(r"""async () => {
        const check = async (text, needle) => {
            await renderReport("~~~\n" + text + "\n~~~");
            const pre = document.querySelector("#report-body .md-code"), selection = getSelection();
            selection.removeAllRanges();
            const found = window.find(needle, true, false, true);
            for (let i = 0; i < 3; i++) await new Promise(requestAnimationFrame);
            const exact = found && String(selection) === needle && pre.textContent === text;
            selection.removeAllRanges();
            return exact;
        };
        const line = "x".repeat(5 * 32768 - 9) + "LeftSide,RightSide";
        const lines = Array.from({length: 4096}, (_, i) => i === 1080 ? "    " : "line-" + i + " eol");
        const mixed = "x".repeat(4090) + "SplitMarker" + "y".repeat(135100) + "🚀";
        // Check a long Unicode fallback, an ordinary newline, and a
        // repeated prefix that can overlap a text node boundary in Gecko.
        return await check(mixed, "SplitMarker") && await check("x".repeat(8191) + "\nNextRow", "x\nNextRow") &&
            await check("abcd".repeat(16385) + "🚀", "abcd".repeat(5) + "🚀") &&
            await check(line, "LeftSide,RightSide") &&
            await check(lines.join("\n"), "line-1023 eol\nline-1024 eol");
    }""")
    assert page.evaluate(r"""async () => {
        const lines = Array.from({length: 4096}, (_, i) => "step " + i);
        lines[2047] = "";
        lines[3500] = '"><img src=x>' + "abc".repeat(100);
        lines[4095] = "";
        const text = lines.join("\n");
        await renderReport("~~~logs\n" + text + "\n~~~");
        const pre = document.querySelector("#report-body .md-code");
        const [first, second] = pre.querySelectorAll(".md-page");
        if (!second || pre.dataset.lang !== "logs" || pre.querySelector("img") || pre.textContent !== text) return false;
        // Force both pages to lay out. A trailing blank line still occupies one row.
        first.style.contentVisibility = second.style.contentVisibility = "visible";
        if (first.offsetHeight !== second.offsetHeight) return false;
        const selection = getSelection();
        selection.setBaseAndExtent(first.firstChild, first.textContent.length - 4, second.firstChild, 9);
        for (let i = 0; i < 2; i++) await new Promise(requestAnimationFrame);
        const selected = String(selection);
        selection.removeAllRanges();
        const found = window.find("step 4094", true, false, true);
        for (let i = 0; i < 3; i++) await new Promise(requestAnimationFrame);
        const wrap = document.querySelector("#report-wrap").getBoundingClientRect();
        const hit = found && selection.getRangeAt(0).getBoundingClientRect();
        if (!hit || hit.top < wrap.top || hit.bottom > wrap.bottom) return false;
        selection.removeAllRanges();
        return selected === "1023\nstep 1024" && found && pre.scrollWidth > pre.clientWidth &&
            !reportCode(lines.concat("🚀"), "logs").includes("md-pages");
    }""")
    assert page.evaluate("""async () => {
        const rep = state.report, original = window.fetch;
        let calls = 0, aborted = false;
        try {
            rep.files = Array.from({length: 250}, (_, i) => ({file: i + ".md", title: "Doc " + i, version: "v" + i}));
            rep.file = "0.md";
            rep.wanted = null;
            rep.version = "demo";
            renderReportSelect();
            const wrap = document.querySelector("#report-select").closest(".dd-wrap");
            wrap.querySelector(".dd-btn").click();
            const menu = wrap.querySelector(".dd-menu");
            rep.files.reverse();
            renderReportSelect();
            if (menu.querySelector(".dd-opt").textContent !== "Doc 249") return false;
            closeDropdown(menu);
            if (menu.childElementCount) return false;

            window.fetch = (path, options) => {
                if (String(path).includes("/reports?")) return Promise.resolve(Response.json({version: "demo"}));
                if (!String(path).includes("/report?")) return original(path, options);
                if (++calls > 1) return Promise.resolve(Response.json({file: rep.file, text: "resumed"}));
                return new Promise((resolve, reject) => options.signal.addEventListener("abort", () => {
                    aborted = true;
                    reject(new DOMException("Cancelled", "AbortError"));
                }));
            };
            const pending = loadReport();
            await activateTab("logs");
            if (!aborted) return false;
            await activateTab("report");
            await pending;
            const body = document.querySelector("#report-body");
            if (calls !== 2 || body.textContent !== "resumed") return false;

            // Ignore an older response even if the transport ignores abort.
            const update = title => Response.json({
                version: title, updated: {file: "0.md", title, version: title + "-file"}, index: 0,
                preview: {file: "0.md", text: title}
            });
            let release;
            window.fetch = () => new Promise(resolve => { release = () => resolve(update("stale")); });
            const held = refreshReport();
            window.fetch = () => Promise.resolve(update("current"));
            await refreshReport();
            release();
            await held;
            const select = document.querySelector("#report-select");
            return rep.version === "current" && body.textContent === "current" &&
                select.selectedIndex === 0 && select.options[0].text === "current";
        } finally {
            window.fetch = original;
        }
    }""")


def _check_picker_updates(page) -> None:
    """Simulate the selected name being reassigned while a header read is pending."""
    assert page.evaluate("""async () => {
        state.live = false;
        await pickerPoll;
        await activateTab("config");
        const fetch = window.fetch, {meta, traces, config, metrics} = state;
        traces.mode = "stream";
        const name = state.run, ref = meta.run_ref, renamed = "other:" + name;
        const select = $("#run-select"), key = traceKey();
        const current = {name: renamed, run_ref: ref, type: "eval", has_traces: true,
            train_envs: [], eval_envs: [], eval_expected: {}, eval_totals: {}};
        const peer = "." + "b".repeat(32), peerLabel = "peer:" + name;
        const reply = {names: [name, renamed, peerLabel], current, peers: {[peer]: peerLabel}};
        let release, pending;
        try {
            window.fetch = async (path, options) => {
                if (path.startsWith("api/picker?") && path.includes("ref=" + ref)) {
                    if (options.method !== "POST" || JSON.parse(options.body)[0] !== peer)
                        throw Error("lost comparison directory");
                    return Response.json(reply);
                }
                if (path.startsWith("api/runs/test-peer/metrics/catalog?") && path.includes("compare=true"))
                    return Response.json({missing:true, run_ref:peer});
                if (path.startsWith("api/runs/" + encodeURIComponent(renamed) + "?"))
                    return Response.json({type:"other", run_ref:"replacement", name:renamed});
                if (!path.startsWith("api/runs/" + ref + "/")) throw Error("lost active directory");
                if (path.endsWith("rollouts?latest=true")) {
                    pending = options.signal;
                    return new Promise(resolve => { release = resolve; });
                }
                return Response.json(path.includes("/live") ? {rows: [], order: [], slots: []} :
                    {series: {env: ["a"], line: [1]}, count: 1, after: 0, complete: true});
            };
            await toggleCompare("test-peer", true);
            const store = state.compare.data.get("test-peer");
            if (store.reader.base !== "api/runs/" + peer + "/metrics") return false;
            Object.assign(meta, {type: "rl", has_traces: true});
            metrics.maxStep = null;
            refreshHeaderStep();
            await loadRuns();
            if (!pending?.aborted || select.value !== renamed || state.run !== renamed) return false;
            if (state.compare.runs[0] !== peerLabel || state.compare.data.get(peerLabel) !== store) return false;
            release(Response.json({last_step: 99}));
            await metrics.evalPending;
            if (!$("#trace-mode").hidden || !$("#overview-search").hidden || metrics.evalCount !== 1 ||
                meta.last_step != null || location.hash.includes(ref) || traceKey() !== key) return false;
            if (!state.filter.envs.includes("a")) return false; // streamed before its plan
            await activateTab("overview");
            const progress = () => [...document.querySelectorAll("#overview-body .ep-pct")].map(e => e.textContent);
            current.eval_expected = {a: 17, extra: 4};
            await loadRuns();
            if (!state.filter.envs.includes("extra") || !progress()[0].startsWith("1/17 ")) return false;
            const extra = document.querySelectorAll("#overview-body .ep-pct")[1];
            current.eval_expected.a = 32;
            await loadRuns();
            if (!extra?.isConnected || !progress()[0].startsWith("1/32 ")) return false;
            delete reply.current;
            await loadRuns();
            if (state.meta !== meta || state.traces !== traces || state.config !== config ||
                select.selectedIndex !== -1 || !select.closest(".dd-wrap").textContent.includes("unavailable"))
                return false;
            const table = $("#episode-table tbody");
            table.innerHTML = "<tr><td>old run</td></tr>";
            await selectRun(renamed, true);
            return !table.childElementCount && state.meta.run_ref === "replacement" && select.value === renamed;
        } finally {
            window.fetch = fetch;
        }
    }""")


def check_dashboard_smoke(output_dir: Path, run_name: str) -> None:
    """Serve ``output_dir`` and assert the dashboard renders the run end to end."""
    from playwright.sync_api import sync_playwright

    port = get_free_port()
    server = subprocess.Popen(
        ["uv", "run", "dashboard", output_dir.as_posix(), "--isolated", "--port", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.monotonic() + DASHBOARD_STARTUP_TIMEOUT_S
        while time.monotonic() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise AssertionError("dashboard did not start listening")

        errors: list[str] = []
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 1600, "height": 1000})
            page.on("console", lambda m: errors.append(f"console: {m.text}") if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(f"page: {e}"))
            base = f"http://127.0.0.1:{port}"

            # overview: the run resolves and the curated view renders with data
            page.goto(f"{base}/#run={run_name}&tab=overview")
            page.wait_for_timeout(PAGE_SETTLE_MS)
            assert page.evaluate("""() => {
                if (platformHref("file:///private") || platformHref("invalid") ||
                    platformHref("https://example.test/run") !== "https://example.test/run") return false;
                const value = "<b>count</b>";
                const record = {line: 1, turns: value, branches: value};
                for (const html of [liveRowHtml(record), episodeRowHtml(record)]) {
                    const tbody = document.createElement("tbody");
                    tbody.innerHTML = html;
                    if (tbody.querySelector("b") || !tbody.textContent.includes(value)) return false;
                }
                return true;
            }""")
            status = page.locator("#run-overview .badge").first.inner_text()
            assert status, "overview card did not render a status"
            fields = page.evaluate(
                """() => Object.fromEntries([...document.querySelectorAll('#run-overview .ov-field')]
                    .map(f => [f.querySelector('.lbl').innerText, f.querySelector('.val, .badge').innerText]))"""
            )
            run_type = fields.get("TYPE")
            assert run_type in ("RL", "SFT", "EVAL"), f"overview type field did not render: {fields!r}"
            if run_type == "EVAL":
                count = page.evaluate("state.metrics.evalCount")
                assert isinstance(count, int) and count >= 0
                assert fields.get("EPISODES") == page.evaluate("n => n.toLocaleString()", count), fields
                cards = page.locator(".stat-card").count()
                assert cards >= 5, f"expected >=5 stat cards, got {cards}"
                _check_eval_overview(page)
            else:
                assert "/" in fields.get("STEP", ""), f"overview step field did not render: {fields!r}"
                charts = page.locator(".chart-card").count()
                assert charts >= 5, f"expected >=5 metric panels, got {charts}"
                with_data = page.evaluate("""() => [...document.querySelectorAll('.chart-card .u-wrap')].length""")
                assert with_data >= 5, f"expected >=5 mounted charts, got {with_data}"
                # the step bar and the summary tiles lead the curated view
                assert page.locator("#overview-body .ep-cell.done").count() >= 1, "overview step bar rendered no steps"
                tiles = page.locator("#overview-body .sum-tile").count()
                assert tiles >= 3, f"expected >=3 summary tiles, got {tiles}"
                assert page.locator("#overview-body .chart-info").count() >= 5, "overview panels carry no info marks"
            # the shared filter menu is mounted on the overview and the traces tab
            assert page.locator("#overview-filter-wrap .flt-btn").count() == 1
            assert page.locator("#trace-filter-wrap .flt-env").count() == 1

            # Browsers can reject a rapid burst of history updates. A
            # queued event for the accepted URL must not trigger a reload.
            assert page.evaluate("""() => {
                const tab = state.tab, init = initializing, replace = history.replaceState;
                const current = location.hash, later = window.setTimeout;
                let retry;
                try {
                    initializing = true;
                    state.tab = "config";
                    window.setTimeout = fn => { retry = fn; };
                    history.replaceState = () => {};
                    updateHash();
                    if (!retry || renderedHash !== current) return false;
                    history.replaceState = () => { throw new DOMException("", "SecurityError"); };
                    retry();
                    if (renderedHash !== current) return false;
                    history.replaceState = replace;
                    retry();
                    return renderedHash === location.hash && location.hash.endsWith("tab=config");
                } finally {
                    history.replaceState = replace;
                    window.setTimeout = later;
                    state.tab = tab;
                    updateHash();
                    initializing = init;
                }
            }"""), "a refused history write must be retried without reloading"

            # metrics: every key in metrics.jsonl, one pane each, for every run type
            page.click("#tabs [data-tab=metrics]")
            page.wait_for_timeout(PAGE_SETTLE_MS)
            panes = page.locator("#metrics-body .chart-card").count()
            assert panes >= 5, f"expected >=5 metric panes, got {panes}"
            mounted = page.evaluate("""() => document.querySelectorAll('#metrics-body .chart-card .u-wrap').length""")
            assert mounted >= 1, f"expected mounted metric panes, got {mounted}"
            _check_metric_smoothing(page)
            _check_metric_pages(page)
            _check_metric_resume(page)

            # An empty search result must release its charts without waiting for an
            # observer callback. An all-matching search still isolates the user's saved section state.
            for query in ("(?!)", "(?:)", ""):
                page.locator("#metrics-search").fill(query)
                _wait_until(
                    page,
                    """q => {
                        const m = state.metrics;
                        if (m.searches.metrics !== q) return false;
                        if (q === "(?!)")
                            return !m.matched && !m.grid && !m.charts.length && !m.waitCharts &&
                                !m.remounting && !m.reader.active.size;
                        return m.grid && m.matched === m.byKey.size &&
                            (m.grid.collapsed === m.collapsedSections) === !q;
                    }""",
                    arg=query,
                )

            # A hidden Overview should release its panel patterns and tile references.
            if run_type != "EVAL":
                page.click("#tabs [data-tab=overview]")
                _wait_until(page, "() => state.metrics.overviewKeys != null")

            # config: the default view renders (launch TOML on new runs), and the
            # resolved concatenated document renders as a tree
            page.click("#tabs [data-tab=config]")
            assert page.evaluate("() => state.metrics.overviewKeys === null && !state.metrics.tiles.size")
            page.wait_for_timeout(1500)
            assert page.locator("#config-attempt-select").input_value() == "latest"
            assert page.locator("#config-attempt-select option:checked").inner_text().startswith("latest (attempt ")
            assert page.eval_on_selector("#config-view", "e => e.innerText.length") > 100, "config view did not render"
            command = page.locator("#config-command-text").inner_text()
            assert command.startswith("uv run "), f"launch command did not render: {command!r}"
            if page.locator("#config-attempt-select option").count() > 2:
                latest_config = page.locator("#config-view").inner_text()
                first_attempt = page.locator("#config-attempt-select option").nth(1).get_attribute("value")
                page.locator("#config-attempt-select").select_option(first_attempt, force=True)
                page.wait_for_timeout(1000)
                assert page.locator("#config-attempt-select").input_value() == first_attempt
                assert page.locator("#config-view").inner_text() != latest_config
                earlier_command = page.locator("#config-command-text").inner_text()
                assert earlier_command.startswith("uv run ")
                assert earlier_command != command, "attempt selector did not change the launch command"
                page.locator("#config-attempt-select").select_option("latest", force=True)
                page.wait_for_timeout(1000)
                assert page.locator("#config-command-text").inner_text() == command
            page.context.grant_permissions(["clipboard-read", "clipboard-write"], origin=base)
            page.click("#config-command-copy")
            _wait_until(page, "document.querySelector('#config-command-copy').classList.contains('copied')")
            assert page.evaluate("navigator.clipboard.readText()") == command
            page.click("#config-format [data-fmt=json]")
            page.wait_for_timeout(1500)
            assert page.locator("#config-view .j-line").count() > 10, "resolved config tree did not render"
            _check_config_pages(page)

            # traces: when the run shipped a cohort, episodes must render and open
            rollout_steps = page.evaluate(
                f"""fetch('{base}/api/runs/{run_name}/rollouts').then(r => r.json()).then(d => d.steps.length)"""
            )
            if rollout_steps:
                page.click("#tabs [data-tab=traces]")
                page.wait_for_timeout(3000)
                rows = page.locator("#episode-table tbody tr").count()
                assert rows > 0, "traces table rendered no episodes"
                # A direct link can overlap its first page with script loading.
                # The normal cursor and table must take over after the preview.
                page.reload()
                _wait_until(
                    page,
                    """() => !initializing && state.traces.key && state.traces.episodes.length &&
                    !window.earlyPage && !!document.querySelector("#episode-table tbody tr")""",
                )
                _check_link_rotation(page)
                _check_trace_resume(page)
                _check_trace_reopen(page)
                _check_rollout_steps(page)
                _check_live_rows(page)
                page.click("#episode-table tbody tr >> nth=0")
                page.wait_for_timeout(3000)
                entries = page.locator("#tm-messages details.entry").count()
                assert entries > 0, "episode viewer rendered no messages"
                _check_token_reads(page)
                _check_model_call_errors(page)
                reward = page.locator(".tm-reward-big").first.inner_text()
                assert reward not in ("", "n/a"), f"episode reward did not render: {reward!r}"
                trace_id = page.evaluate("currentEpisode.traces[currentTraceIdx].id")
                assert page.evaluate("new URLSearchParams(location.hash.slice(1)).get('trace')") == trace_id
                history_length = page.evaluate("history.length")
                page.reload()
                _wait_until(page, "currentEpisode !== null && !document.querySelector('#trace-modal').hidden")
                assert page.evaluate("currentEpisode.traces[currentTraceIdx].id") == trace_id
                assert page.evaluate("history.length") == history_length
                page.click("#tm-view [data-view=timeline]")
                page.wait_for_selector("#tm-timeline .tl-lane")
                _check_semantic_links(page)
                semantic = page.locator("#tm-view [data-view=semantic]")
                if semantic.is_enabled():
                    semantic.click()
                    page.wait_for_selector("#tm-timeline .sg-shell, #tm-timeline .empty-box")
                    turn = page.locator("#tm-timeline .sg-turn").first
                    if turn.count():
                        turn.click()
                        assert page.locator("#sg-inspector-body").inner_text()
                        page.click("#sg-open-transcript")
                        page.wait_for_selector("#tm-messages details.entry")
                page.click("#tm-view [data-view=replay]")
                page.wait_for_timeout(250)
                assert page.locator(".replay-shell").count() == 1, "terminal replay did not render"
                assert page.evaluate("""() => {
                    const active = document.querySelector("#tm-list .tm-item.active");
                    if (!active || +active.dataset.line !== currentLine) return false;
                    const list = active.parentElement.getBoundingClientRect(), row = active.getBoundingClientRect();
                    return row.height > 0 && row.top >= list.top && row.bottom <= list.bottom;
                }"""), "the sidebar must show the selected episode after switching trace views"
                assert page.locator("#replay-output .replay-event").count() > 0, "terminal replay showed no events"
                assert page.locator("#replay-speed").input_value() == "8"
                page.check("#replay-skip-inference")
                assert "inference skipped" in page.locator("#replay-timing-badge").inner_text()
                assert page.locator("#replay-show-thinking").is_checked()
                page.keyboard.press("t")
                assert not page.locator("#replay-show-thinking").is_checked()
                page.keyboard.press("Home")
                assert page.locator("#replay-top").get_attribute("class").find("active") >= 0
                page.keyboard.press("End")
                assert page.locator("#replay-live").get_attribute("class").find("active") >= 0
                page.keyboard.press("Escape")
                assert page.evaluate("new URLSearchParams(location.hash.slice(1)).get('trace')") is None

            # Wait for the merged tail, then exercise asynchronous filtering and pane changes.
            page.click("#tabs [data-tab=logs]")
            _wait_until(page, "document.querySelectorAll('.log-pane.merged .ll').length > 10")
            assert page.locator("#attempt-select").input_value() == "latest"
            assert page.locator("#attempt-select option:checked").inner_text().startswith("latest (attempt ")
            log_lines = page.locator(".log-pane .ll").count()
            assert log_lines > 10, f"log pane rendered only {log_lines} lines"
            page.fill("#log-search", "(?!)")
            _wait_until(page, "document.querySelector('.log-pane.merged .lp-count').textContent === '0 lines'")
            assert page.locator(".log-pane .ll").count() == 0
            page.fill("#log-search", "")
            _wait_until(page, "document.querySelectorAll('.log-pane.merged .ll').length > 10")
            page.click("#log-view [data-view=split]")
            page.wait_for_selector(".log-pane:not(.merged) .ll")
            page.click(".log-pane .lp-max")
            page.wait_for_selector(".log-pane.maximized")
            page.click(".log-pane.maximized .lp-max")
            page.wait_for_selector(".log-pane.maximized", state="detached")
            page.click("#log-view [data-view=merge]")
            _wait_until(page, "document.querySelectorAll('.log-pane.merged .ll').length > 10")

            _check_log_search_rows(page)
            _check_file_resume(page)
            _check_growing_log_line(page)
            _check_log_backlog(page)
            _check_idle_resume(page)
            _check_message_resume(page)
            _check_long_finished_pages(page)
            _check_rendered_token_hosts(page)
            _check_large_evidence(page)
            _check_long_replay(page)
            _check_live_message_split(page)
            _check_transcript_pages(page)
            _check_report_pages(page)
            _check_picker_updates(page)
            browser.close()

        assert not errors, f"dashboard raised browser errors: {errors[:5]}"
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
    print(f"Dashboard smoke passed for {run_name} ({output_dir})", file=sys.stderr)


def make_dashboard_test(process_fixture: str, run_name: str):
    """The per-file dashboard smoke: `test_dashboard = make_dashboard_test("rl_process", RUN_NAME)`.
    Depends on the module's (module-scoped) training-process fixture, so it runs
    against the artifacts that run just produced."""
    import pytest

    @pytest.mark.usefixtures(process_fixture)
    def test_dashboard(output_dir: Path) -> None:
        check_dashboard_smoke(output_dir, run_name)

    return test_dashboard
