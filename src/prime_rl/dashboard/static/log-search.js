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

const ANSI_RE = /\x1b\[[0-9;]*m/g;
const TEE_RE = /^\[[A-Za-z]+\d*\]:\s?/;

const logDecoder = new TextDecoder("utf-8", { ignoreBOM: true });

async function transformLog(bytes, Codec = DecompressionStream) {
  const stream = new Response(bytes).body.pipeThrough(new Codec("deflate"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

// Decode once per scan. Creating a decoder view for every row is
// considerably more expensive than advancing through a temporary string.
function plainLogReader(bytes, keepStyle = false) {
  const text = logDecoder.decode(bytes);
  let start = 0;
  return () => {
    while (start < text.length) {
      const at = start;
      const nl = text.indexOf("\n", at);
      const end = nl < 0 ? text.length : nl;
      start = end + 1;
      if (end !== at) {
        const row = text.slice(at, end).replace(TEE_RE, "");
        return keepStyle ? row : row.replace(ANSI_RE, "");
      }
    }
  };
}

function logMatches(bytes, count, filter, sample) {
  const next = plainLogReader(bytes, true);
  // One bit per row. As in LogBlock.matches, null means the full block.
  const hits = new Uint32Array(Math.ceil(count / 32));
  let n = 0;
  for (let i = 0; i < count; i++) {
    const row = next();
    if (filter.test(row.replace(ANSI_RE, ""))) {
      if (sample?.rows) {
        sample.left -= row.length;
        if (sample.left < 0 || sample.rows.length >= 32) sample.rows = null;
        else sample.rows.push([i, row]);
      }
      hits[i >>> 5] |= 1 << i;
      n++;
    }
  }
  return !n ? new Uint32Array(0) : n === count ? null : hits;
}

if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) {
  self.onmessage = async ({ data: { query, pages } }) => {
    try {
      const filter = makeFilter(query);
      const samples = [];
      const results = await Promise.all(pages.map(async (page, i) => {
        const bytes = page.bytes ?? (await transformLog(page.packed)).subarray(page.skip);
        const sample = page.capture ? { rows: [], left: 2048 } : null;
        const hits = logMatches(bytes, page.length, filter, sample);
        if (sample?.rows?.length) samples[i] = sample.rows;
        return hits;
      }));
      self.postMessage({ results, samples }, results.filter(Boolean).map(result => result.buffer));
    } catch (err) {
      self.postMessage({ error: String(err) });
    }
  };
}
