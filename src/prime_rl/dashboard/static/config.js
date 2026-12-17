// Configuration indexing and syntax. The worker and the visible rows use
// the same token boundaries, including punctuation and hidden fold labels.
function configPattern(query) {
  if (!query) return null;
  try {
    return new RegExp(query, "gi");
  } catch {
    return new RegExp(query.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi");
  }
}

// A matching key keeps its whole subtree. A matching value keeps its
// ancestors. Arrays are renumbered after removing nonmatching entries.
function pruneConfig(node, re) {
  if (typeof node !== "object" || node === null) return re.test(String(node)) ? node : undefined;
  const array = Array.isArray(node);
  const kept = array ? [] : Object.create(null);
  let any = false;
  for (const key of Object.keys(node)) {
    const child = node[key];
    const value = !array && re.test(key) ? child : pruneConfig(child, re);
    if (value === undefined) continue;
    if (array) kept.push(value);
    else kept[key] = value;
    any = true;
  }
  return any ? kept : undefined;
}

// Keep a TOML section header for context, and keep the entire section
// whenever the header itself matches.
function filterToml(text, re) {
  const kept = [];
  let header = null, section = false;
  for (let from = 0; from <= text.length;) {
    let end = text.indexOf("\n", from);
    if (end < 0) end = text.length;
    const line = text.slice(from, end);
    from = end + 1;
    if (/^\s*\[/.test(line)) {
      header = line;
      section = re.test(line);
      if (section) kept.push(line);
    } else if (section || re.test(line)) {
      if (!section && header !== null) {
        kept.push(header);
        header = null;
      }
      kept.push(line);
    }
  }
  return kept.length ? kept.join("\n") : undefined;
}

function configTomlParts(line, emit) {
  if (/^\s*#/.test(line)) return emit(line, "j-punc");
  if (/^\s*\[/.test(line)) return emit(line, "t-section");
  const kv = line.match(/^(\s*[\w."'-]+\s*)=([\s\S]*)$/);
  if (kv) {
    emit(kv[1], "j-key");
    emit("=", "j-punc");
    line = kv[2];
  }
  const re = /("[^"\\]*"|"|'[^']*')|(#)|(\btrue\b|\bfalse\b)|(-?\b\d[\d_]*(?:\.[\d_]+)?(?:[eE][+-]?\d+)?\b)/g;
  let last = 0, match, noCloseBefore = 0, lastBreak;
  while ((match = re.exec(line))) {
    let token = match[0];
    if (token === '"') {
      // A partial string can contain thousands of escaped quotes. Once
      // its end is known, none of those quotes can start a closed string.
      if (match.index < noCloseBefore) continue;
      let end = re.lastIndex;
      while (end < line.length && line[end] !== '"') {
        if (line[end] === "\\") {
          // The original escape pattern (\\.) excludes line terminators.
          const next = line[++end];
          if (next === "\r" || next === "\n" || next === "\u2028" || next === "\u2029") break;
        }
        end++;
      }
      if (line[end] !== '"') {
        noCloseBefore = end;
        continue;
      }
      re.lastIndex = end + 1;
      token = line.slice(match.index, re.lastIndex);
    } else if (match[2]) {
      // Preserve #.*$ without retrying a failed suffix at every hash.
      lastBreak ??= Math.max(
        line.lastIndexOf("\r"), line.lastIndexOf("\n"), line.lastIndexOf("\u2028"), line.lastIndexOf("\u2029"),
      );
      if (match.index < lastBreak) continue;
      re.lastIndex = line.length;
      token = line.slice(match.index);
    }
    if (match.index > last) emit(line.slice(last, match.index));
    emit(token, match[1] ? "j-str" : match[2] ? "j-punc" : match[3] ? "j-lit" : "j-num");
    last = re.lastIndex;
  }
  if (last < line.length) emit(line.slice(last));
}

function configKeyEnd(value) {
  if (value[0] === '"') {
    for (let i = 1; i < value.length; i++) {
      if (value[i] === "\\") i++;
      else if (value[i] === '"') return value[i + 1] === ":" ? i + 1 : 0;
    }
  }
  return 0;
}

function configParts(doc, row, emit) {
  const {text, starts, ends, counts} = doc;
  const line = text.slice(starts[row], starts[row + 1] - 1);
  if (!ends) return configTomlParts(line, emit);
  const value = line.trimStart();
  if (doc.indent?.[row]) emit(" ".repeat(doc.indent[row]));
  else if (value.length < line.length) emit(line.slice(0, line.length - value.length));
  let from = configKeyEnd(value);
  if (from) {
    emit(value.slice(0, from), "j-key");
    emit(": ", "j-punc");
    from += 2;
  }
  const first = value[from];
  if (ends[row]) {
    emit(first, "j-punc");
    emit(` … ${counts[row]} `, "j-ellip");
    const end = ends[row];
    emit(text.slice(starts[end], starts[end + 1] - 1).trimStart(), "j-punc");
  } else if ("{}[]".includes(first)) {
    emit(value.slice(from), "j-punc");
  } else {
    const comma = value.endsWith(",");
    const kind = first === '"' ? "j-str" : "tfn".includes(first) ? "j-lit" : "j-num";
    emit(value.slice(from, comma ? -1 : undefined), kind);
    emit(comma ? "," : "", "j-punc");
  }
}

function configMatches(part, re, hit) {
  re.lastIndex = 0;
  let match;
  while ((match = re.exec(part))) {
    if (match[0].length) hit(match.index, re.lastIndex);
    else re.lastIndex++;
  }
}

// Index the pretty-printed document once. A fold hides a contiguous
// range. Only opening lines own a child count and a closing line.
function indexConfig(text, tree, re) {
  let n = 1;
  for (let pos = 0; (pos = text.indexOf("\n", pos)) >= 0; pos++) n++;
  const starts = new Uint32Array(n + 1);
  const ends = tree ? new Uint32Array(n) : null;
  const counts = tree ? new Uint32Array(n) : null;
  const stack = [];
  // For documents taller than the browser's scroll range, keep a
  // single-line search representation. Store indentation once per row.
  const indent = tree && n > 600000 ? new Uint16Array(n) : null;
  const compact = indent ? (/[^\x00-\x7f]/.test(text) ? new Uint16Array(text.length) : new Uint8Array(text.length)) : null;
  let read = 0, written = 0;
  for (let i = 0; i < n; i++) {
    const original = read;
    let pos = original;
    const end = i === n - 1 ? text.length : text.indexOf("\n", pos);
    read = end + 1;
    starts[i] = compact ? written : pos;
    if (!tree) continue;
    while (text[pos] === " ") pos++;
    if (compact) {
      indent[i] = pos - original;
      for (let k = pos; k < end; k++) compact[written++] = text.charCodeAt(k);
      if (i !== n - 1) compact[written++] = 32;
    }
    if (text[pos] === "]" || text[pos] === "}") {
      ends[stack.pop()] = i;
    } else {
      if (stack.length) counts[stack[stack.length - 1]]++;
      if (text[end - 1] === "{" || text[end - 1] === "[") stack.push(i);
    }
  }
  if (compact) {
    text = new TextDecoder(compact.BYTES_PER_ELEMENT === 1 ? "utf-8" : "utf-16le").decode(compact.subarray(0, written));
  }
  starts[n] = text.length + 1;
  const doc = { text, starts, ends, counts, indent, n, hits: 0, first: -1 };
  return countConfigHits(doc, re);
}

function configWord(re) {
  return re.source.match(/^\^?([a-zA-Z_][a-zA-Z_\d -]*)\$?$/)?.[1];
}

function simpleConfigWord(word, re) {
  return word && word === re.source && !word.includes(" ");
}

function countConfigHits(doc, re) {
  if (!re) return doc;
  // For a simple word, a hit in any syntax span implies that word
  // occurs on the line. Hidden ellipses contain no letters.
  const word = configWord(re);
  // In JSON, a single literal word cannot cross a separator or match an
  // ellipsis label. The rendered syntax therefore has the same matches.
  if (doc.ends && simpleConfigWord(word, re)) {
    configMatches(doc.text, re, start => {
      if (doc.first < 0) {
        doc.first = 0;
        while (doc.starts[doc.first + 1] <= start) doc.first++;
      }
      doc.hits++;
    });
    return doc;
  }
  const possible = word && new RegExp(word, "i");
  const hit = () => { doc.hits++; };
  const count = part => { if (part) configMatches(part, re, hit); };
  const {text, starts, n} = doc;
  for (let i = 0; i < n; i++) {
    if (possible && !possible.test(text.slice(starts[i], starts[i + 1] - 1))) continue;
    configParts(doc, i, count);
    if (doc.hits && doc.first < 0) doc.first = i;
  }
  return doc;
}

// On repeated searches, select source rows directly. JSON.stringify
// already put scalar numbers, nulls and booleans in String(value) form.
function configString(text, start, end) {
  const value = text.slice(start + 1, end - 1);
  return value.includes("\\") ? JSON.parse(text.slice(start, end)) : value;
}

function configLineMatches(line, test) {
  let start = configKeyEnd(line);
  if (start) {
    if (test.test(configString(line, 0, start))) return true;
    start += 2;
  }
  if ("{}[]".includes(line[start])) return false;
  const end = line.length - Number(line.endsWith(","));
  return test.test(line[start] === '"' ? configString(line, start, end) : line.slice(start, end));
}

function selectConfigRows(base, test, word) {
  const {n, text, starts, ends} = base;
  const keep = new Uint8Array(n);
  const stack = [];
  // A literal ASCII word survives JSON string escaping. Skip noncandidate
  // rows entirely, but still visit their opening and closing delimiters.
  const seek = word && new RegExp(word, "gi");
  // In unescaped JSON, a literal index hit is also a decoded key or
  // value hit. Check escaped candidates against the decoded value.
  const plain = simpleConfigWord(word, test);
  let match = seek?.exec(text);
  for (let i = 0; i < n; i++) {
    if (stack.length && ends[stack[stack.length - 1]] === i) {
      if (!keep[stack.pop()]) continue;
      keep[i] = 1;
    } else {
      if (match && match.index < starts[i]) {
        seek.lastIndex = starts[i];
        match = seek.exec(text);
      }
      const line = !seek || match && match.index < starts[i + 1] - 1
        ? text.slice(starts[i], starts[i + 1] - 1) : null;
      if (line !== null && ((plain && !line.includes("\\")) || configLineMatches(line.trimStart(), test))) {
        // A matching key selects its entire subtree.
        const end = ends[i] || i;
        keep.fill(1, i, end + 1);
        i = end;
      } else {
        if (ends[i]) stack.push(i);
        continue;
      }
    }
    if (stack.length) keep[stack[stack.length - 1]] = 1;
  }
  return keep;
}

function selectedConfig(base, query) {
  const re = configPattern(query);
  const keep = selectConfigRows(base, new RegExp(re.source, "i"), configWord(re));
  if (!keep[0]) return null;
  let n = 0;
  for (let i = 0; i < keep.length; i++) n += keep[i];
  if (n === base.n) return countConfigHits({...base, hits: 0, first: -1}, re);

  const starts = new Uint32Array(n + 1), ends = new Uint32Array(n), counts = new Uint32Array(n);
  const indent = base.indent && new Uint16Array(n);
  const from = base.starts, text = base.text;
  const stack = [], pieces = [];
  let cursor = 0, start = 0, prev = -1, row = 0;
  for (let i = 0; i < keep.length; i++) {
    if (!keep[i]) continue;
    const parent = stack[stack.length - 1];
    const closing = parent != null && ends[parent] === i;
    // A run of adjacent retained lines can be copied verbatim. Only
    // the last child before a closing delimiter can lose its comma.
    if (i > prev + 1) {
      const trim = closing && text[from[prev + 1] - 2] === "," ? 1 : 0;
      pieces.push(text.slice(start, from[prev + 1] - 1 - trim));
      cursor -= trim;
      start = from[i];
    }
    if (closing) {
      ends[stack.pop()] = row;
    } else {
      if (parent != null) counts[parent]++;
      if (base.ends[i]) {
        // Keep the source closing row only until we reach it.
        ends[row] = base.ends[i];
        stack.push(row);
      }
    }
    starts[row] = cursor;
    if (indent) indent[row] = base.indent[i];
    cursor += from[i + 1] - from[i];
    prev = i;
    row++;
  }
  starts[n] = cursor;
  pieces.push(text.slice(start, from[prev + 1] - 1));
  const result = {text: pieces.join(indent ? " " : "\n"), starts, ends, counts, indent, n, hits: 0, first: -1};
  return countConfigHits(result, re);
}

function prepareConfig(source, query) {
  const re = configPattern(query);
  const test = re && new RegExp(re.source, "i");
  let parsed;
  try { parsed = JSON.parse(source); } catch { /* launch TOML */ }
  let text;
  if (parsed !== undefined) {
    if (test) parsed = pruneConfig(parsed, test);
    text = JSON.stringify(parsed, null, 2);
  } else {
    text = test ? filterToml(source, test) : source;
  }
  if (text === undefined) return null;
  return indexConfig(text, parsed !== undefined, re);
}

if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) {
  self.onmessage = ({data}) => {
    try {
      const doc = data.base ? selectedConfig(data.base, data.query) : prepareConfig(data.text, data.query);
      const buffers = doc ? [doc.starts, doc.ends, doc.counts, doc.indent].filter(Boolean).map(a => a.buffer) : [];
      self.postMessage({doc}, buffers);
    } catch (err) {
      self.postMessage({error: String(err)});
    }
  };
}
