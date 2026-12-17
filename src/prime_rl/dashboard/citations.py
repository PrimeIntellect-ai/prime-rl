"""Citations are exact, case-sensitive references to transcript text.

Resolve common message formats next to the data. Keep the browser authoritative
for non-text values that require JavaScript's JSON.stringify formatting.
"""

import heapq
import re
from dataclasses import dataclass
from itertools import chain, groupby, islice
from operator import attrgetter
from typing import TypedDict

import msgspec

from prime_rl.dashboard.projection import _text_chunks, projection

# ECMAScript WhiteSpace and LineTerminator. Python's split() also eats
# U+001C..1F and U+0085, and leaves U+FEFF in place.
_ASCII_SPACES = "\t\n\r\f\v"
_SPACES = _ASCII_SPACES + (
    "\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
)
_REGEX = re.compile(f"[ {_SPACES}]+")
_SPECIAL = re.compile(r"[^\S ]|  |\ufeff")


def _spaces(text: str) -> str:
    # re.sub retains every match and intervening substring until the join.
    # On whitespace-heavy tool output this can dwarf the message itself.
    if len(text) < 96:
        return _REGEX.sub(" ", text) if _SPECIAL.search(text) else text
    for separator in _ASCII_SPACES if text.isascii() else _SPACES:
        if separator in text:
            text = text.replace(separator, " ")
    while "  " in text:
        text = text.replace("  ", " ")
    return text


def _norm(text: str) -> str:
    return _spaces(text).strip(" ")


@dataclass(frozen=True)
class Quote:
    episode: str
    quote: str
    trace: int = 0
    branch: int = -1
    node: int | None = None
    field: str | None = None
    prefix: str = ""
    suffix: str = ""


def batches(quotes: list[Quote]):
    """Share scans across adjacent quotes with the same target and keep response prefixes small."""
    for _, group in groupby(quotes, attrgetter("episode", "trace", "branch", "node", "field")):
        while batch := list(islice(group, 16)):
            yield batch


_WINDOW = 128 << 10


def _blocks(text, overlap, normalize):
    if isinstance(text, msgspec.Raw):
        chunks = _text_chunks(text)
    elif len(text) > _WINDOW and normalize:
        chunks = (text[i : i + _WINDOW] for i in range(0, len(text), _WINDOW))
    else:
        chunks = (text,)
    tail = ""
    seen = 0
    for chunk in chunks:
        if normalize:
            chunk = _spaces(chunk)
            if not seen or tail.endswith(" "):
                chunk = chunk.lstrip(" ")
        block = tail + chunk
        yield block, len(tail), seen - len(tail)
        seen += len(chunk)
        tail = block[-overlap:]


def _phrases(quote, prefix, suffix):
    # Search complete phrases in C, including optional spaces on each
    # side. A short quote can occur millions of times in one message.
    lefts = (prefix, prefix + " ") if prefix else ("",)
    rights = (suffix, " " + suffix) if suffix else ("",)
    return [(left + quote + right, len(left)) for left in lefts for right in rights]


def _positions(text, phrase, start, offset):
    while (at := text.find(phrase, start)) >= 0:
        yield at + offset
        start = at + 1


def _matches(text: str | msgspec.Raw, quote: str, prefix: str, suffix: str):
    """Include overlapping matches. Callers can stop at the second one."""
    normalize = prefix or suffix or " " in quote
    if isinstance(text, msgspec.Raw) or (normalize and len(text) >= 1024):
        size = len(quote) + len(prefix) + len(suffix)
        if size > len(text):
            return
        if size < _WINDOW:
            phrases = _phrases(quote, prefix, suffix)
            for block, previous, offset in _blocks(text, size + 1, normalize):
                # Skip matches wholly in the overlapping tail.
                if quote in block:
                    yield from heapq.merge(
                        *(_positions(block, p, max(0, previous - len(p) + 1), offset + left) for p, left in phrases)
                    )
            return
        # A huge overlap would repeatedly concatenate entire messages.
        if isinstance(text, msgspec.Raw):
            text = msgspec.json.decode(text)
    if normalize:
        text = _norm(text)
    at = text.find(quote)
    while at != -1:
        end = at + len(quote)
        before = at - 1 if at and text[at - 1] == " " else at
        after = end + 1 if end < len(text) and text[end] == " " else end
        if (not prefix or text.endswith(prefix, 0, before)) and (not suffix or text.startswith(suffix, after)):
            yield at
        at = text.find(quote, at + 1)


def _shared(active):
    if len(active) <= 1:
        return None
    overlap = max(sum(map(len, terms)) for terms in active.values()) + 1
    if overlap > _WINDOW:
        return None
    normalize = any(pre or post or " " in quote for quote, pre, post in active.values())
    phrases = {j: _phrases(*terms) for j, terms in active.items()}
    # Many context-qualified citations disambiguate the same short phrase.
    first = next(iter(active.values()))[0]
    common = first if all(q == first for q, _, _ in active.values()) else ""
    return overlap, normalize, phrases, common


def _hits(text, active, shared):
    """The caller removes a query from active after its second hit."""
    if not text:
        return
    if not shared:
        for j in tuple(active):
            for _ in _matches(text, *active[j]):
                yield j
                if j not in active:
                    break
        return
    overlap, normalize, phrases, common = shared
    for block, previous, _ in _blocks(text, overlap, normalize):
        if common and common not in block:
            continue
        for j in tuple(active):
            for phrase, _ in phrases[j]:
                at = block.find(phrase, max(0, previous - len(phrase) + 1))
                if at >= 0:
                    yield j
                    if j not in active:
                        break
                    if block.find(phrase, at + 1) >= 0:
                        yield j
                        break
        if not active:
            return


def _read_message(raw: msgspec.Raw):
    if len(raw) < 128 << 10:
        return msgspec.json.decode(raw)
    # Ignore tool arguments and decode wide text in bounded pieces. One
    # emoji near the end should not widen an entire ASCII transcript.
    fields = {}
    for key, value in msgspec.json.decode(raw, type=dict[str, msgspec.Raw]).items():
        if key in ("content", "reasoning_content", "reasoning"):
            if len(value) >= 128 << 10 and memoryview(value)[0] == ord('"'):
                fields[key] = value
            else:
                fields[key] = msgspec.json.decode(value)
    return fields


def _text(message: dict, field: str) -> str | msgspec.Raw | None:
    value = message.get("content" if field == "content" else "reasoning_content")
    if value is None and field == "reasoning":
        value = message.get("reasoning")
    if value is None:
        return ""
    if isinstance(value, (str, msgspec.Raw)):
        return value
    if field == "content" and isinstance(value, list):
        parts = []
        for part in value:
            if not isinstance(part, dict) or not isinstance(kind := part.get("type"), str):
                return None
            if kind == "text":
                text = part.get("text")
                if text is not None and not isinstance(text, str):
                    return None
                parts.append(text or "")
            else:
                parts.append(f"[{kind}]")
        return "".join(parts)
    return None


def _branches(nodes: list[dict]) -> tuple[list[int], list[int]]:
    """Viewer order is depth-first by child index, unlike the monitor's
    leaf order. Follow traceBranches' cycle handling on incomplete trees.
    """
    parent = [-1] * len(nodes)
    children = [[] for _ in nodes]
    roots = []
    for i, node in enumerate(nodes):
        p = node.get("parent")
        if isinstance(p, int) and 0 <= p < len(nodes):
            children[p].append(i)
            parent[i] = p
        else:
            roots.append(i)
    seen = bytearray(len(nodes))
    leaves = []
    for root in chain(roots, range(len(nodes))):
        if seen[root]:
            continue
        parent[root] = -1
        stack = [root]
        while stack:
            i = stack.pop()
            seen[i] = 1
            size = len(stack)
            stack.extend(j for j in reversed(children[i]) if not seen[j])
            if len(stack) == size:
                leaves.append(i)
    return parent, leaves


def failure(reason: str, line: int | None = None) -> dict:
    result = {"matched": False, "reason": reason}
    if line is not None:
        result["line"] = line
    return result


class _Node(TypedDict, total=False):
    parent: int | None
    message: msgspec.Raw


class _Trace(TypedDict, total=False):
    nodes: list[_Node]


class _Episode(TypedDict, total=False):
    traces: list[_Trace]


_decode = msgspec.json.Decoder(_Episode).decode


class Evidence:
    """Share the manifest across quotes, opening only requested messages."""

    def __init__(self, path, line: int, stream, annotated: bool):
        self.line = line
        self.branches = {}
        # For ordinary records, retain raw message slices and skip all
        # timeline, token and annotation work. For large records share the
        # viewer's bounded, individually compressed message frames.
        start = stream.tell()
        limit = 1 << 20
        raw = stream.readline(limit)
        if len(raw) < limit or raw.endswith(b"\n"):
            self.traces = _decode(raw).get("traces", [])
        else:
            stream.seek(start)
            self.item = projection(path, line, stream, annotated)
            self.traces = self.item.record()["traces"]

    def verify(self, query: Quote) -> dict | None:
        return self.verify_many([query])[0]

    def verify_many(self, queries: list[Quote]) -> list[dict | None]:
        """One target from batches(), with independent ambiguity and fallback decisions."""
        query = queries[0]
        line = self.line
        if not 0 <= query.trace < len(self.traces):
            return [failure("trace not found", line)] * len(queries)
        nodes = self.traces[query.trace].get("nodes", [])
        node = query.node
        indices = range(len(nodes)) if node is None else [node] if 0 <= node < len(nodes) else []
        if query.branch != -1:
            if query.trace not in self.branches:
                self.branches[query.trace] = _branches(nodes)
            parents, leaves = self.branches[query.trace]
            if not 0 <= query.branch < len(leaves):
                return [failure("branch not found", line)] * len(queries)
            i = leaves[query.branch]
            indices = []
            while i >= 0:
                if node is None or node == i:
                    indices.append(i)
                i = parents[i]
        if not indices:
            # Let the browser preserve the distinction between a missing and null node.
            missing = None if node is None or node > 2**53 else failure(f"node {node} not found", line)
            return [missing] * len(queries)
        if query.field not in (None, "content", "reasoning"):
            return [None] * len(queries)
        fields = (query.field,) if query.field else ("content", "reasoning")
        terms = [tuple(map(_norm, (q.quote, q.prefix, q.suffix))) for q in queries]
        active = {j: t for j, t in enumerate(terms) if t[0]}
        shared = _shared(active)
        results: list[dict | None] = [None] * len(queries)
        if not active:
            return results

        def unresolved():
            return [None if j in active else value for j, value in enumerate(results)]

        for i in indices:
            try:
                if nodes[i].get("deferred"):
                    message = _read_message(self.item.messages(query.trace, [i])[i])
                else:
                    message = nodes[i].get("message")
                    if isinstance(message, msgspec.Raw):
                        message = msgspec.json.decode(message)
                    message = message or {}
            except msgspec.DecodeError:
                return unresolved()
            if not isinstance(message, dict):
                return unresolved()
            for field in fields:
                text = _text(message, field)
                if text is None:
                    return unresolved()
                for j in _hits(text, active, shared):
                    if results[j] is None:
                        results[j] = {"matched": True, "line": line, "nodeIdx": i, "field": field}
                    else:
                        results[j] = failure("quote is ambiguous — add node and prefix or suffix", line)
                        del active[j]
                if not active:
                    return results
            # Drop borrowed fields before expanding the next frame.
            del message, text
        for j in active:
            if results[j] is None:
                results[j] = failure("quote not found in any node" if node is None else "quote not found in node", line)
        return results
