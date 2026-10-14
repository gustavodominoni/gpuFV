"""Tolerant OpenFOAM dictionary reader and byte-preserving editor.

The editor never re-prints a dictionary. It locates the exact character span
of one entry's value and replaces only that span, so every other byte
(comments, alignment, number spellings such as 0.04166666) is kept. This is
the rule learnt from `foamDictionary -set`, which rewrote whole files with 6
significant digits.

Supported syntax: nested blocks, `key value;` entries, quoted (regex) keys,
`$macro;` inheritance, `#directives` (skipped), // and /* */ comments,
keys with parentheses such as div(phi,U). Anything else is skipped without
raising.
"""

from __future__ import annotations

import difflib
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

_WORD_STOP = set(' \t\r\n;{}"')


@dataclass
class Entry:
    keyword: str
    parent: tuple[str, ...]      # actual keywords of the enclosing blocks
    quoted: bool                 # quoted keyword: a regex in OpenFOAM
    key_start: int
    is_block: bool = False
    value_start: int = -1        # value span (stripped), entries only
    value_end: int = -1
    block_open: int = -1         # '{' and '}' offsets, blocks only
    block_close: int = -1

    @property
    def path(self) -> tuple[str, ...]:
        return self.parent + (self.keyword,)


@dataclass
class Lookup:
    value: str
    entry: Entry
    inherited_from: str | None = None   # "$p_rgh" when found through a macro


class DictEditError(ValueError):
    pass


def _skip_ws_comments(t: str, i: int) -> int:
    n = len(t)
    while i < n:
        c = t[i]
        if c in " \t\r\n":
            i += 1
        elif t.startswith("//", i):
            j = t.find("\n", i)
            i = n if j < 0 else j + 1
        elif t.startswith("/*", i):
            j = t.find("*/", i + 2)
            i = n if j < 0 else j + 2
        else:
            break
    return i


def _skip_string(t: str, i: int) -> int:
    """i at the opening quote; returns the index after the closing quote."""
    n = len(t)
    j = i + 1
    while j < n:
        if t[j] == "\\":
            j += 2
            continue
        if t[j] == '"':
            return j + 1
        j += 1
    return n


def _read_word(t: str, i: int) -> int:
    """A keyword: stops at whitespace/;/{/}, keeps balanced (...) as in div(phi,U)."""
    n = len(t)
    depth = 0
    j = i
    while j < n:
        c = t[j]
        if c == "(":
            depth += 1
        elif c == ")":
            if depth == 0:
                break
            depth -= 1
        elif depth == 0 and (c in _WORD_STOP or t.startswith("//", j) or t.startswith("/*", j)):
            break
        j += 1
    return j


def parse_entries(text: str) -> list[Entry]:
    entries: list[Entry] = []
    stack: list[Entry] = []
    t = text
    n = len(t)
    i = 0
    guard = 0
    while i < n:
        guard += 1
        if guard > 10 * n + 100:   # defensive: never loop forever on odd input
            break
        i = _skip_ws_comments(t, i)
        if i >= n:
            break
        c = t[i]
        if c == "}":
            if stack:
                stack.pop().block_close = i
            i += 1
            continue
        if c in ";)":
            i += 1
            continue
        if c == "#":
            j = t.find("\n", i)
            i = n if j < 0 else j + 1
            continue
        parent = tuple(e.keyword for e in stack)
        kstart = i
        if c == '"':
            kend = _skip_string(t, i)
            keyword, quoted = t[i + 1:kend - 1], True
        else:
            kend = _read_word(t, i)
            if kend == i:          # an unexpected character: skip it
                i += 1
                continue
            keyword, quoted = t[i:kend], False
        j = _skip_ws_comments(t, kend)
        if j < n and t[j] == "{":
            e = Entry(keyword, parent, quoted, kstart, is_block=True, block_open=j)
            entries.append(e)
            stack.append(e)
            i = j + 1
            continue
        # value: up to ';' at bracket depth 0
        k = j
        depth = 0
        while k < n:
            ch = t[k]
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                if depth == 0:
                    break      # a '}' closing the block: entry without ';'
                depth -= 1
            elif ch == '"':
                k = _skip_string(t, k)
                continue
            elif t.startswith("//", k) or t.startswith("/*", k):
                k2 = _skip_ws_comments(t, k)
                k = k2 if k2 > k else k + 1
                continue
            elif ch == ";" and depth == 0:
                break
            k += 1
        vend = k
        while vend > j and t[vend - 1] in " \t\r\n":
            vend -= 1
        entries.append(Entry(keyword, parent, quoted, kstart, value_start=j, value_end=vend))
        i = k + 1 if k < n and t[k] == ";" else k
    return entries


class FoamDict:
    """A dictionary file's text plus its entry index."""

    def __init__(self, text: str, path: Path | None = None) -> None:
        self.original = text
        self.text = text
        self.path = path
        self.entries = parse_entries(text)

    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> "FoamDict":
        p = Path(path)
        # latin-1 round-trips every byte, so saving never alters encoding
        return cls(p.read_bytes().decode("latin-1"), p)

    # -- lookup -------------------------------------------------------------
    def _children(self, parent: tuple[str, ...]) -> list[Entry]:
        return [e for e in self.entries if e.parent == parent]

    def _match(self, parent: tuple[str, ...], key: str) -> Entry | None:
        kids = self._children(parent)
        exact = [e for e in kids if e.keyword == key]
        if exact:
            return exact[-1]   # OpenFOAM: the last definition wins
        for e in reversed(kids):
            if e.quoted:
                try:
                    if re.fullmatch(e.keyword, key):
                        return e
                except re.error:
                    continue
        return None

    def find(self, path: str | tuple[str, ...]) -> Entry | None:
        parts = tuple(p for p in path.split("/") if p) if isinstance(path, str) else tuple(path)
        parent: tuple[str, ...] = ()
        found: Entry | None = None
        for part in parts:
            found = self._match(parent, part)
            if found is None:
                return None
            parent = found.path
        return found

    def raw(self, e: Entry) -> str:
        if e.is_block:
            return self.text[e.block_open:e.block_close + 1] if e.block_close >= 0 else ""
        return self.text[e.value_start:e.value_end]

    def lookup(self, path: str, _depth: int = 0) -> Lookup | None:
        """Value of an entry, following `$macro;` inheritance inside its block."""
        e = self.find(path)
        if e is not None and not e.is_block:
            return Lookup(self.raw(e), e)
        if _depth > 8:
            return None
        parts = [p for p in path.split("/") if p]
        if len(parts) < 2:
            return None
        block = self.find(parts[:-1])
        if block is None or not block.is_block:
            return None
        for m in reversed(self._children(block.path)):
            if m.keyword.startswith("$") and m.value_start == m.value_end:
                name = m.keyword[1:].lstrip(".:")
                base = "/".join(list(block.parent) + [name, parts[-1]])
                got = self.lookup(base, _depth + 1)
                if got is not None:
                    return Lookup(got.value, got.entry, got.inherited_from or m.keyword)
        return None

    def get(self, path: str, default: str | None = None) -> str | None:
        got = self.lookup(path)
        return got.value if got else default

    def get_float(self, path: str) -> float | None:
        v = self.get(path)
        if v is None:
            return None
        try:
            return float(v.split()[0])
        except (ValueError, IndexError):
            return None

    # -- editing ------------------------------------------------------------
    @staticmethod
    def validate_value(value: str) -> str:
        v = value.strip()
        if not v:
            raise DictEditError("empty value")
        if any(ch in v for ch in ';{}\n\r') or "//" in v or "/*" in v:
            raise DictEditError(f"value {value!r} contains ; {{ }} a comment or a newline")
        return v

    def set(self, path: str, value: str, *, insert_missing: bool = True) -> None:
        """Replaces one entry's value in place; a missing entry is added as a
        new line at the end of its (existing) block."""
        v = self.validate_value(value)
        e = self.find(path)   # the entry OpenFOAM would read (regex keys included)
        if e is not None and e.is_block:
            raise DictEditError(f"{path} is a block, not a value")
        if e is not None:
            self.text = self.text[:e.value_start] + v + self.text[e.value_end:]
        else:
            # Not in its block (possibly inherited through $macro): add it to
            # that block only, never to the macro's source block
            if not insert_missing:
                raise DictEditError(f"{path} not found")
            self._insert(path, v)
        self.entries = parse_entries(self.text)

    def _insert(self, path: str, value: str) -> None:
        parts = [p for p in path.split("/") if p]
        key = parts[-1]
        if len(parts) == 1:
            # top level: after the last top-level entry's line
            kids = [e for e in self._children(()) if e.keyword != "FoamFile"]
            pos = self._line_end(max((self._entry_end(e) for e in kids), default=len(self.text)))
            line = f"\n{key:<15} {value};\n"
            self.text = self.text[:pos] + line + self.text[pos:]
            return
        block = self.find(parts[:-1])
        if block is None or not block.is_block or block.block_close < 0:
            raise DictEditError(f"block {'/'.join(parts[:-1])} not found: cannot add {key}")
        kids = self._children(block.path)
        indent = None
        for k in reversed(kids):
            ls = self.text.rfind("\n", 0, k.key_start) + 1
            pre = self.text[ls:k.key_start]
            if pre.strip() == "":
                indent = pre
                break
        if indent is None:
            ls = self.text.rfind("\n", 0, block.key_start) + 1
            indent = self.text[ls:block.key_start].replace("\t", "    ") + "    "
        close_ls = self.text.rfind("\n", 0, block.block_close) + 1
        if self.text[close_ls:block.block_close].strip() == "":
            pos, prefix = close_ls, ""
        else:
            pos, prefix = block.block_close, "\n"
        line = f"{prefix}{indent}{key:<15} {value};\n"
        self.text = self.text[:pos] + line + self.text[pos:]

    def _entry_end(self, e: Entry) -> int:
        if e.is_block:
            return e.block_close + 1 if e.block_close >= 0 else e.block_open + 1
        j = self.text.find(";", e.value_end)
        return (j + 1) if j >= 0 else e.value_end

    def _line_end(self, pos: int) -> int:
        j = self.text.find("\n", pos)
        return len(self.text) if j < 0 else j + 1

    @property
    def changed(self) -> bool:
        return self.text != self.original

    def diff(self, name: str = "") -> str:
        a = self.original.splitlines(keepends=True)
        b = self.text.splitlines(keepends=True)
        label = name or (str(self.path) if self.path else "dictionary")
        return "".join(difflib.unified_diff(a, b, f"a/{label}", f"b/{label}", n=2))

    def save(self, path: str | os.PathLike[str] | None = None) -> None:
        """Atomic write (temp file + rename) keeping the file mode."""
        target = Path(path or self.path or "")
        if not str(target):
            raise DictEditError("no path to save to")
        data = self.text.encode("latin-1")
        mode = None
        try:
            mode = target.stat().st_mode & 0o7777
        except OSError:
            pass
        fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            if mode is not None:
                os.chmod(tmp, mode)
            os.replace(tmp, target)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        self.original = self.text


def number_or_none(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value.split()[0])
    except (ValueError, IndexError):
        return None


def entry_comments(text: str) -> dict[str, str]:
    """The comment line just above each top-level entry, e.g.
    '// Solidus temperature [K]' above 'Tsolidus 1878;' (materials view)."""
    out: dict[str, str] = {}
    fd = FoamDict(text)
    for e in fd._children(()):
        if e.is_block:
            continue
        ls = text.rfind("\n", 0, e.key_start)
        prev_end = ls
        prev_start = text.rfind("\n", 0, max(prev_end, 0)) + 1
        prev = text[prev_start:prev_end].strip() if prev_end > 0 else ""
        if prev.startswith("//"):
            out[e.keyword] = prev.lstrip("/ ").strip()
    return out
