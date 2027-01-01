"""STEP files as text (ISO 10303-21, "Part 21"): the numbered instances of the data section.

    #12 = CARTESIAN_POINT('',(0.,0.,1.));
    #27 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );

An instance is one entity with its values, or several entities in brackets (a "complex" instance,
each part holding its own values). Values are numbers, strings, enumerations (.T.), references to
other instances (#12), lists in brackets, typed values (LENGTH_MEASURE(25.4)), and $ or * for
"not given". Instances are only split apart on reading; each is parsed when it is first asked
for, so the drawings and notes of a big file cost nothing when only its solids are wanted.
"""

from __future__ import annotations

import re

MAX_DEPTH = 64   # lists inside lists; real files stay under 5


class Ref(int):
    """A reference to another instance: #12."""


class Enum(str):
    """An enumeration value, without its dots: .T. is Enum("T")."""


class Typed(tuple):
    """A value with its type written out, (name, values): LENGTH_MEASURE(25.4)."""


class Instance:
    """One instance: parts maps each entity name to its values (one entry unless complex)."""
    __slots__ = ("args", "name", "parts", "ref")

    def __init__(self, ref: int, parts: list[Typed]):
        self.ref = ref
        self.parts = {name: args for name, args in parts}
        self.name, self.args = parts[0] if len(parts) == 1 else ("", [])  # complex ones are read by part

    def __contains__(self, name: str) -> bool:
        return name in self.parts


_COMMENT = re.compile(r"'(?:[^']|'')*'|/\*.*?\*/", re.DOTALL)
_HEAD = re.compile(r"\s*#(\d+)\s*=\s*")
_NAME = re.compile(r"([A-Za-z0-9_]+)\s*\(")
_DATA = re.compile(r"\bDATA\b[^;']*;")
_TOKEN = re.compile(r"""\s*(?:
      \#(\d+)
    | '((?:[^']|'')*)'
    | \.([A-Za-z0-9_]+)\.
    | ([+-]?(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?)
    | ([A-Za-z_!][A-Za-z0-9_]*)
    | ([(),$*])
    | "([0-9A-Fa-f]*)"
    )""", re.VERBOSE)


_CODED = re.compile(r"\\X2\\((?:[0-9A-Fa-f]{4})*)\\X0\\|\\X4\\((?:[0-9A-Fa-f]{8})*)\\X0\\|\\X\\([0-9A-Fa-f]{2})|\\S\\(.)|\\P[A-Ia-i]\\|(\\\\)")


def _uncode(m) -> str:
    wide = m.group(1) if m.group(1) is not None else m.group(2)
    if wide is not None:
        width = 4 if m.group(1) is not None else 8
        codes = [int(wide[i:i + width], 16) for i in range(0, len(wide), width)]
        return "".join(chr(c) if c < 0x110000 else "?" for c in codes)
    if m.group(3) is not None:
        return chr(int(m.group(3), 16))
    if m.group(4) is not None:
        return chr(ord(m.group(4)) + 128) if ord(m.group(4)) < 128 else m.group(4)
    return "\\" if m.group(5) else ""  # (\PA\ only says which alphabet \S\ draws from: Latin-1 is taken)


def text(value) -> str:
    """A string of a file as the characters it stands for. Part 21 keeps to a basic set and writes
    the rest as codes (\\X2\\00E4\\X0\\, \\X\\E4, \\S\\d) and a backslash twice; files that hold UTF-8
    as it is are read as that. Anything that is not a string gives no text."""
    if not isinstance(value, str) or isinstance(value, Enum):
        return ""
    if not value.isascii():
        try:
            value = value.encode("latin-1").decode("utf-8")
        except UnicodeError:
            pass
    if "\\" in value:
        value = _CODED.sub(_uncode, value)
    return "".join(c for c in value if c >= " " and c != "\x7f").strip()


def parse_values(body: str) -> list[Typed]:
    """The entities of one instance, from the text after its '='."""
    stack: list[tuple[list, str | None]] = []
    cur: list = []
    pending = None
    pos, end = 0, len(body)
    while True:
        m = _TOKEN.match(body, pos)
        if m is None:
            if body[pos:].strip():
                raise ValueError(f"unreadable text {body[pos:pos + 20].strip()!r}")
            break
        pos = m.end()
        kind = m.lastindex
        if kind == 6:
            c = m.group(6)
            if c == "(":
                if len(stack) >= MAX_DEPTH:
                    raise ValueError("brackets nested too deep")
                stack.append((cur, pending))
                cur, pending = [], None
            elif c == ")":
                if not stack:
                    raise ValueError("a bracket closes that never opened")
                done = cur
                cur, name = stack.pop()
                cur.append(done if name is None else Typed((name, done)))
            elif c != ",":
                cur.append(None)
            continue
        if pending is not None:
            raise ValueError(f"{pending} without brackets")
        if kind == 1:
            cur.append(Ref(m.group(1)))
        elif kind == 2:
            cur.append(m.group(2).replace("''", "'"))
        elif kind == 3:
            cur.append(Enum(m.group(3).upper()))
        elif kind == 4:
            text = m.group(4)
            cur.append(float(text) if "." in text or "E" in text or "e" in text else int(text))
        elif kind == 5:
            pending = m.group(5).upper()
        else:
            cur.append(m.group(7))
    if stack or pending is not None or pos < end and body[pos:].strip():
        raise ValueError("a bracket never closes")
    if len(cur) == 1 and isinstance(cur[0], Typed):
        return [cur[0]]
    if len(cur) == 1 and isinstance(cur[0], list) and cur[0] and all(isinstance(p, Typed) for p in cur[0]):
        return cur[0]
    raise ValueError("not an entity")


class File:
    """The instances of a STEP file, by number; by_name lists the simple ones of each entity."""

    def __init__(self, data: bytes):
        text = data.decode("latin-1")
        if "ISO-10303-21" not in text[:2000]:
            raise ValueError("it doesn't start with ISO-10303-21")
        if "/*" in text:
            text = _COMMENT.sub(lambda m: m.group(0) if m.group(0)[0] == "'" else " ", text)
        head = text.find("HEADER")
        start = _DATA.search(text, text.find("ENDSEC", head) if head >= 0 else 0)
        if start is None:
            raise ValueError("it has no DATA section")
        schema = re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']*)'", text[:start.start()])
        self.schema = schema.group(1) if schema else ""
        stop = text.rfind("ENDSEC")
        pieces = text[start.end():stop if stop > start.end() else len(text)].split(";")
        self.raw: dict[int, str] = {}
        self.by_name: dict[str, list[int]] = {}
        self._complex: list[int] = []
        self._parsed: dict[int, Instance] = {}
        self._parts: dict[str, list[int]] | None = None
        i, n = 0, len(pieces)
        while i < n:
            piece = pieces[i]
            i += 1
            if piece.count("'") % 2:  # a semicolon inside a string: the instance runs on
                more = [piece]
                while i < n:
                    more.append(pieces[i])
                    i += 1
                    if more[-1].count("'") % 2:
                        break
                piece = ";".join(more)
            m = _HEAD.match(piece)
            if m is None:
                continue
            ref = int(m.group(1))
            self.raw[ref] = piece
            name = _NAME.match(piece, m.end())
            if name is None:
                self._complex.append(ref)
            else:
                self.by_name.setdefault(name.group(1).upper(), []).append(ref)

    def __getitem__(self, ref) -> Instance:
        got = self._parsed.get(ref)
        if got is None:
            if not isinstance(ref, int) or ref not in self.raw:
                raise KeyError(f"#{ref} is not in the file" if isinstance(ref, int) else f"{ref!r} where a reference belongs")
            piece = self.raw[ref]
            try:
                got = Instance(ref, parse_values(piece[_HEAD.match(piece).end():]))
            except ValueError as e:
                raise ValueError(f"#{ref}: {e}") from None
            self._parsed[ref] = got
        return got

    def named(self, *names: str) -> list[int]:
        """Every instance that is one of these entities, simple or as a part of a complex one."""
        if self._parts is None:
            self._parts = {}
            for ref in self._complex:
                try:
                    for part in self[ref].parts:
                        self._parts.setdefault(part, []).append(ref)
                except ValueError:
                    continue  # unreadable: an error only if something uses it
        out = []
        for name in names:
            out += self.by_name.get(name, [])
            out += self._parts.get(name, [])
        return out
