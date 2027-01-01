"""IGES (.igs, .iges: the fixed 80-column text form) -> Scene: the trimmed surfaces of an IGES
file, as triangle meshes.

An IGES file is lines of 80 columns in five sections, told apart by a letter in column 73: a
start section of free text (S), a global section (G) with the two delimiters, the unit and the
finest length the sender meant, a directory (D) with two lines for every entity (its type and
form, where its parameters are, its transformation matrix, colour and status), the parameters
themselves (P), and one closing line (T). Written from the published specification, IGES 5.3, and
from what gmsh makes of hand-written files, and nothing else.

Most files hold their faces as separate trimmed surfaces (entity 144), with no record of which
faces share an edge. To make a closed mesh of them this reader finds the shared edges itself:
the ends of all boundary curves that lie within the file's tolerance of each other become one
corner (and so do the end of one piece of a boundary and the start of the next, which the file
says are one place), two boundary curves between the same two corners that run along the same
path within that tolerance become one edge, and that edge is cut into points once, for both
faces. Faces joined by such edges are one mesh, made by the mesher STEP and BREP files go to
(stepmesh.py), turned so that all its triangles face the same way, out of the solid when it is
closed. An edge that no other face runs along stays free, and its mesh stays open there: nothing
is closed by moving points further than the tolerance. report() says how many edges were shared
and how many stayed free.

An edge that no partner was found for may run along two or more edges of the face next door,
which has it in pieces: it is cut at the corners of the other free edges that lie on it, within
the same tolerance, and the pieces look for partners again.

A hole whose edge the file gives rightly for one of its two faces and wrongly for the other (the same
curve, turned within the plane) takes the right one, the one that lies on both surfaces, for both.

A boundary may be given as curves in space, as curves in its surface's parameters, or both. With
both, the one the file prefers is used (the curves in space when it has no preference) unless
that one is at fault and the other is not; report() counts the boundaries whose two forms are
not in one place. A face on a rational B-spline surface that closes on itself or runs into a
point is laid out in the file's own parameters: each point cut from its edges in space is put
where its curve in the parameters has it.

Solids with topology (186, with their shells, faces, loops and edge and vertex lists) say which
faces share an edge, so nothing is looked for: each is one mesh, turned out of the solid when it
is closed, its voids the other way, and turned the way the file's flags say when it is open.
Bounded surfaces (143, 141) are loose faces like trimmed ones. A subfigure (308) is made once and
shown by a node at each place an instance (408) puts it. A name property (406 form 15), else the
entity's label, names a mesh.

Read: lines, circular and conic arcs (anywhere in their plane), lines of points, parametric and
rational B-spline curves, offset curves and curves made of those; planes, surfaces of revolution,
tabulated cylinders, ruled surfaces, rational B-spline surfaces, parametric spline surfaces,
offset surfaces and the analytic surfaces 190 to 198, as the surface of a face; transformation
matrices, mirroring ones too; colours. Refused by name: a surface that stands by itself, an
offset curve whose distance another curve gives, an offset surface with a matrix of its own.
Levels are not kept (the scene has no place for them), and the entities of a group (402) are read
each by itself. Entities marked as not shown, as parts of other entities, or as notes and
definitions are not drawn; curves and points by themselves are left out.

Lengths are in the unit the global section names (model scale applied); the file's Z-up frame is
turned into the scene's Y-up. How fine each mesh is goes by its own size. What this reader
doesn't know is refused by name, never skipped.
"""

from __future__ import annotations

import itertools
import math
import os

import numpy as np

from .blendcurve import _area, _inside
from .scene import (
    DAMAGED,
    MAX_NODES,
    Budget,
    Material,
    Mesh,
    MeshportError,
    Node,
    Scene,
)
from .step import DETAIL, GAP, MAX_POINTS, MAX_TRIANGLES
from .stepgeom import (
    CLOSE,
    MAX_DEGREE,
    MAX_EDGE_POINTS,
    TWO_PI,
    BSplineCurve,
    BSplineSurface,
    Cone,
    Cylinder,
    Extrusion,
    Offset,
    Plane,
    Quality,
    Revolution,
    Sphere,
    Surface,
    Torus,
    frame,
    nearest_param,
    refine_params,
    unit,
)
from .stepmesh import _ONWARD, CHUNK, Mesher, _edge_pairs, _Flat, _Stereo

MAX_DEPTH = 32            # curves made of curves, matrices that have matrices
MAX_FACES = 2_000_000     # faces one file may place
MAX_SWEPT = 128           # pieces of a curve that is swept or turned into a surface
MAX_CUT_WORK = 20_000_000  # corners looked at when free edges are cut where others end on them
MAX_MISDRAWN = 400  # free edges closed on themselves, up to which a wrongly drawn hole is looked for
MISDRAWN = 0.01  # how far such a hole may differ from the right one: in length, area and place, as a share
MAX_PATCHES = 250_000     # patches of one parametric spline surface
AGREE = 1e-3              # of a boundary's size: its two forms may be this far apart and still be the same boundary
NOWHERE_NEAR = 0.05       # of a boundary's size: a curve in space this far off its surface is not that surface's boundary
TOLERANCE = 1e-6          # of a model's size: ends and edges this close are one, when the file names nothing coarser
MAX_TOLERANCE = 1e-4      # of a model's size: the coarsest tolerance a file is believed to mean
_UP = np.array([[1.0, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])  # CAD's Z up -> the scene's Y up
_MM = {1: 25.4, 2: 1.0, 4: 304.8, 5: 1_609_344.0, 6: 1000.0, 7: 1_000_000.0, 8: 0.0254, 9: 0.001, 10: 10.0, 11: 0.0000254}
_UNIT_NAMES = {"IN": 1, "INCH": 1, "MM": 2, "FT": 4, "MI": 5, "M": 6, "KM": 7, "MIL": 8, "UM": 9, "CM": 10, "UIN": 11}
_COLOURS = {1: (0.0, 0.0, 0.0), 2: (1.0, 0.0, 0.0), 3: (0.0, 1.0, 0.0), 4: (0.0, 0.0, 1.0), 5: (1.0, 1.0, 0.0),
            6: (1.0, 0.0, 1.0), 7: (0.0, 1.0, 1.0), 8: (1.0, 1.0, 1.0)}
_COLOUR_NAMES = {1: "black", 2: "red", 3: "green", 4: "blue", 5: "yellow", 6: "magenta", 7: "cyan", 8: "white"}
_ENTITIES = {
    100: "a circular arc", 102: "a composite curve", 104: "a conic arc", 106: "a line of points", 108: "a plane",
    110: "a line", 112: "a parametric spline curve", 114: "a parametric spline surface", 116: "a point",
    118: "a ruled surface", 120: "a surface of revolution", 122: "a tabulated cylinder", 123: "a direction",
    124: "a transformation matrix", 126: "a rational B-spline curve", 128: "a rational B-spline surface",
    130: "an offset curve", 140: "an offset surface", 141: "a boundary", 142: "a curve on a surface",
    143: "a bounded surface", 144: "a trimmed surface", 186: "a solid with topology", 190: "a plane surface",
    192: "a right circular cylindrical surface", 194: "a right circular conical surface", 196: "a spherical surface",
    198: "a toroidal surface", 308: "a subfigure definition", 314: "a colour definition", 402: "a group",
    406: "a property", 408: "a subfigure instance", 502: "a vertex list", 504: "an edge list", 508: "a loop",
    510: "a face", 514: "a shell",
}
_FACES = (143, 144, 186, 408, 510, 514)  # what is shown as faces, solids or placed subfigures
_ALONE = (108, 114, 118, 120, 122, 128, 140, 190, 192, 194, 196, 198)  # surfaces: read as the surface of a trimmed one only
_FRACTIONS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])  # where along an edge it is looked at to tell it from another
OUTLINE = 32              # points of each piece of a boundary in its surface's parameters, where one side of it is chosen
SIDE_ROWS = 16            # places looked at for a sphere's face's side: this many rows of its parameters, twice as many across


def _unread(what: str) -> MeshportError:
    return MeshportError(f"This IGES file has {what}, which meshport doesn't read")


def _called(kind: int) -> str:
    return f"{_ENTITIES.get(kind, 'an entity')} (entity {kind})"


def detect(data: bytes) -> bool:
    """Whether these are the first bytes of an IGES file: a first line that says in columns 73 to 80
    that it is line 1 of the start section (or of the flag section the other two forms begin with)."""
    line = data[:80]
    return len(line) == 80 and line[72:73] in (b"S", b"C", b"B") and line[73:80].strip().lstrip(b"0") == b"1"


def read(data: bytes, base_dir: str | os.PathLike | None = None, detail: str = "normal") -> Scene:
    if detail not in DETAIL:
        raise MeshportError(f"Detail is one of {', '.join(DETAIL)}, not {detail!r}")
    try:
        with np.errstate(all="ignore"):
            return _Reader(data, detail).scene()
    except DAMAGED as e:
        raise MeshportError(f"This IGES file is damaged ({type(e).__name__}: {e})") from e


def report(data: bytes) -> dict:
    """What closing the loose faces of a file came to, without making any triangles: for every mesh
    the file would give, how many faces it has, how many edges two of them share and how many stayed
    free (0 free: closed), and the tolerance, in the file's unit, within which ends and edges were
    taken as one; and how many boundaries the file gives both as curves in space and as curves in
    their surface's parameters, and how many of those are not in one place."""
    try:
        with np.errstate(all="ignore"):
            reader = _Reader(data, "normal")
            reader.scene(mesh=False)
            return {"unit_mm": reader.unit, "meshes": reader.sewn, "boundaries_given_twice": reader.both,
                    "of_those_not_in_one_place": reader.differ}
    except DAMAGED as e:
        raise MeshportError(f"This IGES file is damaged ({type(e).__name__}: {e})") from e


# ---- the file: lines, sections, the directory, the parameters of an entity

class _Text(str):
    """A string field (written with its length and an H before it), told apart from a number."""


def _tokens(text: str, pd: str, rd: str, at: int = 0) -> list:
    """The fields of one record, from at up to its record delimiter; strings as _Text."""
    out, n = [], len(text)
    while True:
        while at < n and text[at] == " ":
            at += 1
        j = at
        while j < n and text[j].isdigit():
            j += 1
        if at < j < n and text[j] == "H":
            count = int(text[at:j])
            if j + 1 + count > n:
                raise ValueError("a string longer than its record")
            out.append(_Text(text[j + 1:j + 1 + count]))
            at = j + 1 + count
            while at < n and text[at] == " ":
                at += 1
        else:
            ends = [k for k in (text.find(pd, at), text.find(rd, at)) if k >= 0]
            j = min(ends) if ends else n
            out.append(text[at:j].strip())
            at = j
        if at >= n:
            raise ValueError("a record without its end")
        if text[at] == rd:
            return out
        if text[at] != pd:
            raise ValueError("a string with more after it")
        at += 1


def _int(field) -> int:
    if isinstance(field, _Text):
        raise TypeError("a string where a number belongs")
    if not field:
        return 0
    try:
        return int(field)
    except ValueError:
        value = float(field.replace("D", "E").replace("d", "e"))
        if value != int(value):
            raise ValueError(f"{field!r} where a whole number belongs") from None
        return int(value)


def _real(field) -> float:
    if isinstance(field, _Text):
        raise TypeError("a string where a number belongs")
    value = float(field.replace("D", "E").replace("d", "e")) if field else 0.0
    if not math.isfinite(value):
        raise ValueError("a number without a value")
    return value


class _File:
    def __init__(self, data: bytes):
        text = data.decode("latin-1")
        if "\n" not in text[:162] and "\r" not in text[:162] and len(text) >= 160:  # no line ends at all: 80 columns each
            lines = [text[i:i + 80] for i in range(0, len(text), 80)]
        else:
            lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        first = lines[0] if lines else ""
        if first[72:73] == "C":
            raise _unread("the compressed form of IGES")
        if first[72:73] == "B" or (first[:1] == "B" and first[72:73] != "S"):
            raise _unread("the binary form of IGES")
        if first[72:73] != "S":
            raise MeshportError("This is not an IGES file: its first line is not the first of a start section")
        parts: dict = {"S": [], "G": [], "D": [], "P": [], "T": []}
        order, last = "SGDPT", 0
        for line in lines:
            letter = line[72:73]
            where = order.find(letter) if letter else -1
            if where < 0:
                if line.strip():
                    raise ValueError("a line that belongs to no section")
                continue
            if where < last:
                raise ValueError("sections out of order")
            last = where
            parts[letter].append(line)
        if not parts["G"] or not parts["T"]:
            raise ValueError("it ends before its last section" if parts["G"] else "no global section")
        self._globals("".join(line[:72].ljust(72) for line in parts["G"]))
        d = parts["D"]
        if len(d) % 2:
            raise ValueError("half a directory entry")
        self.count = n = len(d) // 2
        self.kind = [0] * n
        self.pd, self.lines, self.matrix, self.level = [0] * n, [0] * n, [0] * n, [0] * n
        self.colour, self.form, self.status, self.label = [0] * n, [0] * n, [""] * n, [""] * n

        def num(s: str) -> int:
            s = s.strip()
            return int(s) if s else 0

        for i in range(n):
            a, b = d[2 * i], d[2 * i + 1]
            self.kind[i], self.pd[i], self.level[i], self.matrix[i] = num(a[0:8]), num(a[8:16]), num(a[32:40]), num(a[48:56])
            self.status[i] = a[64:72].replace(" ", "0").ljust(8, "0")
            self.colour[i], self.lines[i], self.form[i], self.label[i] = num(b[16:24]), num(b[24:32]), num(b[32:40]), b[56:64].strip()
        self.p = parts["P"]

    def _globals(self, text: str) -> None:
        text = text.lstrip()
        pd, rd, at = ",", ";", 0
        if text[:2] == "1H":
            pd, at = text[2:3], 3
        if text[at:at + 1] != pd or not pd:
            raise ValueError("a global section that doesn't begin with its delimiters")
        at += 1
        if text[at:at + 2] == "1H":
            rd, at = text[at + 2:at + 3], at + 3
        if text[at:at + 1] != pd or not rd:
            raise ValueError("a global section that doesn't begin with its delimiters")
        if pd == rd or any(c in " 0123456789+-.DEH" or ord(c) < 32 for c in pd + rd):
            raise ValueError("delimiters that can't be told from the fields")
        self.pd_char, self.rd_char = pd, rd
        g = ["", "", *_tokens(text, pd, rd, at + 1)]
        g += [""] * (26 - len(g))
        self.scale = _real(g[12]) if g[12] else 1.0
        flag = _int(g[13]) or 1
        if flag == 3:
            name = str(g[14]).strip().upper()
            if name not in _UNIT_NAMES:
                raise _unread(f"lengths in a unit it calls {str(g[14])[:40]!r}")
            flag = _UNIT_NAMES[name]
        if flag not in _MM:
            raise ValueError(f"units flag {flag}")
        if not (self.scale > 0 and math.isfinite(self.scale)):
            raise ValueError("a model scale that is not above zero")
        self.unit_mm = _MM[flag]
        self.resolution = abs(_real(g[18])) if g[18] else 0.0

    def at(self, pointer: int) -> int:
        """The place in the directory of the entity a pointer names (its first line's number)."""
        if pointer < 1 or pointer > 2 * self.count or pointer % 2 == 0:
            raise ValueError(f"there is no entity {pointer}")
        return (pointer - 1) // 2

    def fields(self, i: int) -> list:
        """The parameters of entity i after its type number, as written."""
        start, count = self.pd[i] - 1, max(self.lines[i], 1)
        if start < 0 or start >= len(self.p):
            raise ValueError(f"entity {2 * i + 1} has no parameters")
        own = self.p[start][64:72]
        end = start + count
        text = "".join(line[:64].ljust(64) for line in self.p[start:end])
        rd = self.rd_char
        while rd not in text and end < len(self.p) and self.p[end][64:72] == own and end - start < 4_000_000:
            text += self.p[end][:64].ljust(64)  # (more lines than its directory entry counts)
            end += 1
        if "H" in text:
            out = _tokens(text, self.pd_char, rd)
        else:
            stop = text.find(rd)
            if stop < 0:
                raise ValueError(f"entity {2 * i + 1} has parameters without an end")
            out = [f.strip() for f in text[:stop].split(self.pd_char)]
        if _int(out[0]) != self.kind[i]:
            raise ValueError(f"entity {2 * i + 1} has the parameters of another type")
        return out[1:]

    def reals(self, i: int) -> np.ndarray:
        """The parameters of entity i after its type number as numbers (an empty field is 0)."""
        fields = self.fields(i)
        if any(isinstance(f, _Text) for f in fields):
            raise ValueError(f"entity {2 * i + 1} has a string where a number belongs")
        out = np.array([f.replace("D", "E").replace("d", "e") if f else "0" for f in fields], np.float64)
        if not np.isfinite(out).all():
            raise ValueError(f"entity {2 * i + 1} has a number without a value")
        return out


# ---- curves

class _Curve:
    """A curve of the file, where the file puts it: evaluate(t) for lo <= t <= hi.

    kind: "line" (info: its two ends), "arc" (info: centre, the two directions its angle runs from
    and towards, radius), "points" (straight pieces between the parameters in marks) or "curve"
    (anything else; marks: parameters between which it is smooth)."""
    __slots__ = ("f", "hi", "info", "kind", "lo", "marks", "period", "seen", "spline")

    def __init__(self, f, lo: float, hi: float, kind: str = "curve", info=None, marks=None, spline=None):
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError(f"a curve that runs from {lo} to {hi}")
        self.f, self.lo, self.hi, self.kind, self.info, self.marks, self.spline = f, float(lo), float(hi), kind, info, marks, spline
        self.period = None
        self.seen: dict = {}  # points looked at more than once (they don't change): how many evenly from lo to hi -> points

    def _kept(self, key, t: np.ndarray) -> np.ndarray:
        got = self.seen.get(key)
        if got is None:
            got = self.seen[key] = self.f(t)
            got.flags.writeable = False
        return got

    def looked(self, count: int) -> np.ndarray:
        """count points evenly from the curve's start to its end, worked out once."""
        got = self.seen.get(count)
        return got if got is not None else self._kept(count, self.lo + (self.hi - self.lo) * np.linspace(0.0, 1.0, count))

    def evaluate(self, t):
        t = np.asarray(t, np.float64)
        if self.period:
            t = self.lo + np.mod(t - self.lo, self.period)
        return self.f(np.clip(t, self.lo, self.hi))

    def slope(self, t):
        t = np.asarray(t, np.float64)
        h = 1e-6 * (self.hi - self.lo)
        if self.period:
            return self.evaluate(t), (self.evaluate(t + h) - self.evaluate(t - h)) / (2 * h)
        a, b = np.clip(t - h, self.lo, self.hi), np.clip(t + h, self.lo, self.hi)
        return self.evaluate(t), (self.f(b) - self.f(a)) / (b - a)[:, None]

    def box(self):
        got = self.seen.get("box")
        return got if got is not None else self._kept("box", np.linspace(self.lo, self.hi, 33))

    def ends(self):
        got = self.seen.get("ends")
        return got if got is not None else self._kept("ends", np.array([self.lo, self.hi]))

    def closes(self) -> None:
        """Marks the curve as one that comes round to its start, when it does: a surface made by
        sweeping it then knows that it closes too."""
        pts = self.box()
        size = float(np.ptp(pts, axis=0).max()) or 1.0
        self.period = self.hi - self.lo if float(np.linalg.norm(pts[0] - pts[-1])) <= CLOSE * size else None

    def moved(self, r: np.ndarray, t: np.ndarray) -> _Curve:
        f = self.f
        kind, info, spline = self.kind, self.info, None
        if kind == "line":
            info = tuple(r @ p + t for p in info)
        elif kind == "arc":
            centre, x, y, radius = info
            x, y = r @ x, r @ y
            grow = float(np.linalg.norm(x))
            if abs(float(np.linalg.norm(y)) - grow) > 1e-9 * grow or abs(float(x @ y)) > 1e-9 * grow * grow:
                kind, info = "curve", None
            else:
                info = (r @ centre + t, x / grow, y / grow, radius * grow)
        if self.spline is not None:
            s = self.spline
            spline = BSplineCurve(s.p, s.points @ r.T + t, s.knots, s.cw[:, 3])
            return _Curve(lambda u: _spline_at(spline, u), self.lo, self.hi, kind, info, self.marks, spline)
        return _Curve(lambda u: f(u) @ r.T + t, self.lo, self.hi, kind, info, self.marks)

    def backwards(self) -> _Curve:
        """The same curve, run from its end to its start."""
        f, lo, hi = self.f, self.lo, self.hi
        info = (self.info[1], self.info[0]) if self.kind == "line" else self.info
        marks = None if self.marks is None else (lo + hi - self.marks)[::-1]
        return _Curve(lambda t: f(lo + hi - t), lo, hi, self.kind, info, marks)

    def part(self, lo: float, hi: float) -> _Curve:
        """The curve between two of its parameters."""
        info, marks = self.info, self.marks
        if self.kind == "line":
            info = tuple(self.f(np.array([lo, hi])))
        if marks is not None:
            marks = np.concatenate([[lo], marks[(marks > lo) & (marks < hi)], [hi]])
        return _Curve(self.f, lo, hi, self.kind, info, marks, self.spline)

    def points(self, q: Quality) -> np.ndarray:
        """The curve cut into points from its start to its end, close enough together for q."""
        lo, hi = self.lo, self.hi
        if self.kind == "line":
            ts = np.array([lo, hi])
        elif self.kind == "arc":
            n = max(math.ceil((hi - lo) / q.angle(self.info[3]) - 1e-9), 3 if hi - lo > 0.75 * TWO_PI else 1)
            ts = lo + (hi - lo) * np.arange(n + 1) / n
        elif self.kind == "points":
            ts = self.marks
        else:
            marks = np.linspace(lo, hi, 9) if self.marks is None else self.marks
            ts = refine_params(self.f, marks, q)
        if len(ts) > MAX_EDGE_POINTS + 1:
            raise ValueError("an edge of too many points")
        pts = self.f(ts)
        if not np.isfinite(pts).all():
            raise ValueError("a curve without a shape")
        return pts


def _check_knots(knots: np.ndarray, degree: int, count: int) -> None:
    if not (1 <= degree <= MAX_DEGREE and degree < count):
        raise ValueError("a B-spline with an impossible degree or point count")
    if len(knots) != count + degree + 1 or (np.diff(knots) < 0).any() or not knots[degree] < knots[count]:
        raise ValueError("B-spline knots out of order")


def _marks(knots: np.ndarray, degree: int, lo: float, hi: float) -> np.ndarray:
    """Parameters to begin cutting a spline at: its knots between lo and hi, and steps between them."""
    inner = np.unique(knots)
    near = 1e-9 * (hi - lo)
    marks = np.concatenate([[lo], inner[(inner > lo + near) & (inner < hi - near)], [hi]])
    steps = np.arange(max(degree, 2)) / max(degree, 2)
    return np.concatenate([(marks[:-1, None] + np.diff(marks)[:, None] * steps[None]).ravel(), [hi]])


def _turn(points: np.ndarray, origin: np.ndarray, z: np.ndarray, angle) -> np.ndarray:
    """points turned about the axis through origin along z, each by its own angle (the right-hand way)."""
    d = points - origin
    h = d @ z
    rad = d - h[:, None] * z
    angle = np.asarray(angle, np.float64)[:, None]
    return origin + h[:, None] * z + rad * np.cos(angle) + np.cross(z, rad) * np.sin(angle)


class _Ruled(Surface):
    """Straight lines between two curves: at (u, v) the point a share v of the way from the first
    curve at u to the second curve at u, u from 0 to 1 along both (each curve: shares -> points)."""
    wavy, kind, span = True, "ruled surface", (1.0, 1.0)

    def __init__(self, one, other):
        self.rails = (one, other)
        us = np.linspace(0.0, 1.0, 33)
        sides = [one(us), other(us)]
        self.corners = np.stack([np.concatenate(sides).min(0), np.concatenate(sides).max(0)])
        near = CLOSE * (float(np.ptp(self.corners, axis=0).max()) or 1.0)
        closes = all(float(np.linalg.norm(side[0] - side[-1])) <= near for side in sides)
        self.period = (1.0 if closes else None, None)
        self.poles = tuple((1, float(v), side[0].copy()) for v, side in enumerate(sides)
                           if float(np.linalg.norm(side - side[0], axis=1).max()) <= near)
        self._grid = None

    def evaluate(self, uv):
        uv = np.asarray(uv, np.float64)
        u = np.mod(uv[:, 0], 1.0) if self.period[0] else np.clip(uv[:, 0], 0.0, 1.0)
        v = np.clip(uv[:, 1:], 0.0, 1.0)
        return (1.0 - v) * self.rails[0](u) + v * self.rails[1](u)

    def inside(self, uv):
        uv[:, 1] = np.clip(uv[:, 1], 0.0, 1.0)
        if not self.period[0]:
            uv[:, 0] = np.clip(uv[:, 0], 0.0, 1.0)
        return uv

    def invert(self, p):
        p = np.asarray(p, np.float64)
        if self._grid is None:
            uv = np.stack(np.meshgrid(np.linspace(0.0, 1.0, 129), np.linspace(0.0, 1.0, 9), indexing="ij"), axis=-1).reshape(-1, 2)
            self._grid = uv, self.evaluate(uv)
        grid_uv, grid_pts = self._grid
        best = np.empty(len(p), np.int64)
        rows = max(1, 2_000_000 // len(grid_uv))
        for a in range(0, len(p), rows):
            d = p[a:a + rows, None, :] - grid_pts[None]
            best[a:a + rows] = np.einsum("ijk,ijk->ij", d, d).argmin(1)
        return self.foot(p, grid_uv[best], 12, np.array([1 / 128, 1 / 8]))

    def box(self):
        return self.corners


class _Spline(BSplineSurface):
    """A B-spline surface of the file whose points (and slopes) are worked out _LIFT_ROWS places at a
    time when more are asked for at once: each place by the same arithmetic as before, without the
    tables for all of them together (the mesher asks for 16,384 places at a time)."""

    def evaluate(self, uv, slopes=False):
        uv = np.asarray(uv, np.float64)
        if len(uv) <= _LIFT_ROWS:
            return super().evaluate(uv, slopes)
        lots = [super(_Spline, self).evaluate(uv[k:k + _LIFT_ROWS], slopes) for k in range(0, len(uv), _LIFT_ROWS)]
        return tuple(np.concatenate(part) for part in zip(*lots)) if slopes else np.concatenate(lots)


class _Surface:
    """A surface of the file: geom is what the mesher takes; at (when the specification gives the
    surface parameters) gives the point at (u, v), and domain is (u0, u1, v0, v1), the whole of it.
    own: the file's parameters are the ones geom itself goes by. turns: for each parameter that is an
    angle (a circle's, or a turn about an axis), the whole turn (else 0): a file may count such an
    angle from another start, a whole turn away from the domain."""
    __slots__ = ("at", "domain", "geom", "own", "turns")

    def __init__(self, geom, at=None, domain=None, own: bool = False, turns=(0.0, 0.0)):
        self.geom, self.at, self.domain, self.own, self.turns = geom, at, domain, own, turns


class _Edge:
    """One piece of one face's boundary. After sewing: same is the edge that stands for all that run
    along it (itself, when it is the first), and turned whether this one runs against that one.
    flat: the curves in the face's surface's parameters that the edge runs along, where the file
    gives them and the face is laid out by them."""
    __slots__ = ("a", "b", "curve", "face", "flat", "looks", "same", "turned", "va", "vb")

    def __init__(self, curve: _Curve, face: int):
        self.curve, self.face = curve, face
        self.looks = curve.looked(len(_FRACTIONS))
        if not np.isfinite(self.looks).all():
            raise ValueError("a curve without a shape")
        self.a, self.b = self.looks[0], self.looks[-1]
        self.same, self.turned, self.va, self.vb = None, False, -1, -1
        self.flat = None


class _Face:
    __slots__ = ("colour", "entity", "flip", "loops", "loose", "name", "outline", "same", "surface")

    def __init__(self, surface: _Surface, entity: int, colour, name: str):
        self.surface, self.entity, self.colour, self.name = surface, entity, colour, name
        self.outline = None  # the outer boundary in the surface's parameters, where the file gives it and it is needed (on a sphere)
        self.loops: list = []  # each a list of (edge number, whether the loop runs the way the edge does)
        self.loose: list = []  # corners that are a bound by themselves (the tip of a cone, in a solid with topology)
        # in a solid with topology: whether the face's loops run with the face on their left as the mesher's
        # surface looks (else that is found out, where it matters), and whether its triangles are turned over
        self.same, self.flip = None, False

    def by_parameters(self) -> bool:
        """Whether the face is laid out by its boundary as the file gives it in the surface's own
        parameters: on a surface that closes on itself or runs into a point, where the same place on
        the solid is more than one place in the parameters, and only the file says which is meant."""
        s = self.surface
        return s.own and s.at is not None and (any(s.geom.period) or bool(s.geom.poles))


class _Body:
    """The faces of one solid with topology, with its edges and corners as the file numbers them:
    corner_ids and edge_ids give, for (the list an entry is in, its number there), the number here."""
    __slots__ = ("corner_ids", "corners", "edge_ids", "edges", "faces", "flats")

    def __init__(self):
        self.faces, self.edges = [], []
        self.corners, self.corner_ids, self.edge_ids, self.flats = {}, {}, {}, {}


# ---- the reader

class _Reader:
    def __init__(self, data: bytes, detail: str):
        self.file = _File(data)
        self.share, self.steps = DETAIL[detail]
        self.gap = GAP[detail]
        self.unit = self.file.unit_mm / self.file.scale  # millimetres to one length of the file
        self.budget = Budget(MAX_POINTS, f"This IGES file makes too much geometry (over {MAX_POINTS:,} points); it may be "
                                         "damaged or made to stall the reader")
        self.placed = Budget(MAX_FACES, f"This IGES file places too many faces (over {MAX_FACES:,}); it may be damaged")
        self.curves: dict = {}
        self.surfaces: dict = {}
        self.matrices: dict = {}
        self.sewn: list = []
        self.both = self.differ = 0  # boundaries given both in space and in their surface's parameters; of those, not in one place
        self.nodes = Budget(MAX_NODES, f"This IGES file places too many parts (over {MAX_NODES:,}); it may be damaged")
        self.meshing = True
        self.found = self.count = self.parts = 0  # faces found; meshes and placed subfigures named by number
        self.corners: dict = {}
        self.defined: dict = {}  # subfigure definition -> (the nodes of what it holds, its name, its matrix)
        self.lists: dict = {}    # vertex list -> its points; edge list -> its rows
        self.agrees: dict = {}
        self.used = None
        self.making: set = set()  # surfaces being made (one may be made of another)

    # ---- placements

    def _matrix(self, i: int, depth: int = 0):
        """The (rotation, shift) entity i is placed by, or None: its directory entry's matrix, and that
        matrix's own matrix after it."""
        pointer = self.file.matrix[i]
        if not pointer:
            return None
        if depth > MAX_DEPTH:
            raise ValueError("matrices that place each other without end")
        m = self.file.at(pointer)
        got = self.matrices.get(m)
        if got is None:
            if self.file.kind[m] != 124:
                raise ValueError(f"entity {pointer} is used as a transformation matrix and is {_called(self.file.kind[m])}")
            if self.file.form[m] not in (0, 1):
                raise _unread(f"a transformation matrix of form {self.file.form[m]}")
            v = self.file.reals(m)
            if len(v) < 12:
                raise ValueError("a transformation matrix of fewer than twelve numbers")
            rows = v[:12].reshape(3, 4)
            r, t = rows[:, :3].copy(), rows[:, 3].copy()
            if abs(float(np.linalg.det(r))) < 1e-12:
                raise ValueError("a transformation matrix that flattens what it places")
            outer = self._matrix(m, depth + 1)
            if outer is not None:
                r, t = outer[0] @ r, outer[0] @ t + outer[1]
            got = self.matrices[m] = (r, t)
        return got

    # ---- curves

    def _pieces(self, pointer: int, depth: int = 0) -> list:
        """The curve an entity stands for, as the simple curves it is made of, in order."""
        i = self.file.at(pointer)
        got = self.curves.get(i)
        if got is not None:
            return got
        if depth > MAX_DEPTH:
            raise ValueError("curves made of each other without end")
        kind = self.file.kind[i]
        if kind == 102:
            f = self.file.fields(i)
            count = _int(f[0])
            if count < 1 or count > len(f) - 1:
                raise ValueError("a composite curve that lists more curves than it has")
            got = [piece for p in f[1:1 + count] for piece in self._pieces(_int(p), depth + 1)]
        else:
            make = getattr(self, f"_curve_{kind}", None)
            if make is None:
                raise ValueError(f"entity {pointer} is used as a curve and is {_called(kind)}")
            got = make(i, self.file.reals(i))
            got = got if isinstance(got, list) else [got]
        placement = self._matrix(i)
        if placement is not None:
            got = [c.moved(*placement) for c in got]
        self.curves[i] = got
        return got

    def _curve(self, pointer: int) -> _Curve:
        """The curve an entity stands for as one curve, its pieces' parameters one after the other."""
        pieces = self._pieces(pointer)
        if len(pieces) == 1:
            return pieces[0]
        starts = np.concatenate([[0.0], np.cumsum([c.hi - c.lo for c in pieces])])

        def f(t):
            k = np.clip(np.searchsorted(starts, t, side="right") - 1, 0, len(pieces) - 1)
            out = np.empty((len(t), 3))
            for j in np.unique(k):
                rows = k == j
                out[rows] = pieces[j].f(np.clip(pieces[j].lo + t[rows] - starts[j], pieces[j].lo, pieces[j].hi))
            return out

        marks = np.concatenate([starts[j] + np.linspace(0.0, c.hi - c.lo, 9)[:-1] for j, c in enumerate(pieces)] + [starts[-1:]])
        return _Curve(f, 0.0, float(starts[-1]), marks=marks)

    def _curve_110(self, i: int, v: np.ndarray) -> _Curve:
        if len(v) < 6:
            raise ValueError("a line without its two ends")
        a, b = v[:3].copy(), v[3:6].copy()
        return _Curve(lambda t: a + t[:, None] * (b - a), 0.0, 1.0, "line", (a, b))

    def _curve_100(self, i: int, v: np.ndarray) -> _Curve:
        if len(v) < 7:
            raise ValueError("a circular arc of fewer than seven numbers")
        centre = np.array([v[1], v[2], v[0]])
        radius = math.hypot(v[3] - v[1], v[4] - v[2])
        if not radius > 0:
            raise ValueError("a circular arc without radius")
        lo = math.atan2(v[4] - v[2], v[3] - v[1])
        hi = math.atan2(v[6] - v[2], v[5] - v[1])
        if math.hypot(v[5] - v[3], v[6] - v[4]) <= 1e-9 * radius:
            hi = lo + TWO_PI  # it ends where it starts: the whole circle
        elif hi <= lo:
            hi += TWO_PI
        x, y = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
        return _Curve(lambda t: centre + radius * (np.cos(t)[:, None] * x + np.sin(t)[:, None] * y), lo, hi, "arc", (centre, x, y, radius))

    def _curve_104(self, i: int, v: np.ndarray) -> _Curve:
        if len(v) < 11:
            raise ValueError("a conic arc of fewer than eleven numbers")
        a, b, c, d, e, f, z, x1, y1, x2, y2 = v[:11]
        big = max(abs(a), abs(b), abs(c), 1e-300)
        turn, shift = np.eye(2), np.zeros(2)
        central = a * c != 0 and abs(d) <= 1e-9 * big and abs(e) <= 1e-9 * big
        tipped = (a != 0 and c == 0 and e != 0 and abs(d) <= 1e-9 * abs(e) and abs(f) <= 1e-9 * abs(e)) \
            or (c != 0 and a == 0 and d != 0 and abs(e) <= 1e-9 * abs(d) and abs(f) <= 1e-9 * abs(d))
        if abs(b) > 1e-9 * big or not (central or tipped):
            # Not in the standard position (which the specification asks for, and not every sender keeps
            # to): the same conic is one in the standard position, turned and shifted in its plane. Its
            # axes are the directions in which its second-degree part has no mixed term.
            lam, turn = np.linalg.eigh(np.array([[a, b / 2], [b / 2, c]]))
            if abs(lam[0]) < abs(lam[1]) * 1e-9:  # (a parabola: its squared term along the first axis)
                lam, turn = lam[::-1], turn[:, ::-1]
            if np.linalg.det(turn) < 0:
                turn = turn * np.array([1.0, -1.0])
            lin = turn.T @ np.array([d, e])
            if not abs(lam[0]) > 0:
                raise _unread("a conic arc that is a straight line")
            if abs(lam[1]) > 1e-9 * abs(lam[0]):
                shift = np.array([-lin[0] / (2 * lam[0]), -lin[1] / (2 * lam[1])])
                a, b, c, d, e, f = lam[0], 0.0, lam[1], 0.0, 0.0, f - lin[0] ** 2 / (4 * lam[0]) - lin[1] ** 2 / (4 * lam[1])
            elif abs(lin[1]) > 0:
                shift = np.array([-lin[0] / (2 * lam[0]), -(f - lin[0] ** 2 / (4 * lam[0])) / lin[1]])
                a, b, c, d, e, f = lam[0], 0.0, 0.0, 0.0, lin[1], 0.0
            else:
                raise _unread("a conic arc that is two straight lines")
            (x1, y1), (x2, y2) = turn.T @ np.array([x1, y1]) - shift, turn.T @ np.array([x2, y2]) - shift
            big = max(abs(a), abs(c), 1e-300)
        moved = bool(shift.any()) or not np.array_equal(turn, np.eye(2))

        def lift(x, y):
            if moved:
                x, y = ((np.stack([x, y], axis=1) + shift) @ turn.T).T
            return np.stack([x, y, np.full(len(x), z)], axis=1)

        if a * c > 0:  # an ellipse about the origin: counter-clockwise from its start to its end
            if abs(d) > 1e-9 * big or abs(e) > 1e-9 * big or not f * a < 0:
                raise _unread("a conic arc that is not centred (not in the standard position)")
            p, q = math.sqrt(-f / a), math.sqrt(-f / c)
            lo, hi = math.atan2(y1 / q, x1 / p), math.atan2(y2 / q, x2 / p)
            if math.hypot(x2 - x1, y2 - y1) <= 1e-9 * max(p, q):
                hi = lo + TWO_PI
            elif hi <= lo:
                hi += TWO_PI
            if abs(p - q) <= 1e-12 * p:
                centre, x, y = lift(np.zeros(1), np.zeros(1))[0], np.array([*turn[:, 0], 0.0]), np.array([*turn[:, 1], 0.0])
                return _Curve(lambda t: lift(p * np.cos(t), q * np.sin(t)), lo, hi, "arc", (centre, x, y, p))
            return _Curve(lambda t: lift(p * np.cos(t), q * np.sin(t)), lo, hi, marks=np.linspace(lo, hi, max(9, math.ceil((hi - lo) * 4) + 1)))
        if a * c < 0:  # a hyperbola about the origin: the branch its start is on, from its start to its end
            if abs(d) > 1e-9 * big or abs(e) > 1e-9 * big or f == 0:
                raise _unread("a conic arc that is not centred (not in the standard position)")
            if f * a < 0:  # x^2 / p^2 - y^2 / q^2 = 1
                p, q, side = math.sqrt(-f / a), math.sqrt(f / c), 1.0 if x1 >= 0 else -1.0
                lo, hi = math.asinh(y1 / q), math.asinh(y2 / q)
                return _Curve(lambda t: lift(side * p * np.cosh(lo + t * (hi - lo)), q * np.sinh(lo + t * (hi - lo))), 0.0, 1.0)
            p, q, side = math.sqrt(-f / c), math.sqrt(f / a), 1.0 if y1 >= 0 else -1.0
            lo, hi = math.asinh(x1 / q), math.asinh(x2 / q)
            return _Curve(lambda t: lift(q * np.sinh(lo + t * (hi - lo)), side * p * np.cosh(lo + t * (hi - lo))), 0.0, 1.0)
        # a parabola with its tip at the origin
        if a != 0 and e != 0 and abs(d) <= 1e-9 * abs(e) and abs(f) <= 1e-9 * abs(e):
            k = -a / e
            return _Curve(lambda t: lift(x1 + t * (x2 - x1), k * (x1 + t * (x2 - x1)) ** 2), 0.0, 1.0)
        if c != 0 and d != 0 and abs(e) <= 1e-9 * abs(d) and abs(f) <= 1e-9 * abs(d):
            k = -c / d
            return _Curve(lambda t: lift(k * (y1 + t * (y2 - y1)) ** 2, y1 + t * (y2 - y1)), 0.0, 1.0)
        raise _unread("a conic arc that is neither an ellipse, a hyperbola nor a parabola in the standard position")

    def _curve_106(self, i: int, v: np.ndarray) -> list:
        form = self.file.form[i]
        if form not in (1, 2, 3, 11, 12, 13, 63):
            raise _unread(f"a line of points of form {form}")
        if len(v) < 2:
            raise ValueError("a line of points without points")
        width, count = {1: 2, 2: 3, 3: 6}.get(int(v[0]), 0), int(v[1])
        if not width or count < 2:
            raise ValueError("a line of points without points")
        if width == 2:
            if len(v) < 3 + 2 * count:
                raise ValueError("a line of points with fewer points than it counts")
            flat = v[3:3 + 2 * count].reshape(count, 2)
            pts = np.concatenate([flat, np.full((count, 1), v[2])], axis=1)
        else:
            if len(v) < 2 + width * count:
                raise ValueError("a line of points with fewer points than it counts")
            pts = v[2:2 + width * count].reshape(count, width)[:, :3].copy()
        keep = np.concatenate([[True], np.linalg.norm(np.diff(pts, axis=0), axis=1) > 0])
        pts = pts[keep]
        if len(pts) < 2:
            raise ValueError("a line of points that are all one point")
        # so many straight lines, each a piece of its own: a neighbour's edge along one of them is found
        return [self._curve_110(i, np.concatenate([a, b])) for a, b in itertools.pairwise(pts)]

    def _curve_112(self, i: int, v: np.ndarray) -> _Curve:
        if len(v) < 4:
            raise ValueError("a parametric spline curve without its counts")
        n = int(v[3])
        if n < 1 or len(v) < 4 + (n + 1) + 12 * n:
            raise ValueError("a parametric spline curve with fewer pieces than it counts")
        breaks = v[4:5 + n].copy()
        if (np.diff(breaks) <= 0).any():
            raise ValueError("a parametric spline curve whose pieces are out of order")
        coeff = v[5 + n:5 + n + 12 * n].reshape(n, 3, 4)  # piece, coordinate, power

        def f(t):
            k = np.clip(np.searchsorted(breaks, t, side="right") - 1, 0, n - 1)
            s = (t - breaks[k])[:, None]
            c = coeff[k]
            return c[:, :, 0] + s * (c[:, :, 1] + s * (c[:, :, 2] + s * c[:, :, 3]))

        marks = np.concatenate([breaks[j] + (breaks[j + 1] - breaks[j]) * np.arange(4) / 4 for j in range(n)] + [breaks[-1:]])
        return _Curve(f, float(breaks[0]), float(breaks[-1]), marks=marks)

    def _curve_130(self, i: int, v: np.ndarray) -> _Curve:
        """A curve a distance off another in its plane: at each place the other curve's point, moved
        along (the plane's normal crossed with the curve's direction there)."""
        if len(v) < 14:
            raise ValueError("an offset curve of fewer than fourteen numbers")
        base = self._curve(int(v[0]))
        how, by_length = int(v[1]), int(v[4]) == 1
        if how not in (1, 2):
            raise _unread("an offset curve whose distance is given by another curve")
        d1, at1, d2, at2 = (float(x) for x in v[5:9])
        if how == 2 and at1 == at2:
            raise ValueError("an offset curve whose distance changes over no length")
        normal = unit(v[9:12])
        lo, hi = max(float(v[12]), base.lo), min(float(v[13]), base.hi)
        if not lo < hi:
            lo, hi = base.lo, base.hi
        ts = np.linspace(lo, hi, 513)
        run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(base.f(ts), axis=0), axis=1))])

        def f(t):
            point, slope = base.slope(t)
            along = slope / np.maximum(np.linalg.norm(slope, axis=1), 1e-300)[:, None]
            far = np.full(len(t), d1)
            if how == 2:  # from one distance to another, evenly along the curve's length or along its parameter
                far = d1 + (d2 - d1) * ((np.interp(t, ts, run) if by_length else t) - at1) / (at2 - at1)
            return point + far[:, None] * np.cross(normal, along)

        return _Curve(f, lo, hi, marks=np.linspace(lo, hi, 33))

    def _curve_126(self, i: int, v: np.ndarray) -> _Curve:
        if len(v) < 6:
            raise ValueError("a B-spline curve without its counts")
        count, degree = int(v[0]) + 1, int(v[1])
        if count < 2 or degree < 1 or len(v) < 6 + (count + degree + 1) + 4 * count + 2:
            raise ValueError("a B-spline curve with fewer numbers than it counts")
        at = 6
        knots = v[at:at + count + degree + 1].copy()
        at += count + degree + 1
        weights = v[at:at + count]
        at += count
        points = v[at:at + 3 * count].reshape(count, 3).copy()
        at += 3 * count
        _check_knots(knots, degree, count)
        if not (weights > 0).all():
            raise ValueError("a B-spline curve with a weight that is not above zero")
        spline = BSplineCurve(degree, points, knots, None if (weights == weights[0]).all() else weights.copy())
        lo, hi = max(float(v[at]), spline.lo), min(float(v[at + 1]), spline.hi)
        if not lo < hi:
            lo, hi = spline.lo, spline.hi
        return _Curve(lambda t: _spline_at(spline, t), lo, hi, marks=_marks(knots, degree, lo, hi), spline=spline)

    # ---- surfaces

    def _surface(self, pointer: int, depth: int = 0) -> _Surface:
        i = self.file.at(pointer)
        got = self.surfaces.get(i)
        if got is not None:
            return got
        if depth > MAX_DEPTH:
            raise ValueError("surfaces made of each other without end")
        kind = self.file.kind[i]
        make = getattr(self, f"_surface_{kind}", None)
        if make is None:
            raise ValueError(f"entity {pointer} is used as a surface and is {_called(kind)}")
        if i in self.making:
            raise ValueError("surfaces made of each other without end")
        self.making.add(i)
        got = self.surfaces[i] = make(i, self._matrix(i))
        self.making.discard(i)
        return got

    @staticmethod
    def _placed(placement, points: np.ndarray) -> np.ndarray:
        return points if placement is None else points @ placement[0].T + placement[1]

    def _surface_108(self, i: int, placement) -> _Surface:
        v = self.file.reals(i)
        if len(v) < 4:
            raise ValueError("a plane of fewer than four numbers")
        normal = v[:3]
        len2 = float(normal @ normal)
        if not len2 > 0:
            raise ValueError("a plane without a direction")
        origin = normal * v[3] / len2
        if placement is not None:
            origin, normal = placement[0] @ origin + placement[1], np.linalg.inv(placement[0]).T @ normal
        return _Surface(Plane(frame(origin, normal)))

    def _surface_128(self, i: int, placement) -> _Surface:
        v = self.file.reals(i)
        if len(v) < 9:
            raise ValueError("a B-spline surface without its counts")
        nu, nv, pu, pv = int(v[0]) + 1, int(v[1]) + 1, int(v[2]), int(v[3])
        if nu < 2 or nv < 2 or pu < 1 or pv < 1 or len(v) < 9 + (nu + pu + 1) + (nv + pv + 1) + 4 * nu * nv + 4:
            raise ValueError("a B-spline surface with fewer numbers than it counts")
        at = 9
        ku = v[at:at + nu + pu + 1].copy()
        at += nu + pu + 1
        kv = v[at:at + nv + pv + 1].copy()
        at += nv + pv + 1
        weights = v[at:at + nu * nv].reshape(nv, nu).T
        at += nu * nv
        points = self._placed(placement, v[at:at + 3 * nu * nv].reshape(-1, 3)).reshape(nv, nu, 3).transpose(1, 0, 2)
        at += 3 * nu * nv
        _check_knots(ku, pu, nu)
        _check_knots(kv, pv, nv)
        if not (weights > 0).all():
            raise ValueError("a B-spline surface with a weight that is not above zero")
        geom = _Spline(pu, pv, points.copy(), ku, kv, None if (weights == weights[0, 0]).all() else weights.copy())
        if _straight(points, weights) and not _straight(points.transpose(1, 0, 2), weights.T) and _unbent(points):
            # Straight along its second parameter (a cylinder, a cone, a surface swept along a line, written
            # as a B-spline surface): the mesher lays such a face out as it does those, triangles from side
            # to side along the straight lines, which lie in the surface, instead of as many across them.
            geom.kind = "surface of linear extrusion"
        u0, u1, v0, v1 = (float(x) for x in v[at:at + 4])
        u0, u1, v0, v1 = max(u0, geom.lo[0]), min(u1, geom.hi[0]), max(v0, geom.lo[1]), min(v1, geom.hi[1])
        if not (u0 < u1 and v0 < v1):
            u0, v0, u1, v1 = (*geom.lo, *geom.hi)
        return _Surface(geom, lambda uv: _surface_at(geom, uv), (u0, u1, v0, v1), own=True)

    # the surfaces of solids with topology: a place (a point, 116), an axis and a direction to
    # measure angles from (directions, 123), and radii

    def _triple(self, pointer: int, kind: int, placement, direction: bool) -> np.ndarray:
        i = self.file.at(pointer)
        if self.file.kind[i] != kind:
            raise ValueError(f"entity {pointer} is used as {_ENTITIES[kind]} and is {_called(self.file.kind[i])}")
        v = self.file.reals(i)
        if len(v) < 3:
            raise ValueError(f"{_ENTITIES[kind]} of fewer than three numbers")
        p = v[:3].copy()
        for move in (self._matrix(i), placement):
            if move is not None:
                p = move[0] @ p if direction else move[0] @ p + move[1]
        return p

    def _frame(self, i: int, placement, place: int, axis: int | None, ref: int | None):
        """(origin, x, y, z) of an analytic surface: fields place, axis and ref of entity i point to its
        place, its axis and (when the surface is written with its parameters) where its angles start."""
        f = self.file.fields(i)
        if len(f) <= max(place, axis or 0):
            raise ValueError(f"{_ENTITIES[self.file.kind[i]]} with fewer fields than it needs")
        z = self._triple(_int(f[axis]), 123, placement, True) if axis is not None and _int(f[axis]) else None
        x = self._triple(_int(f[ref]), 123, placement, True) if ref is not None and len(f) > ref and _int(f[ref]) else None
        return frame(self._triple(_int(f[place]), 116, placement, False), z, x), f

    def _surface_190(self, i: int, placement) -> _Surface:
        return _Surface(Plane(self._frame(i, placement, 0, 1, 2)[0]))

    def _surface_192(self, i: int, placement) -> _Surface:
        axes, f = self._frame(i, placement, 0, 1, 3)
        return _Surface(Cylinder(axes, _real(f[2]) if len(f) > 2 else 0.0))

    def _surface_194(self, i: int, placement) -> _Surface:
        axes, f = self._frame(i, placement, 0, 1, 4)
        if len(f) < 4:
            raise ValueError("a conical surface of fewer than four fields")
        return _Surface(Cone(axes, _real(f[2]), math.radians(_real(f[3]))))

    def _surface_196(self, i: int, placement) -> _Surface:
        axes, f = self._frame(i, placement, 0, 2 if len(self.file.fields(i)) > 2 else None, 3)
        return _Surface(Sphere(axes, _real(f[1]) if len(f) > 1 else 0.0))

    def _surface_198(self, i: int, placement) -> _Surface:
        axes, f = self._frame(i, placement, 0, 1, 4)
        if len(f) < 4:
            raise ValueError("a toroidal surface of fewer than four fields")
        return _Surface(Torus(axes, _real(f[2]), _real(f[3])))

    def _surface_118(self, i: int, placement) -> _Surface:
        f = self.file.fields(i)
        if len(f) < 3:
            raise ValueError("a ruled surface of fewer than three fields")
        by_length = self.file.form[i] == 0
        rails, straight = [], []
        for n in (0, 1):
            pointer = _int(f[n])
            if self.file.kind[self.file.at(pointer)] == 116:  # (a rail may be one point: the lines all end there)
                end = self._triple(pointer, 116, placement, False)
                rails.append(lambda u, p=end: np.tile(p, (len(u), 1)))
                continue
            pieces = self._pieces(pointer)
            if len(pieces) > MAX_SWEPT:
                raise _unread(f"a ruled surface between curves of {len(pieces):,} pieces")
            c = self._curve(pointer)
            if len(pieces) == 1 and c.kind == "line":
                straight.append(self._placed(placement, c.ends()))
            if by_length and c.kind not in ("line", "arc"):  # points at equal shares of the curves' lengths are joined
                ts = np.linspace(c.lo, c.hi, 513)
                run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(c.f(ts), axis=0), axis=1))])
                if run[-1] > 0:
                    rails.append(lambda u, c=c, ts=ts, run=run / run[-1]: self._placed(placement, c.f(np.interp(u, run, ts))))
                    continue
            rails.append(lambda u, c=c: self._placed(placement, c.f(c.lo + u * (c.hi - c.lo))))
        if _int(f[2]) == 1:  # the first curve's start is joined to the second's end
            rails[1] = lambda u, rail=rails[1]: rail(1.0 - u)
            straight[1:] = [ends[::-1] for ends in straight[1:]]
        geom = _Ruled(*rails)
        if len(straight) == 2:  # between two straight lines in one plane: a plane
            (a, b), (c, d) = straight
            normal = np.cross(b - a, d - a) if float(np.linalg.norm(b - a)) > 0 else np.cross(c - a, d - a)
            size = float(np.linalg.norm(np.ptp(np.stack([a, b, c, d]), axis=0)))
            if float(np.linalg.norm(normal)) > 1e-12 * size * size:
                normal = normal / np.linalg.norm(normal)
                if max(abs(float((p - a) @ normal)) for p in (b, c, d)) <= 1e-9 * size:
                    return _Surface(Plane(frame(a, normal)), geom.evaluate, (0.0, 1.0, 0.0, 1.0))
        return _Surface(geom, geom.evaluate, (0.0, 1.0, 0.0, 1.0), own=True)

    def _surface_140(self, i: int, placement) -> _Surface:
        f = self.file.fields(i)
        if len(f) < 5:
            raise ValueError("an offset surface of fewer than five fields")
        if placement is not None:
            raise _unread("an offset surface placed by a matrix of its own")
        base = self._surface(_int(f[4]))
        g = base.geom
        # the side the distance is measured to: the one the file's arrow points to, at the middle of the surface
        if base.at is not None and base.domain is not None:
            u0, u1, v0, v1 = base.domain
            middle = base.at(np.array([[(u0 + u1) / 2, (v0 + v1) / 2]]))
        else:
            middle = g.evaluate(np.zeros((1, 2)))
        arrow = np.array([_real(f[0]), _real(f[1]), _real(f[2])])
        distance = _real(f[3]) * (-1.0 if float(g.point_normal(g.invert(middle))[1][0] @ arrow) < 0 else 1.0)
        geom = Offset(g, distance)
        return _Surface(geom, geom.evaluate, base.domain, own=True) if base.own else _Surface(geom)

    def _surface_114(self, i: int, placement) -> _Surface:
        """A grid of patches, each a polynomial of degree three both ways: the same surface as a
        B-spline surface of degree three whose knots are the grid's lines, three times each. The
        sixteen numbers of a coordinate are taken with the power of the first parameter going up
        fastest; no file from another program has checked that order."""
        v = self.file.reals(i)
        if len(v) < 4:
            raise ValueError("a parametric spline surface without its counts")
        m, n = int(v[2]), int(v[3])
        if m < 1 or n < 1 or m * n > MAX_PATCHES or len(v) < 6 + m + n + 48 * ((m - 1) * (n + 1) + n):
            raise ValueError("a parametric spline surface with fewer patches than it counts")
        tu, tv = v[4:5 + m].copy(), v[5 + m:6 + m + n].copy()
        if (np.diff(tu) <= 0).any() or (np.diff(tv) <= 0).any():
            raise ValueError("a parametric spline surface whose patches are out of order")
        at = 6 + m + n
        to_bezier = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 1 / 3, 0.0, 0.0], [1.0, 2 / 3, 1 / 3, 0.0], [1.0, 1.0, 1.0, 1.0]])
        net = np.zeros((3 * m + 1, 3 * n + 1, 3))
        for a in range(m):
            wide = (tu[a + 1] - tu[a]) ** np.arange(4)
            for b in range(n):
                tall = (tv[b + 1] - tv[b]) ** np.arange(4)
                start = at + 48 * (a * (n + 1) + b)
                c = v[start:start + 48].reshape(3, 4, 4)  # coordinate, power of the second parameter, power of the first
                for axis in range(3):
                    net[3 * a:3 * a + 4, 3 * b:3 * b + 4, axis] = to_bezier @ (c[axis].T * wide[:, None] * tall[None]) @ to_bezier.T
        ku = np.concatenate([[tu[0]], np.repeat(tu, 3), [tu[-1]]])
        kv = np.concatenate([[tv[0]], np.repeat(tv, 3), [tv[-1]]])
        geom = _Spline(3, 3, self._placed(placement, net.reshape(-1, 3)).reshape(net.shape), ku, kv)
        return _Surface(geom, lambda uv: _surface_at(geom, uv), (float(tu[0]), float(tu[-1]), float(tv[0]), float(tv[-1])), own=True)

    def _swept(self, pointer: int, placement) -> _Curve:
        pieces = len(self._pieces(pointer))
        if pieces > MAX_SWEPT:
            raise _unread(f"a surface swept from a curve of {pieces:,} pieces")
        curve = self._curve(pointer)
        if placement is not None:
            curve = curve.moved(*placement)
        curve.closes()
        return curve

    def _surface_120(self, i: int, placement) -> _Surface:
        f = self.file.fields(i)
        if len(f) < 4:
            raise ValueError("a surface of revolution of fewer than four fields")
        axis = self._pieces(_int(f[0]))
        if len(axis) != 1 or axis[0].kind != "line":
            raise ValueError("a surface of revolution about something that is not a line")
        start, end = _real(f[2]), _real(f[3])
        if not start < end:
            raise ValueError(f"a surface of revolution turned from {start} to {end}")
        a0, a1 = axis[0].info
        z0 = unit(a1 - a0)
        raw = self._curve(_int(f[1]))

        def at(uv):
            return self._placed(placement, _turn(raw.evaluate(uv[:, 0]), a0, z0, uv[:, 1]))

        # the shape itself, where the file puts it
        o = self._placed(placement, a0[None])[0]
        z = unit(self._placed(placement, a1[None])[0] - o)
        curve = self._swept(_int(f[1]), placement)
        geom = None
        size = float(np.abs(curve.box() - o).max()) or 1.0
        near = 1e-9 * size

        def split(p):  # (how far along the axis, the way out from it, how far out)
            d = p - o
            h = float(d @ z)
            out = d - h * z
            return h, out, float(np.linalg.norm(out))

        if curve.kind == "line":
            (h0, out0, r0), (h1, out1, r1) = split(curve.info[0]), split(curve.info[1])
            r0, r1 = (r0 if r0 > near else 0.0), (r1 if r1 > near else 0.0)  # (an end on the axis, to the last digit or not)
            # in one plane with the axis, and on one side of it: a cylinder or a cone
            flat = not (r0 and r1) or (float(np.linalg.norm(np.cross(out0, out1))) <= 1e-9 * r0 * r1 and float(out0 @ out1) > 0)
            ref = out0 if r0 >= r1 else out1
            if abs(h1 - h0) <= near and max(r0, r1) > near:
                geom = Plane(frame(o + h0 * z, z, ref))
            elif flat and abs(r1 - r0) <= near and r0 > near:
                geom = Cylinder(frame(o, z, ref), r0)
            elif flat and abs(h1 - h0) > near and max(r0, r1) > near:
                wide, height = (r0, h0) if r0 >= r1 else (r1, h1)  # (placed at its wider end, as STEP files have their cones)
                geom = Cone(frame(o + height * z, z, ref), wide, math.atan((r1 - r0) / (h1 - h0)))
        elif curve.kind == "arc":
            centre, x, y, radius = curve.info
            normal = np.cross(x, y)
            h, out, away = split(centre)
            if abs(float(normal @ z)) <= 1e-9 and abs(float((centre - o) @ normal)) <= near:
                if away <= near:
                    geom = Sphere(frame(centre, z), radius)
                elif away > radius * (1 + 1e-9):
                    geom = Torus(frame(o + h * z, z, out), away, radius)
        if geom is None:
            geom = Revolution(curve, o, z)
        # (a whole turn at most is the whole of it; the angle about the axis, and a circular arc's own, may be counted from
        # another start: the specification starts an arc's at 0 to 2 pi, this reader where the arc starts, -pi to pi)
        return _Surface(geom, at, (raw.lo, raw.hi, start, min(end, start + TWO_PI)), turns=(TWO_PI if raw.kind == "arc" else 0.0, TWO_PI))

    def _surface_122(self, i: int, placement) -> _Surface:
        f = self.file.fields(i)
        if len(f) < 4:
            raise ValueError("a tabulated cylinder of fewer than four fields")
        raw = self._curve(_int(f[0]))
        far = np.array([_real(f[1]), _real(f[2]), _real(f[3])])
        sweep0 = far - raw.ends()[0]
        if not float(np.linalg.norm(sweep0)) > 0:
            raise ValueError("a tabulated cylinder swept nowhere")
        lo, span = raw.lo, raw.hi - raw.lo

        def at(uv):
            return self._placed(placement, raw.evaluate(lo + uv[:, 0] * span) + uv[:, 1:] * sweep0)

        curve = self._swept(_int(f[0]), placement)
        sweep = sweep0 if placement is None else placement[0] @ sweep0
        geom = None
        if curve.kind == "line":
            a, b = curve.info
            normal = np.cross(b - a, sweep)
            if float(np.linalg.norm(normal)) > 1e-12 * float(np.linalg.norm(b - a)) * float(np.linalg.norm(sweep)):
                geom = Plane(frame(a, normal, b - a))
        elif curve.kind == "arc":
            centre, x, y, radius = curve.info
            normal = unit(np.cross(x, y))
            if float(np.linalg.norm(np.cross(normal, unit(sweep)))) <= 1e-9:
                geom = Cylinder(frame(centre, normal, x), radius)
        if geom is None:
            geom = Extrusion(curve, sweep)
        return _Surface(geom, at, (0.0, 1.0, 0.0, 1.0))

    # ---- faces

    def _shown(self, i: int) -> bool:
        """Whether entity i is something to show by itself: not blanked, not only a part of another
        entity, and geometry (not a note, a definition or a helper)."""
        s = self.file.status[i]
        return s[0:2] == "00" and s[2:4] in ("00", "02") and s[4:6] == "00"

    def _boundary(self, face: _Face, number: int, pointer: int, edges: list) -> None:
        """One closed boundary of a trimmed surface (a curve on a surface), added to the face as a loop."""
        i = self.file.at(pointer)
        if self.file.kind[i] != 142:
            raise ValueError(f"entity {pointer} is used as a boundary and is {_called(self.file.kind[i])}")
        f = self.file.fields(i)
        if len(f) < 4:
            raise ValueError("a curve on a surface of fewer than four fields")
        flat, solid, prefer = _int(f[2]), _int(f[3]), _int(f[4]) if len(f) > 4 else 0
        surface = face.surface
        if not solid and not (flat and surface.at is not None):
            if not flat:
                raise ValueError("a curve on a surface that names no curve")
            raise _unread(f"a boundary given only in the parameters of {_called(self.file.kind[self.file.at(_int(f[1]))])}")
        lifted = self._lifted(surface, flat) if flat and surface.at is not None else None
        groups = self._groups(solid) if solid else None
        if lifted is not None and not face.loops and surface.geom.kind == "sphere":
            face.outline = self._outline(surface, flat)
        if lifted is not None and groups is not None:
            # Both forms: the one the file prefers (the curve in space when it has no preference), unless
            # that one is at fault and the other is not. At fault is a boundary whose pieces don't meet
            # end to end, and a curve in space that is nowhere near its surface (the curve in the
            # surface's parameters can't leave it). A curve in space that is only a little off its
            # surface is kept: it is the one the face next door has too.
            self.both += 1
            same = self._agree(groups, lifted) and self._agree(lifted, groups)
            in_space = self._chains(groups) and (same or self._lies_on(surface, groups))
            in_surface = self._chains(lifted)
            self.differ += not (same and in_space and in_surface)
            if (prefer == 1 and (in_surface or not in_space)) or (prefer != 1 and not in_space and in_surface):
                groups = lifted
        if groups is None:
            groups = lifted
        # where the face is laid out by its surface's parameters: the curve there that each piece runs along
        flats = None
        if lifted is not None and face.by_parameters():
            members = self._groups(flat)
            flats = [[[c] for c in group] for group in members] if groups is lifted else self._paired(groups, lifted, members)
        self._loop(face, number, groups, edges, flats)

    def _paired(self, groups: list, lifted: list, flats: list):
        """For each member of a boundary given in space, the member of its other form (the one in the
        surface's parameters) that runs along it: a file writes the two member for member. None for
        the whole boundary when it is not so written (another count of members with length, or a
        member whose ends are somewhere else than its partner's)."""
        looks = self._looks(groups)
        if not np.isfinite(looks).all():
            return None
        size = float(np.linalg.norm(np.ptp(looks, axis=0)))
        reach, tiny = NOWHERE_NEAR * size, CLOSE * size

        def long(group):
            pts = self._looks([group])
            return bool(np.isfinite(pts).all()) and float(np.linalg.norm(pts - pts[0], axis=1).max()) > tiny

        solid = [k for k, group in enumerate(groups) if group and long(group)]
        flat = [k for k, group in enumerate(lifted) if group and long(group)]
        if len(solid) != len(flat):
            return None
        out: list = [None] * len(groups)
        for k, j in zip(solid, flat):
            a, b = groups[k][0].ends()[0], groups[k][-1].ends()[1]
            c, d = lifted[j][0].ends()[0], lifted[j][-1].ends()[1]
            if min(max(_gap(a, c), _gap(b, d)), max(_gap(a, d), _gap(b, c))) > reach:
                return None
            out[k] = [flats[j]] * len(groups[k])
        return out

    def _outline(self, surface: _Surface, pointer: int):
        """The outer boundary of a face as it runs in its surface's parameters, as one polygon: OUTLINE
        points of each piece, the pieces end to end (one written the other way round is turned), moved
        by whole turns onto the surface's domain where a parameter is an angle that the file counts from
        another start. With it, how far the polygon runs from the curve: the most any piece's curve stands
        off the middle of one of its chords. (Between pieces the polygon goes straight on, as the curve
        does along the edge of a point that files leave out.) None when it has no shape."""
        curves = [c for group in self._groups(pointer) for c in group]
        if not curves:
            return None
        steps = np.arange(2 * OUTLINE + 1) / (2 * OUTLINE)
        both = [c.f(c.lo + (c.hi - c.lo) * steps)[:, :2] for c in curves]
        off = max(float(np.linalg.norm(p[1::2] - (p[0:-1:2] + p[2::2]) / 2, axis=1).max()) for p in both)
        pieces = [p[0::2] for p in both]
        if len(pieces) > 1:  # the first piece is turned when its start, not its end, is where the second one meets it
            a, b = pieces[0], pieces[1]
            if min(_gap(a[0], b[0]), _gap(a[0], b[-1])) < min(_gap(a[-1], b[0]), _gap(a[-1], b[-1])):
                pieces[0] = a[::-1]
        for k in range(1, len(pieces)):
            end, p = pieces[k - 1][-1], pieces[k]
            if _gap(p[-1], end) < _gap(p[0], end):
                pieces[k] = p[::-1]
        uv = np.concatenate([p[:-1] for p in pieces])
        if len(uv) < 3 or not np.isfinite(uv).all() or not math.isfinite(off):
            return None
        return uv + _onto(surface, uv), off

    def _lifted(self, surface: _Surface, pointer: int) -> list:
        """A boundary given in a surface's parameters, as curves in space: the surface at the curve
        (moved by whole turns onto the domain, where the file counts an angle from another start)."""
        at = surface.at
        groups = []
        whole = self._groups(pointer)
        looks = [c.looked(9)[:, :2] for group in whole for c in group]
        shift = _onto(surface, np.concatenate(looks)) if looks else np.zeros(2)
        for group in whole:
            pieces = []
            for c in group:
                def lifted(t, c=c):
                    return at(c.f(t)[:, :2] + shift) if shift.any() else at(c.f(t)[:, :2])
                pieces.append(_Curve(lifted, c.lo, c.hi, marks=np.linspace(c.lo, c.hi, 9) if c.marks is None else c.marks))
            groups.append(pieces)
        return groups

    @staticmethod
    def _looks(groups: list, count: int = 5) -> np.ndarray:
        return np.concatenate([c.looked(count) for group in groups for c in group])

    def _agree(self, one: list, other: list) -> bool:
        """Whether two forms of one boundary are in the same place: every point looked at on one within
        a thousandth of the boundary's size of the other (17 points of each of its pieces, joined by
        lines, and what such lines cut off a round piece)."""
        a, b = self._looks(one), self._looks(other, 17)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            return False
        step = np.diff(b, axis=0)
        len2 = np.maximum(np.einsum("ij,ij->i", step, step), 1e-300)
        reach = AGREE * float(np.linalg.norm(np.ptp(np.concatenate([a, b]), axis=0))) + 0.06 * float(np.sqrt(len2.max()))
        rows = max(1, 200_000 // len(step))  # (points at a time: a table of rows by the lines' count)
        for k in range(0, len(a), rows):
            p = a[k:k + rows, None, :]
            along = np.clip(np.einsum("pij,ij->pi", p - b[None, :-1], step) / len2, 0.0, 1.0)
            if float(np.linalg.norm(b[None, :-1] + along[:, :, None] * step - p, axis=2).min(axis=1).max()) > reach:
                return False
        return True

    def _lies_on(self, surface: _Surface, groups: list) -> bool:
        pts = self._looks(groups)
        if not np.isfinite(pts).all():
            return False
        g = surface.geom
        off = np.linalg.norm(g.evaluate(g.invert(pts)) - pts, axis=1)
        return float(off.max()) <= NOWHERE_NEAR * float(np.linalg.norm(np.ptp(pts, axis=0)))

    def _chains(self, groups: list) -> bool:
        """Whether the members of a boundary meet end to end, once round (either end of each: a member
        may be written the other way round)."""
        pts = self._looks(groups)
        if not np.isfinite(pts).all():
            return False
        reach = AGREE * float(np.linalg.norm(np.ptp(pts, axis=0)))
        ends = [(group[0].ends()[0], group[-1].ends()[1]) for group in groups if group]
        for k, (a, b) in enumerate(ends):
            c, d = ends[(k + 1) % len(ends)]
            if len(ends) == 1:
                return _gap(a, b) <= reach
            if min(_gap(a, c), _gap(a, d), _gap(b, c), _gap(b, d)) > reach:
                return False
        return True

    def _groups(self, pointer: int) -> list:
        """The pieces of a boundary's curve, those of each member of a composite curve together."""
        pieces = self._pieces(pointer)
        i = self.file.at(pointer)
        if self.file.kind[i] != 102:
            return [pieces]
        f = self.file.fields(i)
        groups, at = [], 0
        for p in f[1:1 + _int(f[0])]:
            count = len(self._pieces(_int(p)))
            groups.append(pieces[at:at + count])
            at += count
        return groups

    def _loop(self, face: _Face, number: int, groups: list, edges: list, flats=None) -> None:
        """flats: for each piece of each group the curves in the surface's parameters it runs along,
        when the face is laid out by those."""
        loop, end = [], None
        made = [[_Edge(c, number) for c in group] for group in groups if group]
        if flats is not None:
            for row, known in zip(made, [f for f, group in zip(flats, groups) if group]):
                for e, flat in zip(row, known or ()):
                    e.flat = flat
        for k, group in enumerate(made):
            # Each member runs on from where the one before it ends. A member written the other way round
            # is turned, all its pieces with it: only when that is clearly nearer, so that one which
            # closes on itself (a whole circle), or runs straight back along the one before it (a seam),
            # is taken the way it is written.
            forward = True
            a, b = group[0].a, group[-1].b
            slack = 1e-6 * max(float(np.linalg.norm(e.looks - a, axis=1).max()) for e in group)
            if len(made) > 1 and _gap(a, b) > slack:
                if k == 0:
                    na, nb = made[1][0].a, made[1][-1].b
                    forward = min(_gap(b, na), _gap(b, nb)) <= min(_gap(a, na), _gap(a, nb)) + slack
                else:
                    forward = _gap(end, a) <= _gap(end, b) + slack
            end = b if forward else a
            for e in (group if forward else group[::-1]):
                loop.append((len(edges), forward))
                edges.append(e)
        face.loops.append(loop)

    def _trimmed(self, i: int, faces: list, edges: list) -> None:
        f = self.file.fields(i)
        if len(f) < 4:
            raise ValueError("a trimmed surface of fewer than four fields")
        self.placed.spend()
        self.found += 1
        inner = _int(f[2])
        if inner < 0 or inner > len(f) - 4:
            raise ValueError("a trimmed surface that lists more boundaries than it has")
        surface = self._surface(_int(f[0]))
        face = _Face(surface, i, self.file.colour[i], self._named(i, 4 + inner, f))
        outer = _int(f[3])
        if _int(f[1]) and outer:
            self._boundary(face, len(faces), outer, edges)
        else:
            self._whole(face, len(faces), edges)
        for p in f[4:4 + inner]:
            self._boundary(face, len(faces), _int(p), edges)
        faces.append(face)

    def _whole(self, face: _Face, number: int, edges: list) -> None:
        """The boundary of a surface that is trimmed by nothing but its own limits: the four sides of
        its parameters, once round."""
        surface = face.surface
        if surface.at is None or surface.domain is None:
            raise _unread("a surface without limits that is used whole")
        u0, u1, v0, v1 = surface.domain
        at = surface.at
        corners = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        pieces, flats = [], []
        for k in range(4):
            a, b = np.array(corners[k]), np.array(corners[(k + 1) % 4])

            def side(t, a=a, b=b):
                return at(a + t[:, None] * (b - a))

            def straight(t, a=a, b=b):
                return a + t[:, None] * (b - a)

            pieces.append(_Curve(side, 0.0, 1.0, marks=np.linspace(0.0, 1.0, 17)))
            flats.append([_Curve(straight, 0.0, 1.0, "line", (a, b))])
        self._loop(face, number, [pieces], edges, [flats] if face.by_parameters() else None)

    # ---- closing loose faces: which boundary pieces are one edge

    def _sew(self, faces: list, edges: list) -> tuple:
        """Finds the corners and the edges that faces share. Gives (the faces in groups that hang
        together, the tolerance used). Every edge then knows the edge that stands for it (same)."""
        looks = np.concatenate([e.looks for e in edges]) if edges else np.zeros((0, 3))
        size = float(np.linalg.norm(np.ptp(looks, axis=0))) if len(looks) else 0.0
        tol = min(max(self.file.resolution, TOLERANCE * size), MAX_TOLERANCE * size)
        # a piece without length (the tip of a cone, written as a line) bounds nothing
        live = [k for k, e in enumerate(edges) if float(np.linalg.norm(e.looks - e.a, axis=1).max()) > tol]
        if len(live) < len(edges):
            kept = set(live)
            for face in faces:
                face.loops = [[use for use in loop if use[0] in kept] for loop in face.loops]
        # corners: the ends that lie within the tolerance of each other
        ends = np.array([p for k in live for p in (edges[k].a, edges[k].b)]).reshape(-1, 3)
        corner = _clusters(ends, tol).tolist()
        # ... and the end of each piece of a boundary and the start of the next: a boundary is one closed
        # curve, so they are one corner by what the file says, however exactly its numbers put them
        # (up to the coarsest tolerance a file is believed to mean)
        place = {k: n for n, k in enumerate(live)}

        def top(c):
            while corner[c] != c:
                corner[c] = corner[corner[c]]
                c = corner[c]
            return c

        for face in faces:
            for loop in face.loops:
                for (k, forward), (j, onward) in zip(loop, loop[1:] + loop[:1]):
                    end, start = 2 * place[k] + (1 if forward else 0), 2 * place[j] + (0 if onward else 1)
                    if _gap(ends[end], ends[start]) <= MAX_TOLERANCE * size:
                        a, b = top(end), top(start)
                        corner[max(a, b)] = min(a, b)
        corner = [top(c) for c in range(len(corner))]
        for n, k in enumerate(live):
            edges[k].va, edges[k].vb = corner[2 * n], corner[2 * n + 1]
        self.corners = {}
        for n, c in enumerate(corner):
            self.corners.setdefault(c, ends[n])
        group = list(range(len(faces)))  # which faces hang together

        def find(x):
            while group[x] != x:
                group[x] = group[group[x]]
                x = group[x]
            return x

        def pair(k, j, against):
            edges[j].same, edges[j].turned = k, against != edges[k].turned
            group[find(edges[j].face)] = find(edges[k].face)

        def match(which) -> None:
            """Of these edges, those between the same two corners that run along the same path are one edge."""
            between: dict = {}
            for k in which:
                e = edges[k]
                between.setdefault((min(e.va, e.vb), max(e.va, e.vb)), []).append(k)
            crowded = []
            for members in between.values():
                alike: list = []  # (the edges that run along one path, whether each runs against the first)
                for k in members:
                    for path in alike:
                        way = _along(edges[path[0][0]], edges[k], tol)
                        if way is not None:
                            path.append((k, way < 0))
                            break
                    else:
                        alike.append([(k, False)])
                for path in alike:
                    if len(path) == 2:
                        pair(path[0][0], path[1][0], path[1][1])
                    elif len(path) > 2:
                        crowded.append(path)
            # More than two along one path (two solids that touch there, a sheet standing on an edge): two
            # of them are one edge when they are of one face (a seam) or of faces that hang together
            # already; then a face that hangs on nothing yet goes to one that does; then whatever is left.
            sizes: dict = {}
            for path in crowded:
                for x in range(len(faces)):
                    sizes[find(x)] = sizes.get(find(x), 0) + 1
                left = list(path)

                def rank(p, q):
                    fp, fq = find(edges[p[0]].face), find(edges[q[0]].face)
                    if fp == fq:
                        return 0
                    lone = (sizes.get(fp, 1) == 1) + (sizes.get(fq, 1) == 1)
                    return {1: 1, 0: 2, 2: 3}[lone]

                while len(left) > 1:
                    best = min(((rank(p, q), a, b) for a, p in enumerate(left) for b, q in enumerate(left) if a < b))
                    _, a, b = best
                    p, q = left[a], left[b]
                    edges[q[0]].same, edges[q[0]].turned = p[0], (p[1] != q[1]) != edges[p[0]].turned
                    group[find(edges[q[0]].face)] = find(edges[p[0]].face)
                    left = [m for n, m in enumerate(left) if n not in (a, b)]
                    sizes.clear()
                    for x in range(len(faces)):
                        sizes[find(x)] = sizes.get(find(x), 0) + 1

        match(live)
        # An edge that found no partner may run along two or more edges of the face next door, which
        # has it in pieces: it is cut at every corner of another free edge that lies on it (within the
        # same tolerance, never more), and the pieces look for their partners again.
        stands = {edges[k].same for k in live if edges[k].same is not None}
        free = [k for k in live if edges[k].same is None and k not in stands]
        if len(free) > 1:
            pieces = self._cut(faces, edges, free, tol)
            if pieces:
                gone = set(pieces)
                match([k for k in free if k not in gone] + [j for made in pieces.values() for j in made])
        stands = {e.same for e in edges if e.same is not None}
        for k, j, against in self._misdrawn(faces, edges, [k for k in live if edges[k].same is None and k not in stands], tol):
            pair(k, j, against)
        together: dict = {}
        for x in range(len(faces)):
            together.setdefault(find(x), []).append(x)
        return list(together.values()), tol

    @staticmethod
    def _misdrawn(faces: list, edges: list, free: list, tol: float) -> list:
        """Holes whose edge the file gives rightly for one face and wrongly for the other: [(the right
        edge, the wrong one, whether they run against each other)]. (gmsh writes the ellipse a
        cylinder or a cone leaves in a plane so: turned within the plane, for the plane alone.) The
        right one lies on both surfaces, the wrong one on its own only, is all of its boundary, and is
        the same curve elsewhere: about the same middle, as long and around as much."""
        rings = [k for k in free if edges[k].va == edges[k].vb and edges[k].curve.kind != "line"]
        if not 2 <= len(rings) <= MAX_MISDRAWN:
            return []
        alone = {loop[0][0] for face in faces if not face.by_parameters() for loop in face.loops if len(loop) == 1}
        shape = {}
        for k in rings:
            c = edges[k].curve
            p = c.f(np.linspace(c.lo, c.hi, 129))
            steps = np.linalg.norm(np.diff(p, axis=0), axis=1)
            middle = ((p[1:] + p[:-1]) / 2 * steps[:, None]).sum(0) / max(float(steps.sum()), 1e-300)
            shape[k] = p, middle, float(steps.sum()), np.cross(p[:-1] - middle, p[1:] - middle).sum(0) / 2

        def off(k, face) -> float:
            geom = faces[face].surface.geom
            p = shape[k][0]
            return float(np.linalg.norm(geom.evaluate(geom.invert(p)) - p, axis=1).max())

        found = []
        for j in rings:
            if j not in alone:
                continue
            _, mid, length, area = shape[j]
            around = float(np.linalg.norm(area))
            for k in rings:
                _, mid_k, length_k, area_k = shape[k]
                if edges[k].face == edges[j].face or float(np.linalg.norm(mid - mid_k)) > MISDRAWN * length \
                        or abs(length - length_k) > MISDRAWN * length or abs(float(area @ area_k)) < (1 - MISDRAWN) * around * around \
                        or abs(float(np.linalg.norm(area_k)) - around) > MISDRAWN * around:
                    continue
                if off(k, edges[j].face) <= 2 * tol < off(j, edges[k].face):
                    found.append((k, j, float(area @ area_k) < 0))
        many = [n for k, j, _ in found for n in (k, j)]
        return [pair for pair in found if many.count(pair[0]) == many.count(pair[1]) == 1]

    def _cut(self, faces: list, edges: list, free: list, tol: float) -> dict:
        """Cuts each of the free edges at the corners of the other free edges that lie on it, between
        its ends: {edge: its pieces, in the order they run}. The loops then hold the pieces."""
        ids = sorted({c for k in free for c in (edges[k].va, edges[k].vb)})
        where = np.array([self.corners[c] for c in ids])
        order = np.argsort(where[:, 0], kind="stable")
        xs = where[order, 0]
        work, out = MAX_CUT_WORK, {}
        for k in free:
            e = edges[k]
            c = e.curve
            box = c.f(np.linspace(c.lo, c.hi, 33))
            margin = tol if c.kind == "line" else tol + float(np.linalg.norm(np.diff(box, axis=0), axis=1).max())
            lo, hi = box.min(0) - margin, box.max(0) + margin
            near = order[np.searchsorted(xs, lo[0]):np.searchsorted(xs, hi[0], side="right")]
            work -= len(near)
            if work < 0:
                break  # (a file of very many loose edges: the rest stay as they are)
            near = near[((where[near] >= lo) & (where[near] <= hi)).all(axis=1)]
            near = np.array([n for n in near.tolist() if ids[n] not in (e.va, e.vb)], np.int64)
            if not len(near):
                continue
            pts = where[near]
            if c.kind == "line":
                step = e.b - e.a
                t = c.lo + (c.hi - c.lo) * np.clip((pts - e.a) @ step / float(step @ step), 0.0, 1.0)
            else:
                t = nearest_param(c.f, c.lo, c.hi, pts)
            on = (np.linalg.norm(c.f(t) - pts, axis=1) <= tol) & (np.linalg.norm(pts - e.a, axis=1) > tol) \
                & (np.linalg.norm(pts - e.b, axis=1) > tol)
            if not on.any():
                continue
            stops = [(c.lo, e.va), *sorted((float(t[i]), ids[near[i]]) for i in np.flatnonzero(on)), (c.hi, e.vb)]
            if any(not b[0] > a[0] for a, b in itertools.pairwise(stops)):
                continue
            made = []
            for (t0, v0), (t1, v1) in itertools.pairwise(stops):
                piece = _Edge(c.part(t0, t1), e.face)
                piece.va, piece.vb, piece.flat = v0, v1, e.flat
                made.append(len(edges))
                edges.append(piece)
            out[k] = made
        if out:
            for face in faces:
                face.loops = [[use for k, forward in loop
                               for use in ([(j, forward) for j in (out[k] if forward else out[k][::-1])] if k in out else [(k, forward)])]
                              for loop in face.loops]
        return out

    # ---- one mesh: faces that hang together

    def _mesh(self, faces: list, edges: list, members: list, q: Quality, flat_uses=None):
        """(positions, triangles, the face each triangle is of): the triangles of every face wound the way
        its surface looks, or the other way where the face says so. flat_uses: {(face, edge, whether
        the loop runs the way the edge does): the curves in the face's surface's parameters}, where a
        file gives them for each use of an edge."""
        mesher = Mesher(q, self.budget, MAX_TRIANGLES, "IGES")
        corners: dict = {}
        cut: dict = {}
        flat_uses = flat_uses or {}

        def corner(c):
            got = corners.get(c)
            if got is None:
                got = corners[c] = (mesher.new_points(1)[0], self.corners[c])
            return got

        def points(k):
            got = cut.get(k)
            if got is None:
                e = edges[k]
                pts = e.curve.points(q)
                (ga, pa), (gb, pb) = corner(e.va), corner(e.vb)
                pts[0], pts[-1] = pa, pb
                got = cut[k] = (np.concatenate([[ga], mesher.new_points(len(pts) - 2), [gb]]).astype(np.int64), pts)
            return got

        for number in members:
            face = faces[number]
            segs, flats = [], []
            for loop in face.loops:
                seg = []
                for k, forward in loop:
                    e = edges[k]
                    gids, pts = points(k if e.same is None else e.same)
                    if forward == e.turned:
                        gids, pts = gids[::-1], pts[::-1]
                    seg.append((gids, pts))
                if seg:
                    segs.append(seg)
                    flats.append([flat_uses.get((number, k, forward), edges[k].flat) for k, forward in loop])
            mesher.tag = number
            rings = self._rings(face, segs, flats, q) if face.by_parameters() else None
            if rings is None:
                same = self._side(face, segs) if face.same is None else face.same
                mesher.face(face.surface.geom, face.flip, segs, [corner(c) for c in face.loose], same)
            else:
                geom = face.surface.geom
                chart = _Flat(geom, np.concatenate([uv for uv, _, _ in rings]))
                mesher._outline(geom, chart, face.flip, [(chart.to_xy(uv), gids, pts) for uv, gids, pts in rings])
        positions, tri = mesher.finish()
        return _without_flaps(positions, tri, mesher.owners)

    def _rings(self, face: _Face, segs: list, flats: list, q: Quality):
        """The loops of a face laid out in its surface's own parameters, from the boundary as the file
        gives it there: for each loop (parameters, point numbers, positions), the outer one first. None
        when the file doesn't give every piece so, or gives it somewhere else than the points are.

        The points themselves are the ones every face along an edge shares, cut from the curves in
        space; each takes the parameters of the place nearest to it on its piece's curve in the
        parameters, which is a search along one curve, with nothing to choose between. Where one
        piece ends and the next starts at the same place on the solid but not in the parameters, the
        surface runs into a point there (the tip of a cone, the pole of a sphere), and that point's
        own edge, which files leave out, is put between them."""
        surface = face.surface
        at, g = surface.at, surface.geom
        span = np.array(g.span, np.float64)
        every = np.concatenate([pts for seg in segs for _, pts in seg])
        size = float(np.linalg.norm(np.ptp(every, axis=0)))
        reach = NOWHERE_NEAR * size
        rings = []

        def wide(ring):  # how many times round the surface the ring is wide, at most
            return max((float(np.ptp(ring[0][:, c])) / p for c, p in enumerate(g.period) if p), default=0.0)

        if any(flat is None for known in flats for flat in known):
            return None
        dropped = iter(_dropped(at, [(flat, pts) for seg, known in zip(segs, flats) for (_, pts), flat in zip(seg, known)], reach,
                                AGREE * size))
        for seg in segs:
            laid = []
            for _, pts in seg:
                uv = next(dropped)
                if uv is None:
                    return None
                # The file's curve says which of the places in the parameters a point is at; where exactly,
                # the surface says itself (a file's curves in the parameters may be a little out): the
                # nearest place of the surface to the point, looked for from there and not far from it.
                nearer = g.foot(pts, uv, 8, 0.02 * span)
                better = (np.linalg.norm(at(nearer) - pts, axis=1) < np.linalg.norm(at(uv) - pts, axis=1)) \
                    & (np.abs(nearer - uv) <= NOWHERE_NEAR * span).all(axis=1)
                uv[better] = nearer[better]
                laid.append(uv)
            # where the surface runs into a point, the parameter that goes round the point means nothing
            # there: an edge that ends at the point takes the one its next point has
            for (_, pts), uv in zip(seg, laid):
                for end, beside in ((0, 1), (len(pts) - 1, len(pts) - 2)):
                    for fixed, value, point in g.poles:
                        if _gap(pts[end], point) <= CLOSE * size:
                            uv[end, fixed], uv[end, 1 - fixed] = value, uv[beside, 1 - fixed]
            ring = self._ring(surface, seg, laid, q, size)
            if ring is None:
                return None
            if wide(ring) > 1 + 1e-6:
                # Wider than once round the surface: it would lie over itself. A file may walk the line
                # where the parameters begin and end on the wrong one of its two sides (see _refold);
                # the way round that is the narrower is taken, and it must fit once round (but for
                # what the file's curves in the parameters are out by).
                again = self._refold(seg, laid, NOWHERE_NEAR * span)
                other = None if again is None else self._ring(surface, seg, again, q, size)
                if other is not None and wide(other) < wide(ring) - 1e-6:
                    ring = other
                if wide(ring) > 1 + NOWHERE_NEAR:
                    return None
            if len(ring[0]) >= 3:
                rings.append(ring)
        if not rings:
            return None
        for uv, _, pts in rings:
            if not np.isfinite(uv).all() or float(np.linalg.norm(at(uv) - pts, axis=1).max()) > reach:
                return None
        rings.sort(key=lambda ring: -abs(_area(ring[0])))
        return rings

    def _ring(self, surface: _Surface, seg: list, laid: list, q: Quality, size: float):
        """One loop as (parameters, point numbers, positions) from its edges' points and their
        parameters; None when it is not once round in the parameters. Where an edge starts at the
        place the one before it ends at, but somewhere else in the parameters, and all the way
        between the two the surface is that one place, the edge of that point is put in."""
        at = surface.at
        span = np.array(surface.geom.span, np.float64)
        uvs, numbers, places = [], [], []
        for n, ((gids, pts), uv) in enumerate(zip(seg, laid)):
            before = laid[n - 1][-1]
            jump = uv[0] - before
            if (np.abs(jump) > 1e-9 * span).any():
                line = before + np.linspace(0.0, 1.0, 17)[:, None] * jump
                if float(np.linalg.norm(at(line) - pts[0], axis=1).max()) <= CLOSE * size:
                    steps = self._fan(surface, line, pts[0], q)
                    run = before + (np.arange(steps) / steps)[:, None] * jump
                    uvs.append(run)
                    numbers.append(np.full(len(run), gids[0], np.int64))
                    places.append(np.tile(pts[0], (len(run), 1)))
                elif (np.abs(jump) > NOWHERE_NEAR * span).any():
                    return None  # (not once round in the parameters: no outline of a face)
            uvs.append(uv[:-1])
            numbers.append(gids[:-1])
            places.append(pts[:-1])
        return np.concatenate(uvs), np.concatenate(numbers), np.concatenate(places)

    @staticmethod
    def _refold(seg: list, laid: list, near: np.ndarray):
        """The parameters of a loop's edges, laid out again so that the loop is no wider than once round
        its surface; None when that can't be done.

        A face that reaches all the way round a closed surface is cut open along the line where the
        parameters begin and end: its loop walks that line twice, there and back, once on each side
        of the parameters. Between the two walks lies one whole turn of the surface, and the rest of
        the loop either notches that turn or, when a file walks each side where the other belongs,
        bulges out of it on both sides, over places the turn holds already. The second is turned into
        the first: every walk of the line takes the place of its other walk, and every other edge
        moves with the walk it runs on from or on to."""
        count = len(seg)
        partner: dict = {}
        for i in range(count):
            for j in range(i + 1, count):
                a, b = seg[i][0], seg[j][0]
                if i not in partner and j not in partner and len(a) == len(b) and len(a) > 1 and (a == b[::-1]).all():
                    partner[i], partner[j] = j, i
        if not partner:
            return None
        shift: list = [None] * count
        for i, j in partner.items():
            shift[i] = laid[j][-1] - laid[i][0]
        joined = [bool((np.abs(laid[k][0] - laid[k - 1][-1]) <= near).all()) for k in range(count)]
        for _ in range(count):
            for k in range(count):
                if joined[k]:
                    a, b = shift[k - 1], shift[k]
                    if a is None and b is not None:
                        shift[k - 1] = b
                    elif b is None and a is not None:
                        shift[k] = a
                    elif a is not None and b is not None and (np.abs(a - b) > near).any():
                        return None
        return [uv if s is None else uv + s for uv, s in zip(laid, shift)]

    @staticmethod
    def _fan(surface: _Surface, line: np.ndarray, tip: np.ndarray, q: Quality) -> int:
        """How many steps the edge of a point of a surface gets (line: where it runs in the parameters,
        all of it one place, tip): as many as the level asks for the angle the surface turns through
        around that point, seen a little way off it."""
        u0, u1, v0, v1 = surface.domain
        middle = np.array([(u0 + u1) / 2, (v0 + v1) / 2])
        across = np.abs(line[-1] - line[0])
        c = 0 if across[0] >= across[1] else 1  # (the parameter the line runs along; off it by the other)
        off = np.zeros(2)
        off[1 - c] = 1e-3 * (surface.domain[3 - 2 * c] - surface.domain[2 - 2 * c]) * (1.0 if middle[1 - c] >= line[0, 1 - c] else -1.0)
        away = surface.at(line + off) - tip
        far = np.linalg.norm(away, axis=1)
        if not (far > 0).all() or not np.isfinite(away).all():
            return max(q.steps, 3)
        away = away / far[:, None]
        turned = float(np.arccos(np.clip(np.einsum("ij,ij->i", away[:-1], away[1:]), -1.0, 1.0)).sum())
        return max(math.ceil(turned / q.turn - 1e-9), 1)

    @staticmethod
    def _side(face: _Face, segs: list) -> bool:
        """Whether a face's boundary runs with the face on its left, seen from outside. It matters on
        a sphere, where a closed curve has the sphere on both its sides. An IGES face is the part of
        its surface's parameters that its boundary encloses. So where the file gives the outer boundary
        that way, a place of the sphere well away from that boundary is in the face or not as the
        boundary there encloses its parameters or not; seen from that place, the boundary runs round
        the face the one way or the other (see _far). Else: the face never reaches over the line where
        the parameters begin and end (a boundary may run along that line, not across it), so a point of
        that line that is not on the boundary is outside it."""
        surface = face.surface
        s = surface.geom
        if s.kind != "sphere" or surface.at is None or surface.domain is None or not segs:
            return True
        loops = [np.concatenate([pts[:-1] for _, pts in seg]) for seg in segs]
        loops = [loop for loop in loops if len(loop) >= 3]
        if not loops:
            return True
        every = np.concatenate(loops)
        if face.outline is not None:
            far = _Reader._far(surface, *face.outline, loops[0])
            if far is not None:
                place, enclosed = far
                # seen from a place outside the face, the face lies within the boundary; from one in it, around it
                return bool(_area(_Stereo(s, (place - s.o) / s.r).points(loops[0])) > 0) != enclosed
        u0, u1, v0, _ = surface.domain
        us = np.linspace(u0, u1, 33)
        seam = surface.at(np.stack([us, np.full(len(us), v0)], axis=1))
        clear = np.array([float(np.linalg.norm(every - p, axis=1).min()) for p in seam])
        best = int(clear.argmax())
        if not clear[best] > 1e-3 * s.r:
            return True
        chart = _Stereo(s, (seam[best] - s.o) / s.r)
        areas = [_area(chart.points(loop)) for loop in loops]
        return bool(areas[int(np.argmax(np.abs(areas)))] > 0)

    @staticmethod
    def _far(surface: _Surface, outline: np.ndarray, off: float, outer: np.ndarray):
        """(a place of the surface, whether the boundary in the parameters encloses it) for the place
        found furthest from a face's outer boundary, in both its forms (outer: its points in space as
        cut; outline: in the surface's parameters, off: how far that polygon runs from its curve); None
        when no place is clearly on one side of both.

        Clearly: further from both forms (the polygons through their points) than the two are apart,
        so that both run round it the same way; and in the parameters, further from the outline than
        it runs from its curve, so that the polygon encloses it just when the curve does. A point taken
        a little inside the boundary is not enough: where the curve bends into the face, a polygon
        through a few of its points runs outside the face, and a file's two forms of one boundary may
        be a little apart. The places
        looked at lie inside the domain, off its edges, where each place has one pair of parameters."""
        u0, u1, v0, v1 = surface.domain
        us = u0 + (u1 - u0) * (np.arange(SIDE_ROWS) + 0.5) / SIDE_ROWS
        vs = v0 + (v1 - v0) * (np.arange(2 * SIDE_ROWS) + 0.5) / (2 * SIDE_ROWS)
        grid = np.stack(np.meshgrid(us, vs, indexing="ij"), axis=-1).reshape(-1, 2)
        places, lifted = surface.at(grid), surface.at(outline)
        if not (np.isfinite(places).all() and np.isfinite(lifted).all()):
            return None
        far = np.minimum(_off_loop(places, outer), _off_loop(places, lifted))
        apart = max(float(_off_loop(lifted, outer).max()), float(_off_loop(outer, lifted).max()))
        clear = (far > apart) & (_off_loop(grid, outline) > off)
        if not clear.any():
            return None
        best = int(np.argmax(np.where(clear, far, -1.0)))
        return places[best], bool(_inside(grid[best], outline))

    def scene(self, mesh: bool = True) -> Scene:
        file = self.file
        self.meshing = mesh
        root = Node("IGES", _UP @ np.diag([0.001 * self.unit, 0.001 * self.unit, 0.001 * self.unit, 1.0]))
        root.children = self._content([i for i in range(file.count) if self._shown(i)], True, frozenset())
        if not self.found or (mesh and not root.children):
            raise MeshportError("This IGES file has no surfaces in it")
        return Scene([root])

    def _content(self, members: list, top: bool, above: frozenset) -> list:
        """The nodes of what a list of entities holds (all that is shown by itself, or the entities of
        one subfigure definition): a mesh for each solid with topology and each shell, a mesh for each
        lot of loose faces that hang together, and a node for each placed subfigure."""
        file = self.file
        faces: list = []
        edges: list = []
        later = []
        for i in members:
            kind = file.kind[i]
            if kind not in _FACES and kind not in _ALONE:
                continue  # (curves, points and notes by themselves are left out, as a STEP file's wires are)
            if (kind == 108 and file.form[i] == 0) or not (top or self._drawn(i)):
                continue
            if kind == 144:
                self._trimmed(i, faces, edges)
            elif kind == 143:
                self._bounded(i, faces, edges)
            elif kind in _FACES:
                later.append(i)
            elif top or i not in self._surfaces_used():
                raise _unread(f"{_called(kind)} that stands by itself, not as the surface of a face")
        nodes = self._sewn(faces, edges) if faces else []
        for i in later:
            node = self._instance(i, above) if file.kind[i] == 408 else self._body(i)
            if node is not None:
                nodes.append(node)
        return nodes

    def _drawn(self, i: int) -> bool:
        """Whether an entity of a subfigure definition is drawn with it: not blanked, and geometry."""
        s = self.file.status[i]
        return s[0:2] == "00" and s[4:6] == "00"

    def _surfaces_used(self) -> set:
        """The surfaces of the file that some face lies on."""
        if self.used is None:
            file = self.file
            self.used = set()
            for i in range(file.count):
                where = {144: 0, 510: 0, 143: 1}.get(file.kind[i])
                if where is not None:
                    try:
                        self.used.add(file.at(_int(file.fields(i)[where])))
                    except DAMAGED:
                        pass
        return self.used

    def _named(self, i: int, fixed: int, fields=None) -> str:
        """The name of an entity: its name property (406 form 15) where it has one, else its label in
        the directory. fixed: how many parameters its type has before the two lists of pointers that
        any entity may end with (the second of them holds the properties)."""
        file = self.file
        try:
            f = file.fields(i) if fields is None else fields
            if len(f) > fixed + 1:
                at = fixed + 1 + _int(f[fixed])
                for p in f[at + 1:at + 1 + _int(f[at])] if at < len(f) else ():
                    j = file.at(_int(p))
                    if file.kind[j] == 406 and file.form[j] == 15:
                        g = file.fields(j)
                        if len(g) > 1 and str(g[1]).strip():
                            return str(g[1]).strip()
        except DAMAGED:
            pass
        return file.label[i]

    def _numbered(self, closed: bool) -> str:
        self.count += 1
        return f"solid {self.count}" if closed else f"surface {self.count}"

    def _made(self, name: str, faces: list, edges: list, members: list, used, flat_uses=None, shells=None):
        """The node of one mesh: the faces numbered in members, made into triangles as fine as the size
        of the mesh itself asks. shells: for a solid with topology (its faces, whether it is a void)
        for each of its shells; else the faces are turned to agree with each other."""
        looks = np.concatenate([edges[k].looks for k in used]) if used else np.zeros((0, 3))
        if not len(looks):
            looks = np.concatenate([faces[n].surface.geom.box() for n in members])
        own = float(np.linalg.norm(np.ptp(looks, axis=0))) if len(looks) else 0.0
        if not (own > 0 and math.isfinite(own)):
            raise MeshportError("This IGES file has surfaces without size")
        positions, tri, owners = self._mesh(faces, edges, members, Quality(own * self.gap, self.steps, own / 5000), flat_uses)
        if not np.isfinite(positions).all():
            raise ValueError("points without a place")
        if not len(tri):
            return None
        if shells is None:
            tri = _facing(positions, tri, owners)
        else:
            # A closed shell is turned to face out of what it encloses, a void's the other way: for a solid
            # that is all its flags can say. A shell left open faces the way its flags say.
            tri = tri.copy()
            for part, void in shells:
                rows = np.isin(owners, part)
                if rows.any() and _closed(tri[rows]):
                    turned = _facing(positions, tri[rows], owners[rows])
                    tri[rows] = turned[:, ::-1] if void else turned
        made = Mesh(name, positions, np.full(len(tri), 3, np.int64), tri.astype(np.int64).ravel())
        node = Node(name, np.eye(4), made)
        self._paint(node, faces, owners)
        return node

    def _sewn(self, faces: list, edges: list) -> list:
        """The nodes of loose faces: a mesh for each lot of them that hang together by shared edges."""
        groups, tol = self._sew(faces, edges)
        nodes = []
        for members in groups:
            used = {k for n in members for loop in faces[n].loops for k, _ in loop}
            shared = {edges[k].same for k in used if edges[k].same is not None}
            free = sum(1 for k in used if edges[k].same is None and k not in shared)
            names = {faces[n].name for n in members}
            numbered = self._numbered(not free)
            name = names.pop() if len(names) == 1 and "" not in names else numbered
            self.sewn.append({"name": name, "faces": len(members), "shared_edges": len(shared), "free_edges": free,
                              "closed": free == 0, "tolerance": tol})
            node = self._made(name, faces, edges, members, used) if self.meshing else None
            if node is not None:
                nodes.append(node)
        return nodes

    # ---- solids with topology: faces that say which edges they share

    def _body(self, i: int):
        """The node of a solid with topology (186: a shell and the shells of its voids), of a shell that
        stands by itself (514, closed or open) or of a face that does (510)."""
        file = self.file
        kind = file.kind[i]
        f = file.fields(i)
        body = _Body()
        shells = []  # (the numbers of its faces, whether it is the shell of a void)
        if kind == 186:
            if len(f) < 3:
                raise ValueError("a solid with topology of fewer than three fields")
            voids = _int(f[2])
            if voids < 0 or 3 + 2 * voids > len(f):
                raise ValueError("a solid that lists more voids than it has")
            shells.append((self._shell(body, _int(f[0])), False))
            shells += [(self._shell(body, _int(f[3 + 2 * n])), True) for n in range(voids)]
            fixed = 3 + 2 * voids
        elif kind == 514:
            shells.append((self._shell(body, 2 * i + 1), False))
            fixed = 1 + 2 * _int(f[0])
        else:
            shells.append(([self._face(body, 2 * i + 1, True)], False))
            fixed = 3 + _int(f[1])
        faces, edges = body.faces, body.edges
        uses: dict = {}
        for face in faces:
            face.colour = face.colour or file.colour[i]
            for loop in face.loops:
                for k, _ in loop:
                    uses[k] = uses.get(k, 0) + 1
        free = sum(1 for n in uses.values() if n == 1)
        closed = bool(uses) and all(n == 2 for n in uses.values())
        name = self._named(i, fixed, f) or self._numbered(closed)
        self.sewn.append({"name": name, "faces": len(faces), "shared_edges": sum(1 for n in uses.values() if n > 1), "free_edges": free,
                          "closed": closed, "tolerance": 0.0})
        if not self.meshing:
            return None
        self.corners = body.corners
        node = self._made(name, faces, edges, list(range(len(faces))), list(uses), body.flats, shells)
        placement = self._matrix(i)
        if node is not None and placement is not None:
            node.matrix = _four(*placement)
        return node

    def _shell(self, body: _Body, pointer: int) -> list:
        """The faces of a shell (514), added to the body: their numbers."""
        i = self.file.at(pointer)
        if self.file.kind[i] != 514:
            raise ValueError(f"entity {pointer} is used as a shell and is {_called(self.file.kind[i])}")
        f = self.file.fields(i)
        count = _int(f[0])
        if count < 1 or 1 + 2 * count > len(f):
            raise ValueError("a shell that lists more faces than it has")
        return [self._face(body, _int(f[1 + 2 * n]), _logical(f[2 + 2 * n])) for n in range(count)]

    def _face(self, body: _Body, pointer: int, out: bool) -> int:
        """A face (510) of a shell, added to the body: its number. out: whether the shell looks the
        way the face's surface does there."""
        i = self.file.at(pointer)
        if self.file.kind[i] != 510:
            raise ValueError(f"entity {pointer} is used as a face and is {_called(self.file.kind[i])}")
        f = self.file.fields(i)
        if len(f) < 3:
            raise ValueError("a face of fewer than three fields")
        count = _int(f[1])
        if count < 1 or 3 + count > len(f):
            raise ValueError("a face that lists more loops than it has")
        self.placed.spend()
        self.found += 1
        surface = self._surface(_int(f[0]))
        face = _Face(surface, i, self.file.colour[i], self._named(i, 3 + count, f))
        # The loops of a face run with the face on their left, seen from the side its surface's normal
        # points to: the normal the file's surface has, which the mesher's surface may have the other way.
        face.same = self._agrees(surface)
        face.flip = out != face.same
        number = len(body.faces)
        body.faces.append(face)
        for p in f[3:3 + count]:
            self._edge_loop(body, face, number, _int(p))
        return number

    def _agrees(self, surface: _Surface) -> bool:
        """Whether the mesher's surface looks the way the file's does (the file's normal: how the
        surface moves with its first parameter crossed with how it moves with its second)."""
        got = self.agrees.get(id(surface))
        if got is None:
            got = True  # (a plane, the surfaces 190 to 198: the mesher's surface is the file's own)
            if surface.at is not None and surface.domain is not None:
                u0, u1, v0, v1 = surface.domain
                uv = np.array([[u0 + 0.37 * (u1 - u0), v0 + 0.61 * (v1 - v0)]])
                du, dv = np.array([1e-5 * (u1 - u0), 0.0]), np.array([0.0, 1e-5 * (v1 - v0)])
                normal = np.cross((surface.at(uv + du) - surface.at(uv - du))[0], (surface.at(uv + dv) - surface.at(uv - dv))[0])
                g = surface.geom
                got = bool(float(normal @ g.point_normal(g.invert(surface.at(uv)))[1][0]) >= 0)
            self.agrees[id(surface)] = got
        return got

    def _edge_loop(self, body: _Body, face: _Face, number: int, pointer: int) -> None:
        """One loop (508) of a face: its uses of edges, each the way the loop runs or against it. A use
        of a vertex alone is a place where the surface runs into a point: it adds no edge, and a loop
        of nothing else is that point as a bound by itself."""
        i = self.file.at(pointer)
        if self.file.kind[i] != 508:
            raise ValueError(f"entity {pointer} is used as a loop and is {_called(self.file.kind[i])}")
        f = self.file.fields(i)
        count, at = _int(f[0]), 1
        loop, lone = [], []
        for _ in range(count):
            if at + 5 > len(f):
                raise ValueError("a loop with fewer edges than it counts")
            what, where, index, agrees, flats = _int(f[at]), _int(f[at + 1]), _int(f[at + 2]), _logical(f[at + 3]), _int(f[at + 4])
            at += 5
            if flats < 0 or at + 2 * flats > len(f):
                raise ValueError("a loop with fewer curves than it counts")
            in_uv = [_int(p) for p in f[at + 1:at + 2 * flats:2]]
            at += 2 * flats
            if what == 1:
                lone.append(self._corner(body, where, index))
                continue
            if what != 0:
                raise ValueError(f"a loop with an edge of type {what}")
            k = self._edge(body, self.file.at(where), index)
            loop.append((k, agrees))
            if in_uv and face.by_parameters():
                body.flats[number, k, agrees] = [piece for p in in_uv for piece in self._pieces(p)]
        if loop:
            face.loops.append(loop)
        else:
            face.loose += lone

    def _corner(self, body: _Body, pointer: int, index: int) -> int:
        """The number in the body of a vertex: number index of a vertex list (502)."""
        i = self.file.at(pointer)
        c = body.corner_ids.get((i, index))
        if c is None:
            points = self.lists.get(i)
            if points is None:
                if self.file.kind[i] != 502:
                    raise ValueError(f"entity {pointer} is used as a vertex list and is {_called(self.file.kind[i])}")
                v = self.file.reals(i)
                count = int(v[0]) if len(v) else 0
                if count < 1 or len(v) < 1 + 3 * count:
                    raise ValueError("a vertex list with fewer vertices than it counts")
                points = self.lists[i] = self._placed(self._matrix(i), v[1:1 + 3 * count].reshape(count, 3))
            if index < 1 or index > len(points):
                raise ValueError(f"vertex {index} of a list of {len(points)}")
            c = body.corner_ids[i, index] = len(body.corner_ids)
            body.corners[c] = points[index - 1]
        return c

    def _edge(self, body: _Body, i: int, index: int) -> int:
        """The number in the body of an edge: number index of an edge list (504). Its curve is cut to
        the part between its two vertices."""
        k = body.edge_ids.get((i, index))
        if k is None:
            rows = self.lists.get(i)
            if rows is None:
                if self.file.kind[i] != 504:
                    raise ValueError(f"entity {2 * i + 1} is used as an edge list and is {_called(self.file.kind[i])}")
                f = self.file.fields(i)
                count = _int(f[0])
                if count < 1 or len(f) < 1 + 5 * count:
                    raise ValueError("an edge list with fewer edges than it counts")
                rows = self.lists[i] = [[_int(x) for x in f[1 + 5 * n:6 + 5 * n]] for n in range(count)]
            if index < 1 or index > len(rows):
                raise ValueError(f"edge {index} of a list of {len(rows)}")
            curve, start_list, start, end_list, end = rows[index - 1]
            a, b = self._corner(body, start_list, start), self._corner(body, end_list, end)
            e = _Edge(_between(self._curve(curve), body.corners[a], body.corners[b], a == b), -1)
            e.va, e.vb = a, b
            k = body.edge_ids[i, index] = len(body.edges)
            body.edges.append(e)
        return k

    # ---- bounded surfaces (143): loose faces whose boundaries say which way they run

    def _bounded(self, i: int, faces: list, edges: list) -> None:
        f = self.file.fields(i)
        if len(f) < 3:
            raise ValueError("a bounded surface of fewer than three fields")
        count = _int(f[2])
        if count < 1 or 3 + count > len(f):
            raise ValueError("a bounded surface that lists more boundaries than it has")
        self.placed.spend()
        self.found += 1
        face = _Face(self._surface(_int(f[1])), i, self.file.colour[i], self._named(i, 3 + count, f))
        for p in f[3:3 + count]:
            self._boundary_141(face, len(faces), _int(p), edges)
        faces.append(face)

    def _boundary_141(self, face: _Face, number: int, pointer: int, edges: list) -> None:
        """One boundary (141) of a bounded surface: its curves in space in order, each turned round
        where the file says so, and with each the curves in the surface's parameters that go with it."""
        i = self.file.at(pointer)
        if self.file.kind[i] != 141:
            raise ValueError(f"entity {pointer} is used as a boundary and is {_called(self.file.kind[i])}")
        f = self.file.fields(i)
        if len(f) < 4:
            raise ValueError("a boundary of fewer than four fields")
        count, at = _int(f[3]), 4
        if count < 1:
            raise ValueError("a boundary without curves")
        groups, flats = [], []
        by_parameters = face.by_parameters()
        for _ in range(count):
            if at + 3 > len(f):
                raise ValueError("a boundary with fewer curves than it counts")
            curve, sense, more = _int(f[at]), _int(f[at + 1]), _int(f[at + 2])
            at += 3
            if more < 0 or at + more > len(f):
                raise ValueError("a boundary with fewer curves than it counts")
            in_uv = [_int(p) for p in f[at:at + more]]
            at += more
            pieces = self._pieces(curve)
            if sense == 2:
                pieces = [c.backwards() for c in pieces[::-1]]
            groups.append(pieces)
            flat = [piece for p in in_uv for piece in self._pieces(p)] if in_uv and by_parameters else None
            flats.append(None if flat is None else [flat] * len(pieces))
        self._loop(face, number, groups, edges, flats if by_parameters else None)

    # ---- subfigures: a lot of entities defined once (308) and placed as often as wanted (408)

    def _instance(self, i: int, above: frozenset):
        """The node of a placed subfigure: what its definition holds, under a node that places it. What
        a definition holds is made once, however often it is placed."""
        file = self.file
        f = file.fields(i)
        d = file.at(_int(f[0]))
        if file.kind[d] != 308:
            raise ValueError(f"entity {2 * d + 1} is used as a subfigure definition and is {_called(file.kind[d])}")
        if d in above:
            raise MeshportError("This IGES file has a subfigure that holds itself")
        if len(above) >= MAX_DEPTH:
            raise MeshportError(f"This IGES file has subfigures inside subfigures more than {MAX_DEPTH} deep")
        shift = np.array([_real(x) for x in ([*f[1:4], "", "", ""])[:3]])
        scale = _real(f[4]) if len(f) > 4 and f[4] != "" else 1.0
        if scale == 0:
            raise ValueError("a subfigure placed at scale zero")
        known = self.defined.get(d)
        if known is None:
            g = file.fields(d)
            if len(g) < 3:
                raise ValueError("a subfigure definition of fewer than three fields")
            count = _int(g[2])
            if count < 0 or 3 + count > len(g):
                raise ValueError("a subfigure definition that lists more entities than it has")
            name = str(g[1]).strip() if isinstance(g[1], _Text) else ""
            nodes = self._content([file.at(_int(p)) for p in g[3:3 + count]], False, above | {d})
            known = self.defined[d] = (nodes, name or self._named(d, 3 + count, g), self._matrix(d))
        nodes, name, inner = known
        if not nodes:
            return None  # (a subfigure without faces in it is left out)
        # the definition's own matrix, then the scale, then the instance's matrix, then its shift
        matrix = np.diag([scale, scale, scale, 1.0]) @ (np.eye(4) if inner is None else _four(*inner))
        own = self._matrix(i)
        if own is not None:
            matrix = _four(*own) @ matrix
        matrix[:3, 3] += shift
        self.parts += 1
        return Node(self._named(i, 5, f) or name or f"part {self.parts}", matrix, children=[self._copied(node) for node in nodes])

    def _copied(self, node: Node) -> Node:
        """A node and all under it once more, with the same meshes: one more use of them."""
        self.nodes.spend(1)
        return Node(node.name, node.matrix.copy(), node.mesh, list(node.materials), [self._copied(child) for child in node.children])

    # ---- colours

    def _colour(self, value: int):
        """(name, red, green, blue) of a directory entry's colour: one of the eight numbered colours, or
        (negative) a pointer to a colour definition; None when it has none or it can't be followed."""
        if value in _COLOURS:
            return (_COLOUR_NAMES[value], *_COLOURS[value])
        if value >= 0:
            return None
        try:
            i = self.file.at(-value)
            if self.file.kind[i] != 314:
                return None
            f = self.file.fields(i)
            rgb = tuple(min(max(_real(x) / 100.0, 0.0), 1.0) for x in (f + ["", "", ""])[:3])
            name = str(f[3]).strip() if len(f) > 3 and isinstance(f[3], _Text) else ""
            return (name or "colour {:g} {:g} {:g}".format(*rgb), *rgb)
        except DAMAGED:
            return None

    def _paint(self, node: Node, faces: list, owners: np.ndarray) -> None:
        used = np.unique(owners).tolist()
        looks = {n: self._colour(faces[n].colour) for n in used}
        if not any(looks.values()):
            return
        keys = list(dict.fromkeys(looks.values()))
        node.materials = [Material("default") if k is None else Material(k[0], (k[1], k[2], k[3], 1.0)) for k in keys]
        if len(keys) > 1:
            slot = np.zeros(max(used) + 1, np.int64)
            for n in used:
                slot[n] = keys.index(looks[n])
            node.mesh.face_materials = slot[owners]


def _gap(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _onto(surface: _Surface, uv: np.ndarray) -> np.ndarray:
    """The whole turns that bring a boundary in a surface's parameters (points uv) onto its domain, in
    each parameter that is an angle (none in the others): a file may count an angle from another start
    than this reader does (a circular arc's from 0 to 2 pi, as the specification has it)."""
    shift = np.zeros(2)
    if surface.domain is None or not np.isfinite(uv).all() or not len(uv):
        return shift
    ends = np.array(surface.domain, np.float64).reshape(2, 2)
    for k, turn in enumerate(surface.turns):
        if turn:
            shift[k] = turn * round((ends[k].sum() - uv[:, k].min() - uv[:, k].max()) / (2 * turn))
    return shift


def _off_loop(points: np.ndarray, loop: np.ndarray) -> np.ndarray:
    """For each point, how far it is from the closed polygon through the loop's points (in lots that
    keep the table of points by sides small)."""
    step = np.roll(loop, -1, axis=0) - loop
    len2 = np.maximum(np.einsum("ij,ij->i", step, step), 1e-300)
    out = np.empty(len(points))
    rows = max(1, _LOT // max(len(loop), 1))
    for k in range(0, len(points), rows):
        d = points[k:k + rows, None, :] - loop[None]
        along = np.clip(np.einsum("pij,ij->pi", d, step) / len2, 0.0, 1.0)
        out[k:k + rows] = np.linalg.norm(d - along[:, :, None] * step, axis=2).min(axis=1)
    return out


def _straight(points: np.ndarray, weights: np.ndarray) -> bool:
    """Whether a rational B-spline surface (control points[i][j], i along its first parameter, j along
    its second, and their weights) is straight along its second parameter: every line of control points
    along it lies on a straight line, each point the same share of the way along its line as the points
    of the same number on the others, and the weights in the same proportion along every line. The
    curve of the surface along the second parameter is then a mean of points on one line through two of
    its points, so it is that line."""
    if points.shape[1] < 2:
        return False
    size = float(np.ptp(points.reshape(-1, 3), axis=0).max())
    if not size > 0:
        return False
    first = points[:, :1]
    run = points[:, -1] - points[:, 0]
    length2 = np.einsum("ij,ij->i", run, run)
    if not (length2 > (1e-9 * size) ** 2).all():
        return False
    share = np.einsum("ijk,ik->ij", points - first, run) / length2[:, None]  # how far along its line each point is
    if float(np.abs(points - first - share[:, :, None] * run[:, None]).max()) > 1e-9 * size:
        return False
    if float(np.abs(share - share[:1]).max()) > 1e-9:
        return False
    ratio = weights / weights[:, :1]
    return float(np.abs(ratio - ratio[:1]).max()) <= 1e-9 * float(ratio.max())


def _unbent(points: np.ndarray) -> bool:
    """Whether the straight lines of a surface straight along its second parameter (through the first
    and last control point of each line of them) are all parallel, as a cylinder's or an extrusion's
    are, or all run through one point, as a cone's do. Between two such lines the surface is then flat
    to the first order, which the mesher takes it to be when it cuts along them; between two lines that
    twist past each other (a saddle) it is not."""
    start, run = points[:, 0], points[:, -1] - points[:, 0]
    size = float(np.ptp(points.reshape(-1, 3), axis=0).max())
    way = run / np.linalg.norm(run, axis=1)[:, None]
    if float(np.linalg.norm(np.cross(way, way[0]), axis=1).max()) <= 1e-7:
        return True
    across = np.eye(3)[None] - way[:, :, None] * way[:, None, :]  # (each line's projection across itself)
    meet = np.linalg.lstsq(across.sum(0), np.einsum("nij,nj->i", across, start), rcond=None)[0]  # the point nearest all the lines
    return float(np.linalg.norm(np.einsum("nij,nj->ni", across, meet - start), axis=1).max()) <= 1e-7 * size


def _logical(field) -> bool:
    """A field that is true or false: written as 1 or 0 (nothing is false), by some as a word."""
    text = str(field).strip().upper().strip(".")
    if text in ("", "0", "F", "FALSE"):
        return False
    if text in ("1", "T", "TRUE"):
        return True
    return _int(field) != 0


def _four(r: np.ndarray, t: np.ndarray) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, t
    return m


def _without_flaps(positions: np.ndarray, tri: np.ndarray, owners: np.ndarray) -> tuple:
    """(positions, triangles, owners) without the pairs of triangles that have the same three corners
    and face opposite ways: such a pair lies back to back and encloses nothing. (One comes up where a
    face is cut open along a short line that ends at a point its surface runs into: on each side of
    the cut a triangle is made of the line's own points.)"""
    if len(tri) < 2:
        return positions, tri, owners
    low = tri.argmin(1)
    turned = np.stack([tri[np.arange(len(tri)), (low + k) % 3] for k in range(3)], axis=1)  # each from its lowest corner on
    key = np.stack([turned[:, 0], np.minimum(turned[:, 1], turned[:, 2]), np.maximum(turned[:, 1], turned[:, 2])], axis=1)
    n = int(tri.max()) + 1
    if n < 2 ** 21:  # the three corners as one number (in the same order as the three one after the other)
        one = (key[:, 0].astype(np.int64) * n + key[:, 1]) * n + key[:, 2]
        order = np.argsort(one, kind="stable")
        alike = np.flatnonzero(one[order][1:] == one[order][:-1])
    else:
        order = np.lexsort(key.T[::-1])
        alike = np.flatnonzero((key[order][1:] == key[order][:-1]).all(1))
    drop = np.zeros(len(tri), bool)
    for h in alike.tolist():
        a, b = order[h], order[h + 1]
        if not drop[a] and not drop[b] and turned[a, 1] != turned[b, 1]:
            drop[a] = drop[b] = True
    if not drop.any():
        return positions, tri, owners
    tri, owners = tri[~drop], owners[~drop]
    used = np.zeros(len(positions), bool)
    used[tri] = True
    return positions[used], (np.cumsum(used) - 1).astype(tri.dtype)[tri], owners


def _closed(tri: np.ndarray) -> bool:
    """Whether every edge of these triangles is an edge of exactly two of them."""
    return 2 * sum(len(h1) for h1, _ in _edge_pairs(tri, int(tri.max()) + 1)) == tri.size


def _between(curve: _Curve, a: np.ndarray, b: np.ndarray, whole: bool) -> _Curve:
    """The part of an edge's curve that the edge is: from its first vertex to its second, the way the
    curve runs (a file may give more of the curve than the edge covers, and a curve that closes may
    begin somewhere else than the edge does). whole: the edge starts and ends at one vertex."""
    ends = curve.ends()
    span = curve.hi - curve.lo
    near = 1e-6 * float(np.linalg.norm(np.ptp(curve.box(), axis=0)))
    if _gap(ends[0], a) <= near and _gap(ends[1], b) <= near:
        return curve
    t0, t1 = (float(t) for t in nearest_param(curve.f, curve.lo, curve.hi, np.stack([a, b])))
    if t0 < t1 - 1e-9 * span and not whole:
        return curve.part(t0, t1)
    if _gap(ends[0], ends[1]) > near:  # (a curve that doesn't close)
        return curve if whole or not t0 > t1 else curve.part(t1, t0).backwards()
    f, lo = curve.f, curve.lo  # on through the place where the curve begins and ends
    end = (t0 if whole else t1) + span
    return _Curve(lambda u: f(lo + np.mod(u - lo, span)), t0, end, marks=np.linspace(t0, end, 17))


def _dropped(at, jobs: list, reach: float, close: float) -> list:
    """For each job (flat, points): the parameters (u, v) of points that lie along a curve given in a
    surface's parameters (flat: its pieces; at: the surface), each point's nearest place on the curve;
    None for a job with a point further than reach from all of its curve. Where a curve ends at the
    place it starts from (within close), a first or last point at that place takes the end that the
    point next to it is nearer to along the curve.

    Each piece is looked through in each of its halves by itself (on a piece that comes round to its
    start, a point near that place is as near to the piece's first stretch as to its last). All the
    jobs of a face are looked through together: every point is followed by the same steps as when it
    is looked for alone (see _nearest), so it comes to the same place, to the last bit."""
    searches = []  # (job, piece number, piece, lo, hi, grid)
    for j, (flat, _) in enumerate(jobs):
        for k, c in enumerate(flat):
            count, middle = (17 if c.kind == "line" else 65), (c.lo + c.hi) / 2
            for lo, hi in ((c.lo, middle), (middle, c.hi)):
                searches.append((j, k, c, lo, hi, np.linspace(lo, hi, count)))
    found, there = _nearest(at, [(c, lo, hi, grid, jobs[j][1]) for j, _, c, lo, hi, grid in searches])
    state = [(np.full(len(points), np.inf), np.zeros(len(points)), np.zeros((len(points), 2))) for _, points in jobs]
    for (j, k, c, *_), t, pts_t in zip(searches, found, there):
        best, along, uv = state[j]
        off = np.linalg.norm(pts_t - jobs[j][1], axis=1)
        nearer = off < best
        best[nearer], along[nearer], uv[nearer] = off[nearer], k + (t[nearer] - c.lo) / (c.hi - c.lo), c.f(t[nearer])[:, :2]
    out: list = []
    ends, owners = [], []
    for j, ((flat, points), (best, along, uv)) in enumerate(zip(jobs, state)):
        if not (best <= reach).all():
            out.append(None)
            continue
        out.append(uv)
        if len(points) > 2:
            ends.append(np.stack([flat[0].f(np.array([flat[0].lo]))[0, :2], flat[-1].f(np.array([flat[-1].hi]))[0, :2]]))
            owners.append(j)
    if not ends:
        return out
    places = at(np.concatenate(ends))
    for n, j in enumerate(owners):
        (flat, points), (_, along, uv) = jobs[j], state[j]
        start, end = places[2 * n], places[2 * n + 1]
        last = len(points) - 1
        for i, beside in ((0, 1), (last, last - 1)):
            if _gap(points[i], start) <= close and _gap(points[i], end) <= close:
                uv[i] = ends[n][0] if along[beside] < len(flat) / 2 else ends[n][1]
    return out


_LIFT_ROWS = 4096  # places on a surface worked out at once: enough to keep numpy busy, few enough to keep memory down
_LOT = 65536  # triangles looked at once where each would take a few numbers of its own


def _basis_values(knots: np.ndarray, p: int, t: np.ndarray) -> tuple:
    """stepgeom.basis without the slopes: (span, values), the values worked out by the same steps in
    the same order, to the last bit, a column at a time."""
    n = len(knots) - p - 1
    live = np.flatnonzero(knots[p:n] < knots[p + 1:n + 1]) + p
    span = live[np.clip(np.searchsorted(knots[live], t, side="right") - 1, 0, len(live) - 1)]
    values = [np.ones(len(t))] + [None] * p
    left, right = [None] * (p + 1), [None] * (p + 1)
    for j in range(1, p + 1):
        left[j] = t - knots[span + 1 - j]
        right[j] = knots[span + j] - t
        saved = 0.0
        for r in range(j):
            temp = values[r] / (right[r + 1] + left[j - r])
            values[r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        values[j] = saved
    return span, np.stack(values, axis=1)


def _spline_at(s: BSplineCurve, t) -> np.ndarray:
    """s.evaluate(t, wrap=False), worked out by the same steps to the last bit, without the slopes the
    reader has no use for (the points of a B-spline curve of the file)."""
    t = np.clip(np.asarray(t, np.float64), s.lo, s.hi)
    span, values = _basis_values(s.knots, s.p, t)
    h = np.einsum("ni,nik->nk", values, s.cw[span[:, None] - s.p + np.arange(s.p + 1)])
    return h[:, :3] / h[:, 3:]


def _surface_at(s: BSplineSurface, uv) -> np.ndarray:
    """s.evaluate(uv), worked out by the same steps to the last bit, without the slopes (the points of
    a B-spline surface of the file, at the file's parameters)."""
    u, v = s._params(uv)
    su, bu = _basis_values(s.ku, s.pu, u)
    sv, bv = _basis_values(s.kv, s.pv, v)
    c = s.cw[(su[:, None] - s.pu + np.arange(s.pu + 1))[:, :, None], (sv[:, None] - s.pv + np.arange(s.pv + 1))[:, None, :]]
    h = np.einsum("nj,njk->nk", bv, np.einsum("ni,nijk->njk", bu, c))
    return h[:, :3] / h[:, 3:]


def _lifted_many(at, parts: list) -> tuple:
    """For each (curve in a surface's parameters, parameters along it): (the places in the surface's
    parameters, the points there). Each curve is evaluated once for all its parameters and the surface
    once for every curve's (in lots of _LIFT_ROWS): each row is worked out as it would be alone."""
    uvs: list = [None] * len(parts)
    by_curve: dict = {}
    for n, (c, _) in enumerate(parts):
        by_curve.setdefault(id(c), []).append(n)
    for ns in by_curve.values():
        ts = np.concatenate([parts[n][1] for n in ns])
        got = parts[ns[0]][0].f(ts)[:, :2] if len(ts) else np.zeros((0, 2))
        cuts = np.cumsum([len(parts[n][1]) for n in ns])[:-1]
        for n, piece in zip(ns, np.split(got, cuts)):
            uvs[n] = piece
    every = np.concatenate(uvs) if uvs else np.zeros((0, 2))
    pts = np.concatenate([at(every[a:a + _LIFT_ROWS]) for a in range(0, len(every), _LIFT_ROWS)]) if len(every) else np.zeros((0, 3))
    return uvs, np.split(pts, np.cumsum([len(uv) for uv in uvs])[:-1])


def _nearest(at, searches: list) -> tuple:
    """For each search (curve in a surface's parameters, lo, hi, grid, points): the parameter in
    [lo, hi] where the surface along the curve comes nearest each point, found as
    stepgeom.nearest_param finds it (the best of the grid, then nine rounds of closing in on nine
    places around the best so far), every search taking its steps together with the others; and the
    points of the surface there. The middle one of the nine is the best so far itself, whose point is
    known already."""
    fan = np.linspace(-1.0, 1.0, 9)
    others = np.array([0, 1, 2, 3, 5, 6, 7, 8])
    _, grids = _lifted_many(at, [(c, grid) for c, _, _, grid, _ in searches])
    ats, hs, held = [], [], []
    for (_, _, _, t, targets), pts in zip(searches, grids):
        best = np.empty(len(targets), np.int64)
        rows = max(1, 250_000 // max(len(t), 1))
        for a in range(0, len(targets), rows):
            d = targets[a:a + rows, None, :] - pts[None]
            best[a:a + rows] = np.einsum("ijk,ijk->ij", d, d).argmin(1)
        here = t[best]
        ats.append(here)
        hs.append(np.maximum(t[np.minimum(best + 1, len(t) - 1)] - here, here - t[np.maximum(best - 1, 0)]))
        held.append(pts[best])
    for _ in range(9):
        cands = [np.clip(here[:, None] + h[:, None] * fan[None], lo, hi) for here, h, (_, lo, hi, _, _) in zip(ats, hs, searches)]
        _, got = _lifted_many(at, [(c, cand[:, others].ravel()) for cand, (c, *_) in zip(cands, searches)])
        for s, (cand, pts, (_, _, _, _, targets)) in enumerate(zip(cands, got, searches)):
            n = len(targets)
            nine = np.empty((n, 9, 3))
            nine[:, others] = pts.reshape(n, 8, 3)
            nine[:, 4] = held[s]
            d = nine - targets[:, None, :]
            pick = np.einsum("ijk,ijk->ij", d, d).argmin(1)
            ats[s] = cand[np.arange(n), pick]
            held[s] = nine[np.arange(n), pick]
            hs[s] = hs[s] / 3
    return ats, held


def _clusters(points: np.ndarray, tol: float) -> np.ndarray:
    """For each point the number of the group of points it belongs to: points within tol of each
    other are one group (and so are points joined by a chain of such)."""
    n = len(points)
    label = list(range(n))
    if not n:
        return np.zeros(0, np.int64)

    def find(x):
        while label[x] != x:
            label[x] = label[label[x]]
            x = label[x]
        return x

    cell = max(tol, 1e-300) * 2.0
    keys = np.floor(points / cell).astype(np.int64)
    boxes: dict = {}
    for k, key in enumerate(map(tuple, keys.tolist())):
        boxes.setdefault(key, []).append(k)
    around = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    for (x, y, z), mine in boxes.items():
        near = [j for dx, dy, dz in around for j in boxes.get((x + dx, y + dy, z + dz), ())]
        if len(near) < 2:
            continue
        there = points[near]
        for k in mine:
            close = np.flatnonzero(np.linalg.norm(there - points[k], axis=1) <= tol)
            for j in close:
                a, b = find(k), find(near[j])
                if a != b:
                    label[max(a, b)] = min(a, b)
    return np.array([find(k) for k in range(n)], np.int64)


def _along(one: _Edge, other: _Edge, tol: float):
    """Whether two edges between the same corners run along the same path: +1 when they do and the
    same way, -1 the other way, None when they are two paths."""
    closed = one.va == one.vb
    ways = (1, -1) if closed else ((1,) if one.va == other.va else (-1,))
    for way in ways:  # the same curve, cut the same way: its points fall on each other
        if float(np.linalg.norm(one.looks - other.looks[::way], axis=1).max()) <= tol:
            return way
    span = float(np.linalg.norm(np.diff(other.looks, axis=0), axis=1).sum())
    if float(np.linalg.norm(other.looks - one.looks[2], axis=1).min()) > span:
        return None
    where = []
    for a, b in ((one, other), (other, one)):
        c = b.curve
        t = nearest_param(c.f, c.lo, c.hi, a.looks[1:4])
        if float(np.linalg.norm(c.f(t) - a.looks[1:4], axis=1).max()) > tol:
            return None
        where.append(t)
    if not closed:
        return ways[0]
    return 1 if where[0][2] > where[0][0] else -1


def _facing(positions: np.ndarray, tri: np.ndarray, owners: np.ndarray) -> np.ndarray:
    """tri with the triangles of each face turned so that across every edge two faces share they
    face the same way, and all of them out of the solid when the mesh is closed. (A trimmed surface
    doesn't say which of its sides is the outside.)"""
    if not len(tri):
        return tri
    a = tri.ravel()  # the corner each side (triangle * 3 + side) runs from
    found, pairs = [np.zeros((0, 3), np.int64)], 0
    for h1, h2 in _edge_pairs(tri, int(tri.max()) + 1):  # (a lot at a time: only the links between faces are kept)
        pairs += len(h1)
        f1, f2 = owners[h1 // 3], owners[h2 // 3]
        differ = f1 != f2
        if differ.any():
            h1, h2 = h1[differ], h2[differ]
            to1, to2 = a[h1 - h1 % 3 + _ONWARD[h1 % 3]], a[h2 - h2 % 3 + _ONWARD[h2 % 3]]
            against = (a[h1] < to1) == (a[h2] < to2)  # both run along the edge the same way: one of the two faces is turned
            found.append(np.unique(np.stack([f1[differ], f2[differ], against], axis=1), axis=0))
    closed = 2 * pairs == len(a)
    links = np.unique(np.concatenate(found), axis=0)
    del a, found
    next_to: dict = {}
    for p, q, turn in links.tolist():
        next_to.setdefault(p, []).append((q, turn))
        next_to.setdefault(q, []).append((p, turn))
    turned: dict = {}
    for first in np.unique(owners).tolist():
        if first in turned:
            continue
        turned[first] = False
        todo = [first]
        while todo:
            p = todo.pop()
            for q, turn in next_to.get(p, ()):
                if q not in turned:
                    turned[q] = turned[p] != bool(turn)
                    todo.append(q)
    flip = np.zeros(int(owners.max()) + 1, bool)
    for face, state in turned.items():
        flip[face] = state
    tri = tri.copy()
    for k in range(0, len(tri), CHUNK):
        part = tri[k:k + CHUNK]  # (the rows themselves, not a copy)
        rows = flip[owners[k:k + CHUNK]]
        part[rows] = part[rows][:, ::-1]
    if closed:  # out of the solid: the volume each triangle's corners span with the middle, added up, a lot at a time
        middle = positions.mean(0)
        share = np.empty(len(tri))
        for k in range(0, len(tri), CHUNK):
            p = positions[tri[k:k + CHUNK]]
            p -= middle
            share[k:k + CHUNK] = np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2]))
        if float(share.sum()) < 0:
            tri = tri[:, ::-1]
    return tri
