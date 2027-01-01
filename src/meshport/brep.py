"""OpenCASCADE BREP (.brep, .brp: the text kind) -> Scene: the solids and surface models of a
BREP file, as triangle meshes.

A BREP file is a boundary representation written out as tables: placements ("locations"), curves
in the parameters of a surface, curves in space, surfaces, and then the shapes themselves, each
listing the shapes it is made of: a solid its shells, a shell its faces, a face its wires, a wire
its edges, an edge its two vertices. This reads the tables, follows that chain and hands the
faces to the same mesher STEP files go to (stepmesh.py), with the same curves and surfaces
(stepgeom.py). Written from the format's published description, the "BRep Format" page of
OpenCASCADE's documentation, and nothing else; the one thing that page leaves out, how a periodic
B-spline is laid out, was worked out from the points gmsh gives for hand-written files (see
_round_knots).

An edge is cut along its curve in space between the two parameters the file gives for it; an
edge that has no curve in space, only a curve in the parameters of a surface, is that curve laid
on that surface. A BREP file names no unit: its lengths are taken as millimetres, as gmsh takes
them. When a file has solids, only the solids are read. Every solid is a mesh of its own, made
once and shown by a node at each place the file puts it; how fine goes by the solid's own size.
The format has no names or colours. What this reader doesn't know is refused by name, never
skipped.
"""

from __future__ import annotations

import math
import os
import re

import numpy as np

from .scene import DAMAGED, MAX_NODES, Budget, Mesh, MeshportError, Node, Scene
from .step import DETAIL, GAP, MAX_POINTS, MAX_TRIANGLES
from .stepgeom import (
    MAX_EDGE_POINTS,
    TWO_PI,
    BSplineCurve,
    BSplineSurface,
    Cone,
    Conic,
    Cylinder,
    Extrusion,
    Hyperbola,
    Line,
    Offset,
    Parabola,
    Plane,
    Quality,
    Revolution,
    Sphere,
    Torus,
    expand_knots,
    refine_params,
    unit,
)
from .stepmesh import Mesher

MAX_DEPTH = 32          # curves and surfaces that stand for other curves and surfaces
MAX_PLACED = 4_000_000  # faces one file may place, copies included
_VERSIONS = (1, 2, 3)
_SHAPES = {"Ve": "a vertex", "Ed": "an edge", "Wi": "a wire", "Fa": "a face", "Sh": "a shell", "So": "a solid",
           "CS": "a compsolid", "Co": "a compound"}
_CONTINUITY = ("C0", "C1", "C2", "C3", "CN", "G1", "G2")
_UP = np.array([[1.0, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])  # CAD's Z up -> the scene's Y up
_VERSION = re.compile(rb"CASCADE Topology V(\d+)")
_NUMBER = re.compile(r"(\d+)(.*)")


def _unread(name: str) -> MeshportError:
    return MeshportError(f"This BREP file uses {name}, which meshport can't read yet")


def detect(data: bytes) -> bool:
    """Whether these are the first bytes of a BREP file, text or binary."""
    return b"CASCADE Topology V" in data[:512]


def read(data: bytes, base_dir: str | os.PathLike | None = None, detail: str = "normal") -> Scene:
    if detail not in DETAIL:
        raise MeshportError(f"Detail is one of {', '.join(DETAIL)}, not {detail!r}")
    try:
        with np.errstate(all="ignore"):
            return _Reader(data, detail).scene()
    except DAMAGED as e:
        raise MeshportError(f"This BREP file is damaged ({type(e).__name__}: {e})") from e


class _Words:
    """The file after its first lines, as the words between its spaces and line ends, read in order."""

    def __init__(self, text: str):
        self.t, self.i = text.split(), 0

    def word(self) -> str:
        if self.i >= len(self.t):
            raise ValueError("the file ends early")
        self.i += 1
        return self.t[self.i - 1]

    def peek(self) -> str:
        return self.t[self.i] if self.i < len(self.t) else ""

    def int(self) -> int:
        return int(self.word())

    def count(self) -> int:
        n = int(self.word())
        if not 0 <= n <= len(self.t):  # (nothing can be listed more often than the file has words)
            raise ValueError(f"a count of {n}")
        return n

    def flag(self) -> bool:
        w = self.word()
        if w not in ("0", "1"):
            raise ValueError(f"{w[:20]!r} where 0 or 1 belongs")
        return w == "1"

    def real(self) -> float:
        v = float(self.word())
        if not math.isfinite(v):
            raise ValueError("a number without a value")
        return v

    def reals(self, n: int) -> np.ndarray:
        if n < 0 or self.i + n > len(self.t):
            raise ValueError("the file ends early")
        out = np.array(self.t[self.i:self.i + n], np.float64)
        if not np.isfinite(out).all():
            raise ValueError("a number without a value")
        self.i += n
        return out

    def skip(self, n: int) -> None:
        if n < 0 or self.i + n > len(self.t):
            raise ValueError("the file ends early")
        self.i += n


# ---- the tables: every record as the numbers it holds, made into a curve or a surface when first asked for

def _spline_record(w: _Words, size: int) -> tuple:
    """A B-spline curve's record, in space (size 3) or in a surface's parameters (size 2)."""
    rational, periodic = w.flag(), w.flag()
    degree, count, knots = w.int(), w.count(), w.count()
    poles = w.reals(count * (size + rational)).reshape(count, size + rational)
    return (7, rational, periodic, degree, poles, w.reals(2 * knots).reshape(knots, 2))


def _curve_record(w: _Words, depth: int = 0) -> tuple:
    if depth > MAX_DEPTH:
        raise ValueError("curves that stand for each other without end")
    kind = w.int()
    if kind == 1:
        return (1, w.reals(6))
    if kind in (2, 4):
        return (kind, w.reals(13))
    if kind in (3, 5):
        return (kind, w.reals(14))
    if kind == 6:
        rational, degree = w.flag(), w.count()
        return (6, rational, degree, w.reals((degree + 1) * (3 + rational)).reshape(degree + 1, 3 + rational))
    if kind == 7:
        return _spline_record(w, 3)
    if kind == 8:
        return (8, w.reals(2), _curve_record(w, depth + 1))
    if kind == 9:
        return (9, w.real(), w.reals(3), _curve_record(w, depth + 1))
    raise _unread(f"a curve of kind {kind}")


def _curve2_record(w: _Words, depth: int = 0) -> tuple:
    if depth > MAX_DEPTH:
        raise ValueError("curves that stand for each other without end")
    kind = w.int()
    if kind == 1:
        return (1, w.reals(4))
    if kind in (2, 4):
        return (kind, w.reals(7))
    if kind in (3, 5):
        return (kind, w.reals(8))
    if kind == 6:
        rational, degree = w.flag(), w.count()
        return (6, rational, degree, w.reals((degree + 1) * (2 + rational)).reshape(degree + 1, 2 + rational))
    if kind == 7:
        return _spline_record(w, 2)
    if kind == 8:
        return (8, w.reals(2), _curve2_record(w, depth + 1))
    if kind == 9:
        return (9, w.real(), _curve2_record(w, depth + 1))
    raise _unread(f"a 2D curve of kind {kind}")


def _surface_record(w: _Words, depth: int = 0) -> tuple:
    if depth > MAX_DEPTH:
        raise ValueError("surfaces that stand for each other without end")
    kind = w.int()
    if kind == 1:
        return (1, w.reals(12))
    if kind in (2, 4):
        return (kind, w.reals(13))
    if kind in (3, 5):
        return (kind, w.reals(14))
    if kind == 6:
        return (6, w.reals(3), _curve_record(w))
    if kind == 7:
        return (7, w.reals(6), _curve_record(w))
    if kind == 8:
        rational = w.flag() | w.flag()
        nu, nv = w.count() + 1, w.count() + 1
        return (8, rational, w.reals(nu * nv * (3 + rational)).reshape(nu, nv, 3 + rational))
    if kind == 9:
        rational = w.flag() | w.flag()
        periodic = (w.flag(), w.flag())  # along u, along v
        pu, pv, nu, nv, ku, kv = w.int(), w.int(), w.count(), w.count(), w.count(), w.count()
        poles = w.reals(nu * nv * (3 + rational)).reshape(nu, nv, 3 + rational)
        return (9, rational, periodic, pu, pv, poles, w.reals(2 * ku).reshape(ku, 2), w.reals(2 * kv).reshape(kv, 2))
    if kind == 10:
        return (10, w.reals(4), _surface_record(w, depth + 1))
    if kind == 11:
        return (11, w.real(), _surface_record(w, depth + 1))
    raise _unread(f"a surface of kind {kind}")


def _axes(v: np.ndarray) -> tuple:
    """(origin, x, y, z) from a record's point and its three directions, the axis first."""
    z, x, y = unit(v[3:6]), unit(v[6:9]), unit(v[9:12])
    if max(abs(float(x @ y)), abs(float(y @ z)), abs(float(z @ x))) > 1e-6:
        raise ValueError("directions that are not at right angles")
    if float(np.cross(x, y) @ z) < 0:
        raise _unread("a left-handed set of axes")
    return v[:3], x, y, z


def _bezier_knots(degree: int) -> np.ndarray:
    return np.repeat([0.0, 1.0], degree + 1)


def _knots(pairs: np.ndarray, count: int, degree: int) -> np.ndarray:
    mults = pairs[:, 1]
    if (mults != np.round(mults)).any() or (np.abs(mults) > 1e6).any():
        raise ValueError("B-spline knots don't fit its control points")
    return expand_knots(pairs[:, 0], mults.astype(np.int64), count, degree)


# Periodic B-splines (a record's periodic flag set). The format's description gives the flag as "0"
# and no layout for when it is 1, so the layout was worked out against gmsh 4.15.2 run as a black
# box (nothing of OpenCASCADE's or gmsh's own code was read): BREP files with one edge or one face
# on a periodic record were written by hand, gmsh opened them, and the points its getValue() gave
# were compared with every way of matching the file's poles to the knots. What fits, to 3e-16 of the
# shape's size where the next best way is 8% to 58% of it off:
#
# - The record holds the knots of one period, each with how often it counts. The last knot counts
#   as often as the first, none more often than the degree, and there is one pole for each count
#   of every knot but the last. (gmsh refuses a record that breaks any of these.)
# - The knots go on for ever, a period on and a period back, and so do the poles, the last
#   followed by the first again.
# - The file's first pole goes with the first basis function that is not zero where the curve
#   starts: the one that begins degree knots (counted with how often they count) before the last
#   copy of the first knot. Each pole after it goes with the next basis function.
# - The curve is given on the whole period; past its ends it comes round again.
# - A surface has a periodic flag for u and one for v, in that order, and the same holds along each.
#
# Evidence: 13 curves (degrees 1 to 5, the first knot counted once up to degree times, even and
# uneven knots, with and without weights) and 9 surfaces (periodic along u, along v and both,
# with and without weights), all hand-written; and in the 15 files gmsh wrote that hold periodic
# B-splines, the 120 curves of their edges in a surface's parameters (11 of them periodic
# themselves), laid on that surface, land on the edge's curve in space within 4e-5 of the part's
# size (those 11 within 6e-9), and miss it by 2e-3 or more with the poles listed one place on.
# The tests hold seven of the hand-written records with gmsh's points. So a periodic B-spline is
# read as the open one it equals: the knots of one period with degree more on either side, and
# the first degree poles once more after the last.

def _round_knots(pairs: np.ndarray, count: int, degree: int) -> tuple:
    """(the knots, which of the file's poles each control point is) of the open B-spline that a
    periodic one with these knots and count poles equals."""
    values, mults = pairs[:, 0], pairs[:, 1]
    if len(pairs) < 2 or (mults != np.round(mults)).any() or (mults < 1).any() or (mults > degree).any() \
            or mults[0] != mults[-1] or int(mults[:-1].sum()) != count or not (np.diff(values) > 0).all():
        raise ValueError("a periodic B-spline's knots don't fit its control points")
    mults = mults.astype(np.int64)
    one = np.repeat(values[:-1], mults[:-1])  # one period, the first copy of the first knot at 0
    at = np.arange(count + 2 * degree + 1) + int(mults[0]) - 1 - degree
    knots = one[at % count] + (values[-1] - values[0]) * (at // count)
    knots[(at >= count) & (at < count + mults[0])] = values[-1]  # (the last knot as the file has it, to the digit)
    return knots, np.arange(count + degree) % count


def _spline_curve(rec: tuple, size: int) -> BSplineCurve:
    """A B-spline record as a curve: in space (size 3), or flat with z = 0 (size 2)."""
    _, rational, periodic, degree, poles, pairs = rec
    if periodic:
        knots, which = _round_knots(pairs, len(poles), degree)
        poles = poles[which]
    else:
        knots = _knots(pairs, len(poles), degree)
    points = poles[:, :3] if size == 3 else np.concatenate([poles[:, :2], np.zeros((len(poles), 1))], axis=1)
    curve = BSplineCurve(degree, points, knots, poles[:, size] if rational else None)
    if periodic:
        curve.period = curve.hi - curve.lo
    return curve


class _OffsetCurve:
    """A curve a fixed distance off another: at each point, across both the other curve's own
    direction there and a direction given once."""
    period = None

    def __init__(self, base, factor: float, across, distance: float):
        self.base, self.k, self.across, self.d = base, factor, np.asarray(across, np.float64), float(distance)

    def evaluate(self, t):
        point, slope = self.base.slope(np.asarray(t, np.float64) * self.k)
        side = np.cross(slope, self.across)
        length = np.linalg.norm(side, axis=1, keepdims=True)
        return point + self.d * np.divide(side, length, out=np.zeros_like(side), where=length > 1e-300)

    def box(self):
        return np.zeros((0, 3))


def _make_curve(rec: tuple) -> tuple:
    """(the curve, what the file's parameter is multiplied by to give the curve's own)."""
    kind = rec[0]
    if kind == 1:
        return Line(rec[1][:3], unit(rec[1][3:6])), 1.0
    if kind == 2:
        return Conic(_axes(rec[1]), rec[1][12], rec[1][12]), 1.0
    if kind == 3:
        return Conic(_axes(rec[1]), rec[1][12], rec[1][13]), 1.0
    if kind == 4:  # the file's parabola is origin + u^2 / (4 f) x + u y
        focal = float(rec[1][12])
        if focal == 0:
            return Line(rec[1][:3], _axes(rec[1])[1]), 1.0
        return Parabola(_axes(rec[1]), focal), 1 / (2 * focal)
    if kind == 5:
        return Hyperbola(_axes(rec[1]), rec[1][12], rec[1][13]), 1.0
    if kind == 6:
        _, rational, degree, poles = rec
        return BSplineCurve(degree, poles[:, :3], _bezier_knots(degree), poles[:, 3] if rational else None), 1.0
    if kind == 7:
        return _spline_curve(rec, 3), 1.0
    if kind == 8:
        return _make_curve(rec[2])
    base, factor = _make_curve(rec[3])
    return _OffsetCurve(base, factor, unit(rec[2]), rec[1]), 1.0


def _make_curve2(rec: tuple):
    """A curve in a surface's parameters, as a function from its parameter to (u, v)."""
    kind = rec[0]
    if kind == 9:
        raise _unread("an offset curve in a surface's parameters")
    if kind == 8:
        return _make_curve2(rec[2])
    if kind == 6:
        _, rational, degree, poles = rec
        flat = np.concatenate([poles[:, :2], np.zeros((len(poles), 1))], axis=1)
        curve = BSplineCurve(degree, flat, _bezier_knots(degree), poles[:, 2] if rational else None)
        return lambda t: curve.evaluate(t, wrap=False)[:, :2]
    if kind == 7:
        curve, periodic = _spline_curve(rec, 2), bool(rec[2])  # (only a periodic one comes round again past its ends)
        return lambda t: curve.evaluate(t, wrap=periodic)[:, :2]
    v = rec[1]
    p, x = v[:2], unit(v[2:4])
    if kind == 1:
        return lambda t: p + t[:, None] * x
    y = unit(v[4:6])
    if abs(float(x @ y)) > 1e-6:
        raise ValueError("directions that are not at right angles")
    if kind in (2, 3):
        a, b = float(v[6]), float(v[-1])
        return lambda t: p + a * np.cos(t)[:, None] * x + b * np.sin(t)[:, None] * y
    if kind == 4:
        focal = float(v[6])
        if focal == 0:
            return lambda t: p + t[:, None] * x
        return lambda t: p + (t * t / (4 * focal))[:, None] * x + t[:, None] * y
    a, b = float(v[6]), float(v[7])
    return lambda t: p + a * np.cosh(t)[:, None] * x + b * np.sinh(t)[:, None] * y


def _swept(rec: tuple) -> tuple:
    curve, factor = _make_curve(rec)
    if isinstance(curve, _OffsetCurve):
        raise _unread("an offset curve swept into a surface")
    return curve, factor


def _make_surface(rec: tuple) -> tuple:
    """(the surface, what the file's u and v are multiplied by to give the surface's own)."""
    kind = rec[0]
    if kind == 1:
        return Plane(_axes(rec[1])), (1.0, 1.0)
    if kind == 2:
        return Cylinder(_axes(rec[1]), rec[1][12]), (1.0, 1.0)
    if kind == 3:  # the file's v runs along the cone's side, the cone's own along its axis
        angle = float(rec[1][13])
        return Cone(_axes(rec[1]), rec[1][12], angle), (1.0, math.cos(angle))
    if kind == 4:
        return Sphere(_axes(rec[1]), rec[1][12]), (1.0, 1.0)
    if kind == 5:
        return Torus(_axes(rec[1]), rec[1][12], rec[1][13]), (1.0, 1.0)
    if kind == 6:
        curve, factor = _swept(rec[2])
        return Extrusion(curve, unit(rec[1])), (factor, 1.0)
    if kind == 7:
        curve, factor = _swept(rec[2])
        try:
            return Revolution(curve, rec[1][:3], unit(rec[1][3:6])), (1.0, factor)
        except ValueError:
            if not isinstance(curve, (Hyperbola, Parabola)):
                raise
            raise _unread(f"a {type(curve).__name__.lower()} turned about an axis outside its plane") from None
    if kind == 8:
        _, rational, poles = rec
        pu, pv = poles.shape[0] - 1, poles.shape[1] - 1
        return BSplineSurface(pu, pv, poles[..., :3], _bezier_knots(pu), _bezier_knots(pv),
                              poles[..., 3] if rational else None), (1.0, 1.0)
    if kind == 9:
        _, rational, periodic, pu, pv, poles, ku, kv = rec
        if periodic[0]:
            ku, which = _round_knots(ku, poles.shape[0], pu)
            poles = poles[which]
        else:
            ku = _knots(ku, poles.shape[0], pu)
        if periodic[1]:
            kv, which = _round_knots(kv, poles.shape[1], pv)
            poles = poles[:, which]
        else:
            kv = _knots(kv, poles.shape[1], pv)
        surface = BSplineSurface(pu, pv, poles[..., :3], ku, kv, poles[..., 3] if rational else None)
        surface.period = tuple(float(surface.span[axis]) if periodic[axis] else surface.period[axis] for axis in (0, 1))
        return surface, (1.0, 1.0)
    base, factors = _make_surface(rec[2])
    return (base if kind == 10 else Offset(base, rec[1])), factors


def _moved(g, m: np.ndarray, s: float):
    """The curve or surface g where the placement m (which scales by s) puts it."""
    a, turn = m[:3, :3], m[:3, :3] / s

    def point(p):
        return a @ p + m[:3, 3]

    def axes():
        return point(g.o), turn @ g.x, turn @ g.y, turn @ g.z

    if isinstance(g, Line):
        return Line(point(g.point), a @ g.direction)
    if isinstance(g, Conic):
        return Conic(axes(), g.a * s, g.b * s)
    if isinstance(g, Hyperbola):
        return Hyperbola(axes(), g.a * s, g.b * s)
    if isinstance(g, Parabola):
        return Parabola(axes(), g.f * s)
    if isinstance(g, BSplineCurve):
        return BSplineCurve(g.p, g.points @ a.T + m[:3, 3], g.knots, g.cw[:, 3])
    if isinstance(g, Plane):
        return Plane(axes())
    if isinstance(g, Cylinder):
        return Cylinder(axes(), g.r * s)
    if isinstance(g, Cone):
        return Cone(axes(), g.r * s, math.atan(g.slope))
    if isinstance(g, Sphere):
        return Sphere(axes(), g.r * s)
    if isinstance(g, Torus):
        return Torus(axes(), g.major * s, g.minor * s)
    if isinstance(g, BSplineSurface):
        return BSplineSurface(g.pu, g.pv, g.points @ a.T + m[:3, 3], g.ku, g.kv, g.cw[..., 3])
    if isinstance(g, Offset):
        return Offset(_moved(g.basis, m, s), g.d * s)
    if isinstance(g, Revolution):
        return Revolution(_moved(g.curve, m, s), point(g.a), turn @ g.z)
    if isinstance(g, Extrusion):
        return Extrusion(_moved(g.curve, m, s), a @ g.v)
    raise _unread(f"a moved {type(g).__name__}")


class _Reader:
    def __init__(self, data: bytes, detail: str):
        head = data[:512]
        found = _VERSION.search(head)
        if found is None:
            raise MeshportError("This is not a BREP file: it has no \"CASCADE Topology\" line")
        if head[:found.start()].endswith(b"Open "):
            raise _unread("the binary kind of BREP")
        self.version = int(found.group(1))
        if self.version not in _VERSIONS:
            raise _unread(f"version {self.version} of the format")
        end = data.find(b"\n", found.end())
        self.w = w = _Words(data[end if end >= 0 else len(data):].decode("latin-1"))
        self.share, self.steps = DETAIL[detail]
        self.gap = GAP[detail]
        self.budget = Budget(MAX_POINTS, f"This BREP file makes too much geometry (over {MAX_POINTS:,} points); it may be "
                                         "damaged or made to stall the reader")
        self.placed_faces = Budget(MAX_PLACED, f"This BREP file places too many faces (over {MAX_PLACED:,}); it may be damaged")
        self.cache: dict = {}
        # placements: number 0 stands still; each other is a matrix, and the same matrix is one number
        self.places: list = [None]
        self.scales: list = [1.0]
        self.by_matrix: dict = {tuple(np.eye(4)[:3].ravel()): 0}
        self.steps_to: dict = {}
        self.locations = self._locations()
        self.curves2 = [_curve2_record(w) for _ in range(self._section("Curve2ds"))]
        self.curves = [_curve_record(w) for _ in range(self._section("Curves"))]
        for _ in range(self._section("Polygon3D")):  # lines of points along edges: the curves say more
            count, known = w.count(), w.flag()
            w.skip(1 + 3 * count + (count if known else 0))
        for _ in range(self._section("PolygonOnTriangulations")):
            count = w.count()
            w.skip(count)
            if w.word() != "p":
                raise ValueError("a line of triangle corners without its p")
            w.skip(1)
            if w.flag():
                w.skip(count)
        self.surfaces = [_surface_record(w) for _ in range(self._section("Surfaces"))]
        for _ in range(self._section("Triangulations")):  # triangles someone made before: these are made anew
            nodes, triangles, known = w.count(), w.count(), w.flag()
            normals = self.version >= 3 and w.flag()
            w.skip(1 + 3 * nodes + (2 * nodes if known else 0) + 3 * triangles + (3 * nodes if normals else 0))
        # After an edge's curve on a surface, version 2 writes the curve's two end points out again (four
        # numbers). The description has them "in version 2 or later"; OpenCASCADE itself (as gmsh runs
        # it) reads a version 3 file only without them. So version 3 is read as described, and when
        # that cannot be read, without them.
        self.ends = 4 if self.version >= 2 else 0
        at = w.i
        try:
            self._shapes()
        except DAMAGED:
            if self.version != 3:
                raise
            w.i, self.ends = at, 0
            self._shapes()

    def _section(self, name: str) -> int:
        got = self.w.word()
        if got != name:
            raise ValueError(f"{got[:30]!r} where the {name} table belongs")
        return self.w.count()

    def _locations(self) -> list:
        w, out = self.w, [None]
        for _ in range(self._section("Locations")):
            kind = w.int()
            m = np.eye(4)
            if kind == 1:
                m[:3] = w.reals(12).reshape(3, 4)
            elif kind == 2:  # others before it, each raised to a power, one after the other
                while True:
                    which = w.int()
                    if which == 0:
                        break
                    power = w.int()
                    if not 1 <= which < len(out) or abs(power) > 1000:
                        raise ValueError(f"a location made of location {which} to the power {power}")
                    m = m @ np.linalg.matrix_power(out[which], power)
            else:
                raise ValueError(f"a location of kind {kind}")
            # a movement of space: a turn, a shift and one scale for all directions (below zero: mirrored)
            det = float(np.linalg.det(m[:3, :3]))
            if not (np.isfinite(m).all() and abs(det) > 1e-30):
                raise ValueError("a location without size")
            turn = m[:3, :3] / math.copysign(abs(det) ** (1 / 3), det)
            if np.abs(turn @ turn.T - np.eye(3)).max() > 1e-6:
                raise ValueError("a location that bends space")
            out.append(m)
        return out

    def _shapes(self) -> None:
        """The table of shapes: for each its kind, its own values and the shapes it is made of, as
        (way round, which shape, which location)."""
        w = self.w
        total = self._section("TShapes")
        self.kind, self.data, self.subs = [], [], []
        for index in range(total):
            kind = w.word()
            if kind not in _SHAPES:
                raise ValueError(f"{kind[:30]!r} where a shape belongs")
            data = None
            if kind == "Ve":
                tolerance, point = w.real(), w.reals(3)
                while True:  # where the vertex lies on curves and surfaces: its point says it already
                    w.skip(1)
                    how = w.int()
                    if how == 0:
                        break
                    if how not in (1, 2, 3):
                        raise ValueError(f"a vertex placed in a way numbered {how}")
                    w.skip(2 if how == 1 else 3)
                data = (tolerance, point)
            elif kind == "Ed":
                w.skip(1)  # its tolerance
                w.flag()
                w.flag()
                data = self._edge(w.flag())
            elif kind == "Fa":
                w.flag()  # (whether its surface's own ends bound it)
                w.skip(1)  # its tolerance
                data = (w.int(), w.int())
                if w.peek() == "2":  # triangles someone made of it before
                    w.skip(2)
            flags = w.word()
            if len(flags) != 7 or flags.strip("01"):
                raise ValueError(f"{flags[:30]!r} where a shape's seven flags belong")
            subs = []
            while True:
                item = w.word()
                if item == "*":
                    break
                if item[0] not in "+-ie" or not item[1:].isdigit():
                    raise ValueError(f"{item[:30]!r} where a shape's part belongs")
                which = total - int(item[1:])  # counted back from the end of the table
                if not 0 <= which < index:
                    raise ValueError(f"a shape made of shape {item[1:]}, which is not above it")
                subs.append((item[0], which, w.int()))
            self.kind.append(kind)
            self.data.append(data)
            self.subs.append(subs)
        item = w.word()
        if item[0] not in "+-ie" or not item[1:].isdigit() or not 1 <= int(item[1:]) <= total:
            raise ValueError(f"{item[:30]!r} where the whole shape belongs")
        self.root = (item[0], total - int(item[1:]), w.int())
        self.w = None  # (the words are no longer needed: room for the mesh)

    def _edge(self, degenerated: bool) -> tuple:
        """(whether the edge is one point, its curve in space as (curve, location, first, last) or None,
        its curves on surfaces as (2D curve, surface, location, first, last))."""
        w = self.w
        curve, flat, ends = None, [], self.ends
        while True:
            how = w.int()
            if how == 0:
                break
            if how == 1:
                found = (w.int(), w.int(), w.real(), w.real())
                curve = curve or found
            elif how == 2:
                flat.append((w.int(), w.int(), w.int(), w.real(), w.real()))
                w.skip(ends)
            elif how == 3:  # on a surface that closes on itself: one curve for each side of the seam
                first = w.int()
                second = _NUMBER.fullmatch(w.word())  # (written without a space before what follows it)
                if second is None or (second.group(2) or w.word()) not in _CONTINUITY:
                    raise ValueError("an edge on a seam without its two curves")
                flat.append((first, w.int(), w.int(), w.real(), w.real()))
                w.skip(ends)
            elif how == 4:
                if w.word() not in _CONTINUITY:
                    raise ValueError("an edge between two faces without how smoothly they meet")
                w.skip(4)
            elif how == 5:
                w.skip(2)
            elif how == 6:
                w.skip(3)
            elif how == 7:
                w.skip(4)
            else:
                raise ValueError(f"an edge given in a way numbered {how}")
        return degenerated, curve, flat

    # ---- placements

    def _place(self, parent: int, location: int) -> int:
        """The number of the placement that is location, seen from inside placement parent."""
        if location == 0:
            return parent
        got = self.steps_to.get((parent, location))
        if got is None:
            if not 1 <= location < len(self.locations):
                raise ValueError(f"there is no location {location}")
            m = self.locations[location] if parent == 0 else self.places[parent] @ self.locations[location]
            if not np.isfinite(m).all():
                raise ValueError("a location without size")
            key = tuple(np.round(m[:3], 12).ravel())
            got = self.by_matrix.get(key)
            if got is None:
                got = self.by_matrix[key] = len(self.places)
                det = float(np.linalg.det(m[:3, :3]))
                self.places.append(m)
                self.scales.append(math.copysign(abs(det) ** (1 / 3), det))
            self.steps_to[parent, location] = got
        return got

    def _at(self, place: int, points: np.ndarray) -> np.ndarray:
        m = self.places[place]
        return points if m is None else points @ m[:3, :3].T + m[:3, 3]

    def _inside(self, place: int) -> float:
        """The scale of a placement inside a solid: it may shift, turn and scale, not mirror."""
        s = self.scales[place]
        if s < 0:
            raise _unread("a mirrored placement inside a solid")
        return s

    @staticmethod
    def _turned(way: str, what: str) -> bool:
        if way in "ie":
            raise _unread(f"{what} marked internal or external")
        return way == "-"

    # ---- curves and surfaces

    def _curve(self, number: int) -> tuple:
        got = self.cache.get(("curve", number))
        if got is None:
            if not 1 <= number <= len(self.curves):
                raise ValueError(f"there is no curve {number}")
            got = self.cache["curve", number] = _make_curve(self.curves[number - 1])
        return got

    def _surface(self, number: int, place: int = 0) -> tuple:
        got = self.cache.get(("surface", number, place))
        if got is None:
            if not 1 <= number <= len(self.surfaces):
                raise ValueError(f"there is no surface {number}")
            if place:
                surface, factors = self._surface(number)
                got = _moved(surface, self.places[place], self._inside(place)), factors
            else:
                got = _make_surface(self.surfaces[number - 1])
            self.cache["surface", number, place] = got
        return got

    def _box(self, box: np.ndarray, place: int) -> np.ndarray:
        if not len(box) or not place:
            return box
        lo, hi = box
        return self._at(place, np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]))

    # ---- what there is to mesh: solids, or else shells and loose faces, and where each is put

    def _units(self) -> list:
        """(the shape's faces as (face, turned inside out, placement inside the shape), its placements)."""
        found: dict = {"So": {}, "Sh": {}, "Fa": {}}
        way, index, location = self.root
        todo = [(index, self._turned(way, "the whole shape"), self._place(0, location))]
        spend = Budget(MAX_NODES, f"This BREP file places too many parts (over {MAX_NODES:,}); it may be damaged")
        while todo:
            index, turned, place = todo.pop()
            spend.spend()
            kind = self.kind[index]
            if kind in found:
                found[kind].setdefault((index, turned), []).append(place)
            elif kind in ("Co", "CS"):
                for way, child, location in reversed(self.subs[index]):
                    if self.kind[child] in ("So", "Sh", "Fa", "Co", "CS"):
                        todo.append((child, turned != self._turned(way, _SHAPES[self.kind[child]]), self._place(place, location)))
        units = []
        if found["So"]:
            for (index, turned), places in found["So"].items():
                units.append((self._faces(index, turned), places))
        else:
            for (index, turned), places in found["Sh"].items():
                units.append((self._faces(index, turned), places))
            loose: dict = {}  # faces in no shell, put in one place together: one mesh, so they share their edges
            for (index, turned), places in found["Fa"].items():
                for place in places:
                    loose.setdefault(place, []).append((index, turned, 0))
            units += [(faces, [place]) for place, faces in loose.items()]
        if not units:
            raise MeshportError("This BREP file has no solids or surfaces in it")
        return units

    def _faces(self, index: int, turned: bool) -> list:
        out, todo = [], [(index, turned, 0)]
        while todo:
            index, turned, place = todo.pop()
            self.placed_faces.spend()
            if self.kind[index] == "Fa":
                out.append((index, turned, place))
                continue
            for way, child, location in reversed(self.subs[index]):
                if self.kind[child] not in ("Ve", "Ed", "Wi"):
                    todo.append((child, turned != self._turned(way, _SHAPES[self.kind[child]]), self._place(place, location)))
        return out

    # ---- one solid: its faces, wires and edges

    def _ends(self, edge: tuple) -> tuple:
        """The vertex an edge starts at and the one it ends at, each as (vertex, placement) or None."""
        got = self.cache.get(("ends", edge))
        if got is None:
            start = end = None
            for way, child, location in self.subs[edge[0]]:
                if self.kind[child] != "Ve":
                    raise _unread(f"{_SHAPES[self.kind[child]]} in an edge")
                if way == "+" and start is None:
                    start = (child, self._place(edge[1], location))
                elif way == "-" and end is None:
                    end = (child, self._place(edge[1], location))
            got = self.cache["ends", edge] = (start, end)
        return got

    def _vertex_point(self, vertex: tuple) -> np.ndarray:
        return self._at(vertex[1], self.data[vertex[0]][1][None])[0]

    def _wire(self, index: int, place: int, turned: bool) -> list:
        """The loops of a wire: each a list of (edge, forward) in the order they join end to start."""
        uses = []
        for way, child, location in self.subs[index]:
            kind = self.kind[child]
            if kind == "Ve":
                continue
            if kind != "Ed":
                raise _unread(f"{_SHAPES[kind]} in a wire")
            uses.append(((child, self._place(place, location)), self._turned(way, "an edge of a wire") == turned))
        if turned:
            uses.reverse()
        if len(uses) < 2:
            return [uses] if uses else []

        def start(use):
            return self._ends(use[0])[0 if use[1] else 1]

        def end(use):
            return self._ends(use[0])[1 if use[1] else 0]

        n = len(uses)
        if any(start(use) is None or end(use) is None for use in uses):
            return [uses]
        for order in (uses, uses[::-1]):  # as listed, or listed back to front
            if all(end(order[i]) == start(order[(i + 1) % n]) for i in range(n)):
                return [order]
        # in any other order: pieced together, each edge on from where the one before it ends
        left, loops = set(range(n)), []
        while left:
            first = at = min(left)
            left.discard(at)
            loop = [uses[at]]
            while True:
                here = end(uses[at])
                on = [i for i in sorted(left) if start(uses[i]) == here]
                if not on:
                    if here != start(uses[first]):
                        raise MeshportError("A face of this BREP file has an outline that doesn't close")
                    break
                # not straight back along the edge just walked, when there is another way on
                at = min(on, key=lambda i: (uses[i][0] == uses[at][0], min((i - at) % n, (at - i) % n)))
                left.discard(at)
                loop.append(uses[at])
            loops.append(loop)
        return loops

    def _topology(self, faces: list):
        """Every face as (surface, turned inside out, loops of (edge, forward), loose vertices), and
        the box around the solid, from its corner points and from what closes without any."""
        out, corners, boxes = [], set(), []
        for index, turned, place in faces:
            number, location = self.data[index]
            if number == 0:
                raise _unread("a face without a surface")
            surface = self._surface(number, self._place(place, location))[0]
            loops, loose = [], []
            for way, child, sub in self.subs[index]:
                kind = self.kind[child]
                if kind == "Ve":
                    loose.append((child, self._place(place, sub)))
                elif kind == "Wi":
                    loops += self._wire(child, self._place(place, sub), self._turned(way, "a wire of a face") != turned)
                else:
                    raise _unread(f"{_SHAPES[kind]} in a face, outside any wire")
            for loop in loops:
                for edge, _ in loop:
                    start, end = self._ends(edge)
                    corners.update(v for v in (start, end) if v is not None)
                    if start is None or start == end:  # it closes on itself: its corner alone says little of its size
                        boxes.append(self._edge_box(edge))
            corners.update(loose)
            if not loops:
                boxes.append(self._box(surface.box(), 0))
            out.append((surface, turned, loops, loose))
        points = [self._vertex_point(v) for v in corners]
        boxes = [b for b in boxes if len(b)] + ([np.array(points)] if points else [])
        if not boxes:
            raise MeshportError("This BREP file has a solid without any points")
        stacked = np.concatenate(boxes)
        if not np.isfinite(stacked).all():
            raise ValueError("points without a place")
        return out, stacked.min(0), stacked.max(0)

    def _edge_box(self, edge: tuple) -> np.ndarray:
        degenerated, curve, _ = self.data[edge[0]]
        if degenerated or curve is None:
            return np.zeros((0, 3))
        return self._box(self._curve(curve[0])[0].box(), self._place(edge[1], curve[1]))

    def _edge_points(self, edge: tuple, closed: bool, q: Quality) -> np.ndarray:
        """The points of an edge from its start to its end, close enough together for the tolerance."""
        _, curve, flat = self.data[edge[0]]
        if curve is not None:
            number, location, first, last = curve
            shape, factor = self._curve(number)

            def run(t):
                return shape.evaluate(np.asarray(t, np.float64) * factor)
        elif flat:  # no curve in space: the curve in a surface's parameters, laid on that surface
            number, on, location, first, last = flat[0]
            if not 1 <= number <= len(self.curves2):
                raise ValueError(f"there is no 2D curve {number}")
            surface, factors = self._surface(on)
            across, shape = _make_curve2(self.curves2[number - 1]), None

            def run(t):
                return surface.evaluate(across(np.asarray(t, np.float64)) * factors)
        else:
            raise _unread("an edge without a curve")
        if not first < last or last - first > 1e50:
            raise ValueError(f"an edge that runs from {first} to {last} along its curve")
        place = self._place(edge[1], location)
        s = self._inside(place)
        if s != 1.0:
            q = Quality(q.tol / s, q.steps, q.shortest / s)
        if isinstance(shape, Line):
            ts = np.array([first, last])
        elif isinstance(shape, Conic):
            if last - first > TWO_PI * (1 + 1e-9):
                raise ValueError("an arc longer than its circle")
            n = max(math.ceil((last - first) / q.angle(max(shape.a, shape.b)) - 1e-9), 3 if closed else 1)
            ts = first + (last - first) * np.arange(n + 1) / n
        elif isinstance(shape, BSplineCurve):
            marks = np.unique(shape.knots[shape.p:shape.n + 1])
            if shape.period:
                marks = np.concatenate([marks - shape.period, marks, marks + shape.period])
            near = 1e-9 * (last - first)  # (a knot written a digit short of the edge's end is that end)
            marks = np.concatenate([[first], marks[(marks > first + near) & (marks < last - near)], [last]])
            steps = np.arange(shape.p) / shape.p
            ts = np.concatenate([(marks[:-1, None] + np.diff(marks)[:, None] * steps[None]).ravel(), [last]])
            ts = refine_params(run, ts, q)
        else:
            ts = refine_params(run, np.linspace(first, last, 9), q)
        if len(ts) > MAX_EDGE_POINTS + 1:
            raise ValueError("an edge of too many points")
        pts = self._at(place, run(ts))
        if not np.isfinite(pts).all():
            raise ValueError(f"edge {edge[0] + 1} has no shape")
        return pts

    def _mesh(self, faces: list, q: Quality, reach: float):
        mesher = Mesher(q, self.budget, MAX_TRIANGLES, "BREP")
        vertices: dict = {}
        edges: dict = {}

        def vertex(key):
            got = vertices.get(key)
            if got is None:
                got = vertices[key] = (mesher.new_points(1)[0], self._vertex_point(key))
            return got

        def edge(key):
            got = edges.get(key)
            if got is not None:
                return got
            start, end = self._ends(key)
            if self.data[key[0]][0]:  # one point: the tip of a cone, the end of a sphere
                if start is None and end is None:
                    raise ValueError("an edge that is one point, without a vertex")
                g, p = vertex(start or end)
                got = edges[key] = (np.array([g, g]), np.stack([p, p]))
                return got
            pts = self._edge_points(key, start is not None and start == end, q)
            ids = []
            for corner, at in ((start, 0), (end, -1)):
                if corner is None:  # no vertex there: the end of the curve is all there is
                    same = at == -1 and start is None and float(np.linalg.norm(pts[0] - pts[-1])) <= q.snap
                    ids.append(ids[0] if same else mesher.new_points(1)[0])
                    continue
                g, p = vertex(corner)
                if float(np.linalg.norm(pts[at] - p)) > reach + 100 * self.data[corner[0]][0]:
                    raise ValueError(f"edge {key[0] + 1} does not run between its vertices")
                ids.append(g)
                pts[at] = p
            got = edges[key] = (np.concatenate([ids[:1], mesher.new_points(len(pts) - 2), ids[1:]]).astype(np.int64), pts)
            return got

        for surface, turned, loops, loose in faces:
            segs = [[edge(key) if forward else tuple(x[::-1] for x in edge(key)) for key, forward in loop] for loop in loops]
            # as the mesher takes a STEP face: its loops running with the face on their left seen from outside
            mesher.face(surface, turned, segs, [vertex(v) for v in loose], not turned)
        return mesher.finish()

    def scene(self) -> Scene:
        root = Node("BREP", _UP @ np.diag([0.001, 0.001, 0.001, 1.0]))  # millimetres -> meters
        count = 0
        for faces, places in self._units():
            faces, lo, hi = self._topology(faces)
            # How fine goes by the solid's own size, not the whole file's: a small solid beside a large one
            # is as round as it would be in a file of its own, and one shown at several sizes is made once.
            own = float(np.linalg.norm(hi - lo))
            if not (own > 0 and np.isfinite(own)):
                raise MeshportError("This BREP file has solids without size")
            positions, tri = self._mesh(faces, Quality(own * self.gap, self.steps, own / 5000), 0.01 * own)
            if not np.isfinite(positions).all():
                raise ValueError("points without a place")
            count += 1
            if not len(tri):
                continue
            mesh = Mesh(f"solid {count}", positions, np.full(len(tri), 3, np.int64), tri.ravel().astype(np.int64))
            for place in places:
                m = self.places[place]
                root.children.append(Node(mesh.name, np.eye(4) if m is None else m, mesh))
        if not root.children:
            raise MeshportError("This BREP file has no solids or surfaces in it")
        return Scene([root])
