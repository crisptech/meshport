"""The curves and surfaces of STEP files (ISO 10303-42), each as its formula both ways: a point
from parameters, and the parameters of a point. Formulas are the standard's own definitions and
The NURBS Book's (Piegl and Tiller) for B-splines.

A curve gives sample(a, b, ...): the points of one edge of it, close enough together for the
tolerance. A surface gives evaluate(uv) and invert(points), says along which parameters it closes
on itself (period) and where it shrinks to a point (poles: the ends of a sphere, the tip of a
cone), which is what the mesher needs to lay a face out flat.
"""

from __future__ import annotations

import math

import numpy as np

TWO_PI = 2 * math.pi
MAX_EDGE_POINTS = 20_000   # along one edge
MAX_DEGREE = 30
CLOSE = 1e-4               # of a spline's size: ends this near each other are one place (a closed or pointed surface)
MAX_CONTROL = 4_000_000    # control points of one curve or surface


class Quality:
    """How close the triangles must stay to the true shape: tol is the largest gap allowed, steps the
    least number of segments a full circle gets, and nothing shorter than shortest is cut further
    for roundness alone."""

    def __init__(self, tol: float, steps: int, shortest: float):
        self.tol, self.steps, self.shortest = tol, steps, shortest
        self.turn = TWO_PI / steps
        self.bend = math.tan(math.pi / (2 * steps)) / 2  # gap over length of a chord turning that much
        self.snap = shortest * 1e-3                     # points this close are the same point

    def angle(self, radius: float) -> float:
        """The angle one segment of a circle of this radius may span."""
        if not radius > 0:
            return TWO_PI / 3
        by_gap = 2 * math.acos(max(1 - self.tol / radius, -1.0))
        angle = min(by_gap, max(self.turn, self.shortest / radius))
        return min(max(angle, TWO_PI / MAX_EDGE_POINTS), TWO_PI / 3)

    def split(self, gap, length, slack: float = 1.0):
        """Which chords are too far from the shape they stand for. Edges inside a face get some slack
        on roundness: held to the very limit the face's outline was cut to, an edge running along the
        outline one and a half steps away would be split for ever."""
        return (gap > self.tol) | ((gap > slack * self.bend * length) & (length > self.shortest))


def unit(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    n = float(np.linalg.norm(v))
    if not n > 0 or not math.isfinite(n):
        raise ValueError("a direction without length")
    return v / n


def frame(origin, axis=None, ref=None):
    """(origin, x, y, z) of an axis placement: z along axis, x as near ref as a right angle allows."""
    z = unit(axis) if axis is not None else np.array([0.0, 0.0, 1.0])
    x = np.asarray(ref, np.float64) if ref is not None else np.array([1.0, 0.0, 0.0])
    x = x - (x @ z) * z
    if np.linalg.norm(x) < 1e-9:
        x = np.cross(z, [1.0, 0.0, 0.0] if abs(z[0]) < 0.9 else [0.0, 1.0, 0.0])
        if ref is None and abs(z[2]) > 0.9:
            x = np.array([1.0, 0.0, 0.0]) - z[0] * z
    x = unit(x)
    return np.asarray(origin, np.float64), x, np.cross(z, x), z


def nearest_param(func, lo: float, hi: float, targets: np.ndarray, grid: np.ndarray | None = None) -> np.ndarray:
    """For each target, the parameter in [lo, hi] where func (parameters -> points) comes nearest:
    the best of a grid, then closing in around it."""
    t = np.linspace(lo, hi, 513) if grid is None else grid
    pts = func(t)
    best = np.empty(len(targets), np.int64)
    rows = max(1, 250_000 // max(len(t), 1))  # (a table of rows by len(t) points at a time: more only takes memory)
    for a in range(0, len(targets), rows):
        d = targets[a:a + rows, None, :] - pts[None]
        best[a:a + rows] = np.einsum("ijk,ijk->ij", d, d).argmin(1)
    at = t[best]
    h = np.maximum(t[np.minimum(best + 1, len(t) - 1)] - at, at - t[np.maximum(best - 1, 0)])
    fan = np.linspace(-1.0, 1.0, 9)
    rows = np.arange(len(targets))
    for _ in range(9):
        cand = np.clip(at[:, None] + h[:, None] * fan[None], lo, hi)
        d = func(cand.ravel()).reshape(len(targets), 9, -1) - targets[:, None, :]
        at = cand[rows, np.einsum("ijk,ijk->ij", d, d).argmin(1)]
        h = h / 3
    return at


def refine_params(func, ts: np.ndarray, q: Quality) -> np.ndarray:
    """ts with parameters added until every chord of func's curve is within the tolerance."""
    for _ in range(18):
        pts = func(ts)
        mids = (ts[:-1] + ts[1:]) / 2
        chord = pts[1:] - pts[:-1]
        gap = np.linalg.norm(func(mids) - (pts[:-1] + pts[1:]) / 2, axis=1)
        cut = q.split(gap, np.linalg.norm(chord, axis=1))
        if not cut.any() or len(ts) + int(cut.sum()) > MAX_EDGE_POINTS:
            break
        ts = np.sort(np.concatenate([ts, mids[cut]]))
    return ts


# ---- curves

class Line:
    period = None

    def __init__(self, point, direction):
        self.point, self.direction = np.asarray(point, np.float64), np.asarray(direction, np.float64)
        self.len2 = float(self.direction @ self.direction)
        if not self.len2 > 0:
            raise ValueError("a line without direction")
        self.lo, self.hi = -1e9, 1e9

    def evaluate(self, t):
        return self.point + np.asarray(t, np.float64)[:, None] * self.direction

    def slope(self, t):
        return self.evaluate(t), np.tile(self.direction, (len(t), 1))

    def invert(self, p):
        return (p - self.point) @ self.direction / self.len2

    def sample(self, a, b, sense, same, q):
        return np.stack([a, b])

    def box(self):
        return np.zeros((0, 3))


class Conic:
    """A circle or an ellipse: origin + a cos t x + b sin t y."""
    period = TWO_PI
    lo, hi = 0.0, TWO_PI

    def __init__(self, placement, a: float, b: float):
        self.o, self.x, self.y, self.z = placement
        self.a, self.b = float(a), float(b)
        if not (self.a > 0 and self.b > 0 and math.isfinite(self.a + self.b)):
            raise ValueError("a circle without radius")

    def evaluate(self, t):
        t = np.asarray(t, np.float64)
        return self.o + self.a * np.cos(t)[:, None] * self.x + self.b * np.sin(t)[:, None] * self.y

    def slope(self, t):
        t = np.asarray(t, np.float64)
        return self.evaluate(t), -self.a * np.sin(t)[:, None] * self.x + self.b * np.cos(t)[:, None] * self.y

    def invert(self, p):
        d = p - self.o
        return np.arctan2(d @ self.y / self.b, d @ self.x / self.a)

    def sample(self, a, b, sense, same, q):
        t0, t1 = self.invert(np.stack([a, b]))
        span = (t1 - t0) % TWO_PI if sense else -((t0 - t1) % TWO_PI)
        if same or span == 0:
            span = TWO_PI if sense else -TWO_PI
        n = max(math.ceil(abs(span) / q.angle(max(self.a, self.b)) - 1e-9), 3 if same else 1)
        pts = self.evaluate(t0 + span * np.arange(n + 1) / n)
        pts[0], pts[-1] = a, b
        return pts

    def box(self):
        r = max(self.a, self.b) * np.sqrt(np.maximum(1 - self.z * self.z, 0))
        return np.stack([self.o - r, self.o + r])


def expand_knots(knots, mults, count: int, degree: int) -> np.ndarray:
    knots, mults = np.asarray(knots, np.float64), np.asarray(mults, np.int64)
    if knots.ndim != 1 or len(knots) != len(mults) or (mults < 0).any() or int(mults.sum()) != count + degree + 1:
        raise ValueError("B-spline knots don't fit its control points")
    k = np.repeat(knots, mults)
    if not np.isfinite(k).all() or (np.diff(k) < 0).any() or not k[degree] < k[count]:
        raise ValueError("B-spline knots out of order")
    return k


def implied_knots(kind: str, count: int, degree: int) -> np.ndarray:
    """Knots of the B-spline kinds that don't list them."""
    if kind == "UNIFORM":
        return np.arange(count + degree + 1, dtype=np.float64) - degree
    if kind == "BEZIER":
        if (count - 1) % degree:
            raise ValueError("a Bezier curve with the wrong number of points")
        inner = np.repeat(np.arange(1, (count - 1) // degree, dtype=np.float64), degree)
        return np.concatenate([np.zeros(degree + 1), inner, np.full(degree + 1, float((count - 1) // degree))])
    inner = np.arange(1, count - degree, dtype=np.float64)  # quasi-uniform
    return np.concatenate([np.zeros(degree + 1), inner, np.full(degree + 1, float(count - degree))])


def check_spline(count: int, degree: int) -> None:
    if not (1 <= degree <= MAX_DEGREE and degree < count <= MAX_CONTROL):
        raise ValueError("a B-spline with an impossible degree or point count")


def basis(knots: np.ndarray, p: int, t: np.ndarray):
    """For each t: the knot span it is in, and the p + 1 basis functions that aren't zero there with
    their first derivatives (The NURBS Book, A2.2 and equation 2.7)."""
    n = len(knots) - p - 1
    live = np.flatnonzero(knots[p:n] < knots[p + 1:n + 1]) + p
    span = live[np.clip(np.searchsorted(knots[live], t, side="right") - 1, 0, len(live) - 1)]
    values = np.zeros((len(t), p + 1))
    values[:, 0] = 1.0
    left, right = np.empty((len(t), p + 1)), np.empty((len(t), p + 1))
    lower = values[:, :1].copy()
    for j in range(1, p + 1):
        if j == p:
            lower = values[:, :p].copy()
        left[:, j] = t - knots[span + 1 - j]
        right[:, j] = knots[span + j] - t
        saved = 0.0
        for r in range(j):
            temp = values[:, r] / (right[:, r + 1] + left[:, j - r])
            values[:, r] = saved + right[:, r + 1] * temp
            saved = left[:, j - r] * temp
        values[:, j] = saved
    slopes = np.zeros_like(values)
    for m in range(p + 1):
        if m >= 1:
            slopes[:, m] += p * lower[:, m - 1] / (knots[span + m] - knots[span - p + m])
        if m <= p - 1:
            slopes[:, m] -= p * lower[:, m] / (knots[span + m + 1] - knots[span - p + m + 1])
    return span, values, slopes


def span_grid(knots: np.ndarray, p: int, n: int, pieces: int, most: int) -> np.ndarray:
    """Parameters over the whole range, each knot span cut into pieces (fewer when that is over most)."""
    marks = np.unique(knots[p:n + 1])
    pieces = max(1, min(pieces, most // max(len(marks) - 1, 1)))
    steps = np.arange(pieces) / pieces
    grid = (marks[:-1, None] + (marks[1:] - marks[:-1])[:, None] * steps[None]).ravel()
    return np.concatenate([grid, marks[-1:]])


class BSplineCurve:
    def __init__(self, degree: int, points, knots: np.ndarray, weights=None):
        pts = np.asarray(points, np.float64).reshape(-1, 3)
        self.p, self.n = int(degree), len(pts)
        check_spline(self.n, self.p)
        w = np.ones(self.n) if weights is None else np.asarray(weights, np.float64).reshape(-1)
        if len(w) != self.n or len(knots) != self.n + self.p + 1 or not (w > 0).all() or not np.isfinite(pts).all():
            raise ValueError("a B-spline curve whose weights or knots don't fit")
        self.cw = np.concatenate([pts * w[:, None], w[:, None]], axis=1)
        self.knots, self.points = knots, pts
        self.lo, self.hi, self.period = float(knots[self.p]), float(knots[self.n]), None
        ends = self.evaluate(np.array([self.lo, self.hi]), wrap=False)
        size = float(np.ptp(pts, axis=0).max()) or 1.0
        self.period = self.hi - self.lo if np.linalg.norm(ends[1] - ends[0]) <= CLOSE * size else None
        self._grid = None

    def evaluate(self, t, wrap=True, slope=False):
        t = np.asarray(t, np.float64)
        if self.period and wrap:
            t = self.lo + np.mod(t - self.lo, self.period)
        t = np.clip(t, self.lo, self.hi)
        span, values, slopes = basis(self.knots, self.p, t)
        c = self.cw[span[:, None] - self.p + np.arange(self.p + 1)]
        h = np.einsum("ni,nik->nk", values, c)
        point = h[:, :3] / h[:, 3:]
        if not slope:
            return point
        dh = np.einsum("ni,nik->nk", slopes, c)
        return point, (dh[:, :3] - point * dh[:, 3:]) / h[:, 3:]

    def slope(self, t):
        return self.evaluate(t, slope=True)

    def invert(self, p):
        if self._grid is None:
            self._grid = span_grid(self.knots, self.p, self.n, max(2 * self.p, 4), 4000)
        return nearest_param(lambda t: self.evaluate(t, wrap=False), self.lo, self.hi, np.asarray(p, np.float64), self._grid)

    def sample(self, a, b, sense, same, q):
        t0, t1 = self.invert(np.stack([a, b]))
        if self.period:
            if same:
                t1 = t0 + (self.period if sense else -self.period)
            elif sense and t1 <= t0:
                t1 += self.period
            elif not sense and t1 >= t0:
                t1 -= self.period
        elif same or t0 == t1:
            t0, t1 = (self.lo, self.hi) if sense else (self.hi, self.lo)
        first, last = min(t0, t1), max(t0, t1)
        marks = np.unique(self.knots[self.p:self.n + 1])
        if self.period:
            marks = np.concatenate([marks - self.period, marks, marks + self.period])
        marks = np.concatenate([[first], np.unique(marks[(marks > first) & (marks < last)]), [last]])
        steps = np.arange(max(self.p, 1)) / max(self.p, 1)
        ts = np.concatenate([(marks[:-1, None] + np.diff(marks)[:, None] * steps[None]).ravel(), [last]])
        ts = refine_params(self.evaluate, ts, q)
        pts = self.evaluate(ts if t0 <= t1 else ts[::-1])
        pts[0], pts[-1] = a, b
        return pts

    def box(self):
        return np.stack([self.points.min(0), self.points.max(0)])


# ---- surfaces

class _Open:
    """A curve that runs off both ways without end and never closes: only a piece of it, between two
    points, is ever an edge."""
    period = None
    lo, hi = -1e9, 1e9

    def __init__(self, placement):
        self.o, self.x, self.y, self.z = placement

    def sample(self, a, b, sense, same, q):
        t0, t1 = self.invert(np.stack([a, b]))
        if t0 == t1:
            return np.stack([a, b])
        ts = refine_params(self.evaluate, np.linspace(min(t0, t1), max(t0, t1), 5), q)
        pts = self.evaluate(ts if t0 <= t1 else ts[::-1])
        pts[0], pts[-1] = a, b
        return pts

    def box(self):
        return np.zeros((0, 3))


class Hyperbola(_Open):
    """One branch of a hyperbola: origin + a cosh t x + b sinh t y."""
    REACH = 30.0  # (beyond it cosh and sinh are past any part's size, and soon past any number)

    def __init__(self, placement, a: float, b: float):
        super().__init__(placement)
        self.a, self.b = float(a), float(b)
        if not (self.a > 0 and self.b > 0 and math.isfinite(self.a + self.b)):
            raise ValueError("a hyperbola without size")

    def evaluate(self, t):
        return self.slope(t)[0]

    def slope(self, t):
        t = np.clip(np.asarray(t, np.float64), -self.REACH, self.REACH)
        cosh, sinh = np.cosh(t)[:, None], np.sinh(t)[:, None]
        return self.o + self.a * cosh * self.x + self.b * sinh * self.y, self.a * sinh * self.x + self.b * cosh * self.y

    def invert(self, p):
        return np.arcsinh((p - self.o) @ self.y / self.b)


class Parabola(_Open):
    """origin + f t^2 x + 2 f t y, f the distance from its tip to its focus."""

    def __init__(self, placement, focal: float):
        super().__init__(placement)
        self.f = float(focal)
        if not (self.f > 0 and math.isfinite(self.f)):
            raise ValueError("a parabola without size")

    def evaluate(self, t):
        t = np.asarray(t, np.float64)[:, None]
        return self.o + self.f * t * t * self.x + 2 * self.f * t * self.y

    def slope(self, t):
        t = np.asarray(t, np.float64)[:, None]
        return self.evaluate(t[:, 0]), 2 * self.f * t * self.x + 2 * self.f * self.y

    def invert(self, p):
        return (p - self.o) @ self.y / (2 * self.f)


class Composite:
    """Curves joined end to end. pieces: (the curve, where on it the piece starts, where it ends,
    whether the piece runs the way its curve does)."""
    period = None

    def __init__(self, pieces: list):
        if not pieces:
            raise ValueError("a composite curve without pieces")
        self.pieces = pieces

    def box(self):
        return np.concatenate([c.box() for c, _, _, _ in self.pieces] + [np.stack([s, e]) for _, s, e, _ in self.pieces])

    def sample(self, a, b, sense, same, q):
        runs = [c.sample(s, e, way, float(np.linalg.norm(e - s)) <= q.snap, q) for c, s, e, way in self.pieces]
        line = np.concatenate([runs[0]] + [r[1:] for r in runs[1:]])
        if not sense:
            line = line[::-1]
        step = line[1:] - line[:-1]
        len2 = np.maximum(np.einsum("ij,ij->i", step, step), 1e-300)

        def along(p) -> float:  # how many pieces of the line lie before the point of it nearest p
            f = np.clip(np.einsum("ij,ij->i", p - line[:-1], step) / len2, 0.0, 1.0)
            i = int(np.argmin(np.linalg.norm(line[:-1] + f[:, None] * step - p, axis=1)))
            return i + float(f[i])

        start, end = along(a), along(b)
        first, last = math.floor(start) + 1, math.ceil(end)
        if same or end <= start:  # once round and on, over the place where the line's two ends meet
            inner = np.concatenate([line[first:-1], line[:last]])
        else:
            inner = line[first:last]
        inner = inner[(np.linalg.norm(inner - a, axis=1) > q.snap) & (np.linalg.norm(inner - b, axis=1) > q.snap)]
        return np.concatenate([[a], inner, [b]])


class Surface:
    period: tuple = (None, None)   # how far along u and v until the surface meets itself again
    span: tuple = (TWO_PI, TWO_PI)  # a full turn of u and v, for cutting a pole into steps
    poles: tuple = ()               # (1, v, point): the whole line v shrinks to that point; (0, u, point) likewise
    flat = False                    # a plane: nothing to refine
    wavy = False                    # may bend both ways along one chord: looked at in more places
    full = None                     # (u0, u1, v0, v1) of the whole surface, when it is closed
    kind = "surface"

    def box(self):
        return np.zeros((0, 3))

    def slopes(self, uv):
        """(points, how they move with u, how they move with v); unless a surface knows better, from
        points nearby."""
        hu, hv = 1e-6 * self.span[0], 1e-6 * self.span[1]
        return (self.evaluate(uv), (self.evaluate(uv + [hu, 0.0]) - self.evaluate(uv - [hu, 0.0])) / (2 * hu),
                (self.evaluate(uv + [0.0, hv]) - self.evaluate(uv - [0.0, hv])) / (2 * hv))

    def point_normal(self, uv):
        """(points, unit normals there: zero where the surface has none)."""
        point, tu, tv = self.slopes(uv)
        return point, unit_rows(np.cross(tu, tv))

    def foot(self, p, uv, rounds: int, reach=None):
        """The parameters of the surface point nearest each p, closing in from uv (Gauss-Newton on the
        distance, never stepping further than reach at once)."""
        uv = np.array(uv, np.float64)
        if reach is None:
            reach = 0.25 * np.array(self.span)
        for _ in range(rounds):
            point, tu, tv = self.slopes(uv)
            r = point - p
            a11, a12, a22 = (tu * tu).sum(1), (tu * tv).sum(1), (tv * tv).sum(1)
            b1, b2 = -(tu * r).sum(1), -(tv * r).sum(1)
            lift = 1e-12 * (a11 + a22) + 1e-300
            det = (a11 + lift) * (a22 + lift) - a12 * a12
            step = np.stack([(b1 * (a22 + lift) - b2 * a12) / det, (b2 * (a11 + lift) - b1 * a12) / det], axis=1)
            step = np.clip(np.nan_to_num(step), -reach, reach)
            uv = self.inside(uv + step)
            if np.abs(step).max(initial=0.0) < 1e-12 * float(self.span[0] + self.span[1]):
                break
        return uv

    def inside(self, uv):
        return uv

    def distance(self, p, near):
        """How far each point is from the surface (near: parameters to start looking from)."""
        return np.linalg.norm(p - self.evaluate(self.foot(p, near, 3)), axis=1)


def unit_rows(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return np.divide(v, n, out=np.zeros_like(v), where=n > 1e-300)


class Plane(Surface):
    flat, kind = True, "plane"

    def __init__(self, placement):
        self.o, self.x, self.y, self.z = placement

    def evaluate(self, uv):
        return self.o + uv[:, :1] * self.x + uv[:, 1:] * self.y

    def invert(self, p):
        d = p - self.o
        return np.stack([d @ self.x, d @ self.y], axis=1)


class Cylinder(Surface):
    period, kind = (TWO_PI, None), "cylinder"

    def __init__(self, placement, radius: float):
        self.o, self.x, self.y, self.z = placement
        self.r = float(radius)
        if not self.r > 0:
            raise ValueError("a cylinder without radius")

    def evaluate(self, uv):
        u, v = uv[:, :1], uv[:, 1:]
        return self.o + self.r * (np.cos(u) * self.x + np.sin(u) * self.y) + v * self.z

    def invert(self, p):
        d = p - self.o
        return np.stack([np.arctan2(d @ self.y, d @ self.x), d @ self.z], axis=1)

    def normal(self, uv):
        u = uv[:, :1]
        return np.cos(u) * self.x + np.sin(u) * self.y

    def distance(self, p, near):
        d = p - self.o
        return np.abs(np.hypot(d @ self.x, d @ self.y) - self.r)


class Cone(Surface):
    period, kind = (TWO_PI, None), "cone"

    def __init__(self, placement, radius: float, half_angle: float):
        self.o, self.x, self.y, self.z = placement
        self.r, self.slope = float(radius), math.tan(half_angle)
        if not (self.r >= 0 and math.isfinite(self.slope) and abs(self.slope) > 1e-12):
            raise ValueError("a cone without an opening angle")
        tip = -self.r / self.slope
        self.poles = ((1, tip, self.o + tip * self.z),)

    def evaluate(self, uv):
        u, v = uv[:, :1], uv[:, 1:]
        return self.o + (self.r + v * self.slope) * (np.cos(u) * self.x + np.sin(u) * self.y) + v * self.z

    def invert(self, p):
        d = p - self.o
        return np.stack([np.arctan2(d @ self.y, d @ self.x), d @ self.z], axis=1)

    def normal(self, uv):
        u = uv[:, :1]
        return (np.cos(u) * self.x + np.sin(u) * self.y - self.slope * self.z) / math.hypot(1.0, self.slope)

    def distance(self, p, near):
        d = p - self.o
        return np.abs(np.hypot(d @ self.x, d @ self.y) - (self.r + (d @ self.z) * self.slope)) / math.hypot(1.0, self.slope)


class Sphere(Surface):
    period, kind = (TWO_PI, None), "sphere"
    full = (0.0, TWO_PI, -math.pi / 2, math.pi / 2)

    def __init__(self, placement, radius: float):
        self.o, self.x, self.y, self.z = placement
        self.r = float(radius)
        if not self.r > 0:
            raise ValueError("a sphere without radius")
        self.poles = ((1, -math.pi / 2, self.o - self.r * self.z), (1, math.pi / 2, self.o + self.r * self.z))

    def evaluate(self, uv):
        u, v = uv[:, :1], uv[:, 1:]
        return self.o + self.r * np.cos(v) * (np.cos(u) * self.x + np.sin(u) * self.y) + self.r * np.sin(v) * self.z

    def invert(self, p):
        d = p - self.o
        x, y = d @ self.x, d @ self.y
        return np.stack([np.arctan2(y, x), np.arctan2(d @ self.z, np.hypot(x, y))], axis=1)

    def normal(self, uv):
        u, v = uv[:, :1], uv[:, 1:]
        return np.cos(v) * (np.cos(u) * self.x + np.sin(u) * self.y) + np.sin(v) * self.z

    def distance(self, p, near):
        return np.abs(np.linalg.norm(p - self.o, axis=1) - self.r)

    def box(self):
        return np.stack([self.o - self.r, self.o + self.r])


class Torus(Surface):
    period, kind = (TWO_PI, TWO_PI), "torus"
    full = (0.0, TWO_PI, 0.0, TWO_PI)

    def __init__(self, placement, major: float, minor: float):
        self.o, self.x, self.y, self.z = placement
        self.major, self.minor = float(major), float(minor)
        if not (self.major > 0 and self.minor > 0):
            raise ValueError("a torus without radius")

    def evaluate(self, uv):
        u, v = uv[:, :1], uv[:, 1:]
        return (self.o + (self.major + self.minor * np.cos(v)) * (np.cos(u) * self.x + np.sin(u) * self.y)
                + self.minor * np.sin(v) * self.z)

    def invert(self, p):
        d = p - self.o
        x, y = d @ self.x, d @ self.y
        return np.stack([np.arctan2(y, x), np.arctan2(d @ self.z, np.hypot(x, y) - self.major)], axis=1)

    def normal(self, uv):
        u, v = uv[:, :1], uv[:, 1:]
        return np.cos(v) * (np.cos(u) * self.x + np.sin(u) * self.y) + np.sin(v) * self.z

    def distance(self, p, near):
        d = p - self.o
        return np.abs(np.hypot(np.hypot(d @ self.x, d @ self.y) - self.major, d @ self.z) - self.minor)

    def box(self):
        return np.stack([self.o - self.major - self.minor, self.o + self.major + self.minor])


class BSplineSurface(Surface):
    wavy, kind = True, "B-spline surface"

    def __init__(self, pu: int, pv: int, points, ku: np.ndarray, kv: np.ndarray, weights=None):
        pts = np.asarray(points, np.float64)
        if pts.ndim != 3 or pts.shape[2] != 3 or not np.isfinite(pts).all():
            raise ValueError("a B-spline surface whose control points aren't a grid")
        self.pu, self.pv = int(pu), int(pv)
        self.nu, self.nv = pts.shape[:2]
        check_spline(self.nu, self.pu)
        check_spline(self.nv, self.pv)
        w = np.ones((self.nu, self.nv)) if weights is None else np.asarray(weights, np.float64)
        if w.shape != (self.nu, self.nv) or not (w > 0).all() or self.nu * self.nv > MAX_CONTROL \
                or len(ku) != self.nu + self.pu + 1 or len(kv) != self.nv + self.pv + 1:
            raise ValueError("a B-spline surface whose weights or knots don't fit")
        self.cw = np.concatenate([pts * w[..., None], w[..., None]], axis=2)
        self.ku, self.kv, self.points = ku, kv, pts
        self.lo = np.array([ku[self.pu], kv[self.pv]])
        self.hi = np.array([ku[self.nu], kv[self.nv]])
        self.span = tuple(self.hi - self.lo)
        self.period = (None, None)
        size = float(np.ptp(pts.reshape(-1, 3), axis=0).max()) or 1.0
        t = np.linspace(0.0, 1.0, 7)
        sides, period, poles = {}, [None, None], []
        for axis in (0, 1):  # the two sides where this parameter is at its ends
            for end in (self.lo, self.hi):
                uv = np.empty((7, 2))
                uv[:, axis] = end[axis]
                uv[:, 1 - axis] = self.lo[1 - axis] + t * self.span[1 - axis]
                sides[axis, float(end[axis])] = side = self.evaluate(uv)
                if np.linalg.norm(side - side[0], axis=1).max() <= CLOSE * size:
                    poles.append((axis, float(end[axis]), side[0].copy()))
            if np.linalg.norm(sides[axis, float(self.lo[axis])] - sides[axis, float(self.hi[axis])], axis=1).max() <= CLOSE * size:
                period[axis] = float(self.span[axis])
        self.period, self.poles = tuple(period), tuple(poles)
        self._grid = None

    def _params(self, uv):
        uv = np.asarray(uv, np.float64)
        cols = []
        for axis in (0, 1):
            t = uv[:, axis]
            if self.period[axis]:
                t = self.lo[axis] + np.mod(t - self.lo[axis], self.period[axis])
            cols.append(np.clip(t, self.lo[axis], self.hi[axis]))
        return cols

    def evaluate(self, uv, slopes=False):
        u, v = self._params(uv)
        su, bu, du = basis(self.ku, self.pu, u)
        sv, bv, dv = basis(self.kv, self.pv, v)
        c = self.cw[(su[:, None] - self.pu + np.arange(self.pu + 1))[:, :, None],
                    (sv[:, None] - self.pv + np.arange(self.pv + 1))[:, None, :]]
        rows = np.einsum("ni,nijk->njk", bu, c)  # along u first: the v sums that follow are small
        h = np.einsum("nj,njk->nk", bv, rows)
        point = h[:, :3] / h[:, 3:]
        if not slopes:
            return point
        hu, hv = np.einsum("nj,njk->nk", bv, np.einsum("ni,nijk->njk", du, c)), np.einsum("nj,njk->nk", dv, rows)
        return point, (hu[:, :3] - point * hu[:, 3:]) / h[:, 3:], (hv[:, :3] - point * hv[:, 3:]) / h[:, 3:]

    def slopes(self, uv):
        return self.evaluate(uv, slopes=True)

    def inside(self, uv):
        for axis in (0, 1):
            if not self.period[axis]:
                uv[:, axis] = np.clip(uv[:, axis], self.lo[axis], self.hi[axis])
        return uv

    def invert(self, p):
        p = np.asarray(p, np.float64)
        if self._grid is None:
            gu = span_grid(self.ku, self.pu, self.nu, max(self.pu, 2), 96)
            gv = span_grid(self.kv, self.pv, self.nv, max(self.pv, 2), 96)
            uv = np.stack(np.meshgrid(gu, gv, indexing="ij"), axis=-1).reshape(-1, 2)
            self._grid = uv, self.evaluate(uv), np.array([np.diff(gu).max(), np.diff(gv).max()])
        grid_uv, grid_pts, reach = self._grid
        best = np.empty(len(p), np.int64)
        rows = max(1, 2_000_000 // len(grid_uv))
        for a in range(0, len(p), rows):
            d = p[a:a + rows, None, :] - grid_pts[None]
            best[a:a + rows] = np.einsum("ijk,ijk->ij", d, d).argmin(1)
        return self.foot(p, grid_uv[best], 12, reach)

    def box(self):
        flat = self.points.reshape(-1, 3)
        return np.stack([flat.min(0), flat.max(0)])


class Offset(Surface):
    """A surface a fixed distance off another, along the other's normals."""
    wavy = True

    def __init__(self, basis, distance: float):
        if not math.isfinite(distance):
            raise ValueError("an offset surface without a distance")
        self.basis, self.d = basis, float(distance)
        self.period, self.span, self.flat, self.full = basis.period, basis.span, basis.flat, basis.full
        self.kind = "plane" if basis.flat else "offset surface"
        self.poles = tuple((fixed, value, self._at(fixed, value)) for fixed, value, _ in basis.poles)

    def _at(self, fixed, value):
        uv = np.zeros((1, 2))
        uv[0, fixed] = value
        return self.evaluate(uv)[0]

    def evaluate(self, uv):
        point, normal = self.basis.point_normal(np.asarray(uv, np.float64))
        return point + self.d * normal

    def invert(self, p):
        return self.basis.invert(np.asarray(p, np.float64))  # the nearest point of the other surface lies straight below

    def box(self):
        b = self.basis.box()
        return b if not len(b) else np.stack([b[0] - abs(self.d), b[1] + abs(self.d)])


class Revolution(Surface):
    """A curve turned about an axis: u is the angle, v the curve's own parameter."""
    wavy, kind = True, "surface of revolution"

    def __init__(self, curve, point, axis):
        self.curve, self.a, self.z = curve, np.asarray(point, np.float64), unit(axis)
        self.period = (TWO_PI, curve.period)
        self.span = (TWO_PI, curve.period or (curve.hi - curve.lo if curve.hi - curve.lo < 1e8 else 1.0))
        poles = []
        if isinstance(curve, _Open):
            # A parabola or hyperbola turned about an axis in its own plane (a paraboloid, a hyperboloid):
            # a point of the surface is found by turning it back into that plane, to the side the curve is on.
            side = np.cross(curve.z, self.z)
            reach = 1 + float(np.abs(curve.o - self.a).max())
            if abs(float(curve.z @ self.z)) > 1e-9 or abs(float((self.a - curve.o) @ curve.z)) > 1e-9 * reach:
                raise ValueError("turned about an axis outside its plane")
            self.side = unit(side)
            tip = curve.evaluate(np.array([0.0]))[0]  # the curve's own tip: a point of the axis when the axis is the curve's
            if self._radial(tip[None])[1][0] <= 1e-9 * reach:
                poles.append((1, 0.0, tip))
        elif not isinstance(curve, Line):
            for end in (curve.lo, curve.hi):
                c = curve.evaluate(np.array([end]))[0]
                if self._radial(c[None])[1][0] <= 1e-9 * (1 + float(np.abs(c - self.a).max())) and not curve.period:
                    poles.append((1, float(end), c))
        self.poles = tuple(poles)

    def _radial(self, c):
        d = c - self.a
        h = d @ self.z
        rad = d - h[:, None] * self.z
        return h, np.linalg.norm(rad, axis=1), rad

    def evaluate(self, uv):
        u = uv[:, :1]
        h, _, rad = self._radial(self.curve.evaluate(uv[:, 1]))
        return self.a + h[:, None] * self.z + rad * np.cos(u) + np.cross(self.z, rad) * np.sin(u)

    def slopes(self, uv):
        u = uv[:, :1]
        c, dc = self.curve.slope(uv[:, 1])
        h, _, rad = self._radial(c)
        dh = dc @ self.z
        drad = dc - dh[:, None] * self.z
        cos, sin = np.cos(u), np.sin(u)
        return (self.a + h[:, None] * self.z + rad * cos + np.cross(self.z, rad) * sin,
                -rad * sin + np.cross(self.z, rad) * cos,
                dh[:, None] * self.z + drad * cos + np.cross(self.z, drad) * sin)

    def _profile(self, t):
        h, rho, _ = self._radial(self.curve.evaluate(t))
        return np.stack([rho, h], axis=1)

    def invert(self, p):
        h, rho, rad = self._radial(np.asarray(p, np.float64))
        target = np.stack([rho, h], axis=1)
        c = self.curve
        if isinstance(c, Line):  # where on the line, by height and distance from the axis together
            lo, hi = self._profile(np.array([0.0, 1.0]))
            along = hi - lo
            v = (target - lo) @ along / float(along @ along)
        elif isinstance(c, _Open):
            foot = self.a + h[:, None] * self.z
            v = c.invert(foot + rho[:, None] * self.side)
            miss = np.linalg.norm(self._profile(v) - target, axis=1)
            other = c.invert(foot - rho[:, None] * self.side)  # (the far side of the axis, where the curve is there)
            better = np.linalg.norm(self._profile(other) - target, axis=1) < miss - 1e-9 * (1 + rho)
            v = np.where(better, other, v)
        else:
            v = nearest_param(self._profile, c.lo, c.hi, target)
        _, _, base = self._radial(c.evaluate(v))
        u = np.arctan2(np.einsum("ij,ij->i", np.cross(self.z, base), rad), np.einsum("ij,ij->i", base, rad))
        return np.stack([u, v], axis=1)

    def box(self):
        b = self.curve.box()
        if not len(b):
            return b
        reach = float(np.abs(b - self.a).max()) * math.sqrt(3)
        return np.stack([self.a - reach, self.a + reach])


class Extrusion(Surface):
    """A curve swept along a direction: u is the curve's own parameter, v the distance in sweeps."""
    wavy, kind = True, "surface of linear extrusion"

    def __init__(self, curve, vector):
        self.curve, self.v = curve, np.asarray(vector, np.float64)
        self.len2 = float(self.v @ self.v)
        self.z = unit(self.v)
        self.period = (curve.period, None)
        self.span = (curve.period or (curve.hi - curve.lo if curve.hi - curve.lo < 1e8 else 1.0), 1.0)
        if isinstance(curve, _Open):
            self.rise = float(self.v @ curve.z)  # how far one sweep lifts off the curve's plane
            if abs(self.rise) <= 1e-9 * math.sqrt(self.len2):
                raise ValueError("a curve swept along its own plane")

    def evaluate(self, uv):
        return self.curve.evaluate(uv[:, 0]) + uv[:, 1:] * self.v

    def slopes(self, uv):
        c, dc = self.curve.slope(uv[:, 0])
        return c + uv[:, 1:] * self.v, dc, np.tile(self.v, (len(uv), 1))

    def _shadow(self, pts):
        return pts - (pts @ self.z)[:, None] * self.z

    def invert(self, p):
        p = np.asarray(p, np.float64)
        c = self.curve
        if isinstance(c, Line):
            lo, hi = self._shadow(c.evaluate(np.array([0.0, 1.0])))
            along = hi - lo
            u = (self._shadow(p) - lo) @ along / float(along @ along)
        elif isinstance(c, _Open):  # back along the sweep into the curve's own plane, where the curve knows its points
            u = c.invert(p - ((p - c.o) @ c.z / self.rise)[:, None] * self.v)
        else:
            u = nearest_param(lambda t: self._shadow(c.evaluate(t)), c.lo, c.hi, self._shadow(p))
        v = (p - c.evaluate(u)) @ self.v / self.len2
        return np.stack([u, v], axis=1)
