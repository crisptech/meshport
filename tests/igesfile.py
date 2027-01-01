"""Small IGES files written by hand, for test_iges.py: each solid has a volume known from its
formula. Laid out as the published specification (IGES 5.3) has it: lines of 80 columns, a start
section, a global section, two directory lines for every entity and its parameters, each line
with its section's letter in column 73 and its number after it."""

import math

import numpy as np

TWO_PI = 2 * math.pi


class D(float):
    """A real number written with a D for its exponent (double precision), as old systems write them."""


def field(value, double: bool = False) -> str:
    if isinstance(value, str):
        return f"{len(value)}H{value}" if value else ""
    if isinstance(value, D) or (double and isinstance(value, (float, np.floating))):
        mantissa, _, exponent = f"{float(value):.15E}".partition("E")
        return f"{mantissa}D{int(exponent)}"
    if isinstance(value, (bool, int, np.integer)):
        return str(int(value))
    if value is None:
        return ""
    return repr(float(value)).upper()


def wrap(text: str, width: int) -> list:
    return [text[i:i + width] for i in range(0, len(text), width)] or [""]


class IgesWriter:
    """The entities of one file. add() gives back the number other entities point to it by (the
    number of its first directory line)."""

    def __init__(self, unit: int = 2, unit_name: str = "MM", scale=1.0, resolution=1e-6, delimiters: str = ",;",
                 start: str = "written by hand for meshport's tests", double: bool = False):
        self.unit, self.unit_name, self.scale, self.resolution = unit, unit_name, scale, resolution
        self.double = double  # every real number with a D for its exponent
        self.pd, self.rd = delimiters
        self.start = start
        self.entries: list = []

    def add(self, kind: int, *params, form: int = 0, matrix: int = 0, status: str = "00000000", colour: int = 0,
            level: int = 0, label: str = "", lines: int | None = None, back: int | None = None) -> int:
        self.entries.append({"kind": kind, "params": list(params), "form": form, "matrix": matrix, "status": status,
                             "colour": colour, "level": level, "label": label, "lines": lines, "back": back})
        return 2 * len(self.entries) - 1

    def record(self, kind: int, params: list) -> list:
        """The parameter lines of one entity: fields are not split over lines, strings are."""
        pieces = [field(kind) + self.pd] + [field(p, self.double) + self.pd for p in params]
        pieces[-1] = pieces[-1][:-1] + self.rd
        lines, cur = [], ""
        for piece in pieces:
            if len(cur) + len(piece) > 64:
                if cur and len(piece) <= 64:
                    lines.append(cur)
                    cur = ""
                while len(cur) + len(piece) > 64:  # a string longer than a line: on to column 1 of the next
                    room = 64 - len(cur)
                    lines.append(cur + piece[:room])
                    cur, piece = "", piece[room:]
            cur += piece
        return [*lines, cur] if cur else lines

    def globals(self) -> str:
        head = "" if (self.pd, self.rd) == (",", ";") else f"1H{self.pd}"
        second = "" if self.rd == ";" else f"1H{self.rd}"
        rest = ["meshport test", "test.igs", "meshport tests", "1", 32, 38, 6, 308, 15, "meshport test", self.scale, self.unit,
                self.unit_name, 1, 0.01, "20260101.000000", self.resolution, 1000.0, "Pure Tech", "Pure Tech", 11, 0,
                "20260101.000000", ""]
        return self.pd.join([head, second, *(field(v) for v in rest)]) + self.rd

    def text(self) -> str:
        out = [f"{line:72s}S{n:7d}" for n, line in enumerate(wrap(self.start, 72), 1)]
        s = len(out)
        g = wrap(self.globals(), 72)
        out += [f"{line:72s}G{n:7d}" for n, line in enumerate(g, 1)]
        records, at = [], 1
        directory = []
        for n, e in enumerate(self.entries):
            lines = self.record(e["kind"], e["params"])
            first = 2 * n + 1
            a = f"{e['kind']:8d}{at:8d}{0:8d}{0:8d}{e['level']:8d}{0:8d}{e['matrix']:8d}{0:8d}{e['status']:>8s}"
            b = f"{e['kind']:8d}{0:8d}{e['colour']:8d}{len(lines) if e['lines'] is None else e['lines']:8d}{e['form']:8d}" \
                f"{'':8s}{'':8s}{e['label']:>8s}{0:8d}"
            directory += [f"{a}D{first:7d}", f"{b}D{first + 1:7d}"]
            for line in lines:
                records.append(f"{line:64s} {first if e['back'] is None else e['back']:7d}P{at:7d}")
                at += 1
        out += directory + records
        out.append(f"{f'S{s:7d}G{len(g):7d}D{len(directory):7d}P{len(records):7d}':72s}T{1:7d}")
        return "\n".join(out) + "\n"

    def file(self) -> bytes:
        return self.text().encode("latin-1")

    # ---- curves and surfaces

    def line(self, a, b, **more) -> int:
        return self.add(110, *a, *b, status="00010000", **more)

    def matrix(self, rows, form: int = 0, **more) -> int:
        return self.add(124, *np.asarray(rows, float)[:3, :4].ravel(), form=form, **more)

    def arc(self, centre, start, end, z: float = 0.0, matrix: int = 0, **more) -> int:
        """In its own plane z = const: counter-clockwise from start to end (the whole circle when they are the same)."""
        return self.add(100, z, *centre, *start, *end, matrix=matrix, status="00010000", **more)

    def composite(self, curves: list, **more) -> int:
        return self.add(102, len(curves), *curves, status="00010000", **more)

    def bspline_curve(self, degree: int, points, knots, weights=None, span=None, **more) -> int:
        points = np.asarray(points, float).reshape(-1, 3)
        n = len(points)
        weights = np.ones(n) if weights is None else np.asarray(weights, float)
        span = (knots[degree], knots[n]) if span is None else span
        flat = bool(np.ptp(points[:, 2]) == 0)
        return self.add(126, n - 1, degree, int(flat), 0, int(bool((weights == 1).all())), 0, *knots, *weights, *points.ravel(),
                        *span, 0.0, 0.0, 1.0 if flat else 0.0, status="00010000", **more)

    def plane(self, normal, d: float, **more) -> int:
        return self.add(108, *normal, d, 0, 0.0, 0.0, 0.0, 0.0, status="00010000", **more)

    def revolution(self, axis: int, curve: int, start: float = 0.0, end: float = TWO_PI, **more) -> int:
        return self.add(120, axis, curve, start, end, status="00010000", **more)

    def tabulated(self, curve: int, far, **more) -> int:
        return self.add(122, curve, *far, status="00010000", **more)

    def bspline_surface(self, pu: int, pv: int, points, ku, kv, weights=None, **more) -> int:
        """points[i][j] is the control point number i along u and j along v; the file lists u fastest."""
        points = np.asarray(points, float)
        nu, nv = points.shape[:2]
        weights = np.ones((nu, nv)) if weights is None else np.asarray(weights, float)
        return self.add(128, nu - 1, nv - 1, pu, pv, 0, 0, int(bool((weights == 1).all())), 0, 0, *ku, *kv,
                        *weights.T.ravel(), *points.transpose(1, 0, 2).ravel(), ku[pu], ku[nu], kv[pv], kv[nv],
                        status="00010000", **more)

    def on_surface(self, surface: int, curve: int = 0, flat: int = 0, prefer: int | None = None, **more) -> int:
        """A curve on a surface (142): the curve in space, the curve in the surface's parameters, or both."""
        prefer = (3 if flat and curve else 1 if flat else 2) if prefer is None else prefer
        return self.add(142, 0, surface, flat, curve, prefer, status="00010500", **more)

    def trimmed(self, surface: int, outer: int, inner=(), status: str = "00000000", **more) -> int:
        return self.add(144, surface, 1 if outer else 0, len(inner), outer, *inner, status=status, **more)

    def face(self, surface: int, loops: list, **more) -> int:
        """A trimmed surface whose boundaries are given as lists of curves in space, the outer one first."""
        bounds = [self.on_surface(surface, self.composite(loop) if len(loop) > 1 else loop[0]) for loop in loops]
        return self.trimmed(surface, bounds[0], bounds[1:], **more)


# ---- solids written as loose trimmed surfaces, with no word of which faces share an edge

def box(w: IgesWriter, lo=(0.0, 0.0, 0.0), hi=(10.0, 20.0, 30.0), skip=(), moved=None, short=None, split=None, **more) -> list:
    """Six planes, each trimmed by four lines: volume (hi - lo) multiplied out. skip: faces left out
    (0..5: x low, x high, y low, y high, z low, z high); moved: {face: a shift of that face alone};
    short: {face: (which of its four lines, how far short of its end that line stops)};
    split: {face: (which of its four lines, the share of it at which it is cut in two, how far into
    the face the place of the cut lies off the line)}: that face then has the edge in two pieces
    where the face next to it has it in one."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    faces = []
    for axis in range(3):
        for side, at in enumerate((lo[axis], hi[axis])):
            number = 2 * axis + side
            if number in skip:
                continue
            shift = np.asarray((moved or {}).get(number, (0.0, 0.0, 0.0)), float)
            u, v = (axis + 1) % 3, (axis + 2) % 3
            corners = []
            for cu, cv in ((lo[u], lo[v]), (hi[u], lo[v]), (hi[u], hi[v]), (lo[u], hi[v])):
                p = np.zeros(3)
                p[axis], p[u], p[v] = at, cu, cv
                corners.append(p + shift)
            normal = np.zeros(3)
            normal[axis] = 1.0
            plane = w.plane(normal, float(normal @ corners[0]))
            lines = [[corners[k], corners[(k + 1) % 4]] for k in range(4)]
            if number in (short or {}):
                which, by = short[number]
                a, b = lines[which]
                lines[which][1] = b - by * unit(b - a)
            if number in (split or {}):
                which, share, off = split[number]
                a, b = lines[which]
                after = lines[(which + 1) % 4]
                middle = a + share * (b - a) + off * unit(after[1] - after[0])
                lines[which:which + 1] = [[a, middle], [middle, b]]
            faces.append(w.face(plane, [[w.line(a, b) for a, b in lines]], **more))
    return faces


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def turned_about_x(z: float, y: float = 0.0, x: float = 0.0) -> list:
    """The matrix that turns a circle over (half a turn about the x axis) and lifts it to z: a circular
    arc always runs counter-clockwise in its own plane, so one that must run the other way is turned."""
    return [[1.0, 0.0, 0.0, x], [0.0, -1.0, 0.0, y], [0.0, 0.0, -1.0, z]]


def cylinder(w: IgesWriter, radius: float = 5.0, height: float = 20.0, flat: bool = False, prefer: int | None = None,
             whole: bool = False, lid_cuts=(), **more) -> list:
    """A surface of revolution (a line turned about the z axis) and two planes: volume pi r^2 h.
    flat: its boundary also in the surface's parameters (how far along the line, the angle);
    prefer: which of the two the file says to use; whole: the side given no boundary at all (it is
    its surface's own limits); lid_cuts: the angles (in degrees) at which the upper disc's circle is
    cut in pieces, where the side has that circle in one piece from angle 0 round."""
    axis = w.line((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    side = w.revolution(axis, w.line((radius, 0.0, 0.0), (radius, 0.0, height)))
    start = (radius, 0.0)
    top = w.matrix(turned_about_x(height))
    if whole:
        faces = [w.trimmed(side, 0, **more)]
    else:
        loop = w.composite([w.arc((0.0, 0.0), start, start), w.line((radius, 0.0, 0.0), (radius, 0.0, height)),
                            w.arc((0.0, 0.0), start, start, matrix=top), w.line((radius, 0.0, height), (radius, 0.0, 0.0))])
        in_uv = 0
        if flat:
            in_uv = w.composite([w.line((0.0, 0.0, 0.0), (0.0, TWO_PI, 0.0)), w.line((0.0, TWO_PI, 0.0), (1.0, TWO_PI, 0.0)),
                                 w.line((1.0, TWO_PI, 0.0), (1.0, 0.0, 0.0)), w.line((1.0, 0.0, 0.0), (0.0, 0.0, 0.0))])
        faces = [w.trimmed(side, w.on_surface(side, loop, in_uv, prefer), **more)]
    faces.append(w.face(w.plane((0.0, 0.0, 1.0), 0.0), [[w.arc((0.0, 0.0), start, start)]], **more))
    if lid_cuts:
        stops = [(radius * math.cos(math.radians(a)), radius * math.sin(math.radians(a))) for a in lid_cuts]
        rim = [w.arc((0.0, 0.0), a, b, z=height) for a, b in zip(stops, stops[1:] + stops[:1])]
    else:
        rim = [w.arc((0.0, 0.0), start, start, z=height)]
    faces.append(w.face(w.plane((0.0, 0.0, 1.0), height), [rim], **more))
    return faces


def slanted_cylinder(w: IgesWriter, turn: float = 0.0, grown: float = 1.0, shift: float = 0.0, radius: float = 5.0, height: float = 20.0,
                     slope: float = 0.6, lids: int = 1,
                     stretch: float = 1.0, lift: float = 0.0, back: bool = False, **more) -> list:
    """A cylinder cut off by the plane z = height + slope x, along an ellipse: volume pi r^2 h, whatever the
    slope. The side has the ellipse as it is; the lid's own copy is turned in its plane about its middle by
    turn (degrees), made larger by grown, longer by stretch with
    its area kept, moved along y by shift and up by lift with its plane. lids: how many such lids there are, each
    turned as much further. back: their curves run the other way."""
    h = math.sqrt(0.5)
    ring = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0)]
    knots, weights = [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4], [1, h, 1, h, 1, h, 1, h, 1]
    net = np.array([(radius * x, radius * y, height + slope * radius * x) for x, y in ring])
    start, tall = (radius, 0.0), height + slope * radius
    side = w.revolution(w.line((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)), w.line((radius, 0.0, 0.0), (radius, 0.0, 2.0 * height)))
    loop = w.composite([w.arc((0.0, 0.0), start, start), w.line((radius, 0.0, 0.0), (radius, 0.0, tall)),
                        w.bspline_curve(2, net[::-1], knots, weights), w.line((radius, 0.0, tall), (radius, 0.0, 0.0))])
    faces = [w.trimmed(side, w.on_surface(side, loop, 0, None), **more),
             w.face(w.plane((0.0, 0.0, 1.0), 0.0), [[w.arc((0.0, 0.0), start, start)]], **more)]
    top, up, across = np.array([0.0, 0.0, height]), unit((1.0, 0.0, slope)), np.array([0.0, 1.0, 0.0])
    middle = top + (0.0, 0.0, lift)
    p, q = (net - top) @ up * grown * stretch, (net - top) @ across * grown / stretch
    normal = unit((-slope, 0.0, 1.0))
    for n in range(lids):
        c, s = math.cos(math.radians(turn * (n + 1))), math.sin(math.radians(turn * (n + 1)))
        own = middle + np.outer(c * p - s * q, up) + np.outer(s * p + c * q + shift, across)
        faces.append(w.face(w.plane(tuple(normal), float(normal @ middle)), [[w.bspline_curve(2, own[::-1] if back else own, knots, weights)]], **more))
    return faces


BUMP =np.array([[4.0, 4.0, 4.0], [4.0, 10.0, 4.0], [4.0, 4.0, 4.0]])  # the heights of the free-form top's control points


def bump(w: IgesWriter, a: float = 12.0, b: float = 8.0, heights=BUMP, whole: bool = False, **more) -> list:
    """A block whose top is a free-form surface (a Bezier patch of degree 2 by 2 over the a by b
    rectangle, its control points at the heights given): volume a b times the mean of the heights."""
    heights = np.asarray(heights, float)
    knots = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    net = np.array([[[a * i / 2, b * j / 2, heights[i, j]] for j in range(3)] for i in range(3)])
    top = w.bspline_surface(2, 2, net, knots, knots)
    rims = [net[:, 0], net[2, :], net[::-1, 2], net[0, ::-1]]  # once round the top: y low, x high, y high, x low
    if whole:
        faces = [w.trimmed(top, 0, **more)]
    else:
        faces = [w.face(top, [[w.bspline_curve(2, rim, knots) for rim in rims]], **more)]
    for rim, normal in zip(rims, ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))):
        start, end = rim[0], rim[-1]
        foot_start, foot_end = (start[0], start[1], 0.0), (end[0], end[1], 0.0)
        loop = [w.line(foot_start, foot_end), w.line(foot_end, end), w.bspline_curve(2, rim[::-1], knots), w.line(start, foot_start)]
        faces.append(w.face(w.plane(normal, float(np.dot(normal, start))), [loop], **more))
    corners = [(0.0, 0.0, 0.0), (a, 0.0, 0.0), (a, b, 0.0), (0.0, b, 0.0)]
    faces.append(w.face(w.plane((0.0, 0.0, 1.0), 0.0), [[w.line(corners[k], corners[(k + 1) % 4]) for k in range(4)]], **more))
    return faces


def bump_volume(a: float = 12.0, b: float = 8.0, heights=BUMP) -> float:
    return a * b * float(np.mean(heights))


def prism(w: IgesWriter, outline, height: float = 6.0, **more) -> list:
    """A flat outline swept straight up: every side a tabulated cylinder (122) over its piece of the
    outline, a plane below and one above. outline: pieces as (make, start, end), where make(z) adds
    that piece's curve at height z and start and end are its (x, y) ends; the pieces run on from
    each other, once round. The pieces of the upper rim are written the way the lower ones run,
    which is the wrong way round for the side's own boundary: a reader has to turn them. (Only a
    piece that closes on itself can't be told to run the wrong way, so that one is written turned
    over: make(z, True).)"""
    faces = []
    for make, start, end in outline:
        closed = tuple(start) == tuple(end)
        side = w.tabulated(make(0.0), (start[0], start[1], height))
        if closed:  # a whole oval: the seam there and back between the two rims
            loop = [make(0.0), w.line((*start, 0.0), (*start, height)), make(height, True), w.line((*start, height), (*start, 0.0))]
        else:
            loop = [make(0.0), w.line((*end, 0.0), (*end, height)), make(height), w.line((*start, height), (*start, 0.0))]
        faces.append(w.face(side, [loop], **more))
    faces.append(w.face(w.plane((0.0, 0.0, 1.0), 0.0), [[make(0.0) for make, _, _ in outline]], **more))
    faces.append(w.face(w.plane((0.0, 0.0, 1.0), height), [[make(height) for make, _, _ in outline]], **more))
    return faces


def conic(w: IgesWriter, coefficients, start, end, z: float = 0.0, form: int = 1, **more) -> int:
    """A conic arc (104) in the standard position: A x^2 + B x y + C y^2 + D x + E y + F = 0 at height z."""
    return w.add(104, *coefficients, z, *start, *end, form=form, status="00010000", **more)


def ellipse_outline(w: IgesWriter, a: float = 6.0, b: float = 3.0) -> list:
    """A whole ellipse as one conic arc that ends where it starts: area pi a b."""
    def oval(z, turned=False):
        if turned:
            return conic(w, (1 / a ** 2, 0.0, 1 / b ** 2, 0.0, 0.0, -1.0), (a, 0.0), (a, 0.0), 0.0, 1, matrix=w.matrix(turned_about_x(z)))
        return conic(w, (1 / a ** 2, 0.0, 1 / b ** 2, 0.0, 0.0, -1.0), (a, 0.0), (a, 0.0), z, 1)

    return [(oval, (a, 0.0), (a, 0.0))]


def parabola_outline(w: IgesWriter, how: str = "conic") -> list:
    """The parabola y = x^2 from x = -2 to 2, closed by a line at y = 4: area 32 / 3. The arc as a conic
    (104), a parametric spline (112) or a Bezier curve (126); or 21 points along it joined by straight
    lines (106, three numbers each), which is another outline: see chords_area()."""
    def arc(z):
        if how == "conic":
            return conic(w, (1.0, 0.0, 0.0, 0.0, -1.0, 0.0), (-2.0, 4.0), (2.0, 4.0), z, 3)
        if how == "spline":  # two pieces in t = x + 2: x = t - 2, y = (t - 2)^2, each written from its own start
            pieces = []
            for t0 in (0.0, 1.5):
                x0 = t0 - 2.0
                pieces += [x0, 1.0, 0.0, 0.0, x0 * x0, 2 * x0, 1.0, 0.0, z, 0.0, 0.0, 0.0]
            return w.add(112, 3, 1, 3, 2, 0.0, 1.5, 4.0, *pieces, 2.0, 1.0, 0.0, 0.0, 4.0, 4.0, 1.0, 0.0, z, 0.0, 0.0, 0.0,
                         status="00010000")
        if how == "points":
            xs = np.linspace(-2.0, 2.0, 21)
            return w.add(106, 2, len(xs), *np.stack([xs, xs * xs, np.full(len(xs), z)], axis=1).ravel(), form=12, status="00010000")
        return w.bspline_curve(2, [(-2.0, 4.0, z), (0.0, -4.0, z), (2.0, 4.0, z)], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0])

    return [(arc, (-2.0, 4.0), (2.0, 4.0)), (lambda z: w.line((2.0, 4.0, z), (-2.0, 4.0, z)), (2.0, 4.0), (-2.0, 4.0))]


def chords_area(count: int = 21) -> float:
    """The area between the line y = 4 and straight lines through count points of y = x^2, x from -2 to 2."""
    xs = np.linspace(-2.0, 2.0, count)
    return float(16.0 - ((xs[1:] - xs[:-1]) * (xs[1:] ** 2 + xs[:-1] ** 2) / 2).sum())


def hyperbola_outline(w: IgesWriter, a: float = 2.0, b: float = 1.5, y1: float = 3.0) -> tuple:
    """(the outline, its area): the branch x > 0 of x^2 / a^2 - y^2 / b^2 = 1 between y = -y1 and y1,
    closed by a line."""
    x1 = a * math.sqrt(1 + y1 * y1 / (b * b))
    area = 2 * x1 * y1 - a * (y1 * math.sqrt(1 + y1 * y1 / (b * b)) + b * math.asinh(y1 / b))
    return [(lambda z: conic(w, (1 / a ** 2, 0.0, -1 / b ** 2, 0.0, 0.0, -1.0), (x1, -y1), (x1, y1), z, 2), (x1, -y1), (x1, y1)),
            (lambda z: w.line((x1, y1, z), (x1, -y1, z)), (x1, y1), (x1, -y1))], area


IN_XZ = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0]]       # a curve drawn in x and y, stood up: y becomes z
IN_XZ_OVER = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0]]  # and turned over: y becomes -z


def about_z(rows, angle: float) -> list:
    c, s = math.cos(angle), math.sin(angle)
    return (np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.asarray(rows, float)).tolist()


def ball(w: IgesWriter, radius: float = 7.0) -> int:
    """A sphere as a half circle turned about the z axis (120): its first parameter is the angle up
    from the equator, -pi/2 to pi/2, its second the angle round."""
    half = w.arc((0.0, 0.0), (0.0, -radius), (0.0, radius), matrix=w.matrix(IN_XZ))
    return w.revolution(w.line((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)), half)


def ball_part(w: IgesWriter, radius: float = 7.0, cut: float = 3.0, upper: bool = True, flat: bool = True, **more) -> list:
    """A ball cut by the plane z = cut: the part above it or the part below, as a face of the sphere
    and a disc. The sphere face's boundary runs round the cut and up (or down) the line where the
    sphere's parameters begin and end, to the pole and back. Volume of the upper part:
    pi h^2 (3 r - h) / 3 with h = r - cut. flat: the boundary also in the sphere's parameters."""
    side = ball(w, radius)
    rim = math.sqrt(radius * radius - cut * cut)
    level = math.asin(cut / radius)
    circle = w.arc((0.0, 0.0), (rim, 0.0), (rim, 0.0), z=cut)
    if upper:
        there = w.arc((0.0, 0.0), (rim, cut), (0.0, radius), matrix=w.matrix(IN_XZ))
        back = w.arc((0.0, 0.0), (0.0, -radius), (rim, -cut), matrix=w.matrix(IN_XZ_OVER))
        pole = math.pi / 2
    else:
        there = w.arc((0.0, 0.0), (rim, -cut), (0.0, radius), matrix=w.matrix(IN_XZ_OVER))
        back = w.arc((0.0, 0.0), (0.0, -radius), (rim, cut), matrix=w.matrix(IN_XZ))
        pole = -math.pi / 2
    in_uv = 0
    if flat:
        in_uv = w.composite([w.line((level, 0.0, 0.0), (level, TWO_PI, 0.0)), w.line((level, TWO_PI, 0.0), (pole, TWO_PI, 0.0)),
                             w.line((pole, TWO_PI, 0.0), (pole, 0.0, 0.0)), w.line((pole, 0.0, 0.0), (level, 0.0, 0.0))])
    faces = [w.trimmed(side, w.on_surface(side, w.composite([circle, there, back]), in_uv), **more)]
    faces.append(w.face(w.plane((0.0, 0.0, 1.0), cut), [[w.arc((0.0, 0.0), (rim, 0.0), (rim, 0.0), z=cut)]], **more))
    return faces


def ball_window(w: IgesWriter, radius: float = 7.0, up=(0.2, 0.9), round_=(0.5, 1.7), backwards: bool = False, **more) -> int:
    """One face of a sphere, away from its poles and from the line where its parameters begin and end:
    between two heights (angles up from the equator) and two angles round. Area
    r^2 (sin up1 - sin up0) (round1 - round0). Its boundary is given in space only, once round, or
    backwards: the other way round."""
    side = ball(w, radius)
    pieces = []
    for level in up:  # the two level arcs, each counter-clockwise seen from above
        r, z = radius * math.cos(level), radius * math.sin(level)
        pieces.append(w.arc((0.0, 0.0), (r * math.cos(round_[0]), r * math.sin(round_[0])),
                            (r * math.cos(round_[1]), r * math.sin(round_[1])), z=z))
    for angle in round_:  # the two arcs upward
        start = (radius * math.cos(up[0]), radius * math.sin(up[0]))
        end = (radius * math.cos(up[1]), radius * math.sin(up[1]))
        pieces.append(w.arc((0.0, 0.0), start, end, matrix=w.matrix(about_z(IN_XZ, angle))))
    loop = [pieces[0], pieces[3], pieces[1], pieces[2]]
    return w.face(side, [loop[::-1] if backwards else loop], **more)


def _great(radius: float, low: float, round_) -> tuple:
    """The great circle through the points of a sphere at height low (an angle up from the equator) on
    the two angles round: its plane's normal, and its height above the equator at an angle round."""
    a, b = (np.array([math.cos(low) * math.cos(v), math.cos(low) * math.sin(v), math.sin(low)]) for v in round_)
    n = unit(np.cross(a, b))

    def height(v):
        return np.arctan(-(n[0] * np.cos(v) + n[1] * np.sin(v)) / n[2])
    return n, height


def ball_sliver(w: IgesWriter, radius: float = 7.0, low: float = 0.7, high: float = 1.3, round_=(0.5, 2.5), bent: bool = True,
                apart: float = 0.0, turned: bool = False, prefer: int | None = None, **more) -> tuple:
    """A small face of a sphere written as a surface of revolution (120): between the level high (an
    angle up from the equator) and, below it, the great circle through the points at height low on
    the two angles round (bent), or the level low itself (not bent), between those two angles round.
    Its boundary is given in space (arcs) and in the sphere's parameters (u the angle up, v the angle
    round). The great circle rises between its ends towards the level above it: in the parameters it
    bends into the face, so a polygon through a few of its points runs outside the face along it.
    apart: the boundary in the parameters drawn that much further out all round (in u and in v) than
    the one in space, where the face is. turned: the angle up counted there as the specification
    counts a circular arc's angle, from 0 to 2 pi at its start (the half circle the sphere is turned
    from starts at 3 pi / 2, not at -pi / 2). prefer: which form the file says to use (1: the one
    in the parameters). Gives (the face, its area)."""
    side = ball(w, radius)
    v0, v1 = round_
    rim = radius * math.cos(high)
    top = w.arc((0.0, 0.0), (rim * math.cos(v0), rim * math.sin(v0)), (rim * math.cos(v1), rim * math.sin(v1)), z=radius * math.sin(high))
    ups = [w.arc((0.0, 0.0), (radius * math.cos(low), radius * math.sin(low)), (radius * math.cos(high), radius * math.sin(high)),
                 matrix=w.matrix(about_z(IN_XZ, v))) for v in round_]
    n, height = _great(radius, low, round_)
    if bent:
        a = np.array([math.cos(low) * math.cos(v0), math.cos(low) * math.sin(v0), math.sin(low)])
        e2 = np.cross(n, a)
        b = np.array([math.cos(low) * math.cos(v1), math.cos(low) * math.sin(v1), math.sin(low)])
        turn = math.atan2(float(b @ e2), float(b @ a))
        rows = np.column_stack([a, e2, n, np.zeros(3)])  # the great circle's plane: x along a, z its normal
        bottom = w.arc((0.0, 0.0), (radius, 0.0), (radius * math.cos(turn), radius * math.sin(turn)), matrix=w.matrix(rows))
        vs = np.linspace(v0 - apart, v1 + apart, 65)
        shift = TWO_PI if turned else 0.0
        under = w.bspline_curve(1, np.column_stack([height(vs) - apart + shift, vs, np.zeros(len(vs))]), [0.0, *range(len(vs)), len(vs) - 1.0])
        corner0, corner1 = float(height(v0 - apart)) - apart + shift, float(height(v1 + apart)) - apart + shift
        vv = np.linspace(v0, v1, 20001)
        area = radius ** 2 * float(np.mean(math.sin(high) - np.sin(height(vv)))) * (v1 - v0)
    else:
        rim_low = radius * math.cos(low)
        bottom = w.arc((0.0, 0.0), (rim_low * math.cos(v0), rim_low * math.sin(v0)), (rim_low * math.cos(v1), rim_low * math.sin(v1)),
                       z=radius * math.sin(low))
        shift = TWO_PI if turned else 0.0
        corner0 = corner1 = low - apart + shift
        under = w.line((corner0, v0 - apart, 0.0), (corner1, v1 + apart, 0.0))
        area = radius ** 2 * (math.sin(high) - math.sin(low)) * (v1 - v0)
    up, lo_v, hi_v = high + apart + shift, v0 - apart, v1 + apart
    in_uv = w.composite([under, w.line((corner1, hi_v, 0.0), (up, hi_v, 0.0)), w.line((up, hi_v, 0.0), (up, lo_v, 0.0)),
                         w.line((up, lo_v, 0.0), (corner0, lo_v, 0.0))])
    in_space = w.composite([bottom, ups[1], top, ups[0]])
    return w.trimmed(side, w.on_surface(side, in_space, in_uv, prefer=prefer), **more), area


def ball_eighth(w: IgesWriter, radius: float = 7.0, start: float = 0.3, **more) -> tuple:
    """An eighth of a sphere, the whole of a surface of revolution (120) of a quarter circle from the
    equator up to the pole, turned a quarter turn from start: its boundary in space is three quarter
    circles, in the surface's parameters three lines, the pole's own edge left out as files leave it
    (the boundary jumps along the line of the pole). Gives (the face, its area)."""
    quarter = w.arc((0.0, 0.0), (radius, 0.0), (0.0, radius), matrix=w.matrix(IN_XZ))
    end = start + math.pi / 2
    side = w.revolution(w.line((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)), quarter, start, end)
    rim = w.arc((0.0, 0.0), (radius * math.cos(start), radius * math.sin(start)), (radius * math.cos(end), radius * math.sin(end)))
    ups = [w.arc((0.0, 0.0), (radius, 0.0), (0.0, radius), matrix=w.matrix(about_z(IN_XZ, v))) for v in (start, end)]
    pole = math.pi / 2
    in_uv = w.composite([w.line((0.0, start, 0.0), (0.0, end, 0.0)), w.line((0.0, end, 0.0), (pole, end, 0.0)),
                         w.line((pole, start, 0.0), (0.0, start, 0.0))])
    return w.trimmed(side, w.on_surface(side, w.composite([rim, ups[1], ups[0]]), in_uv), **more), math.pi * radius * radius / 2


def cone(w: IgesWriter, radius: float = 6.0, height: float = 10.0, tip: float = 0.0, **more) -> list:
    """A line from the rim to the tip, turned about the z axis, and a disc: volume pi r^2 h / 3. tip:
    how far from the axis the line ends (a file's numbers put it there to the last digit or not).
    The side's boundary starts with the line to the tip and straight back, then the rim."""
    side = w.revolution(w.line((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)), w.line((radius, 0.0, 0.0), (tip, 0.0, height)))
    loop = [w.line((radius, 0.0, 0.0), (tip, 0.0, height)), w.line((tip, 0.0, height), (radius, 0.0, 0.0)),
            w.arc((0.0, 0.0), (radius, 0.0), (radius, 0.0))]
    return [w.face(side, [loop], **more),
            w.face(w.plane((0.0, 0.0, 1.0), 0.0), [[w.arc((0.0, 0.0), (radius, 0.0), (radius, 0.0))]], **more)]


# ---- closed and pointed surfaces written as rational B-spline surfaces (128), their boundaries in both forms

ROOT_HALF = math.sqrt(0.5)
AROUND = [0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 4.0]  # the knots of a whole turn as four quarter arcs
QUARTER = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
HALF = [0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 2.0]
_COMPASS = [(1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (-1.0, 1.0), (-1.0, 0.0), (-1.0, -1.0), (0.0, -1.0), (1.0, -1.0)]


def turned(profile, weights=None, quarters: int = 4) -> tuple:
    """(control points, weights) of a profile turned about the z axis, as a rational B-spline surface
    of degree 2 around: the profile's control points are (distance from the axis, height); net[i][j]
    is number i around (two for every quarter turn and one more) and j along the profile."""
    profile = np.asarray(profile, float)
    along = np.ones(len(profile)) if weights is None else np.asarray(weights, float)
    count = 2 * quarters + 1
    net, w = np.zeros((count, len(profile), 3)), np.zeros((count, len(profile)))
    for i in range(count):
        c, s = _COMPASS[i % 8]
        net[i, :, 0], net[i, :, 1], net[i, :, 2] = profile[:, 0] * c, profile[:, 0] * s, profile[:, 1]
        w[i] = along * (ROOT_HALF if i % 2 else 1.0)
    return net, w


class Spline:
    """A rational B-spline surface whose knots are whole numbers from 0 on, every inner one as often
    as the degree: the curve along a knot line is then a B-spline curve of the surface's own control
    points, so faces between knot lines can be written with exact boundaries, in space (126) and in
    the surface's parameters (110, straight lines there)."""

    def __init__(self, w: IgesWriter, pu: int, pv: int, net, weights, ku, kv):
        self.w, self.pu, self.pv, self.net, self.weights = w, pu, pv, np.asarray(net, float), np.asarray(weights, float)
        self.ku, self.kv = np.asarray(ku, float), np.asarray(kv, float)
        self.entity = w.bspline_surface(pu, pv, self.net, list(ku), list(kv), self.weights)

    def point(self, u: int, v: int) -> np.ndarray:
        return self.net[self.pu * int(u), self.pv * int(v)]

    def pointed(self, a, b) -> bool:
        """Whether the knot line from a to b is all one place (the surface runs into a point there)."""
        if a[0] == b[0] and float(a[0]).is_integer():
            row = self.net[self.pu * int(a[0]) % len(self.net)]
        elif a[1] == b[1] and float(a[1]).is_integer():
            row = self.net[:, self.pv * int(a[1])]
        else:
            return False
        return bool(np.abs(row - row[0]).max() < 1e-12)

    def side(self, a, b) -> int:
        """The curve in space along a knot line from (u, v) = a to b, written the way it runs."""
        if a[0] == b[0]:
            i = self.pu * int(a[0])
            points, weights, knots, degree, lo, hi = self.net[i], self.weights[i], self.kv, self.pv, a[1], b[1]
        else:
            j = self.pv * int(a[1])
            points, weights, knots, degree, lo, hi = self.net[:, j], self.weights[:, j], self.ku, self.pu, a[0], b[0]
        if lo > hi:  # the other way: the same curve, its control points in the other order
            top = knots[0] + knots[-1]
            points, weights, knots, lo, hi = points[::-1], weights[::-1], (top - knots)[::-1], top - lo, top - hi
        return self.w.bspline_curve(degree, points, [float(k) for k in knots], weights, span=(float(lo), float(hi)))

    def face(self, corners: list, space: bool = True, flat: bool = True, prefer: int | None = None, points: str = "",
             shift=(0.0, 0.0), **more) -> int:
        """A face between knot lines: its corners in (u, v), once round. A side that is all one place
        is left out of both forms, as files leave it out; points: "flat" writes it in the
        parameters only, "both" in both forms. shift: added to the curves in the parameters (a
        control: they are then somewhere else than the curves in space)."""
        in_space, in_uv = [], []
        for a, b in zip(corners, corners[1:] + corners[:1]):
            there = self.pointed(a, b)
            if space and (not there or points == "both"):
                in_space.append(self.side(a, b))
            if not there or points:
                in_uv.append(self.w.line((a[0] + shift[0], a[1] + shift[1], 0.0), (b[0] + shift[0], b[1] + shift[1], 0.0)))
        bound = self.w.on_surface(self.entity, self.w.composite(in_space) if space else 0, self.w.composite(in_uv) if flat else 0, prefer)
        return self.w.trimmed(self.entity, bound, **more)

    def flat_face(self, normal, corners: list, **more) -> int:
        """A plane face whose boundary runs along this surface's knot lines through the corners given
        in (u, v), once round (the last corner may be the first one's place again, a whole turn on)."""
        ends = corners[1:] if np.abs(self.point(*corners[0]) - self.point(*corners[-1])).max() < 1e-12 else corners[1:] + corners[:1]
        loop = [self.side(a, b) for a, b in zip(corners, ends)]
        return self.w.face(self.w.plane(normal, float(np.dot(normal, self.point(*corners[0])))), [loop], **more)


def _without(w: IgesWriter, faces: list, skip) -> list:
    """Marks the faces numbered in skip as not shown (blanked): they are then no part of what is read."""
    for n in skip:
        w.entries[(faces[n] - 1) // 2]["status"] = "01000000"
    return [f for n, f in enumerate(faces) if n not in skip]


def _cone_side(w: IgesWriter, radius: float, height: float) -> Spline:
    """A cone's side with its tip: a line turned once round, in two pieces up its side."""
    return Spline(w, 2, 1, *turned([(radius, 0.0), (radius / 2, height / 2), (0.0, height)]), AROUND, [0.0, 0.0, 1.0, 2.0, 2.0])


def spline_cylinder(w: IgesWriter, radius: float = 5.0, height: float = 20.0, profile=None, skip=(), **how) -> list:
    """A cylinder whose side is one rational B-spline surface (a line turned once round: degree 2 around,
    1 along the line) and one face, round the lower rim, up the line where the surface's parameters
    begin and end, back round the upper rim and down; two discs. Volume pi r^2 h. profile: other
    control points along the side (distance from the axis, height), with knots to suit."""
    if profile is None:
        side = Spline(w, 2, 1, *turned([(radius, 0.0), (radius, height)]), AROUND, [0.0, 0.0, 1.0, 1.0])
    else:
        side = Spline(w, 2, len(profile) - 1, *turned(profile), AROUND, [0.0] * len(profile) + [1.0] * len(profile))
    faces = [side.face([(0, 0), (4, 0), (4, 1), (0, 1)], **how),
             side.flat_face((0.0, 0.0, 1.0), [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]),
             side.flat_face((0.0, 0.0, 1.0), [(0, 1), (1, 1), (2, 1), (3, 1), (4, 1)])]
    return _without(w, faces, skip)


def spline_cone(w: IgesWriter, radius: float = 6.0, height: float = 10.0, cuts=(1, 2), skip=(), **how) -> list:
    """A cone with its tip, its side one rational B-spline surface and one face: up the line where
    the surface's parameters begin and end to the tip, back down it, and round the rim, which is
    cut in pieces at cuts. A disc below. Volume pi r^2 h / 3."""
    side = _cone_side(w, radius, height)
    rim = [(u, 0) for u in (0, *cuts, 4)]
    faces = [side.face([(0, 0), (0, 2), (4, 2), *rim[:0:-1]], **how), side.flat_face((0.0, 0.0, 1.0), rim)]
    return _without(w, faces, skip)


def spline_cone_cap(w: IgesWriter, radius: float = 6.0, height: float = 10.0, skip=(), **how) -> list:
    """The same cone with its side in three faces: one that holds the tip and all of the upper half,
    and reaches down to the rim over a quarter turn; and the two faces left of the lower half,
    which meet at the line where the surface's parameters begin and end. Volume pi r^2 h / 3."""
    side = _cone_side(w, radius, height)
    faces = [side.face([(1, 0), (2, 0), (2, 1), (4, 1), (4, 2), (0, 2), (0, 1), (1, 1)], **how),
             side.face([(2, 0), (4, 0), (4, 1), (2, 1)], **how), side.face([(0, 0), (1, 0), (1, 1), (0, 1)], **how),
             side.flat_face((0.0, 0.0, 1.0), [(0, 0), (1, 0), (2, 0), (4, 0)])]
    return _without(w, faces, skip)


def spline_torus(w: IgesWriter, major: float = 10.0, minor: float = 3.0, skip=(), **how) -> list:
    """A torus as one rational B-spline surface (a circle turned once round) in two faces: a patch
    that lies against the line where the second parameter begins and ends, and all the rest, which
    is one loop: round the whole of the parameters and in and out of the notch the patch leaves.
    Volume 2 pi^2 R r^2."""
    ring = [(major + minor, 0.0), (major + minor, minor), (major, minor), (major - minor, minor), (major - minor, 0.0),
            (major - minor, -minor), (major, -minor), (major + minor, -minor), (major + minor, 0.0)]
    side = Spline(w, 2, 2, *turned(ring, [1.0, ROOT_HALF] * 4 + [1.0]), AROUND, AROUND)
    faces = [side.face([(2, 0), (4, 0), (4, 4), (2, 4), (1, 4), (0, 4), (0, 0), (1, 0), (1, 1), (2, 1)], **how),
             side.face([(1, 0), (2, 0), (2, 1), (1, 1)], **how)]
    return _without(w, faces, skip)


def spline_ball(w: IgesWriter, radius: float = 7.0, whole: bool = False, **how) -> list:
    """A ball as one rational B-spline surface (a half circle turned once round) and one face: down
    the line where the parameters begin and end from pole to pole and back up it; or (whole) the
    surface with no boundary given. Volume 4 pi r^3 / 3."""
    half = [(0.0, -radius), (radius, -radius), (radius, 0.0), (radius, radius), (0.0, radius)]
    side = Spline(w, 2, 2, *turned(half, [1.0, ROOT_HALF, 1.0, ROOT_HALF, 1.0]), AROUND, HALF)
    if whole:
        return [w.trimmed(side.entity, 0, **how)]
    return [side.face([(0, 2), (0, 0), (4, 0), (4, 2)], **how)]


def spline_ball_notched(w: IgesWriter, radius: float = 7.0, fold: bool = True, skip=(), **how) -> list:
    """A ball as one rational B-spline surface in three faces, each given in the surface's parameters
    alone: two patches side by side across the line where the parameters begin and end, and all the
    rest, which reaches round the whole ball and is cut open along that line above and below the
    patches. fold: False writes the rest's boundary inside one turn of the parameters (the patches
    notch it); True as some senders write it, each walk along the line running on into the patch
    that lies on its other side, so that the boundary is wider than one turn and bulges out over the
    patches. Volume 4 pi r^3 / 3."""
    half = [(0.0, -radius), (radius, -radius), (radius, 0.0), (radius, radius), (0.0, radius)]
    side = Spline(w, 2, 2, *turned(half, [1.0, ROOT_HALF, 1.0, ROOT_HALF, 1.0]), AROUND, HALF)
    lo, hi = 0.5, 1.5
    left, right = ((-1, 5) if fold else (1, 3))
    rest = [(0, 2), (0, hi), (left, hi), (left, lo), (0, lo), (0, 0), (4, 0), (4, lo), (right, lo), (right, hi), (4, hi), (4, 2)]
    faces = [side.face(rest, space=False, **how), side.face([(0, lo), (1, lo), (1, hi), (0, hi)], space=False, **how),
             side.face([(3, lo), (4, lo), (4, hi), (3, hi)], space=False, **how)]
    return _without(w, faces, skip)


def spline_cone_slanted(w: IgesWriter, radius: float = 6.0, height: float = 10.0, skip=(), **how) -> list:
    """The cone of spline_cone() with its side in two faces, given in the surface's parameters alone:
    they meet along a line that runs from the line where the parameters begin and end, three quarters
    of the way up, down to a quarter of the way up half a turn on, and back up. The upper face
    holds the tip. Volume pi r^2 h / 3."""
    side = _cone_side(w, radius, height)
    faces = [side.face([(0, 1.5), (2, 0.5), (4, 1.5), (4, 2), (0, 2)], space=False, **how),
             side.face([(0, 0), (4, 0), (4, 1.5), (2, 0.5), (0, 1.5)], space=False, **how),
             side.flat_face((0.0, 0.0, 1.0), [(0, 0), (4, 0)])]
    return _without(w, faces, skip)


def spline_ball_eighth(w: IgesWriter, radius: float = 7.0, skip=(), **how) -> list:
    """An eighth of a ball: a patch of a sphere that runs into a point (a quarter arc turned a quarter
    turn, a rational Bezier patch: its boundary has three sides, the fourth is the pole) and three
    quarter discs. Volume pi r^3 / 6."""
    side = Spline(w, 2, 2, *turned([(radius, 0.0), (radius, radius), (0.0, radius)], [1.0, ROOT_HALF, 1.0], quarters=1), QUARTER, QUARTER)
    faces = [side.face([(0, 0), (1, 0), (1, 1), (0, 1)], **how)]
    centre = np.zeros(3)
    for normal, (a, b) in (((0.0, 0.0, 1.0), ((0, 0), (1, 0))), ((1.0, 0.0, 0.0), ((1, 0), (1, 1))), ((0.0, 1.0, 0.0), ((0, 1), (0, 0)))):
        loop = [w.line(centre, side.point(*a)), side.side(a, b), w.line(side.point(*b), centre)]
        faces.append(w.face(w.plane(normal, 0.0), [loop]))
    return _without(w, faces, skip)


# ---- solids with topology (186): shells (514) of faces (510) with loops (508) of edges (504) between vertices (502)

def place(w: IgesWriter, p) -> int:
    return w.add(116, *(float(x) for x in p), 0, status="00010000")


def direction(w: IgesWriter, d) -> int:
    return w.add(123, *(float(x) for x in d), status="00010200")


def flat_surface(w: IgesWriter, at, normal, how: int = 190) -> int:
    """A plane through at that looks along normal: as a plane surface (190) or as a plane (108)."""
    if how == 190:
        return w.add(190, place(w, at), direction(w, normal), status="00010000")
    return w.plane(normal, float(np.dot(normal, at)))


class Brep:
    """The faces of a shell as they are collected: vertices and edges are numbered from 1 as they are
    added, and written as one list each when the shell is."""

    def __init__(self, w: IgesWriter):
        self.w, self.points, self.rows, self.faces = w, [], [], []

    def vertex(self, p) -> int:
        self.points.append(np.asarray(p, float))
        return len(self.points)

    def edge(self, curve: int, start: int, end: int) -> int:
        self.rows.append((curve, start, end))
        return len(self.rows)

    def face(self, surface: int, loops: list, agrees: bool = True, **more) -> None:
        """loops: each a list of uses, (edge, whether the loop runs the way the edge does) or, for a
        vertex by itself, (minus its number, True); a third item lists the curves in the surface's
        parameters that go with the use. agrees: whether the shell looks the way the surface does."""
        self.faces.append((surface, loops, agrees, more))

    def shell(self, form: int = 1, dependent: bool = True, **more) -> int:
        w = self.w
        vertices = w.add(502, len(self.points), *np.concatenate(self.points), form=1, status="00010000")
        rows = [x for curve, a, b in self.rows for x in (curve, vertices, a, vertices, b)]
        edges = w.add(504, len(self.rows), *rows, form=1, status="00010000")
        uses = []
        for surface, loops, agrees, how in self.faces:
            pointers = []
            for loop in loops:
                params = []
                for what, forward, *rest in loop:
                    flat = rest[0] if rest else []
                    params += [1, vertices, -what, 0, len(flat)] if what < 0 else [0, edges, what, int(forward), len(flat)]
                    params += [x for c in flat for x in (0, c)]
                pointers.append(w.add(508, len(loop), *params, form=1, status="00010000"))
            uses += [w.add(510, surface, len(pointers), 1, *pointers, form=1, status="00010000", **how), int(agrees)]
        return w.add(514, len(self.faces), *uses, form=form, status="00010000" if dependent else "00000000", **more)


def brep_box(w: IgesWriter, lo=(0.0, 0.0, 0.0), hi=(10.0, 20.0, 30.0), planes: int = 190, inward=(), wrong=(), skip=(),
             **shell) -> int:
    """The shell of a box: eight vertices, twelve edges, six faces. inward: faces whose plane looks
    into the box (their loops then run the other way, and the shell is told so); wrong: faces of
    which the shell is told the opposite of what is so; skip: faces left out."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    b = Brep(w)
    corners = [np.where([(n >> axis) & 1 for axis in range(3)], hi, lo) for n in range(8)]
    for c in corners:
        b.vertex(c)
    pairs = [(n, n | (1 << axis)) for axis in range(3) for n in range(8) if not n & (1 << axis)]
    for p, q in pairs:
        b.edge(w.line(corners[p], corners[q]), p + 1, q + 1)
    for axis in range(3):
        for side in (0, 1):
            number = 2 * axis + side
            if number in skip:
                continue
            u, v = (axis + 1) % 3, (axis + 2) % 3
            ring = [(side << axis) | (cu << u) | (cv << v) for cu, cv in ((0, 0), (1, 0), (1, 1), (0, 1))]
            normal = np.zeros(3)
            normal[axis] = 1.0 if side else -1.0
            if (side == 0) != (number in inward):  # (once round with the face on the left, seen from where the plane looks)
                ring = ring[::-1]
            if number in inward:
                normal = -normal
            loop = [(pairs.index((min(p, q), max(p, q))) + 1, p < q) for p, q in zip(ring, ring[1:] + ring[:1])]
            b.face(flat_surface(w, corners[ring[0]], normal, planes), [loop], (number not in inward) != (number in wrong))
    return b.shell(**shell)


def brep_cylinder(w: IgesWriter, radius: float = 5.0, height: float = 20.0, loose_ends: bool = False, **shell) -> int:
    """The shell of a cylinder: a cylindrical surface (192) whose face runs round the lower circle, up
    the seam, back round the upper circle and down the seam; two discs. Volume pi r^2 h.
    loose_ends: the edges' curves are more than the edges (the seam's line runs on 5 past both its
    vertices, and the circles begin a quarter turn away from theirs)."""
    b = Brep(w)
    low, high = b.vertex((radius, 0.0, 0.0)), b.vertex((radius, 0.0, height))
    start = (0.0, radius) if loose_ends else (radius, 0.0)
    over = 5.0 if loose_ends else 0.0
    bottom = b.edge(w.arc((0.0, 0.0), start, start), low, low)
    top = b.edge(w.arc((0.0, 0.0), start, start, z=height), high, high)
    seam = b.edge(w.line((radius, 0.0, -over), (radius, 0.0, height + over)), low, high)
    side = w.add(192, place(w, (0.0, 0.0, 0.0)), direction(w, (0.0, 0.0, 1.0)), radius, status="00010000")
    b.face(side, [[(bottom, True), (seam, True), (top, False), (seam, False)]])
    b.face(flat_surface(w, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0)), [[(bottom, False)]])
    b.face(flat_surface(w, (0.0, 0.0, height), (0.0, 0.0, 1.0)), [[(top, True)]])
    return b.shell(**shell)


def brep_cone(w: IgesWriter, radius: float = 6.0, height: float = 10.0, **shell) -> int:
    """The shell of a cone with its tip: a conical surface (194) placed at the tip, opening downward,
    whose face runs round the rim, up the seam, over the tip (a vertex by itself) and back down;
    a disc. Volume pi r^2 h / 3."""
    b = Brep(w)
    low, tip = b.vertex((radius, 0.0, 0.0)), b.vertex((0.0, 0.0, height))
    rim = b.edge(w.arc((0.0, 0.0), (radius, 0.0), (radius, 0.0)), low, low)
    seam = b.edge(w.line((radius, 0.0, 0.0), (0.0, 0.0, height)), low, tip)
    side = w.add(194, place(w, (0.0, 0.0, height)), direction(w, (0.0, 0.0, -1.0)), 0.0, math.degrees(math.atan(radius / height)),
                 status="00010000")
    b.face(side, [[(rim, True), (seam, True), (-tip, True), (seam, False)]])
    b.face(flat_surface(w, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0)), [[(rim, False)]])
    return b.shell(**shell)


def brep_ball(w: IgesWriter, radius: float = 7.0, **shell) -> int:
    """The shell of a ball: a spherical surface (196) and one face, up a half circle from pole to
    pole, over the pole, back down the same half circle and over the other pole. Volume 4 pi r^3 / 3."""
    b = Brep(w)
    south, north = b.vertex((0.0, 0.0, -radius)), b.vertex((0.0, 0.0, radius))
    seam = b.edge(w.arc((0.0, 0.0), (0.0, -radius), (0.0, radius), matrix=w.matrix(IN_XZ)), south, north)
    b.face(w.add(196, place(w, (0.0, 0.0, 0.0)), radius, status="00010000"), [[(seam, True), (-north, True), (seam, False), (-south, True)]])
    return b.shell(**shell)


def brep_torus(w: IgesWriter, major: float = 10.0, minor: float = 3.0, **shell) -> int:
    """The shell of a torus: a toroidal surface (198) and one face between two circles that meet at
    one vertex, each walked there and back. Volume 2 pi^2 R r^2."""
    b = Brep(w)
    corner = b.vertex((major + minor, 0.0, 0.0))
    outer = (major + minor, 0.0)
    big = b.edge(w.arc((0.0, 0.0), outer, outer), corner, corner)
    small = b.edge(w.arc((major, 0.0), outer, outer, matrix=w.matrix(IN_XZ)), corner, corner)
    surface = w.add(198, place(w, (0.0, 0.0, 0.0)), direction(w, (0.0, 0.0, 1.0)), major, minor, status="00010000")
    b.face(surface, [[(big, True), (small, True), (big, False), (small, False)]])
    return b.shell(**shell)


def brep_spline_cone(w: IgesWriter, radius: float = 6.0, height: float = 10.0, flat: bool = True, **shell) -> int:
    """The shell of a cone whose side is a rational B-spline surface (128): its face runs round the
    rim (in three pieces), up the line where the surface's parameters end, over the tip and down the
    line where they begin; flat: every use of an edge comes with its curve in the surface's
    parameters, and so does the tip. A disc below. Volume pi r^2 h / 3."""
    side = _cone_side(w, radius, height)
    b = Brep(w)
    low = {u: b.vertex(side.point(u, 0)) for u in (0, 1, 2)}
    low[4] = low[0]
    tip = b.vertex(side.point(0, 2))

    def line(a, c):
        return [w.line((a[0], a[1], 0.0), (c[0], c[1], 0.0))] if flat else []

    rim = [(b.edge(side.side((p, 0), (q, 0)), low[p], low[q]), p, q) for p, q in ((0, 1), (1, 2), (2, 4))]
    seam = b.edge(side.side((0, 0), (0, 2)), low[0], tip)
    loop = [(e, True, line((p, 0), (q, 0))) for e, p, q in rim]
    loop += [(seam, True, line((4, 0), (4, 2))), (-tip, True, line((4, 2), (0, 2))), (seam, False, line((0, 2), (0, 0)))]
    b.face(side.entity, [loop])
    b.face(flat_surface(w, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0)), [[(e, False) for e, _, _ in rim[::-1]]])
    return b.shell(**shell)


def solid(w: IgesWriter, shell: int, voids=(), **more) -> int:
    """A solid with topology (186): its shell and the shells of its voids."""
    return w.add(186, shell, 1, len(voids), *(x for v in voids for x in (v, 1)), **more)


# ---- bounded surfaces (143) with their boundaries (141)

def bounded(w: IgesWriter, surface: int, loops: list, **more) -> int:
    """A bounded surface: loops are lists of (curve in space, whether it is written the way the
    boundary runs, the curves in the surface's parameters that go with it)."""
    in_uv = any(flat for loop in loops for _, _, flat in loop)
    bounds = []
    for loop in loops:
        params = [x for curve, forward, flat in loop for x in (curve, 1 if forward else 2, len(flat), *flat)]
        bounds.append(w.add(141, int(in_uv), 3 if in_uv else 1, surface, len(loop), *params, status="00010000"))
    return w.add(143, int(in_uv), surface, len(bounds), *bounds, **more)


def bounded_box(w: IgesWriter, lo=(0.0, 0.0, 0.0), hi=(10.0, 20.0, 30.0), backwards=(), **more) -> list:
    """A box as six bounded surfaces. backwards: (face, line) pairs whose line is written from its end
    to its start and marked as running against its boundary."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    faces = []
    for axis in range(3):
        for side, at in enumerate((lo[axis], hi[axis])):
            u, v = (axis + 1) % 3, (axis + 2) % 3
            corners = []
            for cu, cv in ((lo[u], lo[v]), (hi[u], lo[v]), (hi[u], hi[v]), (lo[u], hi[v])):
                p = np.zeros(3)
                p[axis], p[u], p[v] = at, cu, cv
                corners.append(p)
            normal = np.zeros(3)
            normal[axis] = 1.0
            loop = []
            for k in range(4):
                a, b = corners[k], corners[(k + 1) % 4]
                turned = (2 * axis + side, k) in backwards
                loop.append((w.line(b, a) if turned else w.line(a, b), not turned, []))
            faces.append(bounded(w, w.plane(normal, float(normal @ corners[0])), [loop], **more))
    return faces


def bounded_spline_cone(w: IgesWriter, radius: float = 6.0, height: float = 10.0, flat: bool = True, backwards=(), **more) -> list:
    """The cone of spline_cone() as two bounded surfaces: its side's boundary runs round the rim (in
    three pieces), up the line where the parameters end and down the line where they begin, each
    curve with its curve in the surface's parameters (flat) or without; the tip's own edge is in
    neither. backwards: the numbers of the side's curves that are written against the boundary."""
    side = _cone_side(w, radius, height)
    steps = [((0, 0), (1, 0)), ((1, 0), (2, 0)), ((2, 0), (4, 0)), ((4, 0), (4, 2)), ((0, 2), (0, 0))]
    loop = []
    for n, (a, b) in enumerate(steps):
        in_uv = [w.line((a[0], a[1], 0.0), (b[0], b[1], 0.0))] if flat else []
        loop.append((side.side(b, a) if n in backwards else side.side(a, b), n not in backwards, in_uv))
    rim = [(side.side(a, b), True, []) for a, b in steps[:3]]
    return [bounded(w, side.entity, [loop], **more), bounded(w, w.plane((0.0, 0.0, 1.0), 0.0), [rim], **more)]


# ---- subfigures and names

def subfigure(w: IgesWriter, name: str, members: list, depth: int = 0, **more) -> int:
    """A subfigure definition (308) of entities already written: they become parts of it."""
    for m in members:
        entry = w.entries[(m - 1) // 2]
        entry["status"] = entry["status"][:2] + "01" + entry["status"][4:]
    return w.add(308, depth, name, len(members), *members, status="00000200", **more)


def instance(w: IgesWriter, definition: int, at=(0.0, 0.0, 0.0), scale: float = 1.0, **more) -> int:
    return w.add(408, definition, *(float(x) for x in at), float(scale), **more)


def named(w: IgesWriter, entity: int, name: str) -> int:
    """Gives an entity a name property (406 form 15): after its own parameters come the count of its
    back pointers (none) and the count of its properties with a pointer to each."""
    prop = w.add(406, 1, name, form=15, status="00010300")
    w.entries[(entity - 1) // 2]["params"] += [0, 1, prop]
    return entity
