"""Small BREP files (OpenCASCADE's text format) written by hand, for test_brep.py: each solid has a
volume known from its formula. Laid out as the format's published description has it: the tables
of locations, 2D curves, curves and surfaces, then the shapes, each numbered back from the end."""

import math

import numpy as np

TWO_PI = 2 * math.pi
_HEADS = {1: "CASCADE Topology V1, (c) Matra-Datavision", 2: "CASCADE Topology V2, (c) Matra-Datavision",
          3: "CASCADE Topology V3, (c) Open Cascade"}


def num(*values) -> str:
    return " ".join(repr(float(v)) for value in values for v in np.ravel(value))


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


class BrepWriter:
    """The tables of one file. Curves, surfaces and locations are numbered from 1 as they are added;
    shapes are kept by their place in the table and numbered back from its end on writing."""

    def __init__(self, version: int = 1, end_points: bool | None = None):
        self.version = version
        # After an edge's curve on a surface, its two end points written out again: the description has
        # them from version 2 on; OpenCASCADE itself reads them in version 2 only.
        self.end_points = version == 2 if end_points is None else end_points
        self.locations, self.curves2, self.curves, self.surfaces, self.shapes = [], [], [], [], []
        self.polygons, self.on_triangles, self.triangulations = [], [], []

    def _add(self, table: list, text: str) -> int:
        table.append(text)
        return len(table)

    def location(self, matrix) -> int:
        rows = np.asarray(matrix, float)[:3]
        return self._add(self.locations, "1\n" + "\n".join(" " + num(row) + " " for row in rows))

    def powers(self, *pairs) -> int:
        """A location made of others: (which, to which power), one after the other."""
        return self._add(self.locations, "2 " + " ".join(f"{which} {power}" for which, power in pairs) + " 0")

    def curve(self, text: str) -> int:
        return self._add(self.curves, text)

    def curve2(self, text: str) -> int:
        return self._add(self.curves2, text)

    def surface(self, text: str) -> int:
        return self._add(self.surfaces, text)

    def shape(self, kind: str, body: str, flags: str, parts: list) -> int:
        self.shapes.append((kind, body, flags, parts))
        return len(self.shapes) - 1

    def vertex(self, p) -> int:
        return self.shape("Ve", f"1e-07\n{num(p)}\n0 0\n", "0101101", [])

    def edge(self, curve, first, last, start, end, more=(), degenerated=False) -> int:
        lines = [f" 1e-07 1 1 {int(degenerated)}"]
        if curve:
            lines.append(f"1  {curve} 0 {num(first, last)}")
        body = "\n".join([*lines, *more, "0"]) + "\n"
        return self.shape("Ed", body, "0101000", [("+", start, 0), ("-", end, 0)])

    def line(self, a: int, b: int, points) -> int:
        """The straight edge from vertex a to vertex b."""
        p, q = np.asarray(points[a], float), np.asarray(points[b], float)
        return self.edge(self.curve(f"1 {num(p, unit(q - p))}"), 0.0, float(np.linalg.norm(q - p)), a, b)

    def on_surface(self, curve2: int, surface: int, first, last) -> str:
        """An edge's curve in a surface's parameters."""
        return f"2  {curve2} {surface} 0 {num(first, last)}{self.ends()}"

    def ends(self) -> str:
        return "\n" + num(0, 0, 0, 0) if self.end_points else ""

    def wire(self, *uses) -> int:
        return self.shape("Wi", "", "0101100", [(way, edge, 0) for edge, way in uses])

    def face(self, surface: int, *wires, location: int = 0, more: str = "") -> int:
        parts = [(w[1], w[0], 0) if isinstance(w, tuple) else ("+", w, 0) for w in wires]
        return self.shape("Fa", f"0  1e-07 {surface} {location}\n{more}", "0111000", parts)

    def group(self, kind: str, *parts) -> int:
        """A shell of faces, a solid of shells or a compound: parts as a shape, or (shape, way, location)."""
        full = [(p[1], p[0], p[2] if len(p) > 2 else 0) if isinstance(p, tuple) else ("+", p, 0) for p in parts]
        return self.shape(kind, "", "0101100" if kind == "Sh" else "0100000", full)

    def solid(self, *faces) -> int:
        return self.group("So", self.group("Sh", *faces))

    def file(self, root: int, way: str = "+", location: int = 0, head: str = "DBRep_DrawableShape\n\n") -> bytes:
        total = len(self.shapes)
        out = [head + _HEADS.get(self.version, f"CASCADE Topology V{self.version}, (c) Nobody")]
        for name, table in (("Locations", self.locations), ("Curve2ds", self.curves2), ("Curves", self.curves),
                            ("Polygon3D", self.polygons), ("PolygonOnTriangulations", self.on_triangles),
                            ("Surfaces", self.surfaces), ("Triangulations", self.triangulations)):
            out.append(f"{name} {len(table)}")
            out += table
        out.append(f"\nTShapes {total}")
        for kind, body, flags, parts in self.shapes:
            listed = " ".join(f"{w}{total - index} {location}" for w, index, location in parts)
            out.append(f"{kind}\n{body}\n{flags}\n{listed + ' ' if listed else ''}*")
        out.append(f"\n{way}{total - root} {location}\n")
        return "\n".join(out).encode("ascii")


def plane(p, normal, across) -> str:
    n, x = unit(normal), unit(across)
    return f"1 {num(p, n, x, np.cross(n, x))} "


def flat_face(w: BrepWriter, corners: list, points, edges: dict, inward: bool = False, order: str = "listed"):
    """A flat face through the given vertices, counter-clockwise seen from outside, on a plane whose
    normal points out of the solid, or into it (the face is then one to be used the other way round).
    Returns what a shell lists: the face, or (face, "-")."""
    p = [np.asarray(points[c], float) for c in corners]
    normal = unit(np.cross(p[1] - p[0], p[2] - p[1]))
    uses = []
    for a, b in zip(corners, corners[1:] + corners[:1]):
        key = (min(a, b), max(a, b))
        if key not in edges:
            edges[key] = w.line(key[0], key[1], points)
        uses.append((edges[key], "+" if a < b else "-"))
    if inward:  # the loop runs counter-clockwise about the plane's own normal
        uses = [(edge, "-" if way == "+" else "+") for edge, way in reversed(uses)]
    if order == "backwards":
        uses.reverse()
    elif order == "shuffled":
        uses = [uses[i] for i in (2, 0, 3, 1)] + uses[4:]
    surface = w.surface(plane(p[0], -normal if inward else normal, p[1] - p[0]))
    face = w.face(surface, w.wire(*uses))
    return (face, "-") if inward else face


_BOX_FACES = ([0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3])


def box(w: BrepWriter, a, b, c, inward=(), order: str = "listed") -> int:
    """a by b by c from the origin. inward: which of its six faces lie on planes that look into it."""
    points = [(x, y, z) for x in (0, a) for y in (0, b) for z in (0, c)]
    for p in points:
        w.vertex(p)
    first = len(w.shapes) - 8
    edges: dict = {}
    faces = [flat_face(w, [first + i for i in face], {first + i: p for i, p in enumerate(points)}, edges,
                       n in inward, order) for n, face in enumerate(_BOX_FACES)]
    return w.solid(*faces)


def circle(center, normal, across, radius) -> str:
    n, x = unit(normal), unit(across)
    return f"2 {num(center, n, x, np.cross(n, x), radius)}"


def cylinder(w: BrepWriter, r, h, side: str = "cylinder", flat_only: bool = False, bare: bool = False, rb=None,
             spline_seam: bool = False) -> int:
    """Radius r, height h, standing on the origin: a side closed by a seam, and two discs.

    side: the side's surface as a cylinder, as a circle swept along the axis ("extrusion"), as a line
    turned about it ("revolution"), as a cylinder cut to a rectangle of its parameters ("trimmed") or
    as a smaller cylinder's offset ("offset"). Every edge has its curve in space and its curve in the
    parameters of each face it bounds, the seam one for each side of the side face; bare leaves the
    curves in parameters out. flat_only: the top circle has no curve in space, only its line in the
    side's parameters. rb: a second radius, for a side swept from an ellipse. spline_seam: the seam
    is a B-spline of degree 8 (a straight one), and the edge ends one step of the last digit past
    the curve's last knot, as files have it."""
    axis, x = (0, 0, 1), (1, 0, 0)
    round_ = f"2 {num((0, 0, 0), axis, x, (0, 1, 0), r)}"
    side_surface = w.surface({
        "cylinder": round_,
        "extrusion": f"6 {num(axis)} \n" + (circle((0, 0, 0), axis, x, r) if rb is None
                                           else f"3 {num((0, 0, 0), axis, x, (0, 1, 0), r, rb)}"),
        "revolution": f"7 {num((0, 0, 0), axis)} \n1 {num((r, 0, 0), axis)} ",
        "trimmed": f"10 {num(0, TWO_PI, 0, h)}\n{round_}",
        "offset": f"11 {num(0.25 * r)}\n2 {num((0, 0, 0), axis, x, (0, 1, 0), 0.75 * r)}",
    }[side])
    lid_surface, floor_surface = w.surface(plane((0, 0, h), axis, x)), w.surface(plane((0, 0, 0), axis, x))
    top, bottom = w.vertex((r, 0, h)), w.vertex((r, 0, 0))
    ring = (lambda z: circle((0, 0, z), axis, x, r)) if rb is None else (lambda z: f"3 {num((0, 0, z), axis, x, (0, 1, 0), r, rb)}")
    ring2 = f"2 {num(0, 0, 1, 0, 0, 1, r)}" if rb is None else f"3 {num(0, 0, 1, 0, 0, 1, r, rb)}"  # on the discs' planes

    def on(level, disc):  # a circle's line on the side, and its circle on its disc
        if bare:
            return []
        return [w.on_surface(w.curve2(f"1 {num(0, level, 1, 0)} "), side_surface, 0, TWO_PI),
                w.on_surface(w.curve2(ring2), disc, 0, TWO_PI)]

    top_edge = w.edge(0 if flat_only else w.curve(ring(h)), 0, TWO_PI, top, top, on(h, lid_surface))
    more = []
    if not bare:  # one line for each side of the seam, the second number run into what follows it
        right, left = w.curve2(f"1 {num(TWO_PI, 0, 0, 1)} "), w.curve2(f"1 {num(0, 0, 0, 1)} ")
        more = [f"3  {right} {left}CN {side_surface} 0 {num(0, h)}" + w.ends()]
    if spline_seam:
        straight = w.curve(f"7 0 0  8 9 2  {num(*[(r, 0, h * i / 8) for i in range(9)])} \n {num(0)} 9 {num(h)} 9 ")
        seam_edge = w.edge(straight, 0, float(np.nextafter(h, 2 * h)), bottom, top, more)
    else:
        seam_edge = w.edge(w.curve(f"1 {num((r, 0, 0), axis)} "), 0, h, bottom, top, more)
    bottom_edge = w.edge(w.curve(ring(0)), 0, TWO_PI, bottom, bottom, on(0, floor_surface))
    around = w.face(side_surface, w.wire((top_edge, "-"), (seam_edge, "-"), (bottom_edge, "+"), (seam_edge, "+")))
    lid = w.face(lid_surface, w.wire((top_edge, "+")))
    # the floor lies on a plane that looks up into the solid: used the other way round
    floor = w.face(floor_surface, w.wire((bottom_edge, "+")))
    return w.solid(around, lid, (floor, "-"))


def _seam(w: BrepWriter, surface: int, first, last, along: str = "v") -> str:
    """The two lines of a seam edge in a closed surface's parameters: where it runs forward, then back."""
    if along == "v":
        a, b = w.curve2(f"1 {num(TWO_PI, 0, 0, 1)} "), w.curve2(f"1 {num(0, 0, 0, 1)} ")
    else:
        a, b = w.curve2(f"1 {num(0, 0, 1, 0)} "), w.curve2(f"1 {num(0, TWO_PI, 1, 0)} ")
    return f"3  {a} {b}CN {surface} 0 {num(first, last)}" + w.ends()


def vase(w: BrepWriter, profile) -> int:
    """A cubic spline of one piece, given by its four poles (distance from the z axis, height), turned
    about the z axis and closed by a disc at either end; the side's seam is the spline itself."""
    axis, x = (0, 0, 1), (1, 0, 0)
    points = [(r, 0.0, z) for r, z in profile]
    spline = f"7 0 0  3 4 2  {num(*points)} \n {num(0)} 4 {num(1)} 4 "
    side = w.surface(f"7 {num((0, 0, 0), axis)} \n{spline}")
    discs = [w.surface(plane((0, 0, z), axis, x)) for _, z in (profile[0], profile[-1])]
    ends = [w.vertex(points[0]), w.vertex(points[-1])]
    rims = []
    for level, (r, z), disc, v in zip((0, 1), (profile[0], profile[-1]), discs, ends):
        rims.append(w.edge(w.curve(circle((0, 0, z), axis, x, r)), 0, TWO_PI, v, v,
                           [w.on_surface(w.curve2(f"1 {num(0, level, 1, 0)} "), side, 0, TWO_PI),
                            w.on_surface(w.curve2(f"2 {num(0, 0, 1, 0, 0, 1, r)}"), disc, 0, TWO_PI)]))
    seam = w.edge(w.curve(spline), 0, 1, ends[0], ends[1], [_seam(w, side, 0, 1)])
    around = w.face(side, w.wire((rims[1], "-"), (seam, "-"), (rims[0], "+"), (seam, "+")))
    # the floor lies on a plane that looks up into the solid: used the other way round
    return w.solid(around, w.face(discs[1], w.wire((rims[1], "+"))), (w.face(discs[0], w.wire((rims[0], "+"))), "-"))


def cone(w: BrepWriter, r, h) -> int:
    """A cone of base radius r and height h: its side runs up a seam to the tip, where an edge that
    is one point takes it round."""
    axis, x = (0, 0, 1), (1, 0, 0)
    angle = -math.atan2(r, h)  # the side closes in as it rises
    side = w.surface(f"3 {num((0, 0, 0), axis, x, (0, 1, 0), r, angle)}")
    under = w.surface(plane((0, 0, 0), (0, 0, -1), x))
    low, tip = w.vertex((r, 0, 0)), w.vertex((0, 0, h))
    base = w.edge(w.curve(circle((0, 0, 0), axis, x, r)), 0, TWO_PI, low, low,
                  [w.on_surface(w.curve2(f"1 {num(0, 0, 1, 0)} "), side, 0, TWO_PI),
                   w.on_surface(w.curve2(f"2 {num(0, 0, 1, 0, 0, -1, r)}"), under, 0, TWO_PI)])
    slant = math.hypot(r, h)  # (the file's v runs along the side)
    seam = w.edge(w.curve(f"1 {num((r, 0, 0), unit((-r, 0, h)))} "), 0, slant, low, tip, [_seam(w, side, 0, slant)])
    point = w.edge(0, 0, 0, tip, tip, [w.on_surface(w.curve2(f"1 {num(0, slant, 1, 0)} "), side, 0, TWO_PI)], degenerated=True)
    around = w.face(side, w.wire((base, "+"), (seam, "+"), (point, "-"), (seam, "-")))
    floor = w.face(under, w.wire((base, "-")))
    return w.solid(around, floor)


def sphere(w: BrepWriter, r) -> int:
    """One face: a seam from pole to pole, and an edge that is one point at each pole."""
    surface = w.surface(f"4 {num((0, 0, 0), (0, 0, 1), (1, 0, 0), (0, 1, 0), r)}")
    south, north = w.vertex((0, 0, -r)), w.vertex((0, 0, r))
    half = math.pi / 2
    seam = w.edge(w.curve(circle((0, 0, 0), (0, -1, 0), (1, 0, 0), r)), -half, half, south, north, [_seam(w, surface, -half, half)])
    top = w.edge(0, 0, 0, north, north, [w.on_surface(w.curve2(f"1 {num(0, half, 1, 0)} "), surface, 0, TWO_PI)], degenerated=True)
    low = w.edge(0, 0, 0, south, south, [w.on_surface(w.curve2(f"1 {num(0, -half, 1, 0)} "), surface, 0, TWO_PI)], degenerated=True)
    return w.solid(w.face(surface, w.wire((low, "+"), (seam, "+"), (top, "-"), (seam, "-"))))


def ball_part(w: BrepWriter, r, latitude, part: str = "below", record: str = "right", inside_out: bool = False) -> int:
    """A ball cut by a plane at a latitude: the part below it (the ball less a cap) or the part above
    (the cap), closed by a disc. The sphere's face runs round its cut circle, along the seam to its
    pole and back, and round the pole (an edge that is one point), as OpenCASCADE writes it.

    record: "right", or "turned": the face listed as turned over in its shell and every edge of its
    wire walked the other way to match, which keeps the loop as its neighbour needs it and puts the
    face on the other side of it (what a program wrote that had misread the face). inside_out: the
    whole shell turned over in its solid, a void: the sphere's face is rightly listed as turned."""
    axis, x, half = (0, 0, 1), (1, 0, 0), math.pi / 2
    surface = w.surface(f"4 {num((0, 0, 0), axis, x, (0, 1, 0), r)}")
    z, rim = r * math.sin(latitude), r * math.cos(latitude)
    flat = w.surface(plane((0, 0, z), axis, x))
    corner = w.vertex((rim, 0, z))
    pole = w.vertex((0, 0, -r if part == "below" else r))
    around = w.edge(w.curve(circle((0, 0, z), axis, x, rim)), 0, TWO_PI, corner, corner,
                    [w.on_surface(w.curve2(f"1 {num(0, latitude, 1, 0)} "), surface, 0, TWO_PI),
                     w.on_surface(w.curve2(f"2 {num(0, 0, 1, 0, 0, 1, rim)}"), flat, 0, TWO_PI)])
    meridian = w.curve(circle((0, 0, 0), (0, -1, 0), (1, 0, 0), r))  # (its parameter is the latitude)
    if part == "below":
        seam = w.edge(meridian, -half, latitude, pole, corner, [_seam(w, surface, -half, latitude)])
        point = w.edge(0, 0, 0, pole, pole, [w.on_surface(w.curve2(f"1 {num(0, -half, 1, 0)} "), surface, 0, TWO_PI)], degenerated=True)
        uses = [(point, "+"), (seam, "+"), (around, "-"), (seam, "-")]
    else:
        seam = w.edge(meridian, latitude, half, corner, pole, [_seam(w, surface, latitude, half)])
        point = w.edge(0, 0, 0, pole, pole, [w.on_surface(w.curve2(f"1 {num(0, half, 1, 0)} "), surface, 0, TWO_PI)], degenerated=True)
        uses = [(around, "+"), (seam, "+"), (point, "-"), (seam, "-")]
    if record == "turned":
        round_ = (w.face(surface, w.wire(*[(edge, "-" if way == "+" else "+") for edge, way in reversed(uses)])), "-")
    else:
        round_ = w.face(surface, w.wire(*uses))
    disc = w.face(flat, w.wire((around, "+")))  # (the plane looks up: out of the part below, into the part above)
    shell = w.group("Sh", round_, disc if part == "below" else (disc, "-"))
    return w.group("So", (shell, "-") if inside_out else shell)


_ROUND = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]  # a circle's poles: on it, then a corner
_ROUND_WEIGHTS = [1.0, math.sqrt(0.5)] * 4


def torus(w: BrepWriter, major, minor, spline: bool = False) -> int:
    """One face, closed both ways: each of its two circles is walked there and back. spline: the
    surface is a periodic B-spline surface, the exact torus that a circle of weighted poles turned
    about the axis makes (degree 2 both ways, every knot counted twice)."""
    if spline:
        poles = [[((major + minor * a) * x, (major + minor * a) * y, minor * b) for a, b in _ROUND] for x, y in _ROUND]
        weights = [[wu * wv for wv in _ROUND_WEIGHTS] for wu in _ROUND_WEIGHTS]
        knots = [k * math.pi / 2 for k in range(5)]
        surface = w.surface(surface_record(2, 2, poles, knots, [2] * 5, knots, [2] * 5, True, True, weights))
    else:
        surface = w.surface(f"5 {num((0, 0, 0), (0, 0, 1), (1, 0, 0), (0, 1, 0), major, minor)}")
    v = w.vertex((major + minor, 0, 0))
    long = w.edge(w.curve(circle((0, 0, 0), (0, 0, 1), (1, 0, 0), major + minor)), 0, TWO_PI, v, v,
                  [_seam(w, surface, 0, TWO_PI, "u")])
    short = w.edge(w.curve(circle((major, 0, 0), (0, -1, 0), (1, 0, 0), minor)), 0, TWO_PI, v, v, [_seam(w, surface, 0, TWO_PI)])
    return w.solid(w.face(surface, w.wire((long, "+"), (short, "+"), (long, "-"), (short, "-"))))


def ring_record(size: int, degree: int, poles, knots, mults, weights=None) -> str:
    """A periodic B-spline curve's record, in space or (size 2) in a surface's parameters: the knots
    of one period with how often each counts, the last as often as the first, and one pole for each
    count of every knot but the last."""
    rows = [num(p[:size]) + ("" if weights is None else " " + num(weights[i])) for i, p in enumerate(poles)]
    return (f"7 {int(weights is not None)} 1  {degree} {len(rows)} {len(knots)}  " + "  ".join(rows) + " \n "
            + " ".join(f"{num(k)} {m}" for k, m in zip(knots, mults)))


def surface_record(pu: int, pv: int, poles, ku, mu, kv, mv, round_u=False, round_v=False, weights=None) -> str:
    """A B-spline surface's record: poles[i][j] along u, then along v, periodic along either where said."""
    rational = int(weights is not None)
    rows = "\n".join(" ".join(num(p) + (" " + num(weights[i][j]) if rational else "") for j, p in enumerate(row)) + " "
                     for i, row in enumerate(poles))
    knots = "\n\n".join("\n".join(f"{num(k)} {m}" for k, m in zip(ks, ms)) for ks, ms in ((ku, mu), (kv, mv)))
    return (f"9 {rational} {rational} {int(round_u)} {int(round_v)} {pu} {pv} {len(poles)} {len(poles[0])} {len(ku)} {len(kv)} "
            f"{rows}\n\n{knots}\n")


def _cross(a, b) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def parabola_ring() -> tuple:
    """(degree, poles, knots, how often each counts, weights, where it starts, the area inside) of a
    closed outline of six parabola pieces: a periodic B-spline of degree 2 on uneven knots, each
    counted once. Piece j runs from Q j to Q j+1 and is the parabola that leaves along the line to
    pole j+1 and arrives along the line from it, where Q j divides the line from pole j to pole j+1
    as the knot steps on either side of knot j. By Archimedes each piece adds two thirds of the
    triangle (Q j, pole j+1, Q j+1) to the polygon of the Q."""
    poles = np.array([(10, 0), (6, 9), (-5, 8), (-11, 0), (-4, -9), (7, -7)], float)
    knots = np.array([0, 1, 2.5, 3, 4.5, 5, 7])
    n, step = len(poles), np.diff(knots)
    q = [(step[j] * poles[j] + step[j - 1] * poles[(j + 1) % n]) / (step[j] + step[j - 1]) for j in range(n)]
    area = sum(_cross(q[j], q[(j + 1) % n]) / 2 + _cross(poles[(j + 1) % n] - q[j], q[(j + 1) % n] - q[j]) / 3 for j in range(n))
    return 2, poles, knots, [1] * 7, None, q[0], area


def circle_ring(r: float) -> tuple:
    """The same of a circle as a periodic B-spline: four quarter turns of degree 2, every knot counted
    twice, the poles between the quarters weighing the square root of a half."""
    poles = r * np.array(_ROUND, float)
    return 2, poles, np.arange(5.0), [2] * 5, _ROUND_WEIGHTS, poles[0], math.pi * r * r


def ring_prism(w: BrepWriter, height, outline: tuple, side: str = "swept", flat_only: bool = False) -> int:
    """A closed spline outline (parabola_ring, circle_ring) swept up by height: its volume is the
    outline's area times the height. side: the side's surface as the outline swept along the axis
    ("swept"), as a B-spline surface that is periodic along u ("surface"), or along v ("turned": its
    own normal then looks into the solid, and the face is used the other way round). flat_only: the
    top outline has no curve in space, only a periodic B-spline in the parameters of the lid's plane."""
    degree, poles, knots, mults, weights, start, _ = outline
    rational = weights is not None

    def ring(z, size=3):
        return ring_record(size, degree, [(x, y, z) for x, y in poles], knots, mults, weights)

    grid = [[(x, y, z) for z in (0, height)] for x, y in poles]  # along the outline, then up
    up = ([0, height], [2, 2])
    if side == "swept":
        side_surface = w.surface(f"6 {num((0, 0, 1))} \n" + ring(0))
    elif side == "surface":
        side_surface = w.surface(surface_record(degree, 1, grid, knots, mults, *up, round_u=True,
                                                weights=[[k, k] for k in weights] if rational else None))
    else:
        side_surface = w.surface(surface_record(1, degree, list(zip(*grid)), *up, knots, mults, round_v=True,
                                                weights=[weights, weights] if rational else None))
    axis, x = (0, 0, 1), (1, 0, 0)
    lid_surface, floor_surface = w.surface(plane((0, 0, height), axis, x)), w.surface(plane((0, 0, 0), axis, x))
    top, bottom = w.vertex((*start, height)), w.vertex((*start, 0))
    first, last = float(knots[0]), float(knots[-1])
    if flat_only:
        top_edge = w.edge(0, first, last, top, top, [w.on_surface(w.curve2(ring(height, 2)), lid_surface, first, last)])
    else:
        top_edge = w.edge(w.curve(ring(height)), first, last, top, top)
    seam_edge = w.edge(w.curve(f"1 {num((*start, 0), axis)} "), 0, height, bottom, top)
    bottom_edge = w.edge(w.curve(ring(0)), first, last, bottom, bottom)
    if side == "turned":
        around_face = (w.face(side_surface, w.wire((seam_edge, "-"), (bottom_edge, "-"), (seam_edge, "+"), (top_edge, "+"))), "-")
    else:
        around_face = w.face(side_surface, w.wire((top_edge, "-"), (seam_edge, "-"), (bottom_edge, "+"), (seam_edge, "+")))
    lid = w.face(lid_surface, w.wire((top_edge, "+")))
    floor = w.face(floor_surface, w.wire((bottom_edge, "+")))
    return w.solid(around_face, lid, (floor, "-"))


def bump(w: BrepWriter, a, b, h, lift, spline: bool = False) -> int:
    """A block a by b by h whose top is a free-form surface of degree 2 by 2, flat along its edges
    and lifted in the middle: its volume is a b (h + lift / 9). The top is a Bezier surface, or
    (spline) a rational B-spline surface with every weight 1; of its four edges one is a line, one a
    Bezier curve, one a B-spline curve and one a line cut to length."""
    points = [(x, y, z) for x in (0, a) for y in (0, b) for z in (0, h)]
    for p in points:
        w.vertex(p)
    first = len(w.shapes) - 8
    at = {first + i: np.array(p, float) for i, p in enumerate(points)}
    edges: dict = {}

    def top_edge(i, j, kind):
        i, j = first + i, first + j
        p, q = at[i], at[j]
        if kind == "bezier":
            edges[i, j] = w.edge(w.curve(f"6 0 2 {num(p, (p + q) / 2, q)} "), 0, 1, i, j)
        elif kind == "spline":
            edges[i, j] = w.edge(w.curve(f"7 1 0  2 3 2  {num(p, 1, (p + q) / 2, 1, q, 1)} \n 0 3 1 3 "), 0, 1, i, j)
        else:
            edges[i, j] = w.edge(w.curve(f"8 {num(0, np.linalg.norm(q - p))}\n1 {num(p, unit(q - p))} "), 0, float(np.linalg.norm(q - p)), i, j)

    top_edge(1, 5, "bezier")
    top_edge(5, 7, "spline")
    top_edge(3, 7, "cut")
    faces = [flat_face(w, [first + i for i in face], at, edges) for face in _BOX_FACES[:5]]
    grid = [[(a * i / 2, b * j / 2, h + (lift if i == j == 1 else 0)) for j in range(3)] for i in range(3)]
    if spline:
        rows = "\n".join(" ".join(num(p, 1) for p in row) + " " for row in grid)
        top = w.surface(f"9 1 1 0 0 2 2 3 3 2 2 {rows}\n\n0 3\n1 3\n\n0 3\n1 3\n")
    else:
        rows = "\n".join(" ".join(num(p) for p in row) + " " for row in grid)
        top = w.surface(f"8 0 0 2 2 {rows}\n")
    c = [first + i for i in (1, 5, 7, 3)]
    uses = [(edges[min(i, j), max(i, j)], "+" if i < j else "-") for i, j in zip(c, c[1:] + c[:1])]
    return w.solid(*faces, w.face(top, w.wire(*uses)))


def conic_prism(w: BrepWriter, kind: str, d, height, f=1.0, ka=1.0, kb=1.0) -> tuple:
    """(the solid, its volume): what lies between a parabola (x = y^2 / 4f) or the branch of a
    hyperbola (x = ka cosh t, y = kb sinh t) and the line x = d, swept up by height. Its curved
    side is the conic swept along z."""
    if kind == "parabola":
        y0 = 2 * math.sqrt(f * d)
        first, last = -y0, y0  # the file's parameter of a parabola is its y
        text = lambda z: f"4 {num((0, 0, z), (0, 0, 1), (1, 0, 0), (0, 1, 0), f)}"
        area = 4 / 3 * d * y0
    else:
        y0 = kb * math.sqrt(d * d / (ka * ka) - 1)
        first, last = -math.asinh(y0 / kb), math.asinh(y0 / kb)
        text = lambda z: f"5 {num((0, 0, z), (0, 0, 1), (1, 0, 0), (0, 1, 0), ka, kb)}"
        area = d * y0 - ka * kb * math.asinh(y0 / kb)
    points = {}
    for name, p in (("a0", (d, -y0, 0)), ("b0", (d, y0, 0)), ("a1", (d, -y0, height)), ("b1", (d, y0, height))):
        points[name] = w.vertex(p)
    at = {points[name]: p for name, p in (("a0", (d, -y0, 0)), ("b0", (d, y0, 0)), ("a1", (d, -y0, height)), ("b1", (d, y0, height)))}
    arc0 = w.edge(w.curve(text(0)), first, last, points["a0"], points["b0"])
    arc1 = w.edge(w.curve(text(height)), first, last, points["a1"], points["b1"])
    up_a, up_b = w.line(points["a0"], points["a1"], at), w.line(points["b0"], points["b1"], at)
    chord0, chord1 = w.line(points["a0"], points["b0"], at), w.line(points["a1"], points["b1"], at)
    swept = w.surface(f"6 {num((0, 0, 1))} \n{text(0)}")
    # the swept side: u runs along the conic (towards +y), v up; its own normal looks towards +x, into the solid
    side = w.face(swept, w.wire((arc0, "+"), (up_b, "+"), (arc1, "-"), (up_a, "-")))
    flat = w.face(w.surface(plane((d, 0, 0), (1, 0, 0), (0, 1, 0))), w.wire((chord0, "+"), (up_b, "+"), (chord1, "-"), (up_a, "-")))
    lid = w.face(w.surface(plane((0, 0, height), (0, 0, 1), (1, 0, 0))), w.wire((chord1, "+"), (arc1, "-")))
    floor = w.face(w.surface(plane((0, 0, 0), (0, 0, 1), (1, 0, 0))), w.wire((chord0, "+"), (arc0, "-")))
    return w.solid((side, "-"), flat, lid, (floor, "-")), area * height


def move(shift=(0, 0, 0), turn_z: float = 0.0, scale: float = 1.0) -> np.ndarray:
    """A location's matrix: a turn about z, then a scale (below zero: mirrored through the origin), then a shift."""
    c, s = math.cos(turn_z), math.sin(turn_z)
    m = np.eye(4)
    m[:3, :3] = scale * np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    m[:3, 3] = shift
    return m


def with_tables(w: BrepWriter) -> None:
    """Fill the tables this reader passes over (lines of points along edges, triangles made before),
    with the records of the format description's own example."""
    w.polygons.append("2 1\n0.1\n1 0 0 2 0 0 \n0 1 ")
    w.on_triangles.append("2 1 2 \np 0.1 1 0 3 ")
    w.on_triangles.append("2 1 4 \np 0.1 0 ")
    normals = " 0 0 1 0 0 1 0 0 1 0 0 1" if w.version >= 3 else ""
    w.triangulations.append(("4 2 1 1 0" if w.version >= 3 else "4 2 1 0")
                            + f"\n0 0 0 0 0 3 0 2 3 0 2 0 0 0 3  0 3 -2 0 -2 2 4 3 2 1 4{normals} ")
