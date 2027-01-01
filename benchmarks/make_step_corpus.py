"""Make STEP parts with known volume and surface area, for score_step.py.

    python benchmarks/make_step_corpus.py OUT_DIR

Each part is built with gmsh's geometry kernel (pip install gmsh) and written as OUT_DIR/<name>.step;
OUT_DIR/truth.json holds each part's exact volume and area in millimetres. "formula" parts have
them from a closed formula (checked here against the kernel's own figure, which must agree to
1e-6); "kernel" parts have no formula and carry the kernel's figure. gmsh writes AP214 headers
only, and only millimetres: the inch and metre parts are the same text with the length unit
replaced, which is all the unit of a STEP file is.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import gmsh

PI = math.pi
occ = gmsh.model.occ


def polygon_face(points):
    tags = [occ.addPoint(x, y, z) for x, y, z in points]
    lines = [occ.addLine(a, b) for a, b in zip(tags, tags[1:] + tags[:1])]
    return occ.addPlaneSurface([occ.addCurveLoop(lines)])


def box():
    occ.addBox(0, 0, 0, 30, 20, 10)
    return 6000.0, 2200.0


def l_block():
    face = polygon_face([(0, 0, 0), (30, 0, 0), (30, 10, 0), (10, 10, 0), (10, 25, 0), (0, 25, 0)])
    occ.extrude([(2, face)], 0, 0, 8)
    return 450.0 * 8, 2 * 450.0 + 110.0 * 8


def cylinder():
    occ.addCylinder(0, 0, 0, 0, 0, 20, 5)
    return PI * 25 * 20, 2 * PI * 5 * (5 + 20)


def cone_frustum():
    occ.addCone(0, 0, 0, 0, 0, 10, 6, 2)
    return PI * 10 * (36 + 12 + 4) / 3, PI * 8 * math.hypot(10, 4) + PI * 40


def cone_apex():
    occ.addCone(0, 0, 0, 0, 0, 10, 6, 0)
    return PI * 36 * 10 / 3, PI * 6 * math.hypot(10, 6) + PI * 36


def sphere():
    occ.addSphere(0, 0, 0, 7)
    return 4 / 3 * PI * 343, 4 * PI * 49


def torus():
    occ.addTorus(0, 0, 0, 10, 3)
    return 2 * PI * PI * 10 * 9, 4 * PI * PI * 10 * 3


def plate_holes(scale=1.0):
    s = scale
    plate = occ.addBox(0, 0, 0, 60 * s, 40 * s, 5 * s)
    holes = [(15, 20, 6), (35, 12, 4), (45, 28, 3)]
    tools = [(3, occ.addCylinder(x * s, y * s, -s, 0, 0, 7 * s, r * s)) for x, y, r in holes]
    occ.cut([(3, plate)], tools)
    rr = sum(r * r for _, _, r in holes)
    volume = 60 * 40 * 5 - 5 * PI * rr
    area = 2 * (2400 - PI * rr) + 2 * 5 * 100 + 2 * PI * 5 * sum(r for _, _, r in holes)
    return volume * s ** 3, area * s ** 2


def block_fillet():
    b = occ.addBox(0, 0, 0, 30, 20, 10)
    occ.synchronize()
    occ.fillet([b], [t for _, t in gmsh.model.getEntities(1)], [2.0])
    a, b_, c, r = 26.0, 16.0, 6.0, 2.0  # the block is its core grown by a ball of radius r (Steiner's formula)
    faces, edge_sum = a * b_ + b_ * c + c * a, a + b_ + c
    return (a * b_ * c + 2 * r * faces + PI * r * r * edge_sum + 4 / 3 * PI * r ** 3,
            2 * faces + 2 * PI * r * edge_sum + 4 * PI * r * r)


def revolved():
    profile = [(4, 0), (12, 0), (12, 6), (8, 10), (8, 16), (4, 16)]  # (radius, height)
    face = polygon_face([(x, 0, z) for x, z in profile])
    occ.revolve([(2, face)], 0, 0, 0, 0, 0, 1, 2 * PI)
    volume = area = 0.0
    for (x0, z0), (x1, z1) in zip(profile, profile[1:] + profile[:1]):  # Pappus, edge by edge
        volume += PI * (x0 * x0 + x0 * x1 + x1 * x1) * (z0 - z1) / 3
        area += PI * (x0 + x1) * math.hypot(x1 - x0, z1 - z0)
    return abs(volume), area


def bezier(c, t):
    return c[0] * (1 - t) ** 3 + 3 * c[1] * t * (1 - t) ** 2 + 3 * c[2] * t * t * (1 - t) + c[3] * t ** 3


def bezier_slope(c, t):
    return 3 * ((c[1] - c[0]) * (1 - t) ** 2 + 2 * (c[2] - c[1]) * t * (1 - t) + (c[3] - c[2]) * t * t)


def gauss(f, a, b, panels):
    """The integral of f over [a, b]: 5-point Gauss-Legendre on each of the panels."""
    xs = (0.0, 0.5384693101056831, -0.5384693101056831, 0.906179845938664, -0.906179845938664)
    ws = (0.5688888888888889, 0.47862867049936647, 0.47862867049936647, 0.23692688505618908, 0.23692688505618908)
    h = (b - a) / panels
    return sum(w * f(a + h * (i + 0.5 + 0.5 * x)) for i in range(panels) for x, w in zip(xs, ws)) * h / 2


def spline_patch():
    """A block 40 x 30 whose top is a bicubic patch (one B-spline surface): the patch runs 5 past
    the block on every side and cuts it."""
    heights = [[12, 16, 10, 13], [15, 22, 18, 11], [11, 19, 24, 14], [13, 12, 15, 17]]
    points = []
    for j in range(4):  # gmsh wants v (the y direction) outermost
        for i in range(4):
            points.append(occ.addPoint(-5 + 50 * i / 3, -5 + 40 * j / 3, heights[i][j]))
    patch = occ.addBSplineSurface(points, 4, degreeU=3, degreeV=3)
    block = occ.addBox(0, 0, 0, 40, 30, 40)
    pieces, _ = occ.fragment([(3, block)], [(2, patch)])
    occ.synchronize()
    solids = [t for d, t in pieces if d == 3]
    top = max(solids, key=lambda t: gmsh.model.getBoundingBox(3, t)[2])
    occ.remove([(d, t) for d, t in gmsh.model.getEntities(3) if t == top], recursive=True)
    occ.remove(gmsh.model.getEntities(2), recursive=True)  # what is left of the patch outside the block

    def z(x, y):
        u, v = (x + 5) / 50, (y + 5) / 40
        return bezier([bezier(row, v) for row in heights], u)

    def stretch(x, y):
        u, v = (x + 5) / 50, (y + 5) / 40
        zx = bezier_slope([bezier(row, v) for row in heights], u) / 50
        zy = bezier([bezier_slope(row, v) for row in heights], u) / 40
        return math.sqrt(1 + zx * zx + zy * zy)

    volume = gauss(lambda x: gauss(lambda y: z(x, y), 0, 30, 1), 0, 40, 1)  # a cubic: one panel is exact
    top_area = gauss(lambda x: gauss(lambda y: stretch(x, y), 0, 30, 12), 0, 40, 12)
    sides = (gauss(lambda x: z(x, 0) + z(x, 30), 0, 40, 1) + gauss(lambda y: z(0, y) + z(40, y), 0, 30, 1))
    return volume, 1200.0 + top_area + sides


def many_faces():
    plate = occ.addBox(0, 0, 0, 60, 60, 8)
    holes = [(3, occ.addCylinder(6 + 12 * i, 6 + 12 * j, 4, 0, 0, 5, 2.5)) for i in range(5) for j in range(5)]
    out, _ = occ.cut([(3, plate)], holes)
    bosses = [(3, occ.addBox(4 + 14 * i, 4 + 14 * j, -3, 6, 6, 3)) for i in range(4) for j in range(4)]
    occ.fuse(out, bosses)
    return (60 * 60 * 8 - 25 * PI * 2.5 ** 2 * 4 + 16 * 36 * 3,
            2 * 3600 + 4 * 60 * 8 + 25 * 2 * PI * 2.5 * 4 + 16 * 4 * 6 * 3)


def sphere_flat():
    ball = occ.addSphere(0, 0, 0, 7)
    occ.cut([(3, ball)], [(3, occ.addBox(-10, -10, 4, 20, 20, 10))])
    r, h = 7.0, 3.0
    return 4 / 3 * PI * r ** 3 - PI * h * h * (3 * r - h) / 3, 4 * PI * r * r - 2 * PI * r * h + PI * (2 * r * h - h * h)


def capsule():
    rod = occ.addCylinder(0, 0, 0, 0, 0, 12, 4)
    occ.fuse([(3, rod)], [(3, occ.addSphere(0, 0, 12, 4))])
    return PI * 16 * 12 + 2 / 3 * PI * 64, PI * 16 + 2 * PI * 4 * 12 + 2 * PI * 16


def elbow():
    occ.addTorus(0, 0, 0, 10, 3, angle=PI / 2)
    return PI / 2 * 10 * PI * 9, PI / 2 * 10 * 2 * PI * 3 + 2 * PI * 9


def cross_pipes():
    a = occ.addCylinder(-12, 0, 0, 24, 0, 0, 4)
    occ.fuse([(3, a)], [(3, occ.addCylinder(0, -12, 0, 0, 24, 0, 4))])
    r, length = 4.0, 24.0  # two equal cylinders share a Steinmetz solid: volume 16 r^3 / 3, area 16 r^2
    return 2 * PI * r * r * length - 16 * r ** 3 / 3, 2 * (2 * PI * r * length - 8 * r * r) + 4 * PI * r * r


def branch_pipe():
    a = occ.addCylinder(-12, 0, 0, 24, 0, 0, 4)
    occ.fuse([(3, a)], [(3, occ.addCylinder(0, 0, 0, 0, 0, 12, 2.5))])


def spline_prism():
    pts = [(10, 0), (14, 9), (4, 14), (-8, 10), (-12, -2), (-3, -11), (8, -9)]
    tags = [occ.addPoint(x, y, 0) for x, y in pts]
    curve = occ.addBSpline(tags + tags[:1])
    face = occ.addPlaneSurface([occ.addCurveLoop([curve])])
    occ.extrude([(2, face)], 0, 0, 9)


def spline_vase():
    pts = [(6, 0), (11, 5), (5, 11), (9, 17), (7, 22)]
    curve = occ.addBSpline([occ.addPoint(x, 0, z) for x, z in pts])
    a, b = occ.addPoint(0, 0, 0), occ.addPoint(0, 0, 22)
    occ.synchronize()
    ends = [t for _, t in gmsh.model.getBoundary([(1, curve)], oriented=False)]
    loop = occ.addCurveLoop([occ.addLine(a, ends[0]), curve, occ.addLine(ends[1], b), occ.addLine(b, a)])
    occ.revolve([(2, occ.addPlaneSurface([loop]))], 0, 0, 0, 0, 0, 1, 2 * PI)


INCH = ("#{0} = ( CONVERSION_BASED_UNIT('INCH',#{1}) LENGTH_UNIT() NAMED_UNIT(#{2}) );\n"
        "#{1} = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4),#{3});\n"
        "#{2} = DIMENSIONAL_EXPONENTS(1.,0.,0.,0.,0.,0.,0.);\n"
        "#{3} = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );")
PARTS = [  # name, builder, the unit the file is in (and how many millimetres that is)
    ("box", box, "mm", 1.0), ("l_block", l_block, "mm", 1.0), ("cylinder", cylinder, "mm", 1.0),
    ("cone_frustum", cone_frustum, "mm", 1.0), ("cone_apex", cone_apex, "mm", 1.0), ("sphere", sphere, "mm", 1.0),
    ("torus", torus, "mm", 1.0), ("plate_holes", plate_holes, "mm", 1.0), ("block_fillet", block_fillet, "mm", 1.0),
    ("revolved", revolved, "mm", 1.0), ("spline_patch", spline_patch, "mm", 1.0), ("many_faces", many_faces, "mm", 1.0),
    ("sphere_flat", sphere_flat, "mm", 1.0), ("capsule", capsule, "mm", 1.0), ("elbow", elbow, "mm", 1.0),
    ("cross_pipes", cross_pipes, "mm", 1.0), ("branch_pipe", branch_pipe, "mm", 1.0),
    ("spline_prism", spline_prism, "mm", 1.0), ("spline_vase", spline_vase, "mm", 1.0),
    ("plate_inch", lambda: plate_holes(0.05), "inch", 25.4), ("box_metre", lambda: box_small(), "metre", 1000.0),
]


def box_small():
    occ.addBox(0, 0, 0, 0.03, 0.02, 0.01)
    return 6000e-9, 2200e-6


def relabel(path: Path, unit: str) -> None:
    """Give the file's lengths another unit (the numbers stay as they are)."""
    import re
    text = path.read_text(encoding="ascii")
    found = re.search(r"#(\d+) = \( LENGTH_UNIT\(\) NAMED_UNIT\(\*\) SI_UNIT\(\.MILLI\.,\.METRE\.\) \);", text)
    if not found:
        raise SystemExit(f"{path.name}: no millimetre unit to replace")
    top = max(int(n) for n in re.findall(r"#(\d+) ?=", text))
    if unit == "inch":
        new = INCH.format(found.group(1), top + 1, top + 2, top + 3)
    else:
        new = f"#{found.group(1)} = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.) );"
    path.write_text(text.replace(found.group(0), new), encoding="ascii")


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    truth, bad = {}, 0
    for name, build, unit, mm in PARTS:
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(name)
        formula = build()
        occ.synchronize()
        solids = gmsh.model.getEntities(3)
        skin = {t for _, t in gmsh.model.getBoundary(solids, combined=False, oriented=False)}
        loose = [(2, t) for _, t in gmsh.model.getEntities(2) if t not in skin]
        if loose:  # the profile a full turn was swept from stays behind as a face of its own
            occ.remove(loose, recursive=True)
            occ.synchronize()
        volume = sum(occ.getMass(3, t) for _, t in solids)
        area = sum(occ.getMass(2, t) for _, t in gmsh.model.getEntities(2))
        path = out / f"{name}.step"
        gmsh.write(str(path))
        faces = len(gmsh.model.getEntities(2))
        gmsh.finalize()
        if unit != "mm":
            relabel(path, unit)
        kind = "formula" if formula else "kernel"
        v, a = formula or (volume, area)
        off = max(abs(v - volume) / volume, abs(a - area) / area)
        if len(solids) != 1 or off > 1e-6:
            bad += 1
            print(f"MISMATCH {name}: {len(solids)} solids, formula {v} {a}, kernel {volume} {area}")
        truth[name] = {"file": path.name, "unit": unit, "truth": kind, "volume_mm3": v * mm ** 3, "area_mm2": a * mm ** 2,
                       "faces": faces, "formula_vs_kernel": off}
        print(f"{name:14s} {kind:8s} faces {faces:4d}  volume {v * mm ** 3:14.6f}  area {a * mm ** 2:14.6f}  off {off:.1e}")
    (out / "truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    print(len(truth), "parts,", bad, "mismatches")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
