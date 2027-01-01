"""Make a held-out set of STEP parts from a seeded random recipe, for score_step2.py.

    python benchmarks/make_step_holdout.py OUT_DIR [--count 30] [--seed 20261114] [--numbering own]

The parts are not the ones the reader was fixed on: blocks with holes, bosses and rounded edges,
turned profiles, heaps of primitives joined and cut, blocks cut by a free-form patch, closed spline
outlines (periodic B-splines) extruded, drilled or cut into a block, spline profiles turned, cones
cut by planes (along their axis, along their side or across: the cuts are hyperbolas, parabolas
and ellipses), each in millimetres, inches or metres. They are built with gmsh's geometry
kernel (pip install gmsh), which also gives each part's volume and area (OUT_DIR/truth.json, in
millimetres). A recipe the kernel can't build is drawn again from the next number; the same seed
makes the same set as long as the recipes stay as they are (they were widened between sets, so an
earlier set is not made again by this file: its own commit made it).

Each part is drawn from a number of its own, made of the set's seed and the part's place in the
set (seed * 100,000 + place), so two sets from different seeds never draw the same number and
share no part. The first sets numbered their parts seed, seed + 1, seed + 2, ...: a set from a
seed one higher walked the same numbers and repeated 20 of 30 parts. --numbering consecutive
numbers them that way again, to make such a set as it was; the seed of a set numbered the new way
is 1,000 or more, so its numbers start above every number those sets used. A set goes in a folder
of its own: a folder that already holds a set is not written into.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path

import gmsh
from make_step_corpus import INCH, polygon_face

occ = gmsh.model.occ
UNITS = (("mm", 1.0), ("mm", 1.0), ("mm", 1.0), ("inch", 25.4), ("metre", 1000.0))


def relabel(path: Path, unit: str) -> None:
    """Give the file's lengths another unit (the numbers stay as they are), in every context the
    file has: a part written with loose points or curves beside its solid has one for each."""
    text = path.read_text(encoding="ascii")
    top = max(int(n) for n in re.findall(r"#(\d+) ?=", text))

    def other(found):
        nonlocal top
        if unit != "inch":
            return f"#{found.group(1)} = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.) );"
        top += 3
        return INCH.format(found.group(1), top - 2, top - 1, top)

    text, count = re.subn(r"#(\d+) = \( LENGTH_UNIT\(\) NAMED_UNIT\(\*\) SI_UNIT\(\.MILLI\.,\.METRE\.\) \);", other, text)
    if not count:
        raise SystemExit(f"{path.name}: no millimetre unit to replace")
    path.write_text(text, encoding="ascii")


def block(r: random.Random) -> None:
    a, b, c = r.uniform(30, 80), r.uniform(20, 60), r.uniform(6, 25)
    body = [(3, occ.addBox(0, 0, 0, a, b, c))]
    for _ in range(r.randint(0, 2)):  # bosses on top
        if r.random() < 0.5:
            rad = r.uniform(3, min(a, b) / 5)
            tool = occ.addCylinder(r.uniform(rad + 2, a - rad - 2), r.uniform(rad + 2, b - rad - 2), c - 1, 0, 0, r.uniform(3, 12) + 1, rad)
        else:
            w, d = r.uniform(5, a / 3), r.uniform(5, b / 3)
            tool = occ.addBox(r.uniform(1, a - w - 1), r.uniform(1, b - d - 1), c - 1, w, d, r.uniform(3, 10) + 1)
        body, _ = occ.fuse(body, [(3, tool)])
    for _ in range(r.randint(1, 4)):  # holes, through or blind, some countersunk
        rad = r.uniform(1.5, min(a, b) / 8)
        x, y = r.uniform(rad + 2, a - rad - 2), r.uniform(rad + 2, b - rad - 2)
        depth = c + 2 if r.random() < 0.6 else r.uniform(2, c - 1)
        tools = [(3, occ.addCylinder(x, y, c + 1 - depth - 1, 0, 0, depth + 30, rad))]
        if r.random() < 0.4:
            tools.append((3, occ.addCone(x, y, c - rad, 0, 0, rad + 30, rad, 2 * rad + 30)))
        body, _ = occ.cut(body, tools)
    if r.random() < 0.6:  # some edges rounded over
        occ.synchronize()
        edges = [t for _, t in gmsh.model.getEntities(1)]
        r.shuffle(edges)
        try:
            occ.fillet([t for _, t in body], edges[:r.randint(1, 4)], [r.uniform(0.5, 2.0)])
        except Exception:  # noqa: BLE001 (the kernel can't round every edge: the part stays as it is)
            edges.clear()


def turned(r: random.Random) -> None:
    z, pts = 0.0, []
    inner = r.choice([0.0, 0.0, r.uniform(2, 6)])
    for _ in range(r.randint(3, 6)):
        pts.append((inner + r.uniform(3, 20), z))
        z += r.uniform(3, 12)
        if r.random() < 0.6:
            pts.append((pts[-1][0], z))
            z += r.uniform(0, 4)
    profile = [(inner, 0.0), *pts, (inner, pts[-1][1])] if pts[0][1] == 0.0 else pts
    face = polygon_face([(x, 0, zz) for x, zz in dict.fromkeys(profile)])
    occ.revolve([(2, face)], 0, 0, 0, 0, 0, 1, 2 * math.pi)


def heap(r: random.Random) -> None:
    def one():
        x, y, z = (r.uniform(-8, 8) for _ in range(3))
        kind = r.choice(["sphere", "cylinder", "cone", "torus", "box"])
        if kind == "sphere":
            return occ.addSphere(x, y, z, r.uniform(5, 12))
        if kind == "cylinder":
            d = r.choice([(1, 0, 0), (0, 1, 0), (0, 0, 1)])
            h = r.uniform(10, 30)
            return occ.addCylinder(x - d[0] * h / 2, y - d[1] * h / 2, z - d[2] * h / 2, d[0] * h, d[1] * h, d[2] * h, r.uniform(3, 9))
        if kind == "cone":
            return occ.addCone(x, y, z - 8, 0, 0, r.uniform(10, 22), r.uniform(5, 11), r.choice([0.0, r.uniform(1, 4)]))
        if kind == "torus":
            return occ.addTorus(x, y, z, r.uniform(9, 14), r.uniform(2, 4))
        w, d, h = (r.uniform(8, 24) for _ in range(3))
        return occ.addBox(x - w / 2, y - d / 2, z - h / 2, w, d, h)

    body = [(3, one())]
    for _ in range(r.randint(1, 3)):
        body, _ = occ.fuse(body, [(3, one())])
    if r.random() < 0.5:
        body, _ = occ.cut(body, [(3, one())])


def patch_block(r: random.Random) -> None:
    a, b = r.uniform(30, 60), r.uniform(25, 45)
    heights = [[r.uniform(8, 22) for _ in range(4)] for _ in range(4)]
    points = [occ.addPoint(-5 + (a + 10) * i / 3, -5 + (b + 10) * j / 3, heights[i][j]) for j in range(4) for i in range(4)]
    patch = occ.addBSplineSurface(points, 4, degreeU=3, degreeV=3)
    pieces, _ = occ.fragment([(3, occ.addBox(0, 0, 0, a, b, 40))], [(2, patch)])
    occ.synchronize()
    solids = [t for d, t in pieces if d == 3]
    top = max(solids, key=lambda t: gmsh.model.getBoundingBox(3, t)[2])
    occ.remove([(3, top)], recursive=True)
    if r.random() < 0.5:
        occ.synchronize()
        left = gmsh.model.getEntities(3)
        occ.cut(left, [(3, occ.addCylinder(a / 2, b / 2, -1, 0, 0, 50, r.uniform(3, min(a, b) / 4)))])


def closed_outline(r: random.Random, near: float, far: float, z: float = 0.0, x: float = 0.0, y: float = 0.0) -> int:
    """A flat face inside a closed spline through 5 to 8 points around (x, y): a periodic B-spline."""
    n = r.randint(5, 8)
    pts = [(x + r.uniform(near, far) * math.cos(2 * math.pi * k / n), y + r.uniform(near, far) * math.sin(2 * math.pi * k / n))
           for k in range(n)]
    tags = [occ.addPoint(px, py, z) for px, py in pts]
    return occ.addPlaneSurface([occ.addCurveLoop([occ.addBSpline(tags + tags[:1])])])


def spline_part(r: random.Random) -> None:
    kind = r.random()
    if kind < 0.4:  # a closed spline outline, extruded, sometimes with a round hole through it
        height = r.uniform(5, 20)
        body = occ.extrude([(2, closed_outline(r, 8, 16))], 0, 0, height)
        if r.random() < 0.4:
            occ.cut([(d, t) for d, t in body if d == 3], [(3, occ.addCylinder(0, 0, -1, 0, 0, height + 2, r.uniform(1.5, 5)))])
    elif kind < 0.65:  # a block with a closed spline outline cut into it, right through or part of the way
        a, b, c = r.uniform(40, 70), r.uniform(40, 60), r.uniform(8, 25)
        depth = c + 2 if r.random() < 0.5 else r.uniform(0.3, 0.8) * c
        tool = occ.extrude([(2, closed_outline(r, 6, 14, c + 1 - depth, a / 2, b / 2))], 0, 0, depth + 1)
        occ.cut([(3, occ.addBox(0, 0, 0, a, b, c))], [(d, t) for d, t in tool if d == 3])
    else:  # an open spline profile, turned
        z, pts = 0.0, []
        for _ in range(r.randint(4, 6)):
            pts.append((r.uniform(4, 12), z))
            z += r.uniform(4, 8)
        curve = occ.addBSpline([occ.addPoint(x, 0, zz) for x, zz in pts])
        a, b = occ.addPoint(0, 0, 0), occ.addPoint(0, 0, pts[-1][1])
        occ.synchronize()
        ends = [t for _, t in gmsh.model.getBoundary([(1, curve)], oriented=False)]
        loop = occ.addCurveLoop([occ.addLine(a, ends[0]), curve, occ.addLine(ends[1], b), occ.addLine(b, a)])
        occ.revolve([(2, occ.addPlaneSurface([loop]))], 0, 0, 0, 0, 0, 1, 2 * math.pi)


def cut_cone(r: random.Random) -> None:
    """A cone, whole or without its tip, with one or two slices taken off by planes: steeper than
    its side (a hyperbola), along its side (a parabola) or flatter (an ellipse)."""
    radius, height = r.uniform(8, 20), r.uniform(10, 30)
    top = r.choice([0.0, 0.0, r.uniform(0.15, 0.5) * radius])
    body = [(3, occ.addCone(0, 0, 0, 0, 0, height, radius, top))]
    side = math.atan2(radius - top, height)  # how far the side leans off the axis
    far = 4 * (radius + height)
    for turn in r.sample([0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi], r.randint(1, 2)):
        kind = r.choice(["hyperbola", "parabola", "parabola", "ellipse"])
        lean = {"hyperbola": r.uniform(0.0, 0.6) * side, "parabola": side, "ellipse": r.uniform(side + 0.2, 1.3)}[kind]
        tool = occ.addBox(0, -far, -far, far, 2 * far, 2 * far)  # everything beyond the plane x = 0 ...
        occ.rotate([(3, tool)], 0, 0, 0, 0, 1, 0, -lean)  # ... leant over, towards the tip, ...
        occ.translate([(3, tool)], r.uniform(0.2, 0.7) * radius, 0, r.uniform(0.0, 0.3) * height)
        occ.rotate([(3, tool)], 0, 0, 0, 0, 0, 1, turn)  # ... and brought round to one side of the cone
        body, _ = occ.cut(body, [(3, tool)])
    if r.random() < 0.3:
        occ.cut(body, [(3, occ.addCylinder(0, 0, -1, 0, 0, height + 2, r.uniform(0.1, 0.3) * radius))])


RECIPES = (block, block, turned, heap, heap, patch_block, spline_part, spline_part, cut_cone, cut_cone)


PLACES = 100_000  # more places than any set has tries: a part's number names its set's seed and its place
LEAST_SEED = 1_000  # (times PLACES: above 20,261,270, the highest number a consecutively numbered set drew a part from)


def part_seed(seed: int, place: int, numbering: str = "own") -> int:
    """The number a set's part at this place (from 0) is drawn from."""
    if numbering == "consecutive":
        return seed + place
    if not 0 <= place < PLACES:
        raise ValueError(f"a set has no place {place}")
    return seed * PLACES + place


def build(seed: int, path: Path) -> dict | None:
    """One part from one number, or None when the kernel can't build that recipe."""
    r = random.Random(seed)
    recipe = r.choice(RECIPES)
    unit, mm = r.choice(UNITS)
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(path.stem)
        recipe(r)
        occ.synchronize()
        solids = gmsh.model.getEntities(3)
        if len(solids) != 1:
            return None
        skin = {t for _, t in gmsh.model.getBoundary(solids, combined=False, oriented=False)}
        loose = [(2, t) for _, t in gmsh.model.getEntities(2) if t not in skin]
        if loose:
            occ.remove(loose, recursive=True)
            occ.synchronize()
        volume = sum(occ.getMass(3, t) for _, t in solids)
        area = sum(occ.getMass(2, t) for _, t in gmsh.model.getEntities(2))
        if not (volume > 1 and area > 1):
            return None
        gmsh.write(str(path))
        faces = len(gmsh.model.getEntities(2))
    except Exception:  # noqa: BLE001 (gmsh raises plain Exception; such a recipe is drawn again)
        return None
    finally:
        gmsh.finalize()
    if unit != "mm":
        relabel(path, unit)
    return {"file": path.name, "recipe": recipe.__name__, "seed": seed, "unit": unit, "truth": "kernel",
            "volume_mm3": volume * mm ** 3, "area_mm2": area * mm ** 2, "faces": faces}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--count", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261114)
    ap.add_argument("--numbering", default="own", choices=("own", "consecutive"),
                    help="how parts are numbered: own (seed * 100,000 + place: no two sets share a part) or "
                         "consecutive (seed + place, as the first sets were made)")
    args = ap.parse_args()
    if not 1 <= args.count <= PLACES // 20 or args.seed < (LEAST_SEED if args.numbering == "own" else 0):
        ap.error(f"a set has 1 to {PLACES // 20:,} parts and a seed of {LEAST_SEED:,} or more (0 or more with --numbering consecutive)")
    held = [p.name for p in (args.out / "truth.json", *args.out.glob("held_*.step"), args.out / "ref2") if p.exists()]
    if held:
        print(f"{args.out} already holds a set ({', '.join(held[:3])}{', ...' if len(held) > 3 else ''}): a set goes in a folder "
              "of its own, so that its parts and their references are never taken for another set's", file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    truth, place = {}, 0
    while len(truth) < args.count and place < 20 * args.count:
        name = f"held_{len(truth) + 1:02d}"
        made = build(part_seed(args.seed, place, args.numbering), args.out / f"{name}.step")
        place += 1
        if made is not None:
            made.update(set_seed=args.seed, place=place - 1, numbering=args.numbering)
            truth[name] = made
            print(f"{name} {made['recipe']:12s} {made['unit']:5s} faces {made['faces']:4d} seed {made['seed']}")
    (args.out / "truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    print(len(truth), "parts")
    return 0 if len(truth) == args.count else 1


if __name__ == "__main__":
    sys.exit(main())
