"""Make a set of STEP assemblies with known truth, for score_step_assembly.py.

    python benchmarks/make_step_assembly.py OUT_DIR --seed N [--count 12] [--parts 10]

The parts are the seeded recipe's (make_step_holdout.py, which builds them with gmsh's geometry
kernel and writes each as a STEP file with its volume): --parts of them go to OUT_DIR/parts. Each
assembly is then written by hand around the parts' own text: the text of every part it uses, with
its instances numbered on, and a product structure drawn from the seed:

    a top product, up to two sub-assemblies (one may sit inside the other), each in millimetres or inches
    2 to 5 parts, each used 1 to 3 times, at a placement turned and shifted by drawn numbers
    a use written as a usage occurrence with two representations tied by a transformation (either
        one first), or as a mapped item with its occurrence
    names for the products and for some solids
    a colour on most solids, see-through on some, another colour on a face or two of some, and
        another colour for one use of some (an override in the context of that use)
    in a few assemblies one use mirrored (a Cartesian transformation operator) or one use hidden

OUT_DIR/truth.json says, for every assembly, each use that is to come out: the names on the way down
to it, its part, where it stands (a matrix, in millimetres, from the numbers the file was written
with), its volume (the part's own) and its colours. A hidden use is not in the list. An assembly is
drawn from a number of its own (seed * 100,000 + 50,000 + its place), the parts from the seed's
numbers as in make_step_holdout.py, so two sets from different seeds share nothing. A folder that
already holds a set is not written into.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MM = {"mm": 1.0, "inch": 25.4, "metre": 1000.0}
UNIT = {"mm": "(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.))", "metre": "(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.))"}
WORDS = ("bracket", "housing", "flange", "spacer", "lever", "cover", "shaft", "plate", "clamp", "bush", "yoke", "rib")
SOLIDS = ("body", "core", "PartBody", "Solid1", "blank")
SHADES = ("Medium Royal", "Signal Red", "", "", "")
_REF = re.compile(r"#(\d+)")


def num(x: float) -> str:
    text = repr(float(x))
    return text if "." in text or "e" not in text else text.replace("e", ".e")


def renumbered(text: str, offset: int) -> str:
    """The instances of a file's data section, every number raised by offset (strings left as they are)."""
    pieces = text.split("'")
    return "'".join(p if i % 2 else _REF.sub(lambda m: f"#{int(m.group(1)) + offset}", p) for i, p in enumerate(pieces))


class Part:
    """A part's own file: its data section, and the numbers of what the assembly points at."""

    def __init__(self, path: Path, truth: dict):
        text = path.read_text(encoding="latin-1")
        data = text[text.index("DATA;") + 5:text.rindex("ENDSEC;")]
        self.name, self.truth, self.data = path.stem, truth, data
        self.last = max(int(n) for n in _REF.findall(data))
        # (the kernel writes some parts as a product with one more product inside it, which holds the solid:
        # the first product is the one on top; a part with more products than that is not used)
        self.products = len(re.findall(r"=\s*PRODUCT\s*\(", data))
        self.definition = int(re.search(r"#(\d+)\s*=\s*PRODUCT_DEFINITION\s*\(", data).group(1))
        self.shape = int(re.search(r"SHAPE_DEFINITION_REPRESENTATION\s*\(\s*#\d+\s*,\s*#(\d+)", data).group(1))
        items = re.search(rf"#{self.shape}\s*=\s*\w+\s*\('[^']*'\s*,\s*\(([^)]*)\)", data).group(1)
        self.home = next(int(n) for n in _REF.findall(items)
                         if re.search(rf"#{n}\s*=\s*AXIS2_PLACEMENT_3D\s*\(", data))
        solid = re.search(r"#(\d+)\s*=\s*(MANIFOLD_SOLID_BREP|BREP_WITH_VOIDS)\s*\(\s*'[^']*'\s*,\s*#(\d+)", data)
        self.solid, shell = int(solid.group(1)), int(solid.group(3))
        self.faces = [int(n) for n in _REF.findall(re.search(rf"#{shell}\s*=\s*CLOSED_SHELL\s*\(\s*'[^']*'\s*,\s*\(([^)]*)\)", data).group(1))]

    def text(self, offset: int, product: str, solid: str | None) -> str:
        given = iter((product, f"{product} inside"))
        data = re.sub(r"(=\s*PRODUCT\s*\(\s*)'[^']*'\s*,\s*'[^']*'", lambda m: "{0}'{1}','{1}'".format(m.group(1), next(given)), self.data, count=2)
        if solid:
            data = re.sub(r"(=\s*(?:MANIFOLD_SOLID_BREP|BREP_WITH_VOIDS)\s*\(\s*)'[^']*'", lambda m: f"{m.group(1)}'{solid}'", data, count=1)
        return renumbered(data, offset)


class Writer:
    """The instances the assembly adds, numbered on from the parts' own."""

    def __init__(self, first: int):
        self.next, self.lines, self.app = first, [], None

    def add(self, text: str) -> str:
        self.lines.append(f"#{self.next}={text};")
        self.next += 1
        return f"#{self.next - 1}"

    def point(self, p) -> str:
        return self.add(f"CARTESIAN_POINT('',({num(p[0])},{num(p[1])},{num(p[2])}))")

    def direction(self, d) -> str:
        return self.add(f"DIRECTION('',({num(d[0])},{num(d[1])},{num(d[2])}))")

    def placement(self, origin=(0, 0, 0), z=(0, 0, 1), x=(1, 0, 0)) -> str:
        return self.add(f"AXIS2_PLACEMENT_3D('',{self.point(origin)},{self.direction(z)},{self.direction(x)})")

    def context(self, unit: str) -> str:
        if unit == "inch":
            measure = self.add(f"LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4),{self.add(UNIT['mm'])})")
            exponents = self.add("DIMENSIONAL_EXPONENTS(1.,0.,0.,0.,0.,0.,0.)")
            length = self.add(f"(CONVERSION_BASED_UNIT('INCH',{measure}) LENGTH_UNIT() NAMED_UNIT({exponents}))")
        else:
            length = self.add(UNIT[unit])
        angle = self.add("(NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.))")
        solid = self.add("(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT())")
        fine = self.add(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-07),{length},'distance_accuracy_value','confusion accuracy')")
        return self.add(f"(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT(({fine})) "
                        f"GLOBAL_UNIT_ASSIGNED_CONTEXT(({length},{angle},{solid})) REPRESENTATION_CONTEXT('Context #1','3D Context with UNIT and UNCERTAINTY'))")

    def product(self, name: str) -> str:
        if self.app is None:
            self.app = self.add("APPLICATION_CONTEXT('core data for automotive mechanical design processes')")
        frame = self.add(f"PRODUCT_CONTEXT('',{self.app},'mechanical')")
        product = self.add(f"PRODUCT('{name}','{name}','',({frame}))")
        formation = self.add(f"PRODUCT_DEFINITION_FORMATION('','',{product})")
        return self.add(f"PRODUCT_DEFINITION('design','',{formation},{self.add(f'PRODUCT_DEFINITION_CONTEXT({chr(39)}part definition{chr(39)},{self.app},{chr(39)}design{chr(39)})')})")

    def colour(self, item: str, rgb, name: str = "", transparency: float | None = None, overrides: str | None = None, context: str | None = None) -> str:
        colour = self.add(f"COLOUR_RGB('{name}',{num(rgb[0])},{num(rgb[1])},{num(rgb[2])})")
        fill = self.add(f"FILL_AREA_STYLE('',({self.add(f'FILL_AREA_STYLE_COLOUR({chr(39)}{chr(39)},{colour})')}))")
        styles = [self.add(f"SURFACE_STYLE_FILL_AREA({fill})")]
        if transparency is not None:
            see = self.add(f"SURFACE_STYLE_TRANSPARENT({num(transparency)})")
            styles.append(self.add(f"SURFACE_STYLE_RENDERING_WITH_PROPERTIES(.NORMAL_SHADING.,{colour},({see}))"))
        side = self.add(f"SURFACE_SIDE_STYLE('',({','.join(styles)}))")
        assignment = self.add(f"PRESENTATION_STYLE_ASSIGNMENT(({self.add(f'SURFACE_STYLE_USAGE(.BOTH.,{side})')}))")
        if context is not None:
            return self.add(f"CONTEXT_DEPENDENT_OVER_RIDING_STYLED_ITEM('',({assignment}),{item},{overrides},({context}))")
        if overrides is not None:
            return self.add(f"OVER_RIDING_STYLED_ITEM('',({assignment}),{item},{overrides})")
        return self.add(f"STYLED_ITEM('color',({assignment}),{item})")


def turn(r: random.Random):
    """A placement's axes (z, x) and its matrix: as it stands, a quarter turn or any turn, by the draw."""
    kind = r.random()
    if kind < 0.3:
        z, x = (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)
    elif kind < 0.6:
        z, x = r.choice((((0, 0, 1), (0, 1, 0)), ((1, 0, 0), (0, 1, 0)), ((0, 1, 0), (0, 0, 1)), ((0, 0, -1), (1, 0, 0)), ((0, -1, 0), (1, 0, 0))))
    else:
        while True:
            a = [r.uniform(-1, 1) for _ in range(3)]
            b = [r.uniform(-1, 1) for _ in range(3)]
            la = math.sqrt(sum(c * c for c in a))
            if la < 0.3:
                continue
            z = tuple(c / la for c in a)
            dot = sum(p * q for p, q in zip(b, z))
            b = [p - dot * q for p, q in zip(b, z)]
            lb = math.sqrt(sum(c * c for c in b))
            if lb > 0.3:
                x = tuple(c / lb for c in b)
                break
    z, x = tuple(float(c) for c in z), tuple(float(c) for c in x)
    y = (z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0])
    return z, x, [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]]


def times(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def assembly(seed: int, place: int, parts: list[Part], out: Path) -> dict:
    r = random.Random(seed * 100_000 + 50_000 + place)
    chosen = r.sample(parts, min(len(parts), r.randint(2, 5)))
    offsets, at = {}, 0
    names = r.sample(WORDS, len(chosen))
    bodies = []
    for part, word in zip(chosen, names):
        offsets[part.name] = at
        at += part.last
        bodies.append({"part": part, "offset": offsets[part.name], "product": f"{word}-{r.randint(10, 99)}",
                       "solid": r.choice(SOLIDS) if r.random() < 0.5 else None})
    w = Writer(at + 1)
    text = [b["part"].text(b["offset"], b["product"], b["solid"]) for b in bodies]
    styled = []
    for b in bodies:  # colours of the parts themselves
        b["colour"] = b["face"] = None
        solid = f"#{b['part'].solid + b['offset']}"
        if r.random() < 0.7:
            rgb = [round(r.random(), 3) for _ in range(3)]
            see = round(r.uniform(0.2, 0.7), 2) if r.random() < 0.2 else None
            b["base"] = w.colour(solid, rgb, r.choice(SHADES), see)
            b["colour"] = [*rgb, 1.0 if see is None else round(1.0 - see, 6)]
            styled.append(b["base"])
            if r.random() < 0.4 and len(b["part"].faces) > 2:
                other = [round(r.random(), 3) for _ in range(3)]
                count = r.randint(1, 2)
                for face in b["part"].faces[:count]:
                    styled.append(w.colour(f"#{face + b['offset']}", other, overrides=b["base"]))
                b["face"] = {"colour": [*other, 1.0], "faces": count}
    # the products that hold others: the top, and up to two sub-assemblies (the second may sit in the first)
    holders = [{"name": f"machine-{place:02d}", "unit": r.choice(("mm", "mm", "inch")), "uses": []}]
    for k in range(r.choice((0, 1, 1, 2))):
        holders.append({"name": f"group-{place:02d}-{k + 1}", "unit": r.choice(("mm", "inch")), "uses": []})
    for h in holders:
        h["context"] = w.context(h["unit"])
        h["items"] = [w.placement()]
        h["definition"] = w.product(h["name"])
    mirrored = r.random() < 0.15
    hidden = r.random() < 0.15
    notes = {"mirrored": 0, "hidden": 0}

    # how uses are written: one way through the whole assembly, as a program that writes STEP has; mixed in a few
    ways = r.choice((("relationship",),) * 9 + (("parent first",),) * 4 + (("mapped",),) * 5 + (("relationship", "parent first", "mapped"),) * 2)

    def use(holder, child, label):
        """Writes one use; gives (its matrix in millimetres, what stands for it, how it was written)."""
        size = child.get("size", 50.0) / MM[holder["unit"]]
        origin = [round(r.uniform(-3, 3) * size, 4) for _ in range(3)]
        z, x, rot = turn(r)
        how = r.choice(ways)
        flip = mirrored and how == "mapped" and not notes["mirrored"] and "part" in child
        m = [[*rot[0], origin[0] * MM[holder["unit"]]], [*rot[1], origin[1] * MM[holder["unit"]]], [*rot[2], origin[2] * MM[holder["unit"]]], [0, 0, 0, 1]]
        made = {"how": how}
        occurrence = w.add(f"NEXT_ASSEMBLY_USAGE_OCCURRENCE('{label}','{label}','',{holder['definition']},{child['definition_ref']},$)")
        made["shape"] = w.add(f"PRODUCT_DEFINITION_SHAPE('Placement','Placement of an item',{occurrence})")
        if how == "mapped":
            if flip:  # mirrored through the plane across the placement's second axis
                y = [-rot[0][1], -rot[1][1], -rot[2][1]]
                target = w.add(f"CARTESIAN_TRANSFORMATION_OPERATOR_3D('','',$,{w.direction(x)},{w.direction(y)},{w.point(origin)},1.,{w.direction(z)})")
                for row in m[:3]:
                    row[1] = -row[1]
                notes["mirrored"] += 1
                made["mirrored"] = True
            else:
                target = w.placement(origin, z, x)
            source = w.add(f"REPRESENTATION_MAP({child['home_ref']},{child['shape_ref']})")
            made["mapped"] = w.add(f"MAPPED_ITEM('{label}',{source},{target})")
            holder["items"].append(made["mapped"])
        else:
            target = w.placement(origin, z, x)
            holder["items"].append(target)
            if how == "parent first":
                reps, moves = f"{holder['shape_ref']},{child['shape_ref']}", f"{target},{child['home_ref']}"
            else:
                reps, moves = f"{child['shape_ref']},{holder['shape_ref']}", f"{child['home_ref']},{target}"
            transformation = w.add(f"ITEM_DEFINED_TRANSFORMATION('','',{moves})")
            relationship = w.add(f"(REPRESENTATION_RELATIONSHIP('','',{reps}) REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION({transformation}) "
                                 "SHAPE_REPRESENTATION_RELATIONSHIP())")
            w.add(f"CONTEXT_DEPENDENT_SHAPE_REPRESENTATION({relationship},{made['shape']})")
        return m, made

    for h in holders:  # (the representation's number is known before its items are: written at the end)
        h["shape_ref"] = f"#{w.next}"
        w.next += 1
        w.lines.append(None)
        h["line"] = len(w.lines) - 1
        h["definition_ref"] = h["definition"]
        h["home_ref"] = h["items"][0]
        h["size"] = 150.0
        shape = w.add(f"PRODUCT_DEFINITION_SHAPE('','',{h['definition']})")
        w.add(f"SHAPE_DEFINITION_REPRESENTATION({shape},{h['shape_ref']})")
    for b in bodies:
        b["definition_ref"] = f"#{b['part'].definition + b['offset']}"
        b["shape_ref"] = f"#{b['part'].shape + b['offset']}"
        b["home_ref"] = f"#{b['part'].home + b['offset']}"
        b["size"] = max(b["part"].truth["volume_mm3"] ** (1 / 3), 1e-6) * 1.5
    # who holds what: every part somewhere, some more than once; every sub-assembly in a holder above it
    for b in bodies:
        for k in range(r.choice((1, 1, 2, 3))):
            h = r.choice(holders)
            m, made = use(h, b, f"{b['product']}:{k + 1}")
            h["uses"].append({"body": b, "matrix": m, **made})
    for k, h in enumerate(holders[1:], 1):
        above = holders[r.randrange(k)]
        for n in range(r.choice((1, 1, 2))):
            m, made = use(above, h, f"{h['name']}:{n + 1}")
            above["uses"].append({"holder": h, "matrix": m, **made})
    # one use in another colour, and one hidden, by the draw
    for h in holders:
        for u in h["uses"]:
            b = u.get("body")
            if b is not None and b["colour"] is not None and r.random() < 0.25 and not u.get("mirrored"):
                rgb = [round(r.random(), 3) for _ in range(3)]
                solid = f"#{b['part'].solid + b['offset']}"
                if u["how"] == "mapped":
                    styled.append(w.colour(u["mapped"], rgb, overrides=b["base"]))
                else:
                    styled.append(w.colour(solid, rgb, overrides=b["base"], context=u["shape"]))
                u["override"] = [*rgb, 1.0]
            elif b is not None and hidden and u["how"] == "mapped" and not notes["hidden"] and not u.get("mirrored") \
                    and sum(len(x["uses"]) for x in holders) > 2:
                seen = w.colour(u["mapped"], (0.5, 0.5, 0.5))
                styled.append(seen)
                w.add(f"INVISIBILITY(({seen}))")
                u["hidden"] = True
                notes["hidden"] += 1
    for h in holders:
        w.lines[h["line"]] = f"{h['shape_ref']}=SHAPE_REPRESENTATION('{h['name']}',({','.join(h['items'])}),{h['context']});"
    if styled:
        w.add(f"MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION('',({','.join(styled)}),{holders[0]['context']})")
    name = f"asm_{place:02d}"
    (out / f"{name}.step").write_text(
        "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('an assembly written by hand around parts'),'2;1');\n"
        f"FILE_NAME('{name}.step','',(''),(''),'','','');\nFILE_SCHEMA(('AUTOMOTIVE_DESIGN {{ 1 0 10303 214 1 1 1 1 }}'));\nENDSEC;\nDATA;\n"
        + "\n".join(t.strip("\n") for t in text) + "\n" + "\n".join(w.lines) + "\nENDSEC;\nEND-ISO-10303-21;\n", encoding="latin-1")
    # what is to come out: every use of a part, down from the top
    uses = []
    eye = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]

    def walk(h, world, path, veiled):
        for u in h["uses"]:
            m = times(world, u["matrix"])
            if "holder" in u:
                walk(u["holder"], m, (*path, u["holder"]["name"]), veiled)
                continue
            b = u["body"]
            if u.get("hidden") or veiled:
                continue
            colour = u.get("override") or b["colour"]
            face = b["face"] if b["face"] else None
            inside = [f"{b['product']} inside"] if b["part"].products == 2 else []
            uses.append({"path": [*path, b["product"], *inside], "part": b["part"].name, "mesh": b["solid"] or (inside or [b["product"]])[0], "matrix": m,
                         "volume_mm3": b["part"].truth["volume_mm3"], "colour": colour, "face": face, "how": u["how"],
                         "mirrored": bool(u.get("mirrored")), "recoloured": "override" in u})

    walk(holders[0], eye, (holders[0]["name"],), False)
    reached = set()

    def reach(h):
        reached.add(h["name"])
        for u in h["uses"]:
            if "holder" in u:
                reach(u["holder"])

    reach(holders[0])
    return {"file": f"{name}.step", "number": seed * 100_000 + 50_000 + place, "uses": uses, "parts": sorted({u["part"] for u in uses}),
            "holders": [{"name": h["name"], "unit": h["unit"]} for h in holders if h["name"] in reached], "ways": list(ways),
            "mirrored_uses": notes["mirrored"], "hidden_uses": notes["hidden"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--count", type=int, default=12, help="assemblies")
    ap.add_argument("--parts", type=int, default=10, help="parts made for them to draw from")
    args = ap.parse_args()
    if args.seed < 1000:
        print("a seed of 1,000 or more, as for make_step_holdout.py")
        return 2
    if (args.out / "truth.json").exists() or (args.out / "parts").exists() or list(args.out.glob("asm_*.step")):
        print(f"{args.out} already holds a set: nothing written (a set goes in a folder of its own)")
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    made = subprocess.run([sys.executable, str(HERE / "make_step_holdout.py"), str(args.out / "parts"), "--count", str(args.parts),
                           "--seed", str(args.seed)], check=False)
    if made.returncode != 0:
        print("the parts could not be made")
        return 1
    known = json.loads((args.out / "parts" / "truth.json").read_text(encoding="utf-8"))
    parts = [Part(args.out / "parts" / entry["file"], entry) for _, entry in sorted(known.items())]
    parts = [part for part in parts if part.products <= 2]
    truth = {}
    for place in range(1, args.count + 1):
        entry = assembly(args.seed, place, parts, args.out)
        truth[entry["file"][:-5]] = entry
        print(f"{entry['file']}: {len(entry['uses'])} uses of {len(entry['parts'])} parts under {len(entry['holders'])} products"
              f"{', one mirrored' if entry['mirrored_uses'] else ''}{', one hidden' if entry['hidden_uses'] else ''}")
    (args.out / "truth.json").write_text(json.dumps({"seed": args.seed, "assemblies": truth}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
