"""Small STEP files written by hand for the tests: boundary representations of simple solids, as a CAD
system would export them (AP214 text, one product, units as asked)."""

from __future__ import annotations

import math
import re
from typing import NamedTuple

UNITS = {
    "mm": "(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.))",
    "metre": "(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.))",
}


def num(x) -> str:
    text = repr(float(x))
    return text if "." in text or "e" not in text else text.replace("e", ".e")


class Part(NamedTuple):
    """A product with its shape: its definition, its representation and the items that one holds (a list
    that may still grow: the places of the parts put into it)."""
    definition: str
    shape: str
    items: list
    context: str


class StepWriter:
    def __init__(self):
        self.lines: list[str] = []
        self.edges: dict = {}
        self.open: dict = {}     # representations whose items may still grow: line number -> (text before, items, text after)
        self.styled: list = []   # styled items, for the one presentation representation a file keeps them in
        self.app = None

    def add(self, text: str) -> str:
        self.lines.append(text)
        return f"#{len(self.lines)}"

    def point(self, p) -> str:
        return self.add(f"CARTESIAN_POINT('',({num(p[0])},{num(p[1])},{num(p[2])}))")

    def direction(self, d) -> str:
        return self.add(f"DIRECTION('',({num(d[0])},{num(d[1])},{num(d[2])}))")

    def placement(self, origin=(0, 0, 0), z=(0, 0, 1), x=(1, 0, 0)) -> str:
        return self.add(f"AXIS2_PLACEMENT_3D('',{self.point(origin)},{self.direction(z)},{self.direction(x)})")

    def vertex(self, p) -> str:
        return self.add(f"VERTEX_POINT('',{self.point(p)})")

    def line(self, a, b, pa, pb) -> str:
        d = [q - p for p, q in zip(pa, pb)]
        vector = self.add(f"VECTOR('',{self.direction(d)},1.)")
        return self.add(f"EDGE_CURVE('',{a},{b},{self.add(f'LINE({chr(39)}{chr(39)},{self.point(pa)},{vector})')},.T.)")

    def circle(self, a, b, placement, radius) -> str:
        return self.add(f"EDGE_CURVE('',{a},{b},{self.add(f'CIRCLE({chr(39)}{chr(39)},{placement},{num(radius)})')},.T.)")

    def arcs(self, a, b, placement, radius, turns=(0.0, 0.4, 1.0)) -> str:
        """A whole circle as an edge again, but given as a composite curve: arcs of it joined end to
        end, the last one written back to front and marked as such."""
        q = "''"
        circle = self.add(f"CIRCLE({q},{placement},{num(radius)})")
        segments = []
        for k in range(len(turns) - 1):
            t0, t1, back = turns[k], turns[k + 1], k == len(turns) - 2
            ends = [f"(PARAMETER_VALUE({num(2 * math.pi * t)}))" for t in ((t1, t0) if back else (t0, t1))]
            flag = ".F." if back else ".T."
            arc = self.add(f"TRIMMED_CURVE({q},{circle},{ends[0]},{ends[1]},{flag},.PARAMETER.)")
            segments.append(self.add(f"COMPOSITE_CURVE_SEGMENT(.CONTINUOUS.,{flag},{arc})"))
        curve = self.add(f"COMPOSITE_CURVE({q},({','.join(segments)}),.F.)")
        return self.add(f"EDGE_CURVE({q},{a},{b},{curve},.T.)")

    def edge(self, a, b, curve, how: str = "plain", t0: float = 0.0, t1: float = 1.0) -> str:
        """An edge from a to b along a curve, which it follows from parameter t0 to t1: on the curve
        itself, on a trimmed curve, or on a composite curve of two pieces (the second one written
        back to front and marked as such)."""
        q = "''"

        def trimmed(u0, u1, flag=".T."):
            return self.add(f"TRIMMED_CURVE({q},{curve},(PARAMETER_VALUE({num(u0)})),(PARAMETER_VALUE({num(u1)})),{flag},.PARAMETER.)")

        if how == "trimmed":
            curve = trimmed(t0, t1)
        elif how == "composite":
            middle = t0 + 0.4 * (t1 - t0)
            pieces = [self.add(f"COMPOSITE_CURVE_SEGMENT(.CONTINUOUS.,.T.,{trimmed(t0, middle)})"),
                      self.add(f"COMPOSITE_CURVE_SEGMENT(.CONTINUOUS.,.F.,{trimmed(t1, middle, '.F.')})")]
            curve = self.add(f"COMPOSITE_CURVE({q},({','.join(pieces)}),.F.)")
        return self.add(f"EDGE_CURVE({q},{a},{b},{curve},.T.)")

    def loop(self, edges) -> str:
        oriented = [self.add(f"ORIENTED_EDGE('',*,*,{e},{'.T.' if forward else '.F.'})") for e, forward in edges]
        return self.add(f"EDGE_LOOP('',({','.join(oriented)}))")

    def face(self, surface, loops, same=True, points=()) -> str:
        bounds = [self.add(f"FACE_BOUND('',{self.loop(edges)},.T.)") for edges in loops]
        bounds += [self.add(f"FACE_BOUND('',{self.add(f'VERTEX_LOOP({chr(39)}{chr(39)},{v})')},.T.)") for v in points]
        return self.add(f"ADVANCED_FACE('',({','.join(bounds)}),{surface},{'.T.' if same else '.F.'})")

    def solid(self, faces) -> str:
        shell = self.add(f"CLOSED_SHELL('',({','.join(faces)}))")
        return shell if self.shells_only else self.add(f"MANIFOLD_SOLID_BREP('',{shell})")

    shells_only = False  # (while a solid with voids is being put together: solid() gives the shell alone)

    def hollow(self, outer, *voids) -> str:
        """A solid with voids; outer and each void is a function that makes a solid with this writer.
        A void's shell is written as its own solid's would be, its faces looking out of the void, and
        turned inside out by an oriented shell, as the standard has it."""
        self.shells_only = True
        try:
            shell = outer(self)
            inner = [self.add(f"ORIENTED_CLOSED_SHELL('',*,{make(self)},.F.)") for make in voids]
        finally:
            self.shells_only = False
        return self.add(f"BREP_WITH_VOIDS('',{shell},({','.join(inner)}))")

    def sheet(self, faces) -> str:
        shell = self.add(f"OPEN_SHELL('',({','.join(faces)}))")
        return self.add(f"SHELL_BASED_SURFACE_MODEL('',({shell}))")

    def context(self, unit: str) -> str:
        if unit == "inch":
            mm = self.add(UNITS["mm"])
            measure = self.add(f"LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4),{mm})")
            length = self.add(f"(CONVERSION_BASED_UNIT('INCH',{measure}) LENGTH_UNIT() NAMED_UNIT({self.add('DIMENSIONAL_EXPONENTS(1.,0.,0.,0.,0.,0.,0.)')}))")
        else:
            length = self.add(UNITS[unit])
        angle = self.add("(NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.))")
        return self.add(f"(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNIT_ASSIGNED_CONTEXT(({length},{angle})) "
                        "REPRESENTATION_CONTEXT('','3D'))")

    def product(self, representation: str, name: str = "part", ident: str | None = None) -> str:
        """A product that owns the representation; gives its definition."""
        q = "'"
        if self.app is None:
            self.app = self.add("APPLICATION_CONTEXT('core data for automotive mechanical design processes')")
        app = self.app
        context = self.add(f"PRODUCT_CONTEXT({q}{q},{app},{q}mechanical{q})")
        product = self.add(f"PRODUCT({q}{name if ident is None else ident}{q},{q}{name}{q},{q}{q},({context}))")
        formation = self.add(f"PRODUCT_DEFINITION_FORMATION('','',{product})")
        frame = self.add(f"PRODUCT_DEFINITION_CONTEXT('part definition',{app},'design')")
        definition = self.add(f"PRODUCT_DEFINITION('design','',{formation},{frame})")
        shape = self.add(f"PRODUCT_DEFINITION_SHAPE('','',{definition})")
        self.add(f"SHAPE_DEFINITION_REPRESENTATION({shape},{representation})")
        return definition

    def part(self, items=(), name: str = "part", unit: str = "mm", kind: str | None = None, ident: str | None = None,
             shape_name: str = "") -> Part:
        """A product whose representation holds the items (solids, or nothing yet: an assembly)."""
        context = self.context(unit)
        items = [self.placement(), *items]
        kind = kind or ("ADVANCED_BREP_SHAPE_REPRESENTATION" if len(items) > 1 else "SHAPE_REPRESENTATION")
        shape = self.add("")
        self.open[int(shape[1:]) - 1] = (f"{kind}('{shape_name}',(", items, f"),{context})")
        return Part(self.product(shape, name, ident), shape, items, context)

    def operator(self, origin=(0, 0, 0), x=(1, 0, 0), y=(0, 1, 0), z=(0, 0, 1), scale: float = 1.0, kind: str = "uniform") -> str:
        """A placement that may also mirror and scale: a Cartesian transformation operator."""
        axes = ",".join(self.direction(d) for d in (x, y))
        if kind == "uniform":
            return self.add(f"CARTESIAN_TRANSFORMATION_OPERATOR_3D('','',$,{axes},{self.point(origin)},{num(scale)},{self.direction(z)})")
        return self.add(f"CARTESIAN_TRANSFORMATION_OPERATOR_3D_NON_UNIFORM('','',$,{axes},{self.point(origin)},{num(scale)},"
                        f"{self.direction(z)},{num(2 * scale)},{num(3 * scale)})")

    def use(self, parent: Part, child: Part, origin=(0, 0, 0), z=(0, 0, 1), x=(1, 0, 0), name: str = "", how: str = "relationship",
            parent_first: bool = False, target: str | None = None, home=(0, 0, 0)) -> dict:
        """child put into parent at a placement (origin, z, x; or target, a placement written already), the
        child's own frame at home. how: "relationship" (a usage occurrence and two representations tied
        by a transformation), "mapped" (a mapped item among the parent's items) or "both". Gives the
        references of what was written, by kind."""
        made = {}
        target = target or self.placement(origin, z, x)
        source = self.placement(home)
        if how in ("relationship", "both"):
            parent.items.append(target)
            made["occurrence"] = self.add(f"NEXT_ASSEMBLY_USAGE_OCCURRENCE('{name or 'use'}','{name}','',{parent.definition},{child.definition},$)")
            made["shape"] = self.add(f"PRODUCT_DEFINITION_SHAPE('Placement','Placement of an item',{made['occurrence']})")
            if how == "relationship":
                first, second = (parent.shape, child.shape) if parent_first else (child.shape, parent.shape)
                moves = (target, source) if parent_first else (source, target)
                made["transformation"] = self.add(f"ITEM_DEFINED_TRANSFORMATION('','',{moves[0]},{moves[1]})")
                made["relationship"] = self.add(f"(REPRESENTATION_RELATIONSHIP('','',{first},{second}) REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION("
                                                f"{made['transformation']}) SHAPE_REPRESENTATION_RELATIONSHIP())")
                made["placed"] = self.add(f"CONTEXT_DEPENDENT_SHAPE_REPRESENTATION({made['relationship']},{made['shape']})")
        if how in ("mapped", "both"):
            made["map"] = self.add(f"REPRESENTATION_MAP({source},{child.shape})")
            made["mapped"] = self.add(f"MAPPED_ITEM('{name}',{made['map']},{target})")
            parent.items.append(made["mapped"])
        return made

    def colour(self, item: str, rgb=None, transparency: float | None = None, name: str = "", named: str | None = None,
               overrides: str | None = None, context=None, rendering: bool = False) -> str:
        """A styled item that gives item a surface colour: rgb, or one of the standard's named colours;
        with a transparency through a rendering style; overriding another styled item, in a context."""
        q = "'"
        if named is not None:
            colour = self.add(f"DRAUGHTING_PRE_DEFINED_COLOUR({q}{named}{q})")
        else:
            colour = self.add(f"COLOUR_RGB({q}{name}{q},{num(rgb[0])},{num(rgb[1])},{num(rgb[2])})")
        styles = []
        if not rendering:
            fill = self.add(f"FILL_AREA_STYLE('',({self.add(f'FILL_AREA_STYLE_COLOUR({q}{q},{colour})')}))")
            styles.append(self.add(f"SURFACE_STYLE_FILL_AREA({fill})"))
        if transparency is not None or rendering:
            see = f"({self.add(f'SURFACE_STYLE_TRANSPARENT({num(transparency)})')})" if transparency is not None else "()"
            styles.append(self.add(f"SURFACE_STYLE_RENDERING_WITH_PROPERTIES(.NORMAL_SHADING.,{colour},{see})"))
        side = self.add(f"SURFACE_SIDE_STYLE('',({','.join(styles)}))")
        assignment = self.add(f"PRESENTATION_STYLE_ASSIGNMENT(({self.add(f'SURFACE_STYLE_USAGE(.BOTH.,{side})')}))")
        if context is not None:
            styled = self.add(f"CONTEXT_DEPENDENT_OVER_RIDING_STYLED_ITEM('',({assignment}),{item},{overrides},({','.join(context)}))")
        elif overrides is not None:
            styled = self.add(f"OVER_RIDING_STYLED_ITEM('',({assignment}),{item},{overrides})")
        else:
            styled = self.add(f"STYLED_ITEM('',({assignment}),{item})")
        self.styled.append(styled)
        return styled

    def layer(self, name: str, items) -> str:
        return self.add(f"PRESENTATION_LAYER_ASSIGNMENT('{name}','',({','.join(items)}))")

    def hide(self, *items) -> str:
        return self.add(f"INVISIBILITY(({','.join(items)}))")

    def rename(self, ref: str, name: str) -> str:
        """The instance written as ref, with its name (its first value, empty so far) set."""
        at = int(ref[1:]) - 1
        assert "('')" in self.lines[at] or "(''," in self.lines[at]
        self.lines[at] = self.lines[at].replace("(''", f"('{name}'", 1)
        return ref

    def faces_of(self, solid: str) -> list[str]:
        """The faces of a solid made by solid(), in the order they were given."""
        shell = re.match(r"MANIFOLD_SOLID_BREP\('[^']*',(#\d+)\)", self.lines[int(solid[1:]) - 1]).group(1)
        return re.findall(r"#\d+", self.lines[int(shell[1:]) - 1])

    def text(self) -> bytes:
        """The whole file as it stands."""
        lines = list(self.lines)
        for at, (before, items, after) in self.open.items():
            lines[at] = before + ",".join(items) + after
        if self.styled:
            context = next(after[2:-1] for _, _, after in self.open.values()) if self.open else self.context("mm")
            lines.append(f"MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION('',({','.join(self.styled)}),{context})")
        body = "\n".join(f"#{i + 1}={line};" for i, line in enumerate(lines))
        return ("ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION((''),'2;1');\nFILE_NAME('test','',(''),(''),'','','');\n"
                "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n"
                + body + "\nENDSEC;\nEND-ISO-10303-21;\n").encode("ascii")

    def file(self, items, unit: str = "mm", kind: str = "ADVANCED_BREP_SHAPE_REPRESENTATION", places=None) -> bytes:
        """The whole file: the items in one representation, owned by a product. places: put that
        representation into the product's own at each of these origins instead (mapped items)."""
        context = self.context(unit)
        shape = self.add(f"{kind}('',({','.join(items)}),{context})")
        if places is not None:
            origin = self.placement()
            source = self.add(f"REPRESENTATION_MAP({origin},{shape})")
            mapped = [self.add(f"MAPPED_ITEM('',{source},{self.placement(p)})") for p in places]
            shape = self.add(f"SHAPE_REPRESENTATION('',({','.join(mapped)}),{context})")
        self.product(shape)
        return self.text()


def box(w: StepWriter, a: float, b: float, c: float, origin=(0.0, 0.0, 0.0)) -> str:
    ox, oy, oz = origin
    corners = [(ox + x, oy + y, oz + z) for x in (0, a) for y in (0, b) for z in (0, c)]
    v = [w.vertex(p) for p in corners]
    edges: dict = {}

    def edge(i, j):
        key = (min(i, j), max(i, j))
        if key not in edges:
            edges[key] = w.line(v[key[0]], v[key[1]], corners[key[0]], corners[key[1]])
        return edges[key], i < j

    faces = []
    for ring, normal, x in (((0, 1, 3, 2), (-1, 0, 0), (0, 1, 0)), ((4, 6, 7, 5), (1, 0, 0), (0, 1, 0)),
                            ((0, 4, 5, 1), (0, -1, 0), (1, 0, 0)), ((2, 3, 7, 6), (0, 1, 0), (1, 0, 0)),
                            ((0, 2, 6, 4), (0, 0, -1), (1, 0, 0)), ((1, 5, 7, 3), (0, 0, 1), (1, 0, 0))):
        plane = w.add(f"PLANE('',{w.placement(corners[ring[0]], normal, x)})")
        faces.append(w.face(plane, [[edge(i, j) for i, j in zip(ring, ring[1:] + ring[:1])]]))
    return w.solid(faces)


def cylinder(w: StepWriter, r: float, h: float, seam: bool = True, offset: float = 0.0, pieces: bool = False,
             origin=(0.0, 0.0, 0.0)) -> str:
    """seam: the side is one loop that runs up and down a seam (as most systems write it), or else
    two loops, the bottom and the top circle. offset: the side is given as a surface that far off a
    thinner cylinder. pieces: the two circles are given as composite curves."""
    ox, oy, oz = origin
    low, high = (ox + r, oy, oz), (ox + r, oy, oz + h)
    a, b = w.vertex(low), w.vertex(high)
    circle = w.arcs if pieces else w.circle
    bottom, top = circle(a, a, w.placement(origin), r), circle(b, b, w.placement((ox, oy, oz + h)), r)
    side = w.add(f"CYLINDRICAL_SURFACE('',{w.placement(origin)},{num(r - offset)})")
    if offset:
        side = w.add(f"OFFSET_SURFACE('',{side},{num(offset)},.F.)")
    if seam:
        line = w.line(a, b, low, high)
        wall = w.face(side, [[(bottom, True), (line, True), (top, False), (line, False)]])
    else:
        wall = w.face(side, [[(bottom, True)], [(top, False)]])
    floor = w.face(w.add(f"PLANE('',{w.placement(origin, (0, 0, -1))})"), [[(bottom, False)]])
    roof = w.face(w.add(f"PLANE('',{w.placement((ox, oy, oz + h))})"), [[(top, True)]])
    return w.solid([wall, floor, roof])


def sphere(w: StepWriter, r: float, origin=(0.0, 0.0, 0.0)) -> str:
    surface = w.add(f"SPHERICAL_SURFACE('',{w.placement(origin)},{num(r)})")
    return w.solid([w.face(surface, [], points=[w.vertex((origin[0], origin[1], origin[2] - r))])])


def cone(w: StepWriter, r: float, h: float, origin=(0.0, 0.0, 0.0), tip: str = "point") -> str:
    """A cone standing on its base, its side one face around the base circle up to the tip. tip: the
    tip is a bound of its own that is one point ("point"), is reached up a seam and straight back down
    it ("seam", as CAD kernels write it), or is not said at all ("bare")."""
    ox, oy, oz = origin
    a, top = w.vertex((ox + r, oy, oz)), w.vertex((ox, oy, oz + h))
    base = w.circle(a, a, w.placement(origin), r)
    side = w.add(f"CONICAL_SURFACE('',{w.placement((ox, oy, oz + h), (0, 0, -1))},0.,{num(math.atan2(r, h))})")
    # seen from outside the base circle runs clockwise about the cone's own axis, which points down
    if tip == "seam":
        up = w.line(a, top, (ox + r, oy, oz), (ox, oy, oz + h))
        wall = w.face(side, [[(base, True), (up, True), (up, False)]])
    else:
        wall = w.face(side, [[(base, True)]], points=[top] if tip == "point" else [])
    floor = w.face(w.add(f"PLANE('',{w.placement(origin, (0, 0, -1))})"), [[(base, False)]])
    return w.solid([wall, floor])


def bicone(w: StepWriter, r: float, low: float, high: float, origin=(0.0, 0.0, 0.0), both: bool = True) -> str:
    """Two cones base to base, their tips low below and high above the origin: one surface, a bent
    line turned about the axis, that shrinks to a point at either end. Each half is a face around
    the middle circle, and nothing but the way that circle runs says which tip the face goes to.
    both: the two cones, or else the lower one alone, closed by a disc."""
    ox, oy, oz = origin
    a = w.vertex((ox + r, oy, oz))
    middle = w.circle(a, a, w.placement(origin), r)
    points = ",".join(w.point(p) for p in ((ox, oy, oz - low), (ox + r, oy, oz), (ox, oy, oz + high)))
    bent = w.add(f"B_SPLINE_CURVE_WITH_KNOTS('',1,({points}),.UNSPECIFIED.,.F.,.F.,(2,1,2),(0.,1.,2.),.UNSPECIFIED.)")
    axis = w.add(f"AXIS1_PLACEMENT('',{w.point(origin)},{w.direction((0, 0, 1))})")
    surface = w.add(f"SURFACE_OF_REVOLUTION('',{bent},{axis})")
    lower = w.face(surface, [[(middle, False)]])
    if both:
        return w.solid([w.face(surface, [[(middle, True)]]), lower])
    return w.solid([lower, w.face(w.add(f"PLANE('',{w.placement(origin)})"), [[(middle, True)]])])


def windowed_torus(w: StepWriter, major: float, minor: float, u1: float, u2: float, reach: float, other_way: bool = False) -> str:
    """A torus with a pocket cut into its outside, between the angles u1 and u2 about the axis:
    everything there that lies further from the axis than the two circles the tube angle reach
    above and below the middle. The torus face is the whole torus less a hole that sits on its seam
    (the outer middle circle): one loop, along both seams there and back and around the hole. The
    seams can be walked either way round: as most systems write it, or other_way, when the hole's
    edges lie outside the rectangle the seams make in the torus's own parameters.

    The pocket is flat sides at u1 and u2 and a piece of a cylinder; windowed_torus_volume() has
    its formula."""
    c, s = math.cos(reach), math.sin(reach)
    far, high = major + minor * c, minor * s

    def at(u, radius, z):
        return (radius * math.cos(u), radius * math.sin(u), z)

    x = w.vertex((major + minor, 0, 0))
    p1, p2 = w.vertex(at(u1, major + minor, 0)), w.vertex(at(u2, major + minor, 0))
    low1, top1, low2, top2 = (w.vertex(at(u, far, z)) for u in (u1, u2) for z in (-high, high))
    middle = w.placement()
    eq1 = w.circle(x, p1, middle, major + minor)
    eq2 = w.circle(p2, x, middle, major + minor)
    tube = w.circle(x, x, w.placement((major, 0, 0), (0, -1, 0)), minor)

    def across(u):  # the tube's own circle at the angle u, running upward on the outside
        return w.placement(at(u, major, 0), (math.sin(u), -math.cos(u), 0), (math.cos(u), math.sin(u), 0))

    t1a, t1b = w.circle(low1, p1, across(u1), minor), w.circle(p1, top1, across(u1), minor)
    t2a, t2b = w.circle(low2, p2, across(u2), minor), w.circle(p2, top2, across(u2), minor)
    a_top = w.circle(top1, top2, w.placement((0, 0, high)), far)
    a_low = w.circle(low1, low2, w.placement((0, 0, -high)), far)
    l1, l2 = w.line(low1, top1, at(u1, far, -high), at(u1, far, high)), w.line(low2, top2, at(u2, far, -high), at(u2, far, high))
    upper = [(eq1, True), (t1b, True), (a_top, True), (t2b, False), (eq2, True)]      # along the seam, around the hole's upper half
    lower = [(eq2, False), (t2a, False), (a_low, False), (t1a, True), (eq1, False)]   # back along it, around the lower half
    loop = [(tube, True), *upper, (tube, False), *lower] if other_way else [*upper, (tube, True), *lower, (tube, False)]
    skin = w.face(w.add(f"TOROIDAL_SURFACE('',{middle},{num(major)},{num(minor)})"), [loop])
    back = w.face(w.add(f"CYLINDRICAL_SURFACE('',{middle},{num(far)})"), [[(a_low, True), (l2, True), (a_top, False), (l1, False)]])
    side1 = w.face(w.add(f"PLANE('',{w.placement(at(u1, major, 0), (-math.sin(u1), math.cos(u1), 0), (math.cos(u1), math.sin(u1), 0))})"),
                   [[(l1, True), (t1b, False), (t1a, False)]])
    side2 = w.face(w.add(f"PLANE('',{w.placement(at(u2, major, 0), (math.sin(u2), -math.cos(u2), 0), (math.cos(u2), math.sin(u2), 0))})"),
                   [[(l2, False), (t2a, True), (t2b, True)]])
    return w.solid([skin, back, side1, side2])


def windowed_torus_volume(major: float, minor: float, u1: float, u2: float, reach: float) -> float:
    """The torus less its pocket. By Pappus the pocket is the angle it spans, times the piece of the
    tube's disc beyond the chord (r^2 (b - sin b cos b)), times how far that piece's middle is from
    the axis (R + 4 r sin^3 b / (3 (2 b - sin 2 b)))."""
    piece = minor * minor * (reach - math.sin(reach) * math.cos(reach))
    out = major + 4 * minor * math.sin(reach) ** 3 / (3 * (2 * reach - math.sin(2 * reach)))
    return 2 * math.pi ** 2 * major * minor * minor - (u2 - u1) * out * piece


def half_ring(w: StepWriter, major: float, minor: float, origin=(0.0, 0.0, 0.0)) -> str:
    """The outer half of a ring: what of a torus lies further from its axis than the middle of its
    tube, closed by a cylinder. The torus face is a band between two circles with no seam, and only
    the way the circles run says that it is the outer half and not the inner one. By Pappus its
    volume is pi^2 r^2 R + 4/3 pi r^3 (the inner half: minus)."""
    ox, oy, oz = origin
    top, bottom = w.vertex((ox + major, oy, oz + minor)), w.vertex((ox + major, oy, oz - minor))
    c_top = w.circle(top, top, w.placement((ox, oy, oz + minor)), major)
    c_bottom = w.circle(bottom, bottom, w.placement((ox, oy, oz - minor)), major)
    band = w.face(w.add(f"TOROIDAL_SURFACE('',{w.placement(origin)},{num(major)},{num(minor)})"), [[(c_bottom, True)], [(c_top, False)]])
    # the cylinder's own normal looks away from the axis, into the solid: the face looks the other way
    inside = w.face(w.add(f"CYLINDRICAL_SURFACE('',{w.placement(origin)},{num(major)})"), [[(c_bottom, False)], [(c_top, True)]], same=False)
    return w.solid([band, inside])


def torus(w: StepWriter, major: float, minor: float, origin=(0.0, 0.0, 0.0)) -> str:
    ox, oy, oz = origin
    a = w.vertex((ox + major + minor, oy, oz))
    around = w.circle(a, a, w.placement(origin), major + minor)
    tube = w.circle(a, a, w.placement((ox + major, oy, oz), (0, -1, 0)), minor)
    surface = w.add(f"TOROIDAL_SURFACE('',{w.placement(origin)},{num(major)},{num(minor)})")
    return w.solid([w.face(surface, [[(around, True), (tube, True), (around, False), (tube, False)]])])


def bump(w: StepWriter, height: float, lift: float = 0.0, shift: float = 0.0) -> str:
    """A unit square sheet that rises to a bump in the middle: one B-spline surface, straight edges.
    lift: the surface floats that far above its own edges, shift: and lies that far to one side of
    them (files are only so exact)."""
    grid = [[w.point((i / 2 + shift, j / 2, lift + (height if i == j == 1 else 0.0))) for j in range(3)] for i in range(3)]
    rows = ",".join("(" + ",".join(row) + ")" for row in grid)
    surface = w.add(f"B_SPLINE_SURFACE_WITH_KNOTS('',2,2,({rows}),.UNSPECIFIED.,.F.,.F.,.F.,(3,3),(3,3),(0.,1.),(0.,1.),.UNSPECIFIED.)")
    corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    v = [w.vertex(p) for p in corners]
    ring = [(w.line(v[i], v[(i + 1) % 4], corners[i], corners[(i + 1) % 4]), True) for i in range(4)]
    return w.sheet([w.face(surface, [ring])])


def ball_less_cap(w: StepWriter, r: float, latitude: float, record: str = "right") -> str:
    """A ball with a cap cut off by a plane at a latitude. The sphere's face runs round the cut
    circle, down the seam to the south pole and straight back up, as CAD kernels write it.

    record: "right"; "turned": the face is said to look the other way than its sphere while its
    loop runs as before, which puts the face on the other side of the loop (the cap) though its
    seam lies below; "inside out": said to look the other way and its loop walked the other way
    too, the same part of the sphere looking in; "cap": the cap that was cut off, its face's loop
    the circle alone."""
    z, rim = r * math.sin(latitude), r * math.cos(latitude)
    corner, south = w.vertex((rim, 0, z)), w.vertex((0, 0, -r))
    around = w.circle(corner, corner, w.placement((0, 0, z)), rim)
    seam = w.circle(south, corner, w.placement((0, 0, 0), (0, -1, 0), (1, 0, 0)), r)
    surface = w.add(f"SPHERICAL_SURFACE('',{w.placement()},{num(r)})")
    if record == "cap":
        round_ = w.face(surface, [[(around, True)]])
        flat = w.face(w.add(f"PLANE('',{w.placement((0, 0, z), (0, 0, -1))})"), [[(around, False)]])
        return w.solid([round_, flat])
    if record == "turned":
        round_ = w.face(surface, [[(around, False), (seam, False), (seam, True)]], same=False)
    elif record == "inside out":
        round_ = w.face(surface, [[(seam, False), (seam, True), (around, True)]], same=False)
    else:
        round_ = w.face(surface, [[(around, False), (seam, False), (seam, True)]])
    return w.solid([round_, w.face(w.add(f"PLANE('',{w.placement((0, 0, z))})"), [[(around, True)]])])


def torn_sheet(w: StepWriter, step: float) -> str:
    """A unit square sheet whose surface is torn: it steps up along the line x = 0.5 (a B-spline
    surface of degree 1 whose middle knot counts twice, so its two halves need not meet), under an
    outline that goes from one level to the other as if nothing were there."""
    grid = [[w.point((x, y, z)) for y in (0.0, 1.0)] for x, z in ((0.0, 0.0), (0.5, 0.0), (0.5, step), (1.0, step))]
    rows = ",".join("(" + ",".join(row) + ")" for row in grid)
    surface = w.add(f"B_SPLINE_SURFACE_WITH_KNOTS('',1,1,({rows}),.UNSPECIFIED.,.F.,.F.,.F.,(2,2,2),(2,2),(0.,0.5,1.),(0.,1.),.UNSPECIFIED.)")
    corners = [(0, 0, 0), (1, 0, step), (1, 1, step), (0, 1, 0)]
    v = [w.vertex(p) for p in corners]
    ring = [(w.line(v[i], v[(i + 1) % 4], corners[i], corners[(i + 1) % 4]), True) for i in range(4)]
    return w.sheet([w.face(surface, [ring])])


def half_cone(w: StepWriter, r: float, h: float, side: int = 1) -> str:
    """Half of a cone standing on its base, cut through its axis (side: the half where y is positive,
    or -1 for the other): its curved face runs over the tip, where its two straight edges meet half
    a turn apart."""
    a, b, tip = w.vertex((r, 0, 0)), w.vertex((-r, 0, 0)), w.vertex((0, 0, h))
    arc = w.circle(a, b, w.placement(), r) if side > 0 else w.circle(b, a, w.placement(), r)
    up_a, up_b, across = w.line(a, tip, (r, 0, 0), (0, 0, h)), w.line(b, tip, (-r, 0, 0), (0, 0, h)), w.line(a, b, (r, 0, 0), (-r, 0, 0))
    cone_surface = w.add(f"CONICAL_SURFACE('',{w.placement((0, 0, h), (0, 0, -1))},0.,{num(math.atan2(r, h))})")
    floor = w.add(f"PLANE('',{w.placement((0, 0, 0), (0, 0, -1))})")
    cut = w.add(f"PLANE('',{w.placement((0, 0, 0), (0, -side, 0))})")
    if side > 0:
        loops = ([(arc, True), (up_b, True), (up_a, False)], [(arc, False), (across, True)], [(up_a, True), (up_b, False), (across, False)])
    else:
        loops = ([(arc, True), (up_a, True), (up_b, False)], [(arc, False), (across, False)], [(up_b, True), (up_a, False), (across, True)])
    return w.solid([w.face(surface, [loop]) for surface, loop in zip((cone_surface, floor, cut), loops)])


def bullnose(w: StepWriter, big: float, small: float, height: float) -> str:
    """A round post whose top edge is rounded over: the rounding is a band of a torus between two
    circles, with no seam."""
    top, rim, foot = w.vertex((big, 0, small)), w.vertex((big + small, 0, 0)), w.vertex((big + small, 0, -height))
    c_top = w.circle(top, top, w.placement((0, 0, small)), big)
    c_rim = w.circle(rim, rim, w.placement(), big + small)
    c_foot = w.circle(foot, foot, w.placement((0, 0, -height)), big + small)
    faces = [
        w.face(w.add(f"PLANE('',{w.placement((0, 0, small))})"), [[(c_top, True)]]),
        w.face(w.add(f"TOROIDAL_SURFACE('',{w.placement()},{num(big)},{num(small)})"), [[(c_rim, True)], [(c_top, False)]]),
        w.face(w.add(f"CYLINDRICAL_SURFACE('',{w.placement()},{num(big + small)})"), [[(c_foot, True)], [(c_rim, False)]]),
        w.face(w.add(f"PLANE('',{w.placement((0, 0, -height), (0, 0, -1))})"), [[(c_foot, False)]]),
    ]
    return w.solid(faces)


BOX_FACES = (((0, 1, 3, 2), (-1, 0, 0)), ((4, 6, 7, 5), (1, 0, 0)), ((0, 4, 5, 1), (0, -1, 0)), ((2, 3, 7, 6), (0, 1, 0)),
             ((0, 2, 6, 4), (0, 0, -1)), ((1, 5, 7, 3), (0, 0, 1)))


def tessellated_box(w: StepWriter, a: float, b: float, c: float) -> str:
    """A box the file holds as triangles (AP242 tessellated geometry): strips, a fan and plain
    triangles, one face wound backwards with only its normal to say which way it faces."""
    corners = [(x, y, z) for x in (0, a) for y in (0, b) for z in (0, c)]
    coords = w.add("COORDINATES_LIST('',8,(" + ",".join("(" + ",".join(num(v) for v in p) + ")" for p in corners) + "))")
    faces = []
    for k, (ring, normal) in enumerate(BOX_FACES):
        points = ",".join(str(i + 1) for i in ring)
        facing = "((" + ",".join(num(v) for v in normal) + "))"
        if k < 3:
            faces.append(w.add(f"COMPLEX_TRIANGULATED_FACE('',{coords},4,{facing},$,({points}),((1,2,4,3)),())"))
        elif k == 3:
            faces.append(w.add(f"COMPLEX_TRIANGULATED_FACE('',{coords},4,{facing},$,({points}),(),((1,2,3,4)))"))
        elif k == 4:
            faces.append(w.add(f"TRIANGULATED_FACE('',{coords},4,{facing},$,({points}),((1,2,3),(1,3,4)))"))
        else:
            faces.append(w.add(f"TRIANGULATED_FACE('',{coords},4,{facing},$,({points}),((3,2,1),(4,3,1)))"))
    return w.add(f"TESSELLATED_SOLID('',({','.join(faces)}),$)")


def faceted_box(w: StepWriter, a: float, b: float, c: float) -> str:
    """A box as a faceted solid: flat faces whose bounds are lists of corner points."""
    points = [w.point((x, y, z)) for x in (0, a) for y in (0, b) for z in (0, c)]
    corners = [(x, y, z) for x in (0, a) for y in (0, b) for z in (0, c)]
    faces = []
    for ring, normal in BOX_FACES:
        x = (0, 1, 0) if normal[0] else (1, 0, 0)
        plane = w.add(f"PLANE('',{w.placement(corners[ring[0]], normal, x)})")
        loop = w.add(f"POLY_LOOP('',({','.join(points[i] for i in ring)}))")
        bound = w.add(f"FACE_OUTER_BOUND('',{loop},.T.)")
        faces.append(w.add(f"FACE_SURFACE('',({bound}),{plane},.T.)"))
    return w.add(f"FACETED_BREP('',{w.add('CLOSED_SHELL(' + chr(39) * 2 + ',(' + ','.join(faces) + '))')})")


def cut_cone(w: StepWriter, r: float, h: float, d: float, how: str = "plain") -> str:
    """A cone standing on its base with everything beyond the plane x = d cut away: the cut meets
    the cone in a hyperbola."""
    s = math.sqrt(r * r - d * d)
    a, b, tip = w.vertex((d, -s, 0)), w.vertex((d, s, 0)), w.vertex((0, 0, h))
    arc = w.circle(b, a, w.placement(), r)  # the long way round, from b to a
    chord = w.line(a, b, (d, -s, 0), (d, s, 0))
    curve = w.add(f"HYPERBOLA('',{w.placement((d, 0, h), (1, 0, 0), (0, 0, -1))},{num(h * d / r)},{num(d)})")
    reach = math.acosh(r / d)
    brow = w.edge(a, b, curve, how, -reach, reach)
    side = w.add(f"CONICAL_SURFACE('',{w.placement((0, 0, h), (0, 0, -1))},0.,{num(math.atan2(r, h))})")
    wall = w.face(side, [[(arc, True), (brow, True)]], points=[tip])
    floor = w.face(w.add(f"PLANE('',{w.placement((0, 0, 0), (0, 0, -1))})"), [[(chord, False), (arc, False)]])
    cut = w.face(w.add(f"PLANE('',{w.placement((d, 0, 0), (1, 0, 0), (0, 1, 0))})"), [[(chord, True), (brow, False)]])
    return w.solid([wall, floor, cut])


def cut_cone_volume(r: float, h: float, d: float) -> float:
    s = math.sqrt(r * r - d * d)
    gone = h / r * (r ** 3 / 3 * math.acos(d / r) - 2 / 3 * d * r * s + d ** 3 / 3 * math.log((r + s) / d))
    return math.pi * r * r * h / 3 - gone


def parabola_prism(w: StepWriter, f: float, c: float, t: float, how: str = "plain") -> str:
    """The piece between the parabola y^2 = 4 f x and the line x = c, t thick: its curved side is the
    parabola swept straight up. Its volume is Archimedes': two thirds of the box around it."""
    y = 2 * math.sqrt(f * c)
    reach = math.sqrt(c / f)
    a0, b0, a1, b1 = w.vertex((c, -y, 0)), w.vertex((c, y, 0)), w.vertex((c, -y, t)), w.vertex((c, y, t))
    low = w.add(f"PARABOLA('',{w.placement()},{num(f)})")
    high = w.add(f"PARABOLA('',{w.placement((0, 0, t))},{num(f)})")
    par0, par1 = w.edge(a0, b0, low, how, -reach, reach), w.edge(a1, b1, high, how, -reach, reach)
    line0, line1 = w.line(a0, b0, (c, -y, 0), (c, y, 0)), w.line(a1, b1, (c, -y, t), (c, y, t))
    up_a, up_b = w.line(a0, a1, (c, -y, 0), (c, -y, t)), w.line(b0, b1, (c, y, 0), (c, y, t))
    vector = w.add(f"VECTOR('',{w.direction((0, 0, 1))},1.)")
    swept = w.add(f"SURFACE_OF_LINEAR_EXTRUSION('',{low},{vector})")
    bottom = w.face(w.add(f"PLANE('',{w.placement((0, 0, 0), (0, 0, -1))})"), [[(par0, True), (line0, False)]])
    top = w.face(w.add(f"PLANE('',{w.placement((0, 0, t))})"), [[(line1, True), (par1, False)]])
    flat = w.face(w.add(f"PLANE('',{w.placement((c, 0, 0), (1, 0, 0), (0, 1, 0))})"),
                  [[(line0, True), (up_b, True), (line1, False), (up_a, False)]])
    curved = w.face(swept, [[(par1, True), (up_b, False), (par0, False), (up_a, True)]], same=False)
    return w.solid([bottom, top, flat, curved])


def pitted_cylinder(w: StepWriter, r: float, h: float, pit: float, depth: float) -> str:
    """A cylinder with a cone-shaped pit in its top, written as a CAD kernel writes a cone's tip: one
    loop around the rim, down a seam to the tip and straight back up it. The cone faces into the pit,
    so the face looks the other way than its surface."""
    a, b, c, tip = w.vertex((r, 0, 0)), w.vertex((r, 0, h)), w.vertex((pit, 0, h)), w.vertex((0, 0, h - depth))
    bottom, top = w.circle(a, a, w.placement(), r), w.circle(b, b, w.placement((0, 0, h)), r)
    rim = w.circle(c, c, w.placement((0, 0, h)), pit)
    seam, dive = w.line(a, b, (r, 0, 0), (r, 0, h)), w.line(c, tip, (pit, 0, h), (0, 0, h - depth))
    side = w.add(f"CYLINDRICAL_SURFACE('',{w.placement()},{num(r)})")
    cone_ = w.add(f"CONICAL_SURFACE('',{w.placement((0, 0, h - depth))},0.,{num(math.atan2(pit, depth))})")
    wall = w.face(side, [[(bottom, True), (seam, True), (top, False), (seam, False)]])
    floor = w.face(w.add(f"PLANE('',{w.placement((0, 0, 0), (0, 0, -1))})"), [[(bottom, False)]])
    roof = w.face(w.add(f"PLANE('',{w.placement((0, 0, h))})"), [[(top, True)], [(rim, False)]])
    hollow = w.face(cone_, [[(rim, True), (dive, True), (dive, False)]], same=False)
    return w.solid([wall, floor, roof, hollow])


def paraboloid(w: StepWriter, f: float, r: float, axis=(0, 0, 1)) -> str:
    """A bowl: the parabola z = x^2 / (4 f) turned about its own axis, closed by a lid at the rim.
    Half of the cylinder around it."""
    h = r * r / (4 * f)
    c, tip = w.vertex((r, 0, h)), w.vertex((0, 0, 0))
    rim = w.circle(c, c, w.placement((0, 0, h)), r)
    curve = w.add(f"PARABOLA('',{w.placement((0, 0, 0), (0, 1, 0), (0, 0, 1))},{num(f)})")
    axis = w.add(f"AXIS1_PLACEMENT('',{w.point((0, 0, 0))},{w.direction(axis)})")
    bowl = w.face(w.add(f"SURFACE_OF_REVOLUTION('',{curve},{axis})"), [[(rim, False)]], points=[tip])
    lid = w.face(w.add(f"PLANE('',{w.placement((0, 0, h))})"), [[(rim, True)]])
    return w.solid([bowl, lid])


def turned_spline(w: StepWriter, profile, unit_knots: bool = True) -> str:
    """A vase: a cubic spline of one piece, given by its four control points (distance from the z
    axis, height), turned about the z axis and closed by a disc at either end. The side is one loop
    that runs up and down a seam, as CAD kernels write it."""
    q = "''"
    pts = [(r, 0.0, z) for r, z in profile]
    lo, hi = w.vertex(pts[0]), w.vertex(pts[-1])
    bottom = w.circle(lo, lo, w.placement((0, 0, pts[0][2])), pts[0][0])
    top = w.circle(hi, hi, w.placement((0, 0, pts[-1][2])), pts[-1][0])
    curve = w.add(f"B_SPLINE_CURVE_WITH_KNOTS({q},3,({','.join(w.point(p) for p in pts)}),.UNSPECIFIED.,.F.,.F.,(4,4),"
                  "(0.,1.),.PIECEWISE_BEZIER_KNOTS.)")
    seam = w.add(f"EDGE_CURVE({q},{lo},{hi},{curve},.T.)")
    axis = w.add(f"AXIS1_PLACEMENT({q},{w.point((0, 0, 0))},{w.direction((0, 0, 1))})")
    wall = w.face(w.add(f"SURFACE_OF_REVOLUTION({q},{curve},{axis})"), [[(bottom, True), (seam, True), (top, False), (seam, False)]])
    floor = w.face(w.add(f"PLANE('',{w.placement((0, 0, pts[0][2]), (0, 0, -1))})"), [[(bottom, False)]])
    roof = w.face(w.add(f"PLANE('',{w.placement((0, 0, pts[-1][2]))})"), [[(top, True)]])
    return w.solid([wall, floor, roof])


def turned_spline_volume(profile) -> float:
    """pi times the integral of (distance from the axis) squared along the height: both are cubics in
    the spline's parameter, so the integral is of a polynomial and exact."""
    weights = ((1, -3, 3, -1), (0, 3, -6, 3), (0, 0, 3, -3), (0, 0, 0, 1))  # the four cubic Bernstein polynomials, lowest power first
    r = [sum(p[0] * b[k] for p, b in zip(profile, weights)) for k in range(4)]
    z = [sum(p[1] * b[k] for p, b in zip(profile, weights)) for k in range(4)]
    total = 0.0
    for i in range(4):
        for j in range(4):
            for k in range(1, 4):  # r_i t^i * r_j t^j * k z_k t^(k-1), from 0 to 1
                total += r[i] * r[j] * k * z[k] / (i + j + k)
    return math.pi * total


def hyperboloid(w: StepWriter, a: float, b: float, h: float) -> str:
    """A cooling tower: the hyperbola x = a cosh t, z = b sinh t turned about the z axis, between
    z = -h and z = h. Its volume is pi a^2 2 h (1 + h^2 / (3 b^2))."""
    r = a * math.sqrt(1 + h * h / (b * b))
    lo, hi = w.vertex((r, 0, -h)), w.vertex((r, 0, h))
    bottom, top = w.circle(lo, lo, w.placement((0, 0, -h)), r), w.circle(hi, hi, w.placement((0, 0, h)), r)
    curve = w.add(f"HYPERBOLA('',{w.placement((0, 0, 0), (0, -1, 0), (1, 0, 0))},{num(a)},{num(b)})")
    axis = w.add(f"AXIS1_PLACEMENT('',{w.point((0, 0, 0))},{w.direction((0, 0, 1))})")
    wall = w.face(w.add(f"SURFACE_OF_REVOLUTION('',{curve},{axis})"), [[(bottom, True)], [(top, False)]])
    floor = w.face(w.add(f"PLANE('',{w.placement((0, 0, -h), (0, 0, -1))})"), [[(bottom, False)]])
    roof = w.face(w.add(f"PLANE('',{w.placement((0, 0, h))})"), [[(top, True)]])
    return w.solid([wall, floor, roof])

