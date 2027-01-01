"""STEP (ISO 10303-21, the AP203, AP214 and AP242 schemas) -> Scene: the solids and surface models
of a CAD file, as triangle meshes.

A STEP solid is a boundary representation: shells of faces, each face a piece of a surface cut
out by loops of edges, each edge a piece of a curve between two points. This follows that chain
(step21.py reads the text, stepgeom.py holds the curves and surfaces, stepmesh.py makes the
triangles). Written from the standard's own definitions and the CAx-IF recommended practices.

An assembly comes out as the file has it: a node for each product at the top, under it a node for
every use of a part (a usage occurrence whose two representations are tied by a transformation,
or a mapped item), with the use's placement kept on the node, and so on down; a product or use
that holds one solid is that solid's node. A solid is made into triangles once however often it
is used, and every use shows the one mesh. Nodes are named by the product (its name, else its id),
meshes by the solid, else by the product. The surface colours of solids, of single faces and of
single uses become materials (see-through ones with their opacity); a colour this reader cannot
follow is left out, never a reason to refuse the file. Solids, surface models and uses the file
marks invisible are left out. Curves and points without surfaces (wireframe) are left out; so are
surface models that stand beside a solid, in the same part or as products of their own at the top
of the file (construction geometry). A part of an assembly that has only surface models is read
as open meshes, and so is a file that has nothing else.

Triangles follow the true surfaces as closely as the detail asked for: "coarse", "normal" or
"fine" (the same levels, and about the same closeness, as Latheport's CAD settings), measured
against each solid's own size, so a small part of a large assembly is as round as it would be in
a file of its own. Lengths come out in the scene's meters whatever the units of the file's
representations. An entity of a shape that this reader doesn't know is refused by name, never
skipped.
"""

from __future__ import annotations

import os

import numpy as np

from . import step21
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
from .step21 import Ref, Typed, text
from .stepgeom import (
    BSplineCurve,
    BSplineSurface,
    Composite,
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
    frame,
    implied_knots,
    unit,
)
from .stepmesh import Mesher

# the detail setting: (largest triangle as a share of the part's size, least segments per circle)
DETAIL = {"coarse": (20, 12), "normal": (50, 24), "fine": (150, 48)}
# How far a triangle may stand off the true surface, as a share of the part's size. gmsh at the same
# detail comes this close on a part's largest curves at "fine" and nowhere near it at the other two:
# "normal" is what keeps every part's volume within 0.1%, "coarse" what keeps it within 0.1% or as
# close as gmsh's coarse on each of the parts this was measured on.
GAP = {"coarse": 1 / 4000, "normal": 1 / 10000, "fine": 1 / 45000}
MAX_POINTS = 30_000_000     # mesh points one file may make
MAX_TRIANGLES = 30_000_000
MAX_DEPTH = 32              # assemblies inside assemblies, curves that stand for other curves

_PREFIX = {"EXA": 1e18, "PETA": 1e15, "TERA": 1e12, "GIGA": 1e9, "MEGA": 1e6, "KILO": 1e3, "HECTO": 1e2, "DECA": 1e1,
           "DECI": 1e-1, "CENTI": 1e-2, "MILLI": 1e-3, "MICRO": 1e-6, "NANO": 1e-9, "PICO": 1e-12, "FEMTO": 1e-15, "ATTO": 1e-18}
_SOLIDS = ("MANIFOLD_SOLID_BREP", "BREP_WITH_VOIDS", "FACETED_BREP", "TESSELLATED_SOLID", "SHELL_BASED_SURFACE_MODEL",
           "TESSELLATED_SHELL")  # what a file may hold as its shape: the first kind found here is the one read
_TRIANGLES = ("TESSELLATED_SOLID", "TESSELLATED_SHELL")
# shapes a representation can hold that this reader has no triangles for
_UNREAD = ("CSG_SOLID", "BOOLEAN_RESULT", "EXTRUDED_AREA_SOLID", "REVOLVED_AREA_SOLID", "SWEPT_DISK_SOLID",
           "SOLID_REPLICA", "BLOCK", "SPHERE", "TORUS", "RIGHT_CIRCULAR_CYLINDER", "RIGHT_CIRCULAR_CONE", "HALF_SPACE_SOLID",
           "FACE_BASED_SURFACE_MODEL", "EXTRUDED_FACE_SOLID", "REVOLVED_FACE_SOLID")
# curves and points without surfaces: nothing to make triangles from, so left out
_WIRES = ("GEOMETRIC_CURVE_SET", "GEOMETRIC_SET", "EDGE_BASED_WIREFRAME_MODEL", "SHELL_BASED_WIREFRAME_MODEL")
_STYLED = ("STYLED_ITEM", "OVER_RIDING_STYLED_ITEM", "CONTEXT_DEPENDENT_OVER_RIDING_STYLED_ITEM")
_COLOURS = {"red": (1.0, 0.0, 0.0), "green": (0.0, 1.0, 0.0), "blue": (0.0, 0.0, 1.0), "yellow": (1.0, 1.0, 0.0),
            "magenta": (1.0, 0.0, 1.0), "cyan": (0.0, 1.0, 1.0), "black": (0.0, 0.0, 0.0), "white": (1.0, 1.0, 1.0)}
_IMPLIED = {"QUASI_UNIFORM": "QUASI", "BEZIER": "BEZIER", "UNIFORM": "UNIFORM"}
_UP = np.array([[1.0, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])  # CAD's Z up -> the scene's Y up


def _unread(name: str) -> MeshportError:
    return MeshportError(f"This STEP file uses {name or 'an entity'}, which meshport can't read yet")


def _is_spline(name: str, family: str) -> bool:
    return name in ("B_SPLINE_" + family, f"B_SPLINE_{family}_WITH_KNOTS") or (
        name.endswith("_" + family) and name[:-len(family) - 1] in _IMPLIED)


def read(data: bytes, base_dir: str | os.PathLike | None = None, detail: str = "normal") -> Scene:
    if detail not in DETAIL:
        raise MeshportError(f"Detail is one of {', '.join(DETAIL)}, not {detail!r}")
    try:
        with np.errstate(all="ignore"):
            return _Reader(data, detail).scene()
    except DAMAGED as e:
        raise MeshportError(f"This STEP file is damaged ({type(e).__name__}: {e})") from e


class _Use:
    """One use of a part in an assembly: the group of representations that is put (child), where it is
    put in the one that holds it (matrix, in millimetres), and the instances of the file that stand
    for this use (its relationship, usage occurrence and that one's shape, or its mapped item)."""
    __slots__ = ("child", "ids", "matrix")

    def __init__(self, child: int, matrix: np.ndarray, ids: set):
        self.child, self.matrix, self.ids = child, matrix, ids


class _Body:
    """One solid or surface model as triangles: its mesh, and for each material slot of the mesh what
    gives it its colour, as (a styled item or None, the item that one is on)."""
    __slots__ = ("keys", "mesh")

    def __init__(self, mesh: Mesh, keys: list):
        self.mesh, self.keys = mesh, keys


class _Reader:
    def __init__(self, data: bytes, detail: str):
        self.f = step21.File(data)
        self.share, self.steps = DETAIL[detail]
        self.gap = GAP[detail]
        self.cache: dict = {}
        self.angle = 1.0
        self.made: dict = {}     # solid -> its _Body, or None when it has no triangles
        self.count = 0           # solids named by their number so far
        self.budget = Budget(MAX_POINTS, f"This STEP file makes too much geometry (over {MAX_POINTS:,} points); it may be "
                                         "damaged or made to stall the reader")

    # ---- values

    def _point(self, ref) -> np.ndarray:
        got = self.cache.get(ref)
        if got is None:
            inst = self.f[ref]
            if inst.name != "CARTESIAN_POINT":
                raise _unread(inst.name)
            got = np.array(inst.args[1], np.float64)
            if got.shape != (3,) or not np.isfinite(got).all():
                raise ValueError(f"#{ref} is not a point in space")
            self.cache[ref] = got
        return got

    def _direction(self, ref) -> np.ndarray | None:
        if ref is None:
            return None
        inst = self.f[ref]
        if inst.name != "DIRECTION":
            raise _unread(inst.name)
        got = np.array(inst.args[1], np.float64)
        if got.shape != (3,):
            raise ValueError(f"#{ref} is not a direction in space")
        return got

    def _placement(self, ref):
        inst = self.f[ref]
        if inst.name != "AXIS2_PLACEMENT_3D":
            raise _unread(inst.name)
        return frame(self._point(inst.args[1]), self._direction(inst.args[2]), self._direction(inst.args[3]))

    def _matrix(self, ref, scale: float) -> np.ndarray:
        o, x, y, z = self._placement(ref)
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, o * scale
        return m

    def _operator(self, ref, scale: float) -> np.ndarray:
        """The matrix of a CARTESIAN_TRANSFORMATION_OPERATOR_3D: a turn, an even scaling and a shift, and
        a mirroring when its second axis points against the one its other two give. The axes are
        made square as the standard does it: the third as given, the first as near its own as a right
        angle to the third allows, the second on the side of its own."""
        a = self.f[ref].args
        if len(a) < 7:
            raise ValueError(f"#{ref} is not a transformation in space")
        first, second, origin, size, third = a[-5:]
        z = unit(self._direction(third)) if third is not None else np.array([0.0, 0.0, 1.0])
        x = self._direction(first)
        if x is None:
            x = np.array([0.0, 1.0, 0.0]) if abs(z[0]) > 1 - 1e-12 else np.array([1.0, 0.0, 0.0])
        x = unit(x - (x @ z) * z)
        y = self._direction(second)
        y = np.cross(z, x) if y is None else unit(y - (y @ z) * z - (y @ x) * x)
        size = 1.0 if size is None else float(size)
        if not (size > 0 and np.isfinite(size)):
            raise ValueError(f"#{ref} scales a part by {size:g}")
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x * size, y * size, z * size, self._point(origin) * scale
        return m

    def _vector(self, ref) -> np.ndarray:
        inst = self.f[ref]
        if inst.name != "VECTOR":
            raise _unread(inst.name)
        return self._direction(inst.args[1]) * float(inst.args[2])

    def _kind(self, inst, family: str) -> str:
        """The entity name of a simple instance, or of a complex B-spline's own kind."""
        if inst.name:
            return inst.name
        for name in inst.parts:
            if _is_spline(name, family):
                return name
        for name in inst.parts:
            if name.endswith(family) and name not in (family, "BOUNDED_" + family):
                return name
        raise _unread(" + ".join(inst.parts))

    def _spline_parts(self, inst, family: str, base_count: int):
        """(the B-spline's own values, its knot values or None, its weights or None, its kind)."""
        if inst.name:
            return inst.args[1:1 + base_count], inst.args[1 + base_count:], None, inst.name
        base = inst.parts.get("B_SPLINE_" + family)
        if base is None:
            raise _unread(" + ".join(inst.parts))
        weights = inst.parts.get("RATIONAL_B_SPLINE_" + family, [None])[0]
        for name, args in inst.parts.items():
            if _is_spline(name, family) and name != "B_SPLINE_" + family:
                return base, args, weights, name
        raise _unread("B_SPLINE_" + family + " without knots")

    def _curve(self, ref, depth: int = 0):
        """(the curve, whether it runs the way the entity does)."""
        got = self.cache.get(("curve", ref))
        if got is not None:
            return got
        if depth > MAX_DEPTH:
            raise ValueError("curves that stand for each other without end")
        inst = self.f[ref]
        name, a = self._kind(inst, "CURVE"), inst.args
        if name == "LINE":
            got = Line(self._point(a[1]), self._vector(a[2])), True
        elif name == "CIRCLE":
            got = Conic(self._placement(a[1]), a[2], a[2]), True
        elif name == "ELLIPSE":
            got = Conic(self._placement(a[1]), a[2], a[3]), True
        elif name == "HYPERBOLA":
            got = Hyperbola(self._placement(a[1]), a[2], a[3]), True
        elif name == "PARABOLA":
            got = Parabola(self._placement(a[1]), a[2]), True
        elif name in ("SURFACE_CURVE", "SEAM_CURVE", "INTERSECTION_CURVE"):
            got = self._curve(a[1], depth + 1)
        elif name == "TRIMMED_CURVE":
            curve, agree = self._curve(a[1], depth + 1)
            got = curve, agree == (a[4] == "T")
        elif name == "COMPOSITE_CURVE":
            pieces = []
            for segment in a[1]:
                seg = self.f[segment]
                if seg.name != "COMPOSITE_CURVE_SEGMENT":
                    raise _unread(seg.name)
                piece = self.f[seg.args[2]]
                curve, agree = self._curve(seg.args[2], depth + 1)
                if piece.name == "TRIMMED_CURVE":  # it runs from its first end to its second, whichever way that is on its curve
                    ends = [self._trim(curve, piece.args[2]), self._trim(curve, piece.args[3])]
                elif isinstance(curve, BSplineCurve):
                    ends = list(curve.evaluate(np.array([curve.lo, curve.hi]), wrap=False))
                else:
                    raise _unread(f"{self._kind(piece, 'CURVE')} as a piece of a COMPOSITE_CURVE")
                if seg.args[1] != "T":
                    ends, agree = ends[::-1], not agree
                pieces.append((curve, ends[0], ends[1], agree))
            marks = np.array([p for _, start, end, _ in pieces for p in (start, end)])
            reach = 1e-4 * float(np.linalg.norm(marks.max(0) - marks.min(0)))
            if any(np.linalg.norm(marks[i] - marks[i + 1]) > reach for i in range(1, len(marks) - 1, 2)):
                raise ValueError(f"the pieces of composite curve #{ref} don't join end to end")
            got = Composite(pieces), True
        elif _is_spline(name, "CURVE"):
            base, rest, weights, kind = self._spline_parts(inst, "CURVE", 5)
            degree = int(base[0])
            points = np.array([self._point(p) for p in base[1]])
            if kind == "B_SPLINE_CURVE_WITH_KNOTS":
                knots = expand_knots(rest[1], rest[0], len(points), degree)
            elif kind.split("_CURVE")[0] in _IMPLIED:
                knots = implied_knots(_IMPLIED[kind.split("_CURVE")[0]], len(points), degree)
            else:
                raise _unread(kind)
            got = BSplineCurve(degree, points, knots, weights), True
        else:
            raise _unread(name)
        self.cache["curve", ref] = got
        return got

    def _trim(self, curve, ends) -> np.ndarray:
        """Where a trimmed curve starts or ends: the point given, or the point at the parameter given."""
        for end in ends:
            if isinstance(end, Ref):
                return self._point(end)
        for end in ends:
            if isinstance(end, Typed) and end[0] == "PARAMETER_VALUE" and not isinstance(curve, Composite):
                t = float(end[1][0]) * (self.angle if isinstance(curve, Conic) else 1.0)
                return curve.evaluate(np.array([t]))[0]
        raise ValueError("a trimmed curve without ends")

    def _swept(self, ref):
        """The curve a surface is swept from: one curve, not pieces."""
        curve = self._curve(ref)[0]
        if isinstance(curve, Composite):
            raise _unread("a COMPOSITE_CURVE swept into a surface")
        return curve

    def _surface(self, ref, depth: int = 0):
        got = self.cache.get(("surface", ref))
        if got is not None:
            return got
        if depth > MAX_DEPTH:
            raise ValueError("surfaces that stand for each other without end")
        inst = self.f[ref]
        name, a = self._kind(inst, "SURFACE"), inst.args
        if name == "PLANE":
            got = Plane(self._placement(a[1]))
        elif name == "CYLINDRICAL_SURFACE":
            got = Cylinder(self._placement(a[1]), a[2])
        elif name == "CONICAL_SURFACE":
            got = Cone(self._placement(a[1]), a[2], float(a[3]) * self.angle)
        elif name == "SPHERICAL_SURFACE":
            got = Sphere(self._placement(a[1]), a[2])
        elif name == "TOROIDAL_SURFACE":
            got = Torus(self._placement(a[1]), a[2], a[3])
        elif name == "SURFACE_OF_REVOLUTION":
            axis = self.f[a[2]]
            if axis.name != "AXIS1_PLACEMENT":
                raise _unread(axis.name)
            turn = self._direction(axis.args[2])
            curve = self._swept(a[1])
            try:
                got = Revolution(curve, self._point(axis.args[1]), [0.0, 0.0, 1.0] if turn is None else turn)
            except ValueError:
                if not isinstance(curve, (Hyperbola, Parabola)):
                    raise
                raise _unread(f"a {type(curve).__name__.upper()} turned about an axis outside its plane") from None
        elif name == "SURFACE_OF_LINEAR_EXTRUSION":
            got = Extrusion(self._swept(a[1]), self._vector(a[2]))
        elif name == "RECTANGULAR_TRIMMED_SURFACE":
            got = self._surface(a[1], depth + 1)
        elif name == "OFFSET_SURFACE":
            got = Offset(self._surface(a[1], depth + 1), float(a[2]))
        elif _is_spline(name, "SURFACE"):
            base, rest, weights, kind = self._spline_parts(inst, "SURFACE", 7)
            pu, pv = int(base[0]), int(base[1])
            points = np.array([[self._point(p) for p in row] for row in base[2]])
            if points.ndim != 3:
                raise ValueError("a B-spline surface whose control points aren't a grid")
            if kind == "B_SPLINE_SURFACE_WITH_KNOTS":
                ku = expand_knots(rest[2], rest[0], points.shape[0], pu)
                kv = expand_knots(rest[3], rest[1], points.shape[1], pv)
            elif kind.split("_SURFACE")[0] in _IMPLIED:
                ku = implied_knots(_IMPLIED[kind.split("_SURFACE")[0]], points.shape[0], pu)
                kv = implied_knots(_IMPLIED[kind.split("_SURFACE")[0]], points.shape[1], pv)
            else:
                raise _unread(kind)
            got = BSplineSurface(pu, pv, points, ku, kv, weights)
        else:
            raise _unread(name)
        self.cache["surface", ref] = got
        return got

    # ---- units

    def _unit(self, ref, depth: int = 0) -> tuple[float, str]:
        """(how many base units, which base unit) one of this unit is."""
        inst = self.f[ref]
        si = inst.parts.get("SI_UNIT")
        if si:
            return _PREFIX.get(si[-2], 1.0), str(si[-1])
        based = inst.parts.get("CONVERSION_BASED_UNIT")
        if based and depth < MAX_DEPTH:
            for args in self.f[based[-1]].parts.values():
                if len(args) == 2 and isinstance(args[1], Ref):
                    value = args[0][1][0] if isinstance(args[0], Typed) else args[0]
                    factor, base = self._unit(args[1], depth + 1)
                    return float(value) * factor, base
        raise ValueError(f"#{ref} is not a unit meshport knows")

    def _units(self, context) -> tuple[float, float]:
        """(millimetres per length unit, radians per angle unit) of a representation's context."""
        length, angle = 1.0, 1.0
        units = self.f[context].parts.get("GLOBAL_UNIT_ASSIGNED_CONTEXT") if isinstance(context, Ref) else None
        for ref in (units[0] if units else []):
            try:
                factor, base = self._unit(ref)
            except ValueError:
                continue  # solid angles and the like
            if base == "METRE":
                length = factor * 1000
            elif base == "RADIAN":
                angle = factor
        if not (length > 0 and angle > 0 and np.isfinite(length) and np.isfinite(angle)):
            raise ValueError("units without size")
        return length, angle

    # ---- where the solids are: representations, and how they sit in each other

    def _structure(self) -> None:
        """How the file's representations sit in each other. Representations in the same space are one
        group; this finds each group's solids and surface models (self.bodies: group -> (item,
        representation)), the uses of other groups in it (self.uses), the groups it is used in
        (self.parents), the product definition whose shape it is (self.owner), a name some
        representation of it has (self.titles), and every representation's units (self.units)."""
        f = self.f
        reps: dict[int, tuple[list, object]] = {}
        titles: dict[int, str] = {}
        for name in list(f.by_name):
            if name.endswith("SHAPE_REPRESENTATION"):
                for ref in f.by_name[name]:
                    a = f[ref].args
                    if len(a) >= 3 and isinstance(a[1], list):
                        reps[ref] = (a[1], a[2])
                        titles[ref] = text(a[0])
        for ref in dict.fromkeys(f.named("SHAPE_REPRESENTATION", "REPRESENTATION")):
            a = f[ref].parts.get("REPRESENTATION")
            if a and len(a) >= 3 and isinstance(a[1], list) and ref not in reps:
                reps[ref] = (a[1], a[2])
                titles[ref] = text(a[0])
        self.units = scale = {ref: self._units(ctx) for ref, (_, ctx) in reps.items()}
        group = {ref: ref for ref in reps}  # representations in the same space, joined

        def find(r):
            while group[r] != r:
                group[r] = group[group[r]]
                r = group[r]
            return r

        links = []  # (child, parent, matrix, the instances that stand for this use)
        for ref in dict.fromkeys(f.named("SHAPE_REPRESENTATION_RELATIONSHIP", "REPRESENTATION_RELATIONSHIP")):
            inst = f[ref]
            a = inst.args if inst.name else inst.parts.get("REPRESENTATION_RELATIONSHIP")
            if not a or len(a) < 4:
                continue
            moved = inst.parts.get("REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION")
            if moved:  # a part put into an assembly: both ends have to be there
                for end in a[2:4]:
                    if isinstance(end, Ref) and end not in f.raw:
                        raise KeyError(f"#{end} is not in the file")
            if a[2] not in reps or a[3] not in reps:
                continue
            if not moved:
                group[find(a[2])] = find(a[3])
                continue
            op = f[moved[0]]
            if op.name != "ITEM_DEFINED_TRANSFORMATION":
                raise _unread(op.name)
            child, parent = self._which_is_part(ref, a[2], a[3])
            first, second = (op.args[2], op.args[3]) if child == a[2] else (op.args[3], op.args[2])
            links.append((child, parent, self._matrix(second, scale[parent][0])
                          @ np.linalg.inv(self._matrix(first, scale[child][0])), {ref, *self.cache["by_rep"][1].get(ref, (None, ()))[1]}))
        found, unread = [], set()
        for ref, (items, _) in reps.items():
            for item in items:
                if not isinstance(item, Ref) or item not in f.raw:
                    continue
                inst = f[item]
                if inst.name in _SOLIDS:
                    found.append((item, ref))
                elif inst.name in _UNREAD:
                    unread.add(inst.name)
                elif inst.name == "MAPPED_ITEM":
                    source = f[inst.args[1]]
                    if source.name != "REPRESENTATION_MAP" or source.args[1] not in reps:
                        continue
                    child = source.args[1]
                    if f[source.args[0]].name != "AXIS2_PLACEMENT_3D":
                        continue  # a camera's view of the shape, for a drawing: not a place in the assembly
                    target = f[inst.args[2]].name
                    if target == "AXIS2_PLACEMENT_3D":
                        m = self._matrix(inst.args[2], scale[ref][0])
                    elif target == "CARTESIAN_TRANSFORMATION_OPERATOR_3D":  # may mirror the part, or scale it evenly
                        m = self._operator(inst.args[2], scale[ref][0])
                    elif target.startswith("CARTESIAN_TRANSFORMATION_OPERATOR"):
                        raise _unread(target)  # (one that scales unevenly: no part keeps its shape through that)
                    else:
                        continue  # a view again
                    links.append((child, ref, m @ np.linalg.inv(self._matrix(source.args[0], scale[child][0])), {item}))
        if not found:
            for name in _UNREAD:
                if f.named(name):
                    unread.add(name)
            if unread:
                raise _unread(min(unread))
            if any(f.by_name.get(name) for name in _WIRES):
                raise MeshportError("This STEP file holds only curves and points (a wireframe): it has no surfaces to make "
                                    "triangles from")
            raise MeshportError("This STEP file has no solids or surfaces in it")
        self.groups = list(dict.fromkeys(find(ref) for ref in reps))
        self.titles = {}
        for ref in reps:
            if titles[ref]:
                self.titles.setdefault(find(ref), titles[ref])
        self.bodies: dict[int, list] = {}
        for item, ref in found:
            rows = self.bodies.setdefault(find(ref), [])
            if all(item != other for other, _ in rows):
                rows.append((item, ref))
        self.uses: dict[int, list] = {}
        self.parents: dict[int, list] = {}
        known: dict = {}
        for child, parent, m, ids in links:
            c, p = find(child), find(parent)
            if c == p:
                continue  # (a shape put into itself: nothing more to show)
            key = (p, c, tuple(np.round(m, 9).ravel()))
            if key in known:  # the same use said twice, as a relationship and as a mapped item
                known[key].ids |= ids
                continue
            known[key] = use = _Use(c, m, {i for i in ids if i is not None})
            self.uses.setdefault(p, []).append(use)
            self.parents.setdefault(c, []).append(p)
        # the shapes of products: a solid counts where a chain of uses leads up to one of them, so the
        # copies a file keeps for drawings and notes are not shown a second time
        self.owner: dict[int, int] = {}
        for ref in f.by_name.get("SHAPE_DEFINITION_REPRESENTATION", []):
            a = f[ref].args
            shape = f[a[0]] if len(a) >= 2 and isinstance(a[0], Ref) and a[0] in f.raw else None
            if shape is not None and shape.name == "PRODUCT_DEFINITION_SHAPE" and a[1] in reps \
                    and isinstance(shape.args[2], Ref) and f[shape.args[2]].name.startswith("PRODUCT_DEFINITION"):
                self.owner.setdefault(find(a[1]), shape.args[2])

    def _tops(self, anywhere: bool) -> list:
        """The groups that stand at the top, those of one product together: the shapes of products
        that no use puts into another (anywhere: every group that is put nowhere, for a file that
        ties no solid to a product)."""
        shown: dict = {}

        def reached(g, above=()) -> bool:
            got = shown.get(g)
            if got is None:
                if g in above:
                    raise MeshportError("This STEP file has an assembly that holds itself"
                                        + (f" ({self._label(g)})" if self._label(g) else ""))
                if len(above) > MAX_DEPTH:
                    raise MeshportError(f"This STEP file has assemblies inside assemblies more than {MAX_DEPTH} deep")
                up = [reached(p, (*above, g)) for p in self.parents.get(g, [])]
                got = shown[g] = any(up) or g in self.owner or (anywhere and not up)
            return got

        tops: dict = {}
        for g in self.groups:
            reached(g)
        for g in self.groups:
            ups = self.parents.get(g, [])
            if not any(shown[p] for p in ups) and (g in self.owner or (anywhere and not ups)):
                tops.setdefault(self.owner.get(g, ("group", g)), []).append(g)
        return list(tops.values())

    # ---- names

    def _product(self, definition) -> str:
        """The name of the product a product definition is of: its name, or else its id."""
        got = self.cache.get(("product", definition))
        if got is None:
            got = ""
            try:
                product = self.f[self.f[self.f[definition].args[2]].args[2]]
                if product.name == "PRODUCT":
                    got = text(product.args[1]) or text(product.args[0])
            except DAMAGED:
                pass
            self.cache["product", definition] = got
        return got

    def _label(self, g: int, use: _Use | None = None) -> str:
        """What a group of representations is called: by the product whose shape it is, or the product
        its use names, or the use itself, or one of its representations; nothing when none says."""
        name = self._product(self.owner[g]) if g in self.owner else ""
        for ref in sorted(use.ids) if use is not None and not name else ():
            try:
                inst = self.f[ref]
                if inst.name == "NEXT_ASSEMBLY_USAGE_OCCURRENCE":
                    name = self._product(inst.args[4]) or text(inst.args[1]) or text(inst.args[0])
                elif inst.name == "MAPPED_ITEM":
                    name = text(inst.args[0])
            except DAMAGED:
                continue
            if name:
                break
        return name or self.titles.get(g, "")

    # ---- colours, and what is hidden

    def _presentation(self) -> None:
        """Which items the file styles (self.styled: item -> its styled items) and which it hides
        (self.hidden: the items, styled items and layers an INVISIBILITY lists, and what is on those
        layers)."""
        f = self.f
        self.styled: dict[int, list] = {}
        for name in _STYLED:
            for ref in f.by_name.get(name, []):
                try:
                    a = f[ref].args
                except ValueError:
                    continue
                if len(a) >= 3 and isinstance(a[2], Ref):
                    self.styled.setdefault(a[2], []).append(ref)
        self.hidden: set[int] = set()
        layers = set(f.by_name.get("PRESENTATION_LAYER_ASSIGNMENT", []))
        for name in ("INVISIBILITY", "CONTEXT_DEPENDENT_INVISIBILITY"):
            for ref in f.by_name.get(name, []):
                try:
                    items = [i for i in f[ref].args[0] if isinstance(i, Ref)]
                    for item in items:
                        self.hidden.add(item)
                        if item in layers:
                            self.hidden.update(i for i in f[item].args[2] if isinstance(i, Ref))
                except DAMAGED:
                    continue
        # whether a use may have a colour of its own: by a style that names the use, or one on its mapped item
        mapped = set(f.by_name.get("MAPPED_ITEM", []))
        self.in_context = bool(f.by_name.get(_STYLED[2])) or any(item in mapped for item in self.styled)

    def _is_hidden(self, item) -> bool:
        return bool(self.hidden) and (item in self.hidden or any(s in self.hidden for s in self.styled.get(item, ())))

    def _colour(self, ref):
        """(red, green, blue, name) of a colour instance, or None for one this reader doesn't know."""
        inst = self.f[ref]
        if inst.name == "COLOUR_RGB":
            rgb = tuple(min(max(float(c), 0.0), 1.0) for c in inst.args[1:4])
            if len(rgb) == 3 and all(np.isfinite(rgb)):
                return (*rgb, text(inst.args[0]))
        elif inst.name in ("DRAUGHTING_PRE_DEFINED_COLOUR", "PRE_DEFINED_COLOUR"):
            name = text(inst.args[0]).lower()
            if name in _COLOURS:
                return (*_COLOURS[name], name)
        return None

    def _look(self, styled):
        """What a styled item gives a surface: (red, green, blue, opacity, the colour's name), or None
        when it gives none that this reader can follow (a style for curves, a hatching, a damaged one)."""
        if styled is None:
            return None
        key = ("look", styled)
        if key in self.cache:
            return self.cache[key]
        f, got = self.f, None
        try:
            for assignment in f[styled].args[1]:
                inst = f[assignment]
                args = inst.args if inst.name else next(iter(inst.parts.values()))
                for usage in args[0]:
                    if not isinstance(usage, Ref) or f[usage].name != "SURFACE_STYLE_USAGE":
                        continue
                    side = f[f[usage].args[1]]
                    if side.name != "SURFACE_SIDE_STYLE":
                        continue
                    fill = shade = None
                    opacity = 1.0
                    for ref in side.args[1]:
                        style = f[ref]
                        if style.name == "SURFACE_STYLE_FILL_AREA":
                            for part in f[style.args[0]].args[1]:
                                if f[part].name == "FILL_AREA_STYLE_COLOUR":
                                    fill = fill or self._colour(f[part].args[1])
                        elif style.name in ("SURFACE_STYLE_RENDERING", "SURFACE_STYLE_RENDERING_WITH_PROPERTIES"):
                            shade = shade or self._colour(style.args[1])
                            for part in (style.args[2] if len(style.args) > 2 else []):
                                if f[part].name == "SURFACE_STYLE_TRANSPARENT":
                                    opacity = 1.0 - min(max(float(f[part].args[0]), 0.0), 1.0)
                    colour = fill or shade
                    if colour is not None and got is None and np.isfinite(opacity):
                        got = (*colour[:3], opacity, colour[3])
        except DAMAGED:
            got = None
        self.cache[key] = got
        return got

    def _slots(self, item, faces: list, owners) -> tuple[list, np.ndarray | None]:
        """(what colours each material slot of a solid, the slot of each of its triangles or None when
        there is one): the solid's own styled item first, then each one that a face or a shell of it has
        for itself. A face's own colour goes before its shell's and that before the solid's; an
        overriding styled item before a plain one."""
        def own(carriers):
            for carrier in carriers:
                best = None
                for styled in self.styled.get(carrier, ()):
                    kind = self.f[styled].name
                    if kind != _STYLED[2] and self._look(styled) is not None and (best is None or kind == _STYLED[1]):
                        best = styled
                if best is not None:
                    return best, carrier
            return None, item

        if not self.styled:
            return [(None, item)], None
        keys = [own((item,))]
        if owners is None or not len(owners) or not any(carrier in self.styled for _, _, carriers in faces for carrier in carriers):
            return keys, None
        slot_of = np.zeros(len(faces), np.int64)
        for k, (_, _, carriers) in enumerate(faces):
            key = own((*carriers, item))
            if key not in keys:
                keys.append(key)
            slot_of[k] = keys.index(key)
        return keys, (slot_of[owners] if len(keys) > 1 else None)

    def _shown(self, key, path: tuple):
        """The look of one material slot in one use of its solid: the styled item's own, unless a style
        that names a use on the way down overrides it (the outermost has the last word); and a plain
        colour on a use (on its mapped item) fills in what has none of its own."""
        styled, carrier = key
        look = self._look(styled)
        if not self.in_context or not path:
            return look
        f = self.f
        ids = set().union(*(use.ids for use in path))
        fill = None
        for use in reversed(path):
            for ref in sorted(use.ids):
                for other in self.styled.get(ref, ()):  # styles on the use itself (its mapped item)
                    kind, got = f[other].name, self._look(other)
                    if got is None:
                        continue
                    if kind == _STYLED[0]:
                        fill = fill or got
                    elif styled is not None and f[other].args[3] == styled:
                        look = got
            for other in self.styled.get(carrier, ()):  # styles on the item that hold in the context of a use
                a = f[other].args
                if f[other].name == _STYLED[2] and len(a) >= 5 and (a[3] == styled or styled is None):
                    context = {c for c in a[4] if isinstance(c, Ref)} if isinstance(a[4], list) else set()
                    if context and context <= ids and context & use.ids and self._look(other) is not None:
                        look = self._look(other)
        return look if look is not None else fill

    def _material(self, look) -> Material:
        got = self.cache.get(("material", look))
        if got is None:
            if look is None:
                got = Material("default")  # (a face without a colour next to coloured ones)
            else:
                r, g, b, opacity, name = look
                name = name or f"colour {r:g} {g:g} {b:g}"
                got = Material(name if opacity >= 1.0 else f"{name}, opacity {opacity:g}", (r, g, b, opacity),
                               alpha_mode="OPAQUE" if opacity >= 1.0 else "BLEND")
            self.cache["material", look] = got
        return got

    def _paint(self, placed: list) -> None:
        """Gives every node its materials. placed: (node, body, the uses on the way down to it). Slots
        that show the same material in every use of a mesh are made one."""
        by_mesh: dict = {}
        for node, body, path in placed:
            looks = [self._shown(key, path) for key in body.keys]
            by_mesh.setdefault(id(body.mesh), (body.mesh, []))[1].append((node, looks))
        for mesh, rows in by_mesh.values():
            if all(look is None for _, looks in rows for look in looks):
                mesh.face_materials = None
                continue
            used = [0] if mesh.face_materials is None else np.unique(mesh.face_materials).tolist()  # (a slot no triangle has is dropped)
            merged: dict = {}
            remap = np.zeros(len(rows[0][1]), np.int64)
            for slot in used:
                remap[slot] = merged.setdefault(tuple(looks[slot] for _, looks in rows), len(merged))
            first = {int(remap[slot]): slot for slot in reversed(used)}
            for node, looks in rows:
                bare = len(merged) == 1 and looks[first[0]] is None  # (a use without any colour, of a mesh that has one elsewhere)
                node.materials = [] if bare else [self._material(looks[first[k]]) for k in range(len(merged))]
            if mesh.face_materials is not None:
                mesh.face_materials = remap[mesh.face_materials] if len(merged) > 1 else None

    def _which_is_part(self, relationship, first, second):
        """Of the two representations an assembly link joins, (the part's, the assembly's)."""
        f = self.f
        if "by_rep" not in self.cache:
            owner, by_link = {}, {}
            for ref in f.by_name.get("SHAPE_DEFINITION_REPRESENTATION", []):
                a = f[ref].args
                shape = f[a[0]]
                if shape.name == "PRODUCT_DEFINITION_SHAPE":
                    owner[a[1]] = shape.args[2]
            for ref in f.by_name.get("CONTEXT_DEPENDENT_SHAPE_REPRESENTATION", []):
                a = f[ref].args
                usage = f[f[a[1]].args[2]]
                if usage.name == "NEXT_ASSEMBLY_USAGE_OCCURRENCE":
                    # (the product definition of the part, what stands for this use: the placed shape, its shape, the occurrence)
                    by_link[a[0]] = (usage.args[4], (ref, a[1], f[a[1]].args[2]))
            self.cache["by_rep"] = owner, by_link
        owner, by_link = self.cache["by_rep"]
        part = by_link.get(relationship, (None,))[0]
        if part is not None and owner.get(second) == part and owner.get(first) != part:
            return second, first
        return first, second

    # ---- one solid: its faces, loops and edges

    def _faces(self, ref, flip: bool = False, depth: int = 0, above: tuple = ()) -> list:
        """(face values, turned inside out, the instances a style of the face may be on: the face first,
        then its shell) for every face of a shell."""
        inst = self.f[ref]
        if inst.name in ("ORIENTED_CLOSED_SHELL", "ORIENTED_OPEN_SHELL") and depth < MAX_DEPTH:
            return self._faces(inst.args[-2], flip != (inst.args[-1] != "T"), depth + 1, (ref, *above))
        if inst.name not in ("CLOSED_SHELL", "OPEN_SHELL"):
            raise _unread(inst.name)
        out = []
        for face in inst.args[1]:
            fi, turned, own = self.f[face], flip, (face,)
            if fi.name == "ORIENTED_FACE":
                own = (fi.args[-2], face)
                fi, turned = self.f[fi.args[-2]], flip != (fi.args[-1] != "T")
            if fi.name not in ("ADVANCED_FACE", "FACE_SURFACE"):
                raise _unread(fi.name)
            out.append((fi.args, turned, (*own, ref, *above)))
        return out

    def _solid(self, ref) -> list:
        inst = self.f[ref]
        if inst.name == "SHELL_BASED_SURFACE_MODEL":
            shells = list(inst.args[1])
        else:
            shells = [inst.args[1]] + (list(inst.args[2]) if inst.name == "BREP_WITH_VOIDS" else [])
        return [face for shell in shells for face in self._faces(shell)]

    def _topology(self, faces: list):
        """Every face as (surface, turned, loops of (edge, forward), loose vertices), and the box
        around the solid, from its corner points and from what closes without any."""
        f, out, corners, boxes = self.f, [], set(), []
        for (_, bounds, geometry, same), turned, _ in faces:
            surface = self._surface(geometry)
            loops, loose = [], []
            for bound in bounds:
                b = f[bound]
                if b.name not in ("FACE_BOUND", "FACE_OUTER_BOUND"):
                    raise _unread(b.name)
                loop = f[b.args[1]]
                if loop.name == "VERTEX_LOOP":
                    loose.append(loop.args[1])
                    corners.add(loop.args[1])
                    continue
                if loop.name == "POLY_LOOP":  # a faceted solid: the corners themselves, straight edges between
                    points = list(loop.args[1]) if b.args[2] == "T" else list(loop.args[1])[::-1]
                    for point in points:
                        boxes.append(self._point(point)[None])
                    loops.append(("points", points))
                    continue
                if loop.name != "EDGE_LOOP":
                    raise _unread(loop.name)
                edges = []
                for oriented in loop.args[1]:
                    o = f[oriented]
                    if o.name != "ORIENTED_EDGE":
                        raise _unread(o.name)
                    edge = f[o.args[3]]
                    if edge.name != "EDGE_CURVE":
                        raise _unread(edge.name)
                    edges.append((o.args[3], o.args[4] == "T"))
                    corners.update(edge.args[1:3])
                    if edge.args[1] == edge.args[2]:
                        boxes.append(self._curve(edge.args[3])[0].box())
                if b.args[2] != "T":
                    edges = [(e, not forward) for e, forward in reversed(edges)]
                loops.append(edges)
            if not loops:
                boxes.append(surface.box())
            out.append((surface, turned != (same != "T"), loops, loose, same == "T"))
        points = [self._vertex_point(v) for v in corners]
        boxes = [b for b in boxes if len(b)] + ([np.array(points)] if points else [])
        if not boxes:
            raise MeshportError("This STEP file has a solid without any points")
        stacked = np.concatenate(boxes)
        return out, stacked.min(0), stacked.max(0)

    def _tessellated(self, ref) -> tuple[np.ndarray, np.ndarray]:
        """(positions, triangles) of a shape the file holds as triangles already (AP242's tessellated
        geometry): the faces' strips and fans opened out, each triangle turned to face the way its
        normals say."""
        lists: dict = {}
        positions, triangles, count = [], [], 0
        for face in self.f[ref].args[1]:
            fi = self.f[face]
            if fi.name not in ("TRIANGULATED_FACE", "COMPLEX_TRIANGULATED_FACE", "TRIANGULATED_SURFACE_SET",
                               "COMPLEX_TRIANGULATED_SURFACE_SET"):
                raise _unread(fi.name)
            a = fi.args if "FACE" in fi.name else [*fi.args[:4], None, *fi.args[4:]]  # (a set has no link to a face)
            if a[1] not in lists:
                pts = np.array(self.f[a[1]].args[2], np.float64)
                if pts.ndim != 2 or pts.shape[1] != 3 or not np.isfinite(pts).all():
                    raise ValueError(f"#{a[1]} is not a list of points")
                self.budget.spend(len(pts))
                lists[a[1]] = (count, pts)
                positions.append(pts)
                count += len(pts)
            base, pts = lists[a[1]]
            if fi.name.startswith("COMPLEX"):
                tri = [(s[k + k % 2], s[k + 1 - k % 2], s[k + 2]) for s in a[6] for k in range(len(s) - 2)]
                tri += [(fan[0], fan[k], fan[k + 1]) for fan in a[7] for k in range(1, len(fan) - 1)]
            else:
                tri = a[6]
            tri = np.array(tri, np.int64).reshape(-1, 3) - 1
            index = np.array(a[5], np.int64) - 1 if a[5] else np.arange(len(pts))
            if len(tri) and (tri.min() < 0 or tri.max() >= len(index) or index.min() < 0 or index.max() >= len(pts)):
                raise ValueError(f"#{face} points past its list of points")
            normals = np.array(a[3], np.float64).reshape(-1, 3) if a[3] else np.zeros((0, 3))
            corners = pts[index[tri]]
            facing = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            if len(normals) == len(index):
                against = np.einsum("ij,ij->i", facing, normals[tri].sum(1)) < 0
            elif len(normals) == 1:
                against = facing @ normals[0] < 0
            else:
                against = np.zeros(len(tri), bool)
            tri[against] = tri[against][:, ::-1]
            triangles.append(index[tri] + base)
        if not positions:
            raise MeshportError("This STEP file has a tessellated shape without any points")
        tri = np.concatenate(triangles)
        tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 2] != tri[:, 0])]
        return np.concatenate(positions), tri

    def _vertex_point(self, ref) -> np.ndarray:
        inst = self.f[ref]
        if inst.name != "VERTEX_POINT":
            raise _unread(inst.name)
        return self._point(inst.args[1])

    def _mesh(self, faces: list, q: Quality):
        mesher = Mesher(q, self.budget, MAX_TRIANGLES)
        vertices: dict = {}
        edges: dict = {}

        def vertex(ref):
            got = vertices.get(ref)
            if got is None:
                got = vertices[ref] = (mesher.new_points(1)[0], self._vertex_point(ref))
            return got

        def edge(ref):
            got = edges.get(ref)
            if got is None:
                _, start, end, geometry, same = self.f[ref].args
                (g0, p0), (g1, p1) = vertex(start), vertex(end)
                curve, agree = self._curve(geometry)
                closed = start == end or float(np.linalg.norm(p1 - p0)) <= q.snap
                pts = curve.sample(p0, p1, (same == "T") == agree, closed, q)
                if not np.isfinite(pts).all():
                    raise ValueError(f"edge #{ref} has no shape")
                got = edges[ref] = (np.concatenate([[g0], mesher.new_points(len(pts) - 2), [g1]]), pts)
            return got

        corners: dict = {}

        def corner(ref):
            got = corners.get(ref)
            if got is None:
                got = corners[ref] = (mesher.new_points(1)[0], self._point(ref))
            return got

        for tag, (surface, turned, loops, loose, same) in enumerate(faces):
            mesher.tag = tag
            segs = []
            for loop in loops:
                if loop and loop[0] == "points":
                    ends = [corner(ref) for ref in loop[1]]
                    segs.append([(np.array([g0, g1]), np.stack([p0, p1])) for (g0, p0), (g1, p1) in zip(ends, ends[1:] + ends[:1])])
                    continue
                segs.append([edge(ref) if forward else tuple(x[::-1] for x in edge(ref)) for ref, forward in loop])
            mesher.face(surface, turned, segs, [vertex(v) for v in loose], same)
        return (*mesher.finish(), mesher.owners)

    # ---- the scene: a node for every use of a part, a mesh for every solid

    def _visible(self) -> int:
        """Sets self.kept (group -> the bodies of it that are read) and gives how many bodies were left
        out for being hidden. Solids go before surfaces and exact shapes before triangles: loose
        surfaces next to a solid are construction and datum geometry, not the part (gmsh, which takes
        only the solids of such a file, leaves them out as well), and triangles next to a solid are
        the same shape again. That is weighed within each part that an assembly uses, so a part that
        has only surfaces is read as those; and among everything that stands at the top of the file
        together (some programs write a part's solid and its construction surfaces as two products
        side by side, with nothing to tie them)."""
        def scope_of(g):
            for _ in range(MAX_DEPTH + 2):  # the product a group belongs to: its own, or the one it is put into
                if g not in self.parents:
                    return "top"
                if g in self.owner:
                    return self.owner[g]
                g = self.parents[g][0]
            return "top"

        hidden, scopes = 0, {}
        for g, rows in self.bodies.items():
            scope = scope_of(g)
            for item, rep in rows:
                if self._is_hidden(item):
                    hidden += 1
                    continue
                name = self.f[item].name
                scopes.setdefault(scope, []).append((0 if name in _SOLIDS[:3] else _SOLIDS.index(name), g, item, rep))
        self.kept: dict[int, list] = {}
        for rows in scopes.values():
            best = min(rank for rank, _, _, _ in rows)
            for rank, g, item, rep in rows:
                if rank == best:
                    self.kept.setdefault(g, []).append((item, rep))
        return hidden

    def _body(self, item, rep, g) -> _Body | None:
        """A solid or surface model as triangles, made once however often it is used. How fine goes by
        its own size, not the whole file's: a small part of a large assembly is as round as it would
        be in a file of its own."""
        if item in self.made:
            return self.made[item]
        scale, self.angle = self.units[rep]
        faces, owners = [], None
        if self.f[item].name in _TRIANGLES:
            positions, tri = self._tessellated(item)
        else:
            faces = self._solid(item)
            topology, lo, hi = self._topology(faces)
            size = float(np.linalg.norm(hi * scale - lo * scale))
            if not (size > 0 and np.isfinite(size)):
                raise MeshportError("This STEP file has solids without size")
            positions, tri, owners = self._mesh(topology, Quality(size * self.gap / scale, self.steps, size / 5000 / scale))
        if not np.isfinite(positions).all():
            raise ValueError("points without a place")
        if not len(tri):
            self.made[item] = None
            return None
        name = text(self.f[item].args[0])
        if not name:
            base = self._label(g)
            unnamed = [other for other, _ in self.kept.get(g, []) if not text(self.f[other].args[0])]
            if base:
                name = base if len(unnamed) < 2 else f"{base} {unnamed.index(item) + 1}"
            else:
                self.count += 1
                name = f"solid {self.count}"
        mesh = Mesh(name, positions * scale, np.full(len(tri), 3, np.int64), tri.ravel().astype(np.int64))
        keys, mesh.face_materials = self._slots(item, faces, owners)
        self.made[item] = _Body(mesh, keys)
        return self.made[item]

    def _content(self, groups: list, world: np.ndarray, path: tuple, above: frozenset, depth: int) -> list:
        """The nodes of what these groups hold: one for each of their bodies, and one for each use of
        another group in them, with what that one holds under it."""
        out = []
        for g in groups:
            for item, rep in self.kept.get(g, []):
                key = (item, tuple(np.round(world, 9).ravel()))
                if key in self.shown:
                    continue  # the same solid in the same place again (a file may say a shape twice)
                body = self._body(item, rep, g)
                if body is None:
                    continue
                self.shown.add(key)
                self.nodes.spend(1)
                node = Node(body.mesh.name, np.eye(4), body.mesh)
                self.placed.append((node, body, path))
                out.append(node)
            for use in self.uses.get(g, []):
                if any(self._is_hidden(ref) for ref in use.ids):
                    continue
                if use.child in above:
                    raise MeshportError("This STEP file has an assembly that holds itself")
                if depth >= MAX_DEPTH:
                    raise MeshportError(f"This STEP file has assemblies inside assemblies more than {MAX_DEPTH} deep")
                inner = self._content([use.child], world @ use.matrix, (*path, use), above | {use.child}, depth + 1)
                if inner:  # (a use of a part without a shape is left out)
                    out.append(self._wrap(inner, self._label(use.child, use), use.matrix))
        return out

    def _wrap(self, content: list, name: str, matrix: np.ndarray) -> Node:
        """The node of a product or of a use of one: its one body itself when that is all it holds."""
        only = content[0]
        if len(content) == 1 and only.mesh is not None and not only.children \
                and np.array_equal(only.matrix, np.eye(4)) and id(only) not in self.wrapped:
            only.matrix, only.name = matrix, name or only.name
            self.wrapped.add(id(only))
            return only
        self.nodes.spend(1)
        self.parts += 1
        return Node(name or f"part {self.parts}", matrix, children=content)

    def scene(self) -> Scene:
        self._structure()
        self._presentation()
        hidden = self._visible()
        self.nodes = Budget(MAX_NODES, f"This STEP file places too many parts (over {MAX_NODES:,}); it may be damaged")
        root = Node("STEP", _UP @ np.diag([0.001, 0.001, 0.001, 1.0]))  # millimetres -> meters
        for anywhere in (False, True):  # a file that ties no solid to a product: every solid where it stands
            self.shown: set = set()
            self.placed: list = []
            self.wrapped: set = set()
            self.parts = 0
            for groups in self._tops(anywhere):
                content = self._content(groups, np.eye(4), (), frozenset(groups), 0)
                if content:
                    root.children.append(self._wrap(content, self._label(groups[0]), np.eye(4)))
            if root.children:
                break
        if not root.children:
            if hidden:
                raise MeshportError(f"Everything in this STEP file is hidden ({hidden} solid{'s' if hidden > 1 else ''} or "
                                    "surfaces marked invisible): there is nothing shown to read")
            raise MeshportError("This STEP file has no solids or surfaces in it")
        self._paint(self.placed)
        return Scene([root])
