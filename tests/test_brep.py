"""BREP reading (OpenCASCADE's text format): the tables of a file, solids made of planes, cylinders,
cones, spheres, tori and free-form surfaces, placed copies, the detail levels, what gets refused,
and damaged files. The files are written by hand in brepfile.py, each with a volume known from its
formula; every check has a control that must fail."""

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from brepfile import (
    BrepWriter,
    ball_part,
    box,
    bump,
    circle_ring,
    cone,
    conic_prism,
    cylinder,
    move,
    num,
    parabola_ring,
    plane,
    ring_prism,
    ring_record,
    sphere,
    surface_record,
    torus,
    vase,
    with_tables,
)
from stepfile import turned_spline_volume
from test_step import VASE, area, open_edges, triangles, volume

import meshport
from meshport import MeshportError, brep

TESTS = Path(__file__).parent


def stl_triangles(scene) -> np.ndarray:
    """The triangles of the STL a scene writes: millimetres, each solid where it is put and facing out."""
    rec = np.frombuffer(meshport.write(scene, "stl"), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84)
    return rec["v"].astype(np.float64)


def solid(make, *args, version=1, end_points=None, **more) -> bytes:
    w = BrepWriter(version, end_points)
    root = make(w, *args, **more)
    return w.file(root[0] if isinstance(root, tuple) else root)


def within(tri, exact_mm3: float, rel: float) -> bool:
    """Whether a mesh (in the scene's meters) is closed and holds the volume its formula gives."""
    return open_edges(tri) == 0 and abs(volume(tri) - exact_mm3 * 1e-9) <= rel * exact_mm3 * 1e-9


def stl_volume(scene) -> float:
    """The volume of a scene as its STL file holds it, in cubic millimetres: mirrored copies turned right way out."""
    raw = meshport.write(scene, "stl")
    rec = np.frombuffer(raw, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84)
    return volume(rec["v"].astype(np.float64))


@pytest.mark.parametrize("inward, order", [((), "listed"), ((0, 3, 5), "listed"), ((), "backwards"), ((1, 4), "shuffled")])
def test_box_is_twelve_triangles(inward, order):
    """Faces on planes that look out of the solid and into it, their edges listed in the order they
    join, back to front and in no order."""
    tri = triangles(brep.read(solid(box, 30, 20, 10, inward=inward, order=order)))
    assert len(tri) == 12 and open_edges(tri) == 0
    assert volume(tri) == pytest.approx(6000e-9, rel=1e-12)   # outward, in cubic meters
    assert area(tri) == pytest.approx(2200e-6, rel=1e-12)
    assert np.allclose(np.ptp(tri.reshape(-1, 3), axis=0), [0.030, 0.010, 0.020])  # Y is up in a scene
    assert not within(triangles(brep.read(solid(box, 30, 20, 10.1, inward=inward, order=order))), 6000, 1e-3)  # control


SOLIDS = [
    ("cylinder", lambda w, k=1.0: cylinder(w, 5 * k, 20), math.pi * 25 * 20),
    ("cylinder without curves on its faces", lambda w, k=1.0: cylinder(w, 5 * k, 20, bare=True), math.pi * 25 * 20),
    ("swept circle", lambda w, k=1.0: cylinder(w, 5 * k, 20, side="extrusion"), math.pi * 25 * 20),
    ("turned line", lambda w, k=1.0: cylinder(w, 5 * k, 20, side="revolution"), math.pi * 25 * 20),
    ("cut cylinder", lambda w, k=1.0: cylinder(w, 5 * k, 20, side="trimmed"), math.pi * 25 * 20),
    ("offset cylinder", lambda w, k=1.0: cylinder(w, 5 * k, 20, side="offset"), math.pi * 25 * 20),
    ("swept ellipse", lambda w, k=1.0: cylinder(w, 5 * k, 20, side="extrusion", rb=3), math.pi * 15 * 20),
    ("cone", lambda w, k=1.0: cone(w, 6 * k, 10), math.pi * 36 * 10 / 3),
    ("sphere", lambda w, k=1.0: sphere(w, 7 * k), 4 / 3 * math.pi * 343),
    ("torus", lambda w, k=1.0: torus(w, 10 * k, 3), 2 * math.pi ** 2 * 10 * 9),
    ("Bezier top", lambda w, k=1.0: bump(w, 30 * k, 20, 10, 6), 600 * (10 + 6 / 9)),
    ("B-spline top", lambda w, k=1.0: bump(w, 30 * k, 20, 10, 6, spline=True), 600 * (10 + 6 / 9)),
    ("parabola", lambda w, k=1.0: conic_prism(w, "parabola", 9, 5 * k, f=1.5)[0], 4 / 3 * 9 * 2 * math.sqrt(1.5 * 9) * 5),
    ("hyperbola", lambda w, k=1.0: conic_prism(w, "hyperbola", 9, 5 * k, ka=3, kb=2)[0],
     (9 * 2 * math.sqrt(8) - 6 * math.asinh(math.sqrt(8))) * 5),
    # periodic B-splines: closed outlines and the surfaces swept from them
    ("closed spline outline", lambda w, k=1.0: ring_prism(w, 9 * k, parabola_ring()), parabola_ring()[6] * 9),
    ("closed spline outline, on its plane only", lambda w, k=1.0: ring_prism(w, 9 * k, parabola_ring(), flat_only=True),
     parabola_ring()[6] * 9),
    ("circle as a periodic spline", lambda w, k=1.0: ring_prism(w, 9 * k, circle_ring(5)), math.pi * 25 * 9),
    ("circle as a periodic spline, on its plane only", lambda w, k=1.0: ring_prism(w, 9 * k, circle_ring(5), flat_only=True),
     math.pi * 25 * 9),
    ("side periodic along u", lambda w, k=1.0: ring_prism(w, 9 * k, parabola_ring(), side="surface"), parabola_ring()[6] * 9),
    ("side periodic along v", lambda w, k=1.0: ring_prism(w, 9 * k, parabola_ring(), side="turned"), parabola_ring()[6] * 9),
    ("round side periodic along u", lambda w, k=1.0: ring_prism(w, 9 * k, circle_ring(5), side="surface"), math.pi * 25 * 9),
    ("round side periodic along v", lambda w, k=1.0: ring_prism(w, 9 * k, circle_ring(5), side="turned"), math.pi * 25 * 9),
    ("torus periodic both ways", lambda w, k=1.0: torus(w, 10 * k, 3, spline=True), 2 * math.pi ** 2 * 10 * 9),
]


@pytest.mark.parametrize("name, make, exact", SOLIDS, ids=[s[0] for s in SOLIDS])
def test_solids_hold_the_volume_of_their_formula(name, make, exact):
    w = BrepWriter()
    tri = triangles(brep.read(w.file(make(w))))
    assert within(tri, exact, 1e-3), (open_edges(tri), volume(tri) * 1e9, exact)
    # controls: the same solid one hundredth bigger one way, and the mesh less one triangle
    w = BrepWriter()
    assert not within(triangles(brep.read(w.file(make(w, 1.01)))), exact, 1e-3)
    assert not within(tri[1:], exact, 1e-3) and open_edges(tri[1:]) == 3


@pytest.mark.parametrize("detail, close", [("coarse", 3e-3), ("normal", 1e-3), ("fine", 3e-4)])
def test_a_spline_turned_into_a_vase(detail, close):
    """The vase of test_step.py: at fine its cutting takes about a hundred rounds, walking round it."""
    exact = turned_spline_volume(VASE)
    tri = triangles(brep.read(solid(vase, VASE), detail=detail))
    assert within(tri, exact, close), (open_edges(tri), volume(tri) * 1e9, exact)
    r0, r1, h = VASE[0][0], VASE[-1][0], VASE[-1][1]
    assert not within(tri, math.pi * h * (r0 * r0 + r0 * r1 + r1 * r1) / 3, close)  # the control: straight from rim to rim


@pytest.mark.parametrize("part", ["below", "above"])
def test_a_sphere_face_listed_on_the_wrong_side_of_its_loop(part):
    """What gmsh writes after misreading such a face from a STEP file: the face turned over in its
    shell and its wire walked the other way to match, which is the sphere's other part, facing in.
    The wire still runs along the seam to the pole and back, and that lies in the face."""
    r, latitude = 7.0, 0.5
    h = r * (1 - math.sin(latitude))
    cap = math.pi * h * h * (3 * r - h) / 3
    exact = cap if part == "above" else 4 / 3 * math.pi * r ** 3 - cap
    for record in ("right", "turned"):
        tri = triangles(brep.read(solid(ball_part, r, latitude, part, record)))
        assert within(tri, exact, 1e-3), (record, open_edges(tri), volume(tri) * 1e9, exact)
    # controls: a void (the whole shell turned over, the sphere's face rightly listed as turned) stays a void,
    # and the other part of the ball is told apart
    void = triangles(brep.read(solid(ball_part, r, latitude, part, inside_out=True)))
    assert open_edges(void) == 0 and volume(void) == pytest.approx(-exact * 1e-9, rel=1e-3)
    assert not within(tri, 4 / 3 * math.pi * r ** 3 - exact, 1e-3)


def test_the_test_solids_are_what_their_formulas_say():
    assert conic_prism(BrepWriter(), "parabola", 9, 5, f=1.5)[1] == pytest.approx(
        next(s for s in SOLIDS if s[0] == "parabola")[2], rel=1e-12)
    assert conic_prism(BrepWriter(), "hyperbola", 9, 5, ka=3, kb=2)[1] == pytest.approx(
        next(s for s in SOLIDS if s[0] == "hyperbola")[2], rel=1e-12)
    # the outline of parabola pieces: each piece drawn as the parabola through its three points, 2,000 points a piece
    _, poles, knots, _, _, start, inside = parabola_ring()
    step, t = np.diff(knots), np.arange(2000)[:, None] / 2000
    q = [(step[j] * poles[j] + step[j - 1] * poles[(j + 1) % 6]) / (step[j] + step[j - 1]) for j in range(6)]
    line = np.concatenate([(1 - t) ** 2 * q[j] + 2 * t * (1 - t) * poles[(j + 1) % 6] + t * t * q[(j + 1) % 6] for j in range(6)])
    x, y = line.T
    assert 0.5 * float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))) == pytest.approx(inside, rel=1e-6)
    assert inside == pytest.approx(239.8409722222222, rel=1e-12) and np.allclose(start, [22 / 3, 6])


# What gmsh 4.15.2 (OpenCASCADE) gives for periodic B-splines written by hand, one edge or one face a
# file: (degree, poles, knots, how often each counts, weights), the parameters asked for and the
# points its getValue() answered, to twelve digits.
_RING = [(10, 0, 1), (6, 9, 0), (-5, 8, 2), (-11, 0, 0), (-4, -9, 1), (7, -7, 0), (12, -3, 2), (11, -1, 1)]
_STEPS = [0, 1, 2.5, 3, 4.5, 5, 7]
GMSH_CURVES = [
    ("every knot once", (3, _RING[:6], _STEPS, [1] * 7, None), [0, 0.4, 2.5, 3.7, 6.9],
     [[3.12169312169, 7.84656084656, 0.687830687831], [0.539885714286, 8.24739047619, 1.0019047619],
      [-8.5, -2.55952380952, 0.404761904762], [0.832283333333, -7.43599285714, 0.517288095238],
      [3.71169021164, 7.60655582011, 0.634585978836]]),
    ("the first knot twice", (3, _RING[:7], _STEPS, [2, 1, 1, 1, 1, 1, 2], None), [0, 0.4, 2.5, 3.7, 6.9],
     [[7.33333333333, 6.0, 0.333333333333], [4.51904, 8.12757333333, 0.367253333333], [-8.5, -2.55952380952, 0.404761904762],
      [0.88945, -7.52174285714, 0.545871428571], [7.72505666667, 5.12659, 0.434136666667]]),
    ("the first knot three times", (3, _RING, _STEPS, [3, 1, 1, 1, 1, 1, 3], None), [0, 0.4, 2.5, 3.7, 6.9],
     [[10.0, 0.0, 1.0], [5.09504, 6.83157333333, 0.511253333333], [-8.5, -2.55952380952, 0.404761904762],
      [0.88945, -7.52174285714, 0.545871428571], [10.148195, -0.154465, 1.00572]]),
    ("degree 5 with weights", (5, _RING[:7], [-1, 0, 2.5, 3, 4.5], [3, 1, 2, 1, 3], [1, 2, 1, 0.5, 1, 3, 1]),
     [-1, -0.4, 2.5, 3.7, 4.4],
     [[5.14229249012, 8.18181818182, 0.292490118577], [1.0846421423, 8.14039301797, 0.779988767901],
      [6.51491801366, -6.69715566269, 0.348461894646], [9.05996672206, 0.704410323048, 0.887669373514],
      [5.66672353187, 7.77459408124, 0.281670523991]]),
]
_ROUND5 = [(10, 0), (3, 9), (-8, 6), (-8, -6), (3, -9), (9, -5)]
_TOPS = [5, 6, 5, 7, 5, 5]
_KNOTS5 = [0, 1, 2.5, 3, 4, 6]
GMSH_SURFACES = [
    ("periodic along u", (3, 1, [[(x, y, 0), (x, y, z)] for (x, y), z in zip(_ROUND5[:5], _TOPS)], _KNOTS5, [1] * 6, [0, 1], [2, 2],
                          True, False, None),
     [(0, 0), (0.3, 0.2), (2.5, 0.5), (4.2, 0.9), (5.9, 1)],
     [[0.324074074074, 7.36111111111, 0.0], [-1.69744259259, 7.36386111111, 1.10667740741], [-3.875, -6.625, 3.08333333333],
      [7.05407407407, -1.21631746032, 4.62813333333], [0.980509259259, 7.24071031746, 5.63521296296]]),
    ("periodic along v, with weights", (1, 3, [[(x, y, 0) for x, y in _ROUND5], [(x, y, z) for (x, y), z in zip(_ROUND5, _TOPS)]],
                                        [0, 1], [2, 2], _KNOTS5, [2, 1, 1, 1, 1, 2], False, True, [[1, 2, 1, 1, 0.5, 1]] * 2),
     [(0, 0), (0.2, 0.3), (0.5, 2.5), (0.9, 4.2), (1, 5.9)],
     [[4.4, 7.2, 0.0], [2.87653485449, 8.24651380718, 1.17768687853], [-5.46153846154, -6.07692307692, 3.21794871795],
      [8.24367333407, -4.52436733341, 4.50139241905], [4.90496751533, 6.53123098328, 5.72740907955]]),
    ("periodic both ways", (2, 3, [[(13, 0, 0), (10, 0, 3), (7, 0, 0), (10, 0, -3)], [(0, 13, 1), (0, 10, 3), (0, 7, 0), (0, 10, -3)],
                                   [(-13, 0, 0), (-10, 0, 3), (-7, 0, 1), (-10, 0, -3)], [(0, -13, 0), (0, -10, 4), (0, -7, 0), (0, -10, -3)]],
                            [0, 1, 2.5, 3, 4], [1] * 5, [0, 1, 2, 4, 5], [1] * 5, True, True, None),
     [(0, 0), (0.3, 0.2), (2.5, 2.5), (3.2, 4.9), (3.9, 1)],
     [[4.9375, 4.9375, 2.1875], [1.952687, 6.717617, 2.009204], [-2.5859375, -7.7578125, -1.7421875],
      [5.60713416667, -4.12090583333, 2.44442638889], [4.633125, 3.136875, 0.126111111111]]),
]


def _words(text: str):
    return brep._Words(text)


@pytest.mark.parametrize("name, spline, params, points", GMSH_CURVES, ids=[c[0] for c in GMSH_CURVES])
def test_a_periodic_curve_lies_where_gmsh_has_it(name, spline, params, points):
    """The file's first pole goes with the first basis function that is not zero where the curve
    starts: in space and in a surface's parameters, and past the curve's ends round again."""
    degree, poles, knots, mults, weights = spline
    curve, factor = brep._make_curve(brep._curve_record(_words(ring_record(3, degree, poles, knots, mults, weights))))
    assert factor == 1.0 and np.abs(curve.evaluate(np.array(params, float)) - points).max() < 1e-9
    period = knots[-1] - knots[0]
    assert np.abs(curve.evaluate(np.array(params, float) + period) - points).max() < 1e-9
    assert np.abs(curve.evaluate(np.array(params[1:], float) - period) - points[1:]).max() < 1e-9
    flat = brep._make_curve2(brep._curve2_record(_words(ring_record(2, degree, poles, knots, mults, weights))))
    level = brep._make_curve(brep._curve_record(_words(ring_record(3, degree, [(x, y, 0) for x, y, _ in poles], knots, mults,
                                                                   weights))))[0]
    more = np.concatenate([params, np.array(params) + period, np.linspace(knots[0], knots[-1], 50)])
    assert np.abs(flat(more) - level.evaluate(more)[:, :2]).max() < 1e-12
    assert np.abs(flat(np.array(params, float)) - np.array(points)[:, :2]).max() < 1e-9
    # control: the same poles listed one place on are another curve
    turned = brep._make_curve(brep._curve_record(_words(ring_record(3, degree, poles[1:] + poles[:1], knots, mults,
                                                                    None if weights is None else weights[1:] + weights[:1]))))[0]
    assert np.abs(turned.evaluate(np.array(params, float)) - points).max() > 0.5


@pytest.mark.parametrize("name, spline, params, points", GMSH_SURFACES, ids=[s[0] for s in GMSH_SURFACES])
def test_a_periodic_surface_lies_where_gmsh_has_it(name, spline, params, points):
    surface, factors = brep._make_surface(brep._surface_record(_words(surface_record(*spline))))
    assert factors == (1.0, 1.0) and np.abs(surface.evaluate(np.array(params, float)) - points).max() < 1e-9
    round_u, round_v = spline[7], spline[8]
    assert (surface.period[0] is not None) == round_u and (surface.period[1] is not None) == round_v
    spans = np.array([spline[3][-1] - spline[3][0] if round_u else 0, spline[5][-1] - spline[5][0] if round_v else 0])
    assert np.abs(surface.evaluate(np.array(params, float) + spans) - points).max() < 1e-9   # round again
    # control: the same poles listed one place on along the periodic parameter are another surface
    poles, weights = [list(row) for row in spline[2]], spline[9] and [list(row) for row in spline[9]]
    if round_u:
        poles, weights = poles[1:] + poles[:1], weights and weights[1:] + weights[:1]
    else:
        poles, weights = [row[1:] + row[:1] for row in poles], weights and [row[1:] + row[:1] for row in weights]
    turned = brep._make_surface(brep._surface_record(_words(surface_record(*spline[:2], poles, *spline[3:9], weights))))[0]
    assert np.abs(turned.evaluate(np.array(params, float)) - points).max() > 0.5


def test_detail_levels():
    data = solid(sphere, 7)
    exact = 4 / 3 * math.pi * 343e-9
    counts, errors = [], []
    for detail in ("coarse", "normal", "fine"):
        tri = triangles(brep.read(data, detail=detail))
        assert open_edges(tri) == 0
        counts.append(len(tri))
        errors.append(abs(volume(tri) - exact) / exact)
    assert counts[0] < counts[1] < counts[2] and errors[0] > errors[1] > errors[2]
    assert errors[1] < 1e-3 and errors[2] < 2e-4
    with pytest.raises(MeshportError, match="Detail"):
        brep.read(data, detail="finest")
    assert len(triangles(meshport.read(data, detail="fine"))) == counts[2]  # found by its first lines


@pytest.mark.parametrize("version, end_points", [(1, None), (2, None), (3, False), (3, True)])
def test_an_edge_given_only_on_its_surface(version, end_points):
    """A circle with no curve in space: its line in the cylinder's parameters, laid on the cylinder.
    In version 2 the curve's end points follow it; in version 3 they do as the description has it,
    and don't as OpenCASCADE writes it: both are read."""
    data = solid(cylinder, 5, 20, flat_only=True, version=version, end_points=end_points)
    assert (b"\n0.0 0.0 0.0 0.0\n" in data) == (version == 2 or bool(end_points))
    tri = triangles(brep.read(data))
    assert within(tri, math.pi * 25 * 20, 1e-3)
    top = tri.reshape(-1, 3)[np.isclose(tri.reshape(-1, 3)[:, 1], 0.020)]
    assert len(top) > 20 and np.allclose(np.hypot(top[:, 0], top[:, 2]), 0.005)
    assert not within(triangles(brep.read(solid(cylinder, 5.05, 20, flat_only=True, version=version))), math.pi * 25 * 20, 1e-3)
    with pytest.raises(MeshportError, match="an edge without a curve"):  # control: neither kind of curve
        brep.read(solid(cylinder, 5, 20, flat_only=True, bare=True))
    if version < 3:  # control: the end points where that version has none, or none where it has them
        with pytest.raises(MeshportError, match="damaged"):
            brep.read(solid(cylinder, 5, 20, flat_only=True, version=version, end_points=version == 1))


def test_an_edge_that_ends_a_digit_past_its_curve():
    """Files give an edge's end to fewer digits than its curve's last knot: no points pile up there."""
    scene = brep.read(solid(cylinder, 5, 20, spline_seam=True))
    tri = triangles(scene)
    assert within(tri, math.pi * 25 * 20, 1e-3)
    points = np.concatenate([n.mesh.positions for n, _ in scene.walk() if n.mesh is not None])
    assert len(np.unique(points.round(9), axis=0)) == len(points)


@pytest.mark.parametrize("version", [1, 2, 3])
def test_tables_that_are_passed_over(version):
    """Lines of points along edges and triangles someone made before: read past, in every version."""
    w = BrepWriter(version)
    root = box(w, 30, 20, 10)
    plain = triangles(brep.read(w.file(root)))
    with_tables(w)
    index = next(i for i, s in enumerate(w.shapes) if s[0] == "Fa")
    kind, body, flags, parts = w.shapes[index]
    w.shapes[index] = (kind, body + "2  1\n", flags, parts)  # a face with its old triangles
    data = w.file(root)
    assert b"Triangulations 1" in data and b"PolygonOnTriangulations 2" in data and b"Polygon3D 1" in data
    tri = triangles(brep.read(data))
    assert len(tri) == 12 and np.array_equal(tri, plain)
    with pytest.raises(MeshportError, match="damaged"):  # control: a triangle table one number short
        brep.read(data.replace(b"2 4 3 2 1 4", b"2 4 3 2 1"))


def test_copies_are_placed():
    """One solid in three places: shifted, turned and shifted, and by a location made of the two others."""
    w = BrepWriter()
    part = box(w, 30, 20, 10)
    shift, turn = w.location(move((100, 0, 0))), w.location(move((0, 50, 0), math.pi / 2))
    both = w.powers((shift, 1), (turn, 1), (shift, -2))  # shift, then turn, then back twice: (-100, 50 + 100, 0) turned
    scene = brep.read(w.file(w.group("Co", (part, "+", shift), (part, "+", turn), (part, "+", both))))
    nodes = [n for n, _ in scene.walk() if n.mesh is not None]
    assert len(nodes) == 3 and len({id(n.mesh) for n in nodes}) == 1   # meshed once
    tri = triangles(scene)
    assert open_edges(tri) == 0 and volume(tri) == pytest.approx(3 * 6000e-9, rel=1e-12)
    # the middle of the box, (15, 10, 5), in each place; a scene's axes are the file's x, z and -y, in meters
    middles = sorted(tuple(np.round((t.reshape(-1, 3).min(0) + t.reshape(-1, 3).max(0)) * 500, 6)) for t in np.split(tri, 3))
    assert middles == [(-10.0, 5.0, -65.0), (90.0, 5.0, 135.0), (115.0, 5.0, -10.0)]
    spans = sorted(tuple(np.round(np.ptp(t.reshape(-1, 3), axis=0) * 1000, 6)) for t in np.split(tri, 3))
    assert spans == [(20.0, 10.0, 30.0), (20.0, 10.0, 30.0), (30.0, 10.0, 20.0)]
    with pytest.raises(MeshportError, match="location"):  # control: a place there isn't
        brep.read(w.file(w.group("Co", (part, "+", 9))))


def test_a_mirrored_and_a_scaled_copy():
    w = BrepWriter()
    part = cone(w, 6, 10)
    mirror, double = w.location(move((40, 0, 0), scale=-1.0)), w.location(move((0, 40, 0), scale=2.0))
    scene = brep.read(w.file(w.group("Co", part, (part, "+", mirror), (part, "+", double))))
    exact = math.pi * 36 * 10 / 3
    assert stl_volume(scene) == pytest.approx(exact * (1 + 1 + 8), rel=3e-3)   # each right way out
    assert volume(triangles(scene)) == pytest.approx(exact * (1 - 1 + 8) * 1e-9, rel=3e-3)   # control: unturned, the mirrored one takes away
    # each copy is as close to its shape, for its size, as the others: the one mesh, shown at three sizes
    nodes = [n for n, _ in scene.walk() if n.mesh is not None]
    assert len(nodes) == 3 and len({id(n.mesh) for n in nodes}) == 1
    each = np.split(stl_triangles(scene), 3)
    assert [volume(t) for t in each] == pytest.approx([exact, exact, 8 * exact], rel=3e-3)


def test_solids_of_different_sizes_in_one_file_are_each_as_fine_as_alone():
    """A plate of a metre and a screw of a millimetre in one compound: two nodes in their places, and the
    screw as round as in a file of its own (by the whole file's size it would have 24 flat sides, 1.1%
    short of its volume)."""
    w = BrepWriter()
    plate, screw = box(w, 1000, 600, 20), cylinder(w, 1, 4)
    up = w.location(move((100, 300, 20)))
    scene = brep.read(w.file(w.group("Co", plate, (screw[0] if isinstance(screw, tuple) else screw, "+", up))))
    nodes = [n for n, _ in scene.walk() if n.mesh is not None]
    assert [n.name for n in nodes] == ["solid 1", "solid 2"] and len({id(n.mesh) for n in nodes}) == 2
    tri = stl_triangles(scene)
    first = len(nodes[0].mesh.face_sizes)
    big, small = tri[:first], tri[first:]
    assert volume(big) == pytest.approx(1000 * 600 * 20, rel=1e-9)
    assert volume(small) == pytest.approx(math.pi * 4, rel=1e-3)
    assert np.allclose(small.reshape(-1, 3).min(0), [99, 299, 20], atol=1e-3) and np.allclose(small.reshape(-1, 3).max(0), [101, 301, 24], atol=1e-3)
    alone = solid(cylinder, 1, 4)
    assert len(small) == len(triangles(brep.read(alone)))
    assert abs(24 * math.sin(2 * math.pi / 24) / 2 * 4 - math.pi * 4) / (math.pi * 4) > 1e-2   # the control: 24 sides miss the mark


def test_a_shell_placed_inside_its_solid():
    """A location below the solid: its faces, curves and points all move with it."""
    for scale, shift in ((1.0, (5, 6, 7)), (2.0, (0, 0, 0))):
        w = BrepWriter()
        cylinder(w, 5, 20, flat_only=True)
        shell = next(i for i, s in enumerate(w.shapes) if s[0] == "Sh")
        inner = w.group("So", (shell, "+", w.location(move(shift, 0.7, scale))))
        tri = triangles(brep.read(w.file(inner)))
        assert within(tri, math.pi * 25 * 20 * scale ** 3, 1e-3)
        assert np.allclose(tri.reshape(-1, 3)[:, 1].min() * 1000, shift[2])
        assert not within(tri, math.pi * 25 * 20 * (scale + 0.01) ** 3, 1e-3)
    w = BrepWriter()
    cylinder(w, 5, 20)
    shell = next(i for i, s in enumerate(w.shapes) if s[0] == "Sh")
    with pytest.raises(MeshportError, match="mirrored placement inside a solid"):
        brep.read(w.file(w.group("So", (shell, "+", w.location(move(scale=-1.0))))))


def test_only_the_solids_of_a_file_are_read():
    w = BrepWriter()
    part = box(w, 30, 20, 10)
    loose = next(i for i, s in enumerate(w.shapes) if s[0] == "Fa")
    assert len(triangles(brep.read(w.file(w.group("Co", part, loose))))) == 12
    faces = [i for i, s in enumerate(w.shapes) if s[0] == "Fa"]
    tri = triangles(brep.read(w.file(w.group("Co", *faces[:5]))))   # no solid: the faces themselves, sharing their edges
    assert len(tri) == 10 and open_edges(tri) == 4
    with pytest.raises(MeshportError, match="no solids or surfaces"):
        brep.read(w.file(w.group("Co", next(i for i, s in enumerate(w.shapes) if s[0] == "Wi"))))


@pytest.mark.parametrize("mults, count, side", [
    ([3, 1, 1, 1, 1, 1, 3], 8, "swept"),     # a knot counted more often than the degree
    ([1, 1, 3, 1, 1, 1, 1], 8, "swept"),
    ([2, 1, 1, 1, 1, 1, 1], 7, "swept"),     # the last knot not as often as the first
    ([1, 1, 1, 1, 1, 1, 2], 6, "swept"),
    ([1, 1, 1, 1, 1, 1, 1], 7, "swept"),     # a pole too many
    ([1, 1, 1, 1, 1, 1, 1], 5, "swept"),     # a pole too few
    ([1, 1, 1, 1, 1, 1, 1], 7, "surface"),
    ([2, 1, 1, 1, 1, 1, 1], 7, "turned"),
])
def test_a_periodic_spline_whose_knots_do_not_fit_is_damaged(mults, count, side):
    """What gmsh refuses too: a periodic B-spline has one pole for each count of every knot but the
    last, its last knot counts as often as its first, and none more often than the degree."""
    degree, poles, knots, _, _, start, inside = parabola_ring()
    more = np.array([poles[i % 6] for i in range(count)])
    w = BrepWriter()
    with pytest.raises(MeshportError, match="damaged .*periodic B-spline"):
        brep.read(w.file(ring_prism(w, 9, (degree, more, knots, mults, None, start, inside), side=side)))
    w = BrepWriter()   # control: with the knots that fit it reads
    assert within(triangles(brep.read(w.file(ring_prism(w, 9, parabola_ring(), side=side)))), inside * 9, 1e-3)


def _refusals():
    def curve_kind(w):
        root = box(w, 3, 2, 1)
        w.curve("13 1 2 3")
        return root, None

    def curve2_kind(w):
        root = box(w, 3, 2, 1)
        w.curve2("10 1 2")
        return root, None

    def surface_kind(w):
        root = box(w, 3, 2, 1)
        w.surface("12 1 2 3")
        return root, None

    def no_surface(w):
        root = box(w, 3, 2, 1)
        return root, (b"Fa\n0  1e-07 1 0", b"Fa\n0  1e-07 0 0")

    def inner_wire(w):
        root = box(w, 3, 2, 1)
        index = next(i for i, s in enumerate(w.shapes) if s[0] == "Fa")
        kind, body, flags, parts = w.shapes[index]
        w.shapes[index] = (kind, body, flags, [("i", parts[0][1], 0)])
        return root, None

    def left_handed(w):
        root = box(w, 3, 2, 1)
        w.surfaces[0] = f"1 {num((0, 0, 0), (0, 0, 1), (1, 0, 0), (0, -1, 0))} "
        return root, None

    def offset_flat(w):
        root = cylinder(w, 5, 20, flat_only=True)
        w.curves2[0] = f"9 {num(0.5)}\n" + w.curves2[0]
        return root, None

    def swept_offset(w):
        root = cylinder(w, 5, 20, side="extrusion")
        return root, (b"6 0.0 0.0 1.0 \n2 ", b"6 0.0 0.0 1.0 \n9 1.0\n0.0 0.0 1.0\n2 ")

    def loose_edge(w):
        root = box(w, 3, 2, 1)
        index = next(i for i, s in enumerate(w.shapes) if s[0] == "Fa")
        kind, body, flags, parts = w.shapes[index]
        w.shapes[index] = (kind, body, flags, [*parts, ("+", next(i for i, s in enumerate(w.shapes) if s[0] == "Ed"), 0)])
        return root, None

    return [(curve_kind, "a curve of kind 13"), (curve2_kind, "a 2D curve of kind 10"), (surface_kind, "a surface of kind 12"),
            (no_surface, "a face without a surface"), (inner_wire, "a wire of a face marked internal or external"),
            (left_handed, "a left-handed set of axes"), (offset_flat, "an offset curve in a surface's parameters"),
            (swept_offset, "an offset curve swept into a surface"), (loose_edge, "an edge in a face, outside any wire")]


@pytest.mark.parametrize("make, name", _refusals(), ids=[name for _, name in _refusals()])
def test_what_is_not_read_is_refused_by_name(make, name):
    w = BrepWriter()
    root, swap = make(w)
    data = w.file(root)
    if swap:
        assert data.count(swap[0]) == 1
        data = data.replace(*swap)
    with pytest.raises(MeshportError, match=name) as refused:
        brep.read(data)
    assert "can't read yet" in str(refused.value)
    if swap:   # control: before the swap it reads
        brep.read(w.file(root))


def test_other_kinds_of_file_are_refused_by_name():
    data = solid(box, 3, 2, 1)
    with pytest.raises(MeshportError, match="binary"):
        brep.read(data.replace(b"DBRep_DrawableShape\n\nCASCADE", b"\nOpen CASCADE"))
    with pytest.raises(MeshportError, match="version 4"):
        brep.read(solid(box, 3, 2, 1, version=4))
    with pytest.raises(MeshportError, match="not a BREP file"):
        brep.read(b"solid of nothing\n")
    with pytest.raises(MeshportError, match="BREP"):
        meshport.write(brep.read(data), "brep")
    assert len(triangles(brep.read(data.replace(b"DBRep_DrawableShape\n\n", b"")))) == 12   # the first line may be missing


def test_an_offset_curve_as_an_edge():
    """A circle given as a smaller circle's offset, across its own direction and the axis."""
    data = solid(cylinder, 5, 20, bare=True)
    ring = f"2 {num((0, 0, 20), (0, 0, 1), (1, 0, 0), (0, 1, 0), 5)}".encode()
    assert data.count(ring) == 1
    inner = f"9 {num(2)}\n{num(0, 0, 1)}\n2 {num((0, 0, 20), (0, 0, 1), (1, 0, 0), (0, 1, 0), 3)}".encode()
    tri = triangles(brep.read(data.replace(ring, inner)))
    assert within(tri, math.pi * 25 * 20, 1e-3)
    wrong = inner.replace(f"9 {num(2)}".encode(), f"9 {num(2.5)}".encode())   # control: off by another distance
    with pytest.raises(MeshportError, match="does not run between its vertices"):
        brep.read(data.replace(ring, wrong))


@pytest.mark.parametrize("damage, why", [
    (lambda d: d[:d.index(b"TShapes")], "ends early"),
    (lambda d: d[:len(d) * 3 // 4], "damaged"),
    (lambda d: d.replace(b"Curves ", b"Curbs ", 1), "Curves"),
    (lambda d: d.replace(b"Surfaces 3", b"Surfaces -3"), "count"),
    (lambda d: d.replace(b"Surfaces 3", b"Surfaces 4"), "damaged"),
    (lambda d: d.replace(b"0101101", b"0101121", 1), "flags"),
    (lambda d: d.replace(b"+13 0 -13 0", b"+14 0 -13 0", 1), "not above"),
    (lambda d: d.replace(b"\n5.0 0.0 20.0\n", b"\n5.0 nan 20.0\n", 1), "damaged"),
    (lambda d: d.replace(b"\n5.0 0.0 20.0\n", b"\n1e400 0.0 20.0\n", 1), "damaged"),
    (lambda d: d.replace(b"\n5.0 0.0 20.0\n", b"\n9.0 0.0 20.0\n", 1), "does not run between its vertices"),
    (lambda d: d.replace(b" 0.0 6.283185307179586\n", b" 0.0 60.0\n", 1), "arc longer than its circle"),
    (lambda d: d.replace(b"0.0 0.0 1.0 1.0 0.0 0.0 0.0 1.0 0.0 5.0", b"0.0 0.0 1.0 1.0 0.0 0.0 0.0 0.0 0.0 5.0", 1), "direction"),
    (lambda d: d.replace(b"Locations 0", b"Locations 1\n1\n 1 0 0 0 \n 0 1 0 0 \n 0 0 0 0 "), "location"),
    (lambda d: d.replace(b"Locations 0", b"Locations 1\n1\n 1 1 0 0 \n 0 1 0 0 \n 0 0 1 0 "), "bends space"),
])
def test_damaged_files_give_a_clear_error(damage, why):
    data = solid(cylinder, 5, 20, bare=True)
    assert damage(data) != data
    with pytest.raises(MeshportError, match=why):
        brep.read(damage(data))


def test_hostile_files_are_bounded():
    w = BrepWriter()
    part = box(w, 3, 2, 1)
    for _ in range(40):  # each compound holds the one before it twice: 2^40 boxes
        part = w.group("Co", part, part)
    with pytest.raises(MeshportError, match="too many parts"):
        brep.read(w.file(part))
    data = solid(cylinder, 5, 20, bare=True)
    with pytest.raises(MeshportError):
        brep.read(data.replace(b"Curves 3", b"Curves 300000000"))
    huge = data.replace(b" 5.0\n", b" 5e12\n").replace(b"\n5.0 0.0 ", b"\n5e12 0.0 ")  # circles of 5e12, a height of 20
    try:
        brep.read(huge, detail="fine")
    except MeshportError:
        pass
    w = BrepWriter()
    root = box(w, 3, 2, 1)
    w.locations.append("2 1 1 0")   # a location made of itself
    with pytest.raises(MeshportError, match="location"):
        brep.read(w.file(root))


_DAMAGE = r"""
import random, sys, time
import meshport
from meshport import MeshportError, brep
from brepfile import (BrepWriter, box, bump, circle_ring, cone, conic_prism, cylinder, move, parabola_ring, ring_prism,
                      sphere, torus, with_tables)
rounds = int(sys.argv[1])
files = []
for version, make in ((1, lambda w: box(w, 3, 2, 1, inward=(1,))), (2, lambda w: cylinder(w, 5, 20, flat_only=True)),
                      (1, lambda w: sphere(w, 7)), (1, lambda w: cone(w, 6, 10)), (1, lambda w: torus(w, 10, 3)),
                      (3, lambda w: bump(w, 30, 20, 10, 6, spline=True)), (1, lambda w: conic_prism(w, "hyperbola", 9, 5, ka=3, kb=2)[0]),
                      (1, lambda w: ring_prism(w, 9, parabola_ring(), side="surface")),
                      (2, lambda w: ring_prism(w, 9, circle_ring(5), flat_only=True)), (1, lambda w: torus(w, 10, 3, spline=True))):
    w = BrepWriter(version)
    root = make(w)
    with_tables(w)
    files.append(w.file(w.group("Co", root, (root, "+", w.location(move((50, 0, 0), 0.5))))))
rng = random.Random(21)
read = refused = 0
bad, slowest, start = [], 0.0, time.perf_counter()
for i in range(rounds):
    b = bytearray(files[i % len(files)])
    r = rng.random()
    if r < 0.3:
        b = b[:rng.randrange(len(b))]
    else:
        for _ in range(rng.randint(1, 6)):
            at = rng.randrange(len(b))
            b[at] = b[at] ^ (1 << rng.randrange(8)) if r < 0.7 else rng.choice(b"0123456789+-*.e \n")
    t = time.perf_counter()
    try:
        brep.read(bytes(b), detail="coarse")
        read += 1
    except MeshportError:
        refused += 1
    except BaseException as e:
        bad.append(f"{i}: {type(e).__name__}: {e}")
    slowest = max(slowest, time.perf_counter() - t)
print(f"read {read} refused {refused} crashed {len(bad)} slowest {slowest:.2f}s total {time.perf_counter() - start:.1f}s")
for line in bad[:5]:
    print(line)
sys.exit(1 if bad or slowest > 20 else 0)
"""


def test_damaged_file_loop():
    """Cut-short and bit-flipped files: 0 crashes and 0 hangs is the pass mark (its own Python, so a
    hang fails this test instead of stopping the run)."""
    # the child must load the meshport under test, not another copy that happens to be installed
    here = str(Path(meshport.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (here, os.environ.get("PYTHONPATH")) if p)}
    proc = subprocess.Popen([sys.executable, "-c", _DAMAGE, "3000"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, cwd=TESTS, env=env)
    try:
        out, _ = proc.communicate(timeout=300)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        pytest.fail("still running after 300 s")
    assert proc.returncode == 0, out
    assert " crashed 0 " in out, out
    assert int(out.split()[1]) > 20 and int(out.split()[3]) > 1500, out   # control: some still read, most are refused


def test_brep_on_the_command_line(tmp_path, capsys):
    from meshport.__main__ import main

    part = tmp_path / "part.brep"
    part.write_bytes(solid(cylinder, 5, 20))
    sizes = {}
    for detail in ("coarse", "normal", "fine"):
        assert main([str(part), str(tmp_path / f"{detail}.stl"), "--detail", detail]) == 0
        sizes[detail] = (tmp_path / f"{detail}.stl").stat().st_size
    assert sizes["coarse"] < sizes["normal"] < sizes["fine"]
    assert main([str(part), str(tmp_path / "plain.stl")]) == 0  # normal when nothing is said
    assert (tmp_path / "plain.stl").read_bytes() == (tmp_path / "normal.stl").read_bytes()
    raw = (tmp_path / "plain.stl").read_bytes()
    rec = np.frombuffer(raw, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84)
    assert np.allclose(np.ptp(rec["v"].reshape(-1, 3), axis=0), [10, 10, 20], atol=0.05)   # millimetres, Z up
    assert volume(rec["v"].astype(np.float64)) == pytest.approx(math.pi * 25 * 20, rel=1e-3)
    other = tmp_path / "part.brp"   # the other extension, and by its first lines whatever the extension
    other.write_bytes(part.read_bytes())
    odd = tmp_path / "part.dat"
    odd.write_bytes(part.read_bytes())
    assert len(triangles(meshport.load(other))) == len(triangles(meshport.load(odd))) == len(rec)
    assert len(triangles(meshport.load(part, detail="fine"))) > len(rec)
    # controls: a level there isn't, a damaged file, and help that says what the option is for
    with pytest.raises(SystemExit) as stop:
        main([str(part), str(tmp_path / "x.stl"), "--detail", "finest"])
    assert stop.value.code == 2 and not (tmp_path / "x.stl").exists()
    part.write_bytes(part.read_bytes()[:400])
    capsys.readouterr()
    assert main([str(part), str(tmp_path / "y.stl")]) == 1
    assert "BREP file is damaged" in capsys.readouterr().err and not (tmp_path / "y.stl").exists()
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "BREP" in capsys.readouterr().out
    assert "brep" in meshport.FORMATS and "brp" in meshport.FORMATS


def test_refusals_from_the_mesher_name_the_kind_of_file():
    """A face with no edges around it on a surface that does not close: refused, as a BREP file."""
    w = BrepWriter()
    endless = w.face(w.surface(plane((0, 0, 0), (0, 0, 1), (1, 0, 0))))
    root = box(w, 3, 2, 1)
    shell = next(i for i, s in enumerate(w.shapes) if s[0] == "Sh")
    kind, body, flags, parts = w.shapes[shell]
    w.shapes[shell] = (kind, body, flags, [*parts, ("+", endless, 0)])
    with pytest.raises(MeshportError, match="A face of this BREP file is a plane with no edges around it"):
        brep.read(w.file(root))
    w = BrepWriter()   # control: a sphere closes, and is a face all by itself
    surface = w.surface(f"4 {num((0, 0, 0), (0, 0, 1), (1, 0, 0), (0, 1, 0), 7)}")
    assert within(triangles(brep.read(w.file(w.solid(w.face(surface))))), 4 / 3 * math.pi * 343, 1e-3)
