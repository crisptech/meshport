"""IGES reading: the file itself (80-column lines, sections, delimiters, strings, units), curves
and surfaces, trimmed surfaces, the closing of loose faces into solids, colours, what gets refused
and damaged files. The files are written by hand in igesfile.py, each with a volume known from its
formula; every check has a control that must fail."""

import itertools
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from igesfile import (
    BUMP,
    TWO_PI,
    D,
    IgesWriter,
    ball_eighth,
    ball_part,
    ball_sliver,
    ball_window,
    bounded_box,
    bounded_spline_cone,
    box,
    brep_ball,
    brep_box,
    brep_cone,
    brep_cylinder,
    brep_spline_cone,
    brep_torus,
    bump,
    bump_volume,
    chords_area,
    cone,
    cylinder,
    ellipse_outline,
    hyperbola_outline,
    instance,
    named,
    parabola_outline,
    prism,
    slanted_cylinder,
    spline_ball,
    spline_ball_eighth,
    spline_ball_notched,
    spline_cone,
    spline_cone_cap,
    spline_cone_slanted,
    spline_cylinder,
    spline_torus,
    subfigure,
    turned,
)
from igesfile import solid as solid_of
from test_step import area, open_edges, triangles, volume

import meshport
from meshport import MeshportError, iges, stepmesh
from meshport.stepgeom import BSplineCurve, BSplineSurface, nearest_param
from meshport.stepmesh import _edge_pairs

TESTS = Path(__file__).parent


def made(make, *args, **more) -> bytes:
    keys = ("unit", "unit_name", "scale", "resolution", "delimiters", "start", "double")
    w = IgesWriter(**{k: more.pop(k) for k in keys if k in more})
    make(w, *args, **more)
    return w.file()


def mm(scene) -> np.ndarray:
    """The triangles of the STL a scene writes: millimetres, Z up, each mesh where it is put."""
    rec = np.frombuffer(meshport.write(scene, "stl"), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84)
    return rec["v"].astype(np.float64)


def meshes(scene) -> list:
    """Each mesh of a scene as its triangles in the file's own lengths (millimetres here)."""
    return [node.mesh.positions[node.mesh.corners.reshape(-1, 3)] for node, _ in scene.walk() if node.mesh is not None]


def solid(tri: np.ndarray, exact: float, rel: float = 1e-3) -> bool:
    """Whether a mesh is closed, faces outward and holds the volume its formula gives."""
    return open_edges(tri) == 0 and abs(volume(tri) - exact) <= rel * exact


# ---- the file itself

def test_a_box_is_twelve_triangles_in_millimetres_z_up():
    data = made(box)
    assert iges.detect(data) and meshport.read(data).roots[0].name == "IGES"   # found by its first line
    tri = mm(iges.read(data))
    assert len(tri) == 12 and open_edges(tri) == 0
    assert volume(tri) == pytest.approx(6000.0, rel=1e-9)
    assert np.allclose(tri.reshape(-1, 3).min(0), 0) and np.allclose(tri.reshape(-1, 3).max(0), [10, 20, 30])
    world = triangles(iges.read(data))   # the scene: metres, Y up
    assert np.allclose(np.ptp(world.reshape(-1, 3), axis=0), [0.010, 0.030, 0.020])
    assert not iges.detect(data[:72] + b"X" + data[73:])   # control: a first line that is not line 1 of a start section
    with pytest.raises(MeshportError, match="not an IGES file"):
        iges.read(data[:72] + b"X" + data[73:])


@pytest.mark.parametrize("unit, name, to_mm", [(2, "MM", 1.0), (1, "INCH", 25.4), (4, "FT", 304.8), (6, "M", 1000.0), (10, "CM", 10.0),
                                               (9, "UM", 0.001), (3, "CM", 10.0), (3, "in", 25.4), (0, "", 25.4)])
def test_units_by_flag_and_by_name(unit, name, to_mm):
    """The units flag decides; the name only when the flag is 3; nothing said is inches."""
    tri = mm(iges.read(made(box, unit=unit, unit_name=name)))
    assert volume(tri) == pytest.approx(6000.0 * to_mm ** 3, rel=1e-6)
    wrong = mm(iges.read(made(box, unit=2, unit_name="INCH")))   # control: a name that disagrees with its flag is not believed
    assert volume(wrong) == pytest.approx(6000.0, rel=1e-6)


def test_a_unit_that_is_only_named_and_not_known_is_refused_by_name():
    with pytest.raises(MeshportError, match="unit it calls 'FURLONG'"):
        iges.read(made(box, unit=3, unit_name="FURLONG"))
    with pytest.raises(MeshportError, match="damaged .*units flag 12"):
        iges.read(made(box, unit=12))


def test_model_scale():
    """The model scale is how many lengths of the file one real length is: a file at scale 2 holds a
    part half the size its numbers say."""
    assert volume(mm(iges.read(made(box, scale=2.0)))) == pytest.approx(6000.0 / 8, rel=1e-6)
    assert volume(mm(iges.read(made(box, scale=0.125)))) == pytest.approx(6000.0 * 512, rel=1e-6)
    with pytest.raises(MeshportError, match="damaged .*scale"):   # control
        iges.read(made(box, scale=0.0))


def test_delimiters_strings_and_exponents():
    """Other delimiters than comma and semicolon; strings that hold delimiters, an H and blanks, and
    run over the end of a line; numbers with a D for their exponent."""
    plain = mm(iges.read(made(box)))
    odd = made(box, delimiters="|!", start="a start section; with, delimiters 3Hin it")
    assert b"1H||1H!|" in odd and np.array_equal(mm(iges.read(odd)), plain)
    for pair in (",!", "|;"):
        assert np.array_equal(mm(iges.read(made(box, delimiters=pair))), plain)
    w = IgesWriter(unit=3, unit_name="MM", double=True)
    w.start = "x" * 200   # three lines of start section
    box(w)
    w.add(110, D(0.0), D(0.0), D(0.0), D(1.5e-7), D(0.0), D(0.0))
    text = w.text()
    assert "1.000000000000000D1," in text and "D-7," in text and sum(line[72:73] == "S" for line in text.splitlines()) == 3
    assert np.allclose(mm(iges.read(text.encode())), plain)
    w = IgesWriter()
    name = "a name, with; delimiters 5Hand an H in it, long enough to run over the end of its line and on"
    shade = w.add(314, 20.0, 40.0, 60.0, name)
    box(w, colour=-shade)
    node = iges.read(w.file()).roots[0].children[0]
    assert [m.name for m in node.materials] == [name] and node.materials[0].base_color == pytest.approx((0.2, 0.4, 0.6, 1.0))
    with pytest.raises(MeshportError, match="damaged .*delimiters"):   # control: a delimiter that could be part of a number
        iges.read(made(box).replace(b",,13H", b"1H.,,", 1))


def test_line_ends_and_lines_without_any():
    data = made(cylinder)
    plain = mm(iges.read(data))
    assert np.array_equal(mm(iges.read(data.replace(b"\n", b"\r\n"))), plain)
    assert np.array_equal(mm(iges.read(data.replace(b"\n", b"\r"))), plain)
    assert np.array_equal(mm(iges.read(data.replace(b"\n", b""))), plain)   # 80 columns each, nothing between them
    stripped = b"\n".join(line.rstrip() for line in data.split(b"\n")) + b"\n\n\n"   # (every line still has its column 73)
    assert np.array_equal(mm(iges.read(stripped)), plain)
    with pytest.raises(MeshportError, match="damaged"):   # control: one column gone out of the middle of the file
        iges.read(data.replace(b"\n", b"")[:1000] + data.replace(b"\n", b"")[1001:])


def test_a_record_longer_than_its_directory_entry_says_is_still_read():
    """The directory counts the lines of each entity's parameters; a count that is too small or not
    there is not believed over the record's own end mark."""
    w = IgesWriter()
    bump(w)
    for e in w.entries:
        if e["kind"] in (126, 128):
            assert len(w.record(e["kind"], e["params"])) > 1
            e["lines"] = 1 if e["kind"] == 128 else 0
    data = w.file()
    assert solid(meshes(iges.read(data))[0], bump_volume())
    at = data.rindex(b";")   # control: a record without its end mark is not read on into the next entity's
    with pytest.raises(MeshportError, match="damaged .*without an end"):
        iges.read(data[:at] + b"," + data[at + 1:])


def test_the_compressed_and_the_binary_form_are_refused_by_name():
    data = made(box)
    flagged = b" " * 72 + b"C      1\n" + data
    with pytest.raises(MeshportError, match="compressed form of IGES"):
        iges.read(flagged)
    assert iges.detect(flagged) and meshport.read  # (still told to be IGES, so the refusal is the reader's)
    with pytest.raises(MeshportError, match="compressed form of IGES"):
        meshport.read(flagged)
    with pytest.raises(MeshportError, match="binary form of IGES"):
        iges.read(b" " * 72 + b"B      1\n" + data)
    assert len(mm(iges.read(data))) == 12   # control


# ---- curves and surfaces

@pytest.mark.parametrize("detail, most", [("coarse", 2.5e-3), ("normal", 1e-3), ("fine", 2.5e-4)])
def test_cylinder_at_each_detail(detail, most):
    tri = mm(iges.read(made(cylinder), detail=detail))
    exact = math.pi * 25 * 20
    assert open_edges(tri) == 0 and 0 < exact - volume(tri) <= most * exact
    assert area(tri) == pytest.approx(2 * math.pi * 25 + TWO_PI * 5 * 20, rel=most)


def test_detail_levels_differ_and_a_wrong_one_is_refused():
    data = made(cylinder)
    counts = [len(mm(iges.read(data, detail=d))) for d in ("coarse", "normal", "fine")]
    assert counts[0] < counts[1] < counts[2]
    assert len(mm(meshport.read(data, detail="fine"))) == counts[2] and len(mm(meshport.read(data))) == counts[1]
    with pytest.raises(MeshportError, match="Detail is one of"):
        iges.read(data, detail="finest")


@pytest.mark.parametrize("how", [{}, {"flat": True}, {"flat": True, "prefer": 1}, {"flat": True, "prefer": 2}, {"whole": True}])
def test_a_boundary_in_space_in_the_surface_or_not_given(how):
    """The side of a cylinder with its boundary as curves in space, as curves in the surface's own
    parameters (used when the file prefers them), with both, and with none at all (the surface's
    own limits are then its boundary): the same solid every time."""
    tri = meshes(iges.read(made(cylinder, **how)))
    assert len(tri) == 1 and solid(tri[0], math.pi * 25 * 20)
    assert np.allclose(tri[0].reshape(-1, 3).min(0), [-5, -5, 0], atol=0.01) and np.allclose(tri[0].reshape(-1, 3).max(0), [5, 5, 20], atol=0.01)


def test_a_boundary_given_only_in_the_parameters_of_a_plane_is_refused_by_name():
    w = IgesWriter()
    plane = w.plane((0.0, 0.0, 1.0), 0.0)
    square = w.composite([w.line(a, b) for a, b in (((0, 0, 0), (1, 0, 0)), ((1, 0, 0), (1, 1, 0)), ((1, 1, 0), (0, 1, 0)), ((0, 1, 0), (0, 0, 0)))])
    w.trimmed(plane, w.on_surface(plane, 0, square))
    with pytest.raises(MeshportError, match="only in the parameters of a plane"):
        iges.read(w.file())
    w = IgesWriter()   # control: the same curves, said to be in space
    plane = w.plane((0.0, 0.0, 1.0), 0.0)
    square = w.composite([w.line(a, b) for a, b in (((0, 0, 0), (1, 0, 0)), ((1, 0, 0), (1, 1, 0)), ((1, 1, 0), (0, 1, 0)), ((0, 1, 0), (0, 0, 0)))])
    w.trimmed(plane, w.on_surface(plane, square))
    assert area(meshes(iges.read(w.file()))[0]) == pytest.approx(1.0)


@pytest.mark.parametrize("whole", [False, True])
def test_a_free_form_face(whole):
    """A block with a Bezier patch on top: its volume is the rectangle times the mean height of the
    patch's control points."""
    tri = meshes(iges.read(made(bump, whole=whole)))
    assert len(tri) == 1 and solid(tri[0], bump_volume())
    flat = np.full((3, 3), 4.0)   # control: the patch without its bump holds another volume
    assert solid(meshes(iges.read(made(bump, heights=flat, whole=whole)))[0], 12 * 8 * 4.0, 1e-9)
    assert bump_volume() != pytest.approx(12 * 8 * 4.0, rel=0.1) and float(BUMP.max()) == 10.0


@pytest.mark.parametrize("how", ["conic", "spline", "bezier", "points"])
def test_a_parabola_four_ways(how):
    """y = x^2 between x = -2 and 2 under a line, swept 6 up: as a conic arc, a parametric spline, a
    Bezier curve and a line of 21 points (which holds a little less). The upper rim is written the
    way the lower one runs."""
    tri = meshes(iges.read(made(lambda w: prism(w, parabola_outline(w, how)))))
    exact = (chords_area() if how == "points" else 32 / 3) * 6
    assert len(tri) == 1 and solid(tri[0], exact, 2e-4 if how == "points" else 1e-3)
    assert np.allclose(tri[0].reshape(-1, 3).min(0), [-2, 0, 0], atol=1e-3)
    assert 32 / 3 - chords_area() > 2e-3 * 32 / 3   # control: the two outlines are told apart by their volumes


def test_a_surface_swept_from_too_many_straight_pieces_is_refused_by_name():
    def many(w):
        xs = np.linspace(-2.0, 2.0, 400)
        path = w.add(106, 2, len(xs), *np.stack([xs, xs * xs, np.zeros(len(xs))], axis=1).ravel(), form=12, status="00010000")
        w.trimmed(w.tabulated(path, (-2.0, 4.0, 6.0)), 0)

    with pytest.raises(MeshportError, match="swept from a curve of 399 pieces"):
        iges.read(made(many))


def test_an_ellipse_and_a_hyperbola():
    tri = meshes(iges.read(made(lambda w: prism(w, ellipse_outline(w, 6.0, 3.0)))))
    assert len(tri) == 1 and solid(tri[0], math.pi * 6 * 3 * 6)
    w = IgesWriter()
    outline, flat = hyperbola_outline(w)
    prism(w, outline)
    tri = meshes(iges.read(w.file()))
    assert len(tri) == 1 and solid(tri[0], flat * 6)
    assert flat * 6 != pytest.approx(math.pi * 6 * 3 * 6, rel=0.5)   # control: two different solids


def moved_in_its_plane(w: IgesWriter, angle: float, shift) -> None:
    """Turns everything in a file of prisms about the z axis and shifts it, by rewriting the numbers:
    lines, the far points of swept surfaces, matrices, and the conic arcs that have no matrix, whose
    six coefficients then stand for a conic that is not in the standard position any more."""
    c, s = math.cos(angle), math.sin(angle)
    r, t = np.array([[c, -s], [s, c]]), np.asarray(shift, float)
    for e in w.entries:
        p = e["params"]
        if e["kind"] == 110:
            p[0:2], p[3:5] = (r @ p[0:2] + t).tolist(), (r @ p[3:5] + t).tolist()
        elif e["kind"] == 122:
            p[1:3] = (r @ p[1:3] + t).tolist()
        elif e["kind"] == 124:
            rows = np.array(p[:12], float).reshape(3, 4)
            rows[:2] = r @ rows[:2]
            rows[:2, 3] += t
            p[:12] = rows.ravel().tolist()
        elif e["kind"] == 104 and not e["matrix"]:
            q = r @ np.array([[p[0], p[1] / 2], [p[1] / 2, p[2]]]) @ r.T
            line = r @ np.array([p[3], p[4]])
            p[0:6] = [q[0, 0], 2 * q[0, 1], q[1, 1], *(line - 2 * q @ t), p[5] + t @ q @ t - line @ t]
            p[7:9], p[9:11] = (r @ p[7:9] + t).tolist(), (r @ p[9:11] + t).tolist()


@pytest.mark.parametrize("which", ["ellipse", "hyperbola", "parabola"])
def test_a_conic_out_of_the_standard_position(which):
    """The specification asks for conic arcs in the standard position (centred, or with their tip, at
    the origin, their axes along x and y), and a file that doesn't keep to it is read all the same:
    its six coefficients say which conic it is, wherever it lies."""
    def build(w, angle=0.7, shift=(3.0, -2.0)):
        outline, flat = (ellipse_outline(w), math.pi * 18.0) if which == "ellipse" else hyperbola_outline(w) if which == "hyperbola" \
            else (parabola_outline(w), 32.0 / 3)
        prism(w, outline)
        moved_in_its_plane(w, angle, shift)
        return flat

    w = IgesWriter()
    flat = build(w)
    assert any(e["kind"] == 104 and abs(e["params"][1]) > 1e-3 and abs(e["params"][3]) > 1e-3 for e in w.entries)   # an x y term, an x term
    tri = meshes(iges.read(w.file()))
    assert len(tri) == 1 and solid(tri[0], flat * 6)
    w = IgesWriter()   # control: the same solid where it was is somewhere else
    build(w, 0.0, (0.0, 0.0))
    still = meshes(iges.read(w.file()))[0]
    turn = np.array([[math.cos(0.7), -math.sin(0.7)], [math.sin(0.7), math.cos(0.7)]])
    back = (tri[0].reshape(-1, 3)[:, :2] - [3.0, -2.0]) @ turn   # (moved back, the turned solid is in the other's place)
    there = still.reshape(-1, 3)[:, :2]
    assert np.allclose(back.min(0), there.min(0), atol=0.02) and np.allclose(back.max(0), there.max(0), atol=0.02)
    assert not np.allclose(tri[0].reshape(-1, 3)[:, :2].min(0), there.min(0), atol=0.5)


def test_matrices_turn_shift_mirror_and_place_each_other():
    """A cylinder whose every entity is placed by a matrix: turned and shifted, mirrored (form 1), and
    by a matrix that is itself placed by another."""
    def placed(w, rows, form=0, outer=None):
        m = w.matrix(rows, form, matrix=0 if outer is None else w.matrix(outer))
        first = len(w.entries)
        cylinder(w)
        for e in w.entries[first + 2:]:   # (not the axis and the line turned about it: they go where their surface goes)
            if e["kind"] == 124 or (e["kind"] in (100, 110, 108, 120) and not e["matrix"]):
                e["matrix"] = m   # (the upper rim has a matrix of its own: that one is placed by the one for everything)

    exact = math.pi * 25 * 20
    turn = [[0.0, 0.0, 1.0, 100.0], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]   # z -> x, x -> y, y -> z
    tri = meshes(iges.read(made(placed, turn)))[0]
    assert solid(tri, exact) and np.allclose(tri.reshape(-1, 3).min(0), [100, -5, -5], atol=0.01)
    mirror = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0]]
    tri = meshes(iges.read(made(placed, mirror, 1)))[0]
    assert solid(tri, exact) and np.allclose(tri.reshape(-1, 3).min(0), [-5, -5, -20], atol=0.01)
    lift = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 7.0]]
    tri = meshes(iges.read(made(placed, turn, 0, lift)))[0]
    assert solid(tri, exact) and np.allclose(tri.reshape(-1, 3).min(0), [100, -5, 2], atol=0.01)
    with pytest.raises(MeshportError, match="damaged .*flattens"):   # control
        iges.read(made(placed, [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]))


# ---- closing loose faces

def test_loose_faces_are_closed_into_a_solid_and_the_report_counts_the_edges(monkeypatch):
    data = made(box)
    found = iges.report(data)
    assert [(m["faces"], m["shared_edges"], m["free_edges"], m["closed"]) for m in found["meshes"]] == [(6, 12, 0, True)]
    assert found["meshes"][0]["tolerance"] == pytest.approx(1e-6 * math.sqrt(10 ** 2 + 20 ** 2 + 30 ** 2))
    assert iges.read(data).roots[0].children[0].name == "solid 1"
    for other, exact in ((cylinder, math.pi * 25 * 20), (bump, bump_volume())):
        found = iges.report(made(other))["meshes"]
        assert len(found) == 1 and found[0]["free_edges"] == 0 and found[0]["closed"]
        assert solid(meshes(iges.read(made(other)))[0], exact)
    # control: with no edge taken for another, every face is a mesh of its own and nothing is closed
    monkeypatch.setattr(iges, "_along", lambda one, other, tol: None)
    found = iges.report(data)["meshes"]
    assert [(m["faces"], m["shared_edges"], m["free_edges"]) for m in found] == [(1, 0, 4)] * 6
    assert [open_edges(tri) for tri in meshes(iges.read(data))] == [4] * 6


def test_a_sheet_stays_open_and_is_reported_open():
    """A box without its lid is an open sheet: nothing is closed over, and the report says which
    edges are free."""
    data = made(box, skip=(5,))
    found = iges.report(data)["meshes"]
    assert [(m["faces"], m["shared_edges"], m["free_edges"], m["closed"]) for m in found] == [(5, 8, 4, False)]
    scene = iges.read(data)
    tri = meshes(scene)[0]
    assert open_edges(tri) == 4 and len(tri) == 10 and area(tri) == pytest.approx(2200.0 - 200.0)
    assert scene.roots[0].children[0].name == "surface 1"
    assert open_edges(meshes(iges.read(made(box)))[0]) == 0   # control: with its lid it is closed


@pytest.mark.parametrize("turn", [0.0, 25.0, 90.0, -140.0])
def test_a_hole_drawn_wrongly_for_one_face_takes_the_other_faces_edge(turn, monkeypatch):
    """gmsh writes the ellipse a cylinder leaves in a plane turned within that plane, for the plane alone:
    the part came out open there. The side's edge lies on both surfaces, so it stands for both."""
    data = made(slanted_cylinder, turn=turn)
    found = iges.report(data)["meshes"]
    assert [(m["faces"], m["free_edges"], m["closed"]) for m in found] == [(3, 0, True)]
    tri, = meshes(iges.read(data, detail="fine"))
    assert solid(tri, math.pi * 25 * 20, 1e-3)
    top = tri[np.abs(tri[:, :, 2] - 20 - 0.6 * tri[:, :, 0]).max(1) < 1e-3]  # (the lid lies in its plane, within the cylinder)
    assert len(top) and np.linalg.norm(top[:, :, :2], axis=2).max() < 5.001
    monkeypatch.setattr(iges._Reader, "_misdrawn", staticmethod(lambda *a: []))
    assert (sum(m["free_edges"] for m in iges.report(data)["meshes"]) == 0) == (turn == 0.0)


def test_which_way_the_wrongly_drawn_edge_runs(monkeypatch):
    real, seen = iges._Reader._misdrawn, []
    monkeypatch.setattr(iges._Reader, "_misdrawn", staticmethod(lambda *a: seen.append(real(*a)) or seen[-1]))
    for back in (False, True):  # (the side runs along its ellipse backwards)
        assert iges.report(made(slanted_cylinder, turn=25.0, back=back))["meshes"][0]["closed"]
    assert [found[0][2] for found in seen] == [True, False]


@pytest.mark.parametrize("how", [{"grown": 1.03}, {"grown": 0.97, "turn": 90.0}, {"stretch": 1.2}, {"shift": 0.7}, {"lift": 0.1},
                                 {"turn": 25.0, "lids": 2}])
def test_another_hole_near_by_is_left_as_it_is(how):
    """A larger, a smaller or a longer ring round the same middle, one beside it, one in a plane just above, and two lids that could each be the one."""
    assert not any(m["closed"] for m in iges.report(made(slanted_cylinder, **how))["meshes"])


def test_two_solids_that_touch_are_not_merged():
    """Two boxes with a whole face in common: four boundary pieces run along each edge of that face.
    Each box is closed by its own six faces, and they stay two meshes."""
    def two(w, gap=0.0):
        box(w)
        box(w, lo=(10.0 + gap, 0.0, 0.0), hi=(20.0 + gap, 20.0, 30.0))

    data = made(two)
    found = iges.report(data)["meshes"]
    assert [(m["faces"], m["shared_edges"], m["free_edges"]) for m in found] == [(6, 12, 0), (6, 12, 0)]
    parts = meshes(iges.read(data))
    assert len(parts) == 2 and all(solid(p, 6000.0, 1e-9) for p in parts)
    assert sorted(float(p[..., 0].min()) for p in parts) == [0.0, 10.0]
    apart = meshes(iges.read(made(two, gap=5.0)))   # control: the same two boxes apart
    assert len(apart) == 2 and all(solid(p, 6000.0, 1e-9) for p in apart)


def test_solids_that_only_lie_near_each_other_are_not_joined():
    """Two boxes a hundredth of a millimetre apart (far more than the tolerance, far less than their
    size) and a sheet a hundredth above a box: nothing of one is taken for the other's."""
    def near(w):
        box(w)
        box(w, lo=(10.01, 0.0, 0.0), hi=(20.01, 20.0, 30.0))
        box(w, lo=(0.0, 0.0, 30.01), hi=(10.0, 20.0, 40.0), skip=(0, 1, 2, 3, 4))   # one loose face over the first box

    found = iges.report(made(near))["meshes"]
    assert sorted((m["faces"], m["shared_edges"], m["free_edges"]) for m in found) == [(1, 0, 4), (6, 12, 0), (6, 12, 0)]
    parts = meshes(iges.read(made(near)))
    assert sorted(len(p) for p in parts) == [2, 12, 12]
    assert all(solid(p, 6000.0, 1e-9) for p in parts if len(p) == 12)


@pytest.mark.parametrize("shift, closed", [(1e-7, True), (2e-5, True), (2e-4, False), (0.05, False)])
def test_a_face_off_its_neighbours_by_less_and_by_more_than_the_tolerance(shift, closed):
    """The lid of a box moved sideways (along x and y both, by shift times the root of two): within the
    tolerance (a millionth of the model's size, 3.7e-5 here) its edges are its neighbours' edges and
    the solid is closed; beyond it they are not, the lid's four edges and its neighbours' four stay
    free, and the mesh is left open, as the file is."""
    shift /= math.sqrt(2.0)
    data = made(box, moved={5: (shift, shift, 0.0)})
    found = iges.report(data)["meshes"]
    tri = np.concatenate(meshes(iges.read(data)))
    if closed:
        assert [(m["faces"], m["shared_edges"], m["free_edges"]) for m in found] == [(6, 12, 0)]
        assert open_edges(tri) == 0 and volume(tri) == pytest.approx(6000.0, rel=1e-5)
    else:
        assert sorted((m["faces"], m["shared_edges"], m["free_edges"]) for m in found) == [(1, 0, 4), (5, 8, 4)]
        assert open_edges(tri) == 8


def test_the_tolerance_a_file_names_is_used_up_to_a_limit():
    """A file that says its finest length is 0.001 closes a gap of 0.0005; one that claims a
    tolerance of a tenth of the model is not believed past a ten-thousandth of its size."""
    gap = {5: (5e-4, 0.0, 0.0)}
    assert not iges.report(made(box, moved=gap))["meshes"][0]["closed"]   # control: at the usual tolerance it stays open
    found = iges.report(made(box, moved=gap, resolution=1e-3))["meshes"]
    assert len(found) == 1 and found[0]["closed"] and found[0]["tolerance"] == pytest.approx(1e-3)
    wide = iges.report(made(box, moved={5: (0.05, 0.05, 0.0)}, resolution=4.0))["meshes"]
    assert len(wide) == 2 and wide[0]["tolerance"] == pytest.approx(1e-4 * math.sqrt(1400), rel=1e-2)


def test_the_pieces_of_one_boundary_meet_at_one_corner():
    """A boundary is one closed curve: where one of its pieces ends and the next begins is one corner
    by what the file says, also when its numbers put the two a little apart (a line of the lid that
    stops 0.001 short, 27 times the tolerance for ends found by nearness). A gap wider than the
    coarsest tolerance a file is believed to mean (a ten-thousandth of the size) is left a gap."""
    data = made(box, short={5: (1, 1e-3)})
    found = iges.report(data)["meshes"]
    assert [(m["faces"], m["shared_edges"], m["free_edges"]) for m in found] == [(6, 12, 0)]
    tri = meshes(iges.read(data))[0]
    assert open_edges(tri) == 0 and volume(tri) == pytest.approx(6000.0, rel=1e-4)
    wide = iges.report(made(box, short={5: (1, 0.01)}))["meshes"]   # control
    assert sum(m["free_edges"] for m in wide) > 0


def test_faces_are_turned_to_face_out_of_the_solid():
    """A trimmed surface does not say which side is the outside: every solid comes out with a
    positive volume, whichever way its planes look and its boundaries run."""
    def inward(w, flip):
        first = len(w.entries)
        box(w)
        planes = [e for e in w.entries[first:] if e["kind"] == 108]
        for k in flip:
            planes[k]["params"][:4] = [-float(v) for v in planes[k]["params"][:4]]   # the same plane, looking the other way

    for flip in ((), (0, 3, 5), (0, 1, 2, 3, 4, 5)):
        tri = meshes(iges.read(made(inward, flip)))[0]
        assert open_edges(tri) == 0 and volume(tri) == pytest.approx(6000.0, rel=1e-9)
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        centre = tri.reshape(-1, 3).mean(0)
        assert (np.einsum("ij,ij->i", normals, tri.mean(1) - centre) > 0).all()


# ---- colours, hidden faces, parts of other entities

def test_colours_by_number_and_by_definition():
    w = IgesWriter()
    teal = w.add(314, 20.0, 40.0, 60.0, "teal")
    first = len(w.entries)
    box(w)
    faces = [e for e in w.entries[first:] if e["kind"] == 144]
    for k, e in enumerate(faces):
        e["colour"] = (2, 2, -teal, -teal, 0, 0)[k]   # red on x, teal on y, none on z
    node = iges.read(w.file()).roots[0].children[0]
    looks = {m.name: m.base_color for m in node.materials}
    assert looks == {"red": (1.0, 0.0, 0.0, 1.0), "teal": pytest.approx((0.2, 0.4, 0.6, 1.0)), "default": looks["default"]}
    tri = node.mesh.positions[node.mesh.corners.reshape(-1, 3)]
    by_name = {}
    for slot, material in enumerate(node.materials):
        by_name[material.name] = area(tri[node.mesh.face_materials == slot])
    assert by_name == pytest.approx({"red": 2 * 600.0, "teal": 2 * 300.0, "default": 2 * 200.0})
    plain = iges.read(made(box)).roots[0].children[0]   # control: a file without colours has no materials
    assert plain.materials == [] and plain.mesh.face_materials is None
    one = iges.read(made(box, colour=5)).roots[0].children[0]
    assert [m.name for m in one.materials] == ["yellow"] and one.mesh.face_materials is None


def test_blanked_faces_and_parts_of_other_entities_are_left_out():
    """A face marked as not shown is left out, and so is one that is only a part of another entity,
    a note or a definition: a box with one more face of each kind over it is still the box."""
    def more(w, status):
        box(w)
        box(w, lo=(0.0, 0.0, 40.0), hi=(10.0, 20.0, 50.0), skip=(0, 1, 2, 3, 4), status=status)

    for status in ("01000000", "00010000", "00000100", "00000200", "00030600"):
        tri = meshes(iges.read(made(more, status)))
        assert len(tri) == 1 and solid(tri[0], 6000.0, 1e-9), status
    for status in ("00000000", "00020000", "00000003"):   # control: shown, by itself or as a member of a group
        assert len(meshes(iges.read(made(more, status)))) == 2, status
    with pytest.raises(MeshportError, match="no surfaces"):
        iges.read(made(box, status="01000000"))


# ---- refusals, damaged and hostile files

def test_what_is_not_read_is_refused_by_name():
    w = IgesWriter()
    plane = w.plane((0.0, 0.0, 1.0), 0.0)
    w.trimmed(w.add(140, 0.0, 0.0, 1.0, 2.0, plane, status="00010000"), 0)
    with pytest.raises(MeshportError, match="a surface without limits that is used whole, which meshport doesn't read"):
        iges.read(w.file())
    w = IgesWriter()
    plane = w.plane((0.0, 0.0, 1.0), 0.0)
    w.trimmed(w.add(140, 0.0, 0.0, 1.0, 2.0, plane, status="00010000", matrix=w.matrix(np.eye(4))), 0)
    with pytest.raises(MeshportError, match="an offset surface placed by a matrix of its own, which meshport doesn't read"):
        iges.read(w.file())
    w = IgesWriter()
    plane = w.plane((0.0, 0.0, 1.0), 0.0)
    w.face(plane, [[w.add(130, w.line((0, 0, 0), (1, 0, 0)), 3, w.line((0, 0, 0), (1, 1, 0)), 2, 2, 0.1, 0.0, 0.1, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0,
                          status="00010000")]])
    with pytest.raises(MeshportError, match="an offset curve whose distance is given by another curve"):
        iges.read(w.file())
    w = IgesWriter()
    box(w)
    next(e for e in w.entries if e["kind"] == 110)["matrix"] = w.matrix(np.eye(4), form=10)
    with pytest.raises(MeshportError, match="a transformation matrix of form 10, which meshport doesn't read"):
        iges.read(w.file())
    w = IgesWriter()
    w.add(116, 1.0, 2.0, 3.0, 0)
    w.line((0, 0, 0), (1, 0, 0), )
    with pytest.raises(MeshportError, match="no surfaces in it"):
        iges.read(w.file())
    # geometry beside faces that are read is not skipped: a surface that stands by itself
    knots = [0.0, 0.0, 1.0, 1.0]
    patch = [[(0.0, 0.0, 50.0), (0.0, 1.0, 50.0)], [(1.0, 0.0, 50.0), (1.0, 1.0, 50.0)]]
    w = IgesWriter()
    box(w)
    w.entries[(w.bspline_surface(1, 1, patch, knots, knots) - 1) // 2]["status"] = "00000000"
    with pytest.raises(MeshportError, match=r"a rational B-spline surface \(entity 128\) that stands by itself"):
        iges.read(w.file())
    for status in ("00010000", "01000000", "00000200"):   # control: as a part of another entity, not shown, or a definition
        w = IgesWriter()
        box(w)
        w.entries[(w.bspline_surface(1, 1, patch, knots, knots) - 1) // 2]["status"] = status
        w.add(186, 1, 1, 0, status=status)
        w.add(110, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0)   # (a curve by itself is left out)
        assert len(mm(iges.read(w.file()))) == 12


@pytest.mark.parametrize("damage, why", [
    (lambda d: d[:len(d) // 2], "damaged"),
    (lambda d: d[:len(d) - 81], "damaged .*ends before"),
    (lambda d: d.replace(b"110,", b"11O,", 1), "damaged"),
    (lambda d: d.replace(b",10.0,", b", INF,", 1), "damaged .*without a value"),
    (lambda d: d.replace(b",10.0,", b", NAN,", 1), "damaged .*without a value"),
    (lambda d: d.replace(b"144,1,1,0,13;   ", b"144,9999,1,0,13;", 1), "damaged .*no entity 9999"),
    (lambda d: d.replace(b"144,1,1,0,", b"144,3,1,0,", 1), "damaged .*used as a surface and is a line"),
    (lambda d: d.replace(b"102,4,3,5,7,9;  ", b"102,400,3,5,7,9;", 1), "damaged .*composite"),
    (lambda d: d.replace(b"     110", b"     999", 2), "damaged"),
])
def test_damaged_files_give_a_clear_error(damage, why):
    data = made(box)
    assert len(mm(iges.read(data))) == 12   # control: undamaged it reads
    with pytest.raises(MeshportError, match=why):
        iges.read(damage(data))


def test_hostile_files_are_bounded():
    w = IgesWriter()   # a curve made of itself
    plane = w.plane((0.0, 0.0, 1.0), 0.0)
    loop = w.composite([0, 0])
    w.entries[-1]["params"] = [2, loop, loop]
    w.trimmed(plane, w.on_surface(plane, loop))
    with pytest.raises(MeshportError, match="without end"):
        iges.read(w.file())
    w = IgesWriter()   # a matrix placed by itself
    m = w.matrix(np.eye(4))
    w.entries[-1]["matrix"] = m
    cylinder(w)
    for e in w.entries:
        if e["kind"] == 120:
            e["matrix"] = m
    with pytest.raises(MeshportError, match="without end"):
        iges.read(w.file())
    w = IgesWriter()   # counts far past the file's end
    cylinder(w)
    for e in w.entries:
        if e["kind"] == 102:
            e["params"][0] = 400_000_000
        if e["kind"] == 120:
            e["params"][3] = 4.0e9
    with pytest.raises(MeshportError, match="damaged"):
        iges.read(w.file())
    data = made(cylinder)   # a circle of 5e12 on a height of 20
    huge = data.replace(b"5.0,0.0,5.0,0.0;  ", b"5E12,0.0,5E12,0.0;")
    assert huge != data and len(huge) == len(data)
    try:
        iges.read(huge, detail="fine")
    except MeshportError:
        pass


_DAMAGE = r"""
import random, sys, time
import meshport
from meshport import MeshportError, iges
from igesfile import IgesWriter, box, bump, cylinder, ellipse_outline, hyperbola_outline, parabola_outline, prism
rounds = int(sys.argv[1])
files = []
for make in (lambda w: box(w, colour=3), lambda w: cylinder(w, flat=True, prefer=1), lambda w: cylinder(w, whole=True), bump,
             lambda w: bump(w, whole=True), lambda w: prism(w, ellipse_outline(w)), lambda w: prism(w, hyperbola_outline(w)[0]),
             lambda w: prism(w, parabola_outline(w, "spline")), lambda w: prism(w, parabola_outline(w, "conic")),
             lambda w: (box(w), box(w, lo=(10, 0, 0), hi=(20, 20, 30)))):
    w = IgesWriter()
    make(w)
    files.append(w.file())
rng = random.Random(33)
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
            b[at] = b[at] ^ (1 << rng.randrange(8)) if r < 0.7 else rng.choice(b"0123456789+-,;.EDH \n")
    t = time.perf_counter()
    try:
        iges.read(bytes(b), detail="coarse")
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
    assert int(out.split()[1]) > 20 and int(out.split()[3]) > 1000, out   # control: some still read, most are refused


def test_iges_on_the_command_line(tmp_path, capsys):
    from meshport.__main__ import main

    part = tmp_path / "part.igs"
    part.write_bytes(made(cylinder))
    sizes = {}
    for detail in ("coarse", "normal", "fine"):
        assert main([str(part), str(tmp_path / f"{detail}.stl"), "--detail", detail]) == 0
        sizes[detail] = (tmp_path / f"{detail}.stl").stat().st_size
    assert sizes["coarse"] < sizes["normal"] < sizes["fine"]
    assert main([str(part), str(tmp_path / "plain.stl")]) == 0   # normal when nothing is said
    assert (tmp_path / "plain.stl").read_bytes() == (tmp_path / "normal.stl").read_bytes()
    raw = (tmp_path / "plain.stl").read_bytes()
    rec = np.frombuffer(raw, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84)
    assert np.allclose(np.ptp(rec["v"].reshape(-1, 3), axis=0), [10, 10, 20], atol=0.05)   # millimetres, Z up
    assert volume(rec["v"].astype(np.float64)) == pytest.approx(math.pi * 25 * 20, rel=1e-3)
    other = tmp_path / "part.iges"   # the other ending, and by its first line whatever the ending
    other.write_bytes(part.read_bytes())
    odd = tmp_path / "part.dat"
    odd.write_bytes(part.read_bytes())
    assert len(triangles(meshport.load(other))) == len(triangles(meshport.load(odd))) == len(rec)
    assert len(triangles(meshport.load(part, detail="fine"))) > len(rec)
    assert main([str(part), str(tmp_path / "part.glb")]) == 0 and (tmp_path / "part.glb").stat().st_size > 1000
    # controls: a level there isn't, a damaged file, writing, and help that names the format
    with pytest.raises(SystemExit) as stop:
        main([str(part), str(tmp_path / "x.stl"), "--detail", "finest"])
    assert stop.value.code == 2 and not (tmp_path / "x.stl").exists()
    with pytest.raises(MeshportError, match="reads IGES files but can't write them"):
        meshport.write(meshport.load(part), "igs")
    part.write_bytes(part.read_bytes()[:900])
    capsys.readouterr()
    assert main([str(part), str(tmp_path / "y.stl")]) == 1
    assert "IGES file is damaged" in capsys.readouterr().err and not (tmp_path / "y.stl").exists()
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "IGES" in capsys.readouterr().out
    assert "igs" in meshport.FORMATS and "iges" in meshport.FORMATS


# ---- faces of spheres and cones, and boundaries given twice

@pytest.mark.parametrize("upper", [True, False])
@pytest.mark.parametrize("flat", [True, False])
def test_a_ball_cut_in_two(upper, flat):
    """The part of a ball above a plane and the part below it: the same circle bounds both faces of
    the sphere, and which one is meant is told by the line to the pole that the boundary runs along
    and back, and by the boundary in the sphere's own parameters when the file has it."""
    cap = math.pi * 4 ** 2 * (3 * 7 - 4) / 3
    exact = cap if upper else 4 / 3 * math.pi * 7 ** 3 - cap
    tri = meshes(iges.read(made(ball_part, upper=upper, flat=flat)))
    assert len(tri) == 1 and solid(tri[0], exact)
    assert cap != pytest.approx(4 / 3 * math.pi * 7 ** 3 - cap, rel=0.5)   # control: the two parts are told apart by volume


@pytest.mark.parametrize("backwards", [False, True])
def test_a_face_of_a_sphere_lies_on_the_side_its_parameters_enclose(backwards, monkeypatch):
    """A window on a sphere, its boundary given in space only: a closed curve on a sphere has the
    sphere on both sides, and the face is the side that does not reach over the line where the
    sphere's parameters begin and end, whichever way round the boundary is written."""
    window = 49.0 * (math.sin(0.9) - math.sin(0.2)) * 1.2
    data = made(ball_window, backwards=backwards)
    assert area(meshes(iges.read(data))[0]) == pytest.approx(window, rel=2e-3)
    # control: going by the way the boundary runs alone, one of the two ways round gives the rest of the sphere
    monkeypatch.setattr(iges._Reader, "_side", staticmethod(lambda face, segs: True))
    sides = [area(meshes(iges.read(made(ball_window, backwards=way)))[0]) for way in (False, True)]
    assert sorted(sides) == pytest.approx([window, 4 * math.pi * 49.0 - window], rel=2e-3)


@pytest.mark.parametrize("detail", ["coarse", "normal", "fine"])
@pytest.mark.parametrize("how", [{"bent": True}, {"bent": False, "apart": 0.005}, {"bent": True, "turned": True},
                                 {"bent": True, "turned": True, "prefer": 1}, {"bent": False}],
                         ids=["bent", "apart", "turned", "turned_preferred", "plain"])
def test_a_small_face_of_a_sphere_is_meshed_on_its_own_side(detail, how, monkeypatch):
    """A small face of a sphere written as a surface of revolution, its boundary given both in space
    and in the sphere's parameters. Which side of the boundary is the face is told by the boundary in
    the parameters; a point taken a little inside it there (the reader's way until this test) can lie
    outside the face: where the curve there bends into the face, a polygon through a few of its points
    runs outside the face ("bent"), and where the file draws it a little further out than the curve in
    space ("apart"). And the angle up the half circle the sphere is turned from may be counted from
    the circle's own start, as the specification counts an arc's angle ("turned": a whole turn on),
    also where the file says to take the boundary from the parameters ("turned_preferred"). The face
    must come out as itself, not as the rest of the sphere."""
    w = IgesWriter()
    _, exact = ball_sliver(w, **how)
    rest = 4 * math.pi * 49.0 - exact
    tri = meshes(iges.read(w.file(), detail=detail))
    assert len(tri) == 1 and area(tri[0]) == pytest.approx(exact, rel=2e-3)
    # control: the other side of the same boundary is the rest of the sphere, which the check tells apart
    monkeypatch.setattr(iges._Reader, "_side", staticmethod(lambda face, segs: False))
    other = area(meshes(iges.read(w.file(), detail=detail))[0])
    assert other == pytest.approx(rest, rel=2e-3) and rest > 10 * exact


@pytest.mark.parametrize("detail", ["coarse", "normal", "fine"])
def test_an_eighth_of_a_sphere_whose_boundary_leaves_out_its_pole(detail, monkeypatch):
    """A face that is the whole of its surface of revolution, an eighth of a sphere, its boundary in the
    parameters leaving out the pole's own edge (it jumps along the line of the pole, as files write
    it). The polygon through that boundary there is one long straight step, which is the curve itself
    (the line of the pole), and does not make the face's every place too near its boundary to tell
    its side by (as a place's distance to the polygon against the polygon's longest step did)."""
    w = IgesWriter()
    _, exact = ball_eighth(w)
    tri = meshes(iges.read(w.file(), detail=detail))
    assert len(tri) == 1 and area(tri[0]) == pytest.approx(exact, rel=2e-3)
    monkeypatch.setattr(iges._Reader, "_side", staticmethod(lambda face, segs: False))  # control: the other side
    assert area(meshes(iges.read(w.file(), detail=detail))[0]) == pytest.approx(7 * exact, rel=2e-3)


def enclosed_area(at, loops: list, rows: int = 160) -> float:
    """The area of a surface (at: its point at (u, v)) over the part of its parameters that the loops
    (polygons there) enclose, even-odd: rows across u, each summed along v by Gauss's three points."""
    a = np.concatenate(loops)
    b = np.concatenate([np.roll(p, -1, axis=0) for p in loops])
    lo, hi = a.min(0), a.max(0)
    h = (hi[0] - lo[0]) / rows
    total = 0.0
    gx, gw = np.array([-math.sqrt(0.6), 0.0, math.sqrt(0.6)]), np.array([5 / 9, 8 / 9, 5 / 9])
    du, dv = 1e-6 * (hi[0] - lo[0]), 1e-6 * (hi[1] - lo[1])
    for u in lo[0] + (np.arange(rows) + 0.5) * h:
        cut = (a[:, 0] <= u) != (b[:, 0] <= u)
        v = np.sort(a[cut, 1] + (u - a[cut, 0]) * (b[cut, 1] - a[cut, 1]) / (b[cut, 0] - a[cut, 0]))
        for v0, v1 in zip(v[0::2], v[1::2]):
            pieces = max(1, math.ceil((v1 - v0) / ((hi[1] - lo[1]) / 48)))
            s = v0 + (v1 - v0) * (np.arange(pieces)[:, None] + (gx + 1) / 2) / pieces
            pts = np.stack([np.full(s.size, u), s.ravel()], axis=1)
            su = (at(pts + [du, 0.0]) - at(pts - [du, 0.0])) / (2 * du)
            sv = (at(pts + [0.0, dv]) - at(pts - [0.0, dv])) / (2 * dv)
            total += h * (v1 - v0) / pieces / 2 * float((np.linalg.norm(np.cross(su, sv), axis=1) * np.tile(gw, pieces)).sum())
    return total


def faces_against_their_boundaries(data: bytes, detail: str, monkeypatch) -> list:
    """(meshed area, the area its boundaries enclose in its surface's parameters) for every face whose
    boundaries the file gives there: worked out from the file's own curves there and its surface,
    apart from how the reader lays the face out. The guard against a closed mesh of the wrong shape,
    which no count of open edges finds. (Not for a boundary written more than once round its surface's
    parameters, as gmsh writes some faces that reach round a seam: its polygon there crosses itself.)"""
    loops: dict = {}
    got: list = []
    real_boundary, real_mesh = iges._Reader._boundary, iges._Reader._mesh

    def boundary(self, face, number, pointer, edges):
        flat = iges._int(self.file.fields(self.file.at(pointer))[2])
        if flat and face.surface.at is not None and face.surface.domain is not None:
            pieces = [c.f(np.linspace(c.lo, c.hi, 33))[:, :2] for group in self._groups(flat) for c in group]
            for k in range(1, len(pieces)):  # end to end
                if np.linalg.norm(pieces[k][-1] - pieces[k - 1][-1]) < np.linalg.norm(pieces[k][0] - pieces[k - 1][-1]):
                    pieces[k] = pieces[k][::-1]
            uv = np.concatenate([p[:-1] for p in pieces])
            ends = np.array(face.surface.domain).reshape(2, 2)
            for c in (0, 1):  # an angle counted from another start: a whole turn back onto the domain
                uv[:, c] += TWO_PI * round((ends[c].sum() - uv[:, c].min() - uv[:, c].max()) / (2 * TWO_PI))
            loops.setdefault(id(face), (face, []))[1].append(uv)
        return real_boundary(self, face, number, pointer, edges)

    def mesh(self, faces, edges, members, q, flat_uses=None):
        positions, tri, owners = out = real_mesh(self, faces, edges, members, q, flat_uses)
        for number in members:
            face = faces[number]
            if id(face) in loops:
                got.append((area(positions[tri[owners == number]]), enclosed_area(face.surface.at, loops[id(face)][1])))
        return out

    monkeypatch.setattr(iges._Reader, "_boundary", boundary)
    monkeypatch.setattr(iges._Reader, "_mesh", mesh)
    iges.read(data, detail=detail)
    monkeypatch.undo()
    return got


@pytest.mark.parametrize("make, how", [(ball_part, {"upper": True}), (ball_part, {"upper": False}), (ball_sliver, {}),
                                       (ball_sliver, {"bent": False}), (ball_sliver, {"turned": True}), (spline_ball, {}),
                                       (spline_ball_notched, {"fold": False}), (spline_torus, {}), (spline_ball_eighth, {}),
                                       (spline_cone_cap, {}), (ball_eighth, {})],
                         ids=["upper", "lower", "sliver", "level", "turned", "ball", "notched", "torus", "eighth", "cone_cap", "eighth_120"])
def test_every_face_covers_what_its_boundary_encloses_in_its_parameters(make, how, monkeypatch):
    """Every face whose boundary the file gives in its surface's parameters is meshed over the area that
    boundary encloses there, within 1%; on a closed surface the other side of the same boundary is far
    from it (the check could fail). Control: a sphere's face turned to its other side is caught."""
    got = faces_against_their_boundaries(made(make, **how), "normal", monkeypatch)
    assert got and all(abs(meshed - inside) <= 0.01 * inside for meshed, inside in got)
    if make is ball_sliver:
        monkeypatch.setattr(iges._Reader, "_side", staticmethod(lambda face, segs: False))
        wrong = faces_against_their_boundaries(made(make, **how), "normal", monkeypatch)
        assert any(abs(meshed - inside) > 0.01 * inside for meshed, inside in wrong)


@pytest.mark.parametrize("tip", [0.0, -1.6e-10, 1e-10])
def test_a_cone_whose_line_ends_on_the_axis_to_the_last_digit_or_not(tip):
    """A line turned about an axis it ends on is a cone, also when the file's numbers put that end a
    hair to either side of the axis; its boundary may start with the line to the tip and back."""
    tri = meshes(iges.read(made(cone, tip=tip)))
    assert len(tri) == 1 and solid(tri[0], math.pi * 36 * 10 / 3)
    assert not solid(meshes(iges.read(made(cone, height=5.0, tip=tip)))[0], math.pi * 36 * 10 / 3)   # control: half as high


def test_a_surface_of_revolution_written_past_a_whole_turn():
    def wide(w):
        cylinder(w)
        for e in w.entries:
            if e["kind"] == 120:
                e["params"][2:4] = [-1.0, 7.5]

    tri = meshes(iges.read(made(wide)))
    assert len(tri) == 1 and solid(tri[0], math.pi * 25 * 20)
    with pytest.raises(MeshportError, match="damaged .*turned from 2.0 to 1.0"):   # control
        iges.read(made(wide).replace(b"-1.0,7.5;", b"2.0,1.0; "))


def test_a_boundary_given_twice_that_is_not_in_one_place():
    """A boundary may come both as curves in space and as curves in its surface's parameters. Where the
    two are not in one place, the one at fault is left: a curve in space whose pieces don't meet
    (the upper rim of a cylinder's side, written 3 to one side), or a curve in the parameters that
    doesn't close when the file prefers that one. The report counts both."""
    def shifted(w, **how):
        cylinder(w, **how)
        rim = next(e for e in w.entries if e["kind"] == 124)
        rim["params"][3] = 3.0

    exact = math.pi * 25 * 20
    for prefer in (None, 2, 0):   # (whatever the file prefers but the parameters)
        data = made(shifted, flat=True, prefer=prefer)
        found = iges.report(data)
        assert (found["boundaries_given_twice"], found["of_those_not_in_one_place"]) == (1, 1)
        assert [m["closed"] for m in found["meshes"]] == [True]
        tri = meshes(iges.read(data))
        assert len(tri) == 1 and solid(tri[0], exact)
    sound = iges.report(made(cylinder, flat=True))   # control: the same file with its rim in place
    assert (sound["boundaries_given_twice"], sound["of_those_not_in_one_place"]) == (1, 0)
    alone = iges.report(made(shifted))   # control: without the second form there is nothing to go by, and the solid stays open
    assert alone["boundaries_given_twice"] == 0 and not all(m["closed"] for m in alone["meshes"])

    def torn(w):   # the boundary in the parameters stops short of where it began, and the file prefers it
        cylinder(w, flat=True, prefer=1)
        lines = [e for e in w.entries if e["kind"] == 110 and e["params"][2] == 0.0 and e["params"][5] == 0.0 and e["params"][4] == TWO_PI]
        lines[1]["params"][3] = 0.5

    data = made(torn)
    found = iges.report(data)
    assert (found["boundaries_given_twice"], found["of_those_not_in_one_place"]) == (1, 1)
    assert solid(meshes(iges.read(data))[0], exact)


# ---- edges that one face has in one piece and the face next to it in several

@pytest.mark.parametrize("off, resolution, closed", [(0.0, 1e-6, True), (2e-5, 1e-6, True), (7.5e-3, 1e-6, False),
                                                     (2e-3, 1.0, True), (7.5e-3, 1.0, False)])
def test_an_edge_in_two_pieces_beside_a_face_that_has_it_in_one(off, resolution, closed):
    """The lid of a box has one of its four edges in two pieces, the side next to it has that edge in
    one: the one piece is cut where the two meet, and the box is closed. The place they meet at may
    lie off the edge by less than the tolerance (3.7e-5 here; with a file that names a coarse one, a
    ten-thousandth of the size at most, 3.7e-3), never by more: 2e-4 of the size (7.5e-3) is left open."""
    data = made(box, split={5: (1, 0.4, off)}, resolution=resolution)
    found = iges.report(data)["meshes"]
    tri = meshes(iges.read(data))
    if closed:
        assert [(m["faces"], m["shared_edges"], m["free_edges"], m["closed"]) for m in found] == [(6, 13, 0, True)]
        assert len(tri) == 1 and solid(tri[0], 6000.0, 1e-4)   # (the corner itself is where the lid has it: up to 2e-3 off the side's plane)
    else:
        assert [(m["faces"], m["shared_edges"], m["free_edges"], m["closed"]) for m in found] == [(6, 11, 3, False)]
        assert open_edges(tri[0]) == 3


@pytest.mark.parametrize("cuts", [(0, 180), (90, 270), (10, 100, 200)])
def test_a_circle_in_one_piece_beside_the_same_circle_in_pieces(cuts, monkeypatch):
    """The side of a cylinder has its upper circle in one piece that starts at angle 0; the disc above
    has the circle in two or three arcs that start somewhere else: each is cut at the other's corners."""
    data = made(cylinder, lid_cuts=cuts)
    found = iges.report(data)["meshes"]
    assert len(found) == 1 and found[0]["closed"] and found[0]["free_edges"] == 0
    tri = meshes(iges.read(data))
    assert len(tri) == 1 and solid(tri[0], math.pi * 25 * 20)
    monkeypatch.setattr(iges, "MAX_CUT_WORK", 0)   # control: with no edge cut, the circle and its pieces stay free
    assert not any(m["closed"] for m in iges.report(data)["meshes"])


def test_edges_that_run_along_each_other_for_part_of_their_length():
    """The lid of a box moved 0.05 along two of its edges: those two run along the sides' edges for
    all but 0.05 of their length and are joined to them there (each cut at the other's end); the
    other two lie 0.05 off their neighbours and stay free. One mesh, open where the file is."""
    data = made(box, moved={5: (0.05, 0.0, 0.0)})
    found = iges.report(data)["meshes"]
    assert [(m["faces"], m["shared_edges"], m["free_edges"], m["closed"]) for m in found] == [(6, 10, 8, False)]
    assert open_edges(meshes(iges.read(data))[0]) == 8
    apart = iges.report(made(box, moved={5: (0.05, 0.03, 0.0)}))["meshes"]   # control: off all four, nothing is joined
    assert sorted((m["faces"], m["shared_edges"], m["free_edges"]) for m in apart) == [(1, 0, 4), (5, 8, 4)]


# ---- closed and pointed B-spline surfaces: laid out by the boundary in the surface's own parameters

CONE, TORUS, BALL = math.pi * 36 * 10 / 3, 2 * math.pi ** 2 * 10 * 9, 4 / 3 * math.pi * 343


def laid_out(monkeypatch) -> list:
    """Records, for every face that could be laid out by its parameter curves, whether it was."""
    seen: list = []
    real = iges._Reader._rings

    def spy(self, face, segs, flats, q):
        seen.append(real(self, face, segs, flats, q) is not None)
        return real(self, face, segs, flats, q)

    monkeypatch.setattr(iges._Reader, "_rings", spy)
    return seen


@pytest.mark.parametrize("make, how, exact", [
    (spline_cone, {}, CONE), (spline_cone, {"cuts": ()}, CONE), (spline_cone, {"space": False}, CONE), (spline_cone, {"prefer": 1}, CONE),
    (spline_cone, {"points": "flat"}, CONE), (spline_cone, {"points": "both"}, CONE), (spline_cone_cap, {}, CONE),
    (spline_cone_slanted, {}, CONE), (spline_torus, {}, TORUS), (spline_torus, {"space": False}, TORUS), (spline_ball, {}, BALL),
    (spline_ball, {"whole": True}, BALL), (spline_ball_eighth, {}, BALL / 8), (spline_ball_notched, {"fold": False}, BALL)])
def test_a_closed_or_pointed_spline_surface_is_laid_out_by_its_own_parameters(make, how, exact, monkeypatch):
    """Cones with their tip, balls and a torus written as rational B-spline surfaces, whose faces run
    along the line where the parameters begin and end and over the points the surface runs into:
    where the file gives a boundary in the surface's parameters, the face is laid out by it."""
    seen = laid_out(monkeypatch)
    tri = meshes(iges.read(made(make, **how)))
    assert len(tri) == 1 and solid(tri[0], exact, 2e-3)
    assert seen and all(seen)
    if make is not spline_ball:   # control: the same solid without its first face is open
        assert open_edges(np.concatenate(meshes(iges.read(made(make, skip=(0,), **how))))) > 0


def test_curves_in_the_parameters_are_gone_by_only_where_the_points_are(monkeypatch):
    """A boundary whose curves in the parameters lie somewhere else than its curves in space (0.3 of
    the cone's height further up) is not laid out by them: the report counts it, and the face is laid
    out from its points, as a face without such curves is."""
    seen = laid_out(monkeypatch)
    for how in ({"shift": (0.0, 0.3)}, {"flat": False}):
        del seen[:]
        data = made(spline_cone, **how)
        tri = meshes(iges.read(data))
        assert len(tri) == 1 and solid(tri[0], CONE, 2e-3) and seen == [False]
    assert iges.report(made(spline_cone, shift=(0.0, 0.3)))["of_those_not_in_one_place"] == 1
    assert iges.report(made(spline_cone))["of_those_not_in_one_place"] == 0


@pytest.mark.parametrize("detail", ["coarse", "normal", "fine"])
def test_a_face_cut_open_along_the_seam_and_written_on_the_other_side_of_it(detail, monkeypatch):
    """A face that reaches right round a ball is cut open along the line where the parameters begin
    and end. Some senders write each walk along that line running on into what lies on the line's
    other side: the boundary is then wider than one turn of the parameters and lies over the
    neighbouring faces. It is the same face as the one that fits in one turn, and is laid out so."""
    data = made(spline_ball_notched)
    tri = meshes(iges.read(data, detail=detail))
    assert len(tri) == 1 and solid(tri[0], BALL, {"coarse": 5e-3, "normal": 2e-3, "fine": 5e-4}[detail])
    monkeypatch.setattr(iges._Reader, "_refold", staticmethod(lambda seg, laid, near: None))   # control: not folded again, it can't be laid out
    with pytest.raises(MeshportError, match="cut open along its B-spline surface's seam and yet runs on past it"):
        iges.read(data, detail=detail)


def test_two_triangles_back_to_back_enclose_nothing_and_are_dropped():
    positions = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, -0.1]])
    solid_ = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]
    owners = np.zeros(6, np.int64)
    pos, tri, own = iges._without_flaps(positions, np.array([*solid_, [1, 2, 4], [2, 1, 4]]), owners)
    assert len(pos) == 4 and len(own) == 4 and sorted(map(tuple, tri.tolist())) == sorted(map(tuple, solid_))
    pos, tri, own = iges._without_flaps(positions, np.array([*solid_, [1, 2, 4], [2, 4, 1]]), owners)   # control: the same triangle twice is kept
    assert len(pos) == 5 and len(tri) == 6


# ---- the same meshes with less work and less memory: each faster way against the way it replaces

@pytest.mark.parametrize("degree, count", [(1, 4), (2, 9), (3, 12), (8, 40)])
def test_the_reader_works_out_its_splines_as_stepgeom_does_to_the_last_bit(degree, count):
    """The reader evaluates the B-spline curves and surfaces of a file without the slopes stepgeom also
    works out, a column at a time: the same steps on the same numbers, so the same points to the last
    bit, between the knots, on them (one of them twice) and past both ends."""
    rng = np.random.default_rng(degree)
    knots = np.concatenate([np.zeros(degree + 1), np.sort(rng.random(count - degree - 1)), np.ones(degree + 1)])
    knots[degree + 2] = knots[degree + 1]
    curve = BSplineCurve(degree, rng.random((count, 3)) * 50, knots, 0.5 + rng.random(count))
    t = np.concatenate([rng.random(500) * 1.2 - 0.1, knots, [0.0, 1.0]])
    assert iges._spline_at(curve, t).tobytes() == curve.evaluate(t, wrap=False).tobytes()
    kv = np.array([0.0, 0.0, 0.0, 0.4, 0.7, 1.0, 1.0, 1.0])
    surface = BSplineSurface(degree, 2, rng.random((count, 5, 3)) * 50, knots, kv, 0.5 + rng.random((count, 5)))
    uv = np.concatenate([np.stack([rng.random(500) * 1.2 - 0.1, rng.random(500) * 1.2 - 0.1], axis=1), np.stack([knots, knots], axis=1)])
    assert iges._surface_at(surface, uv).tobytes() == surface.evaluate(uv).tobytes()
    # control: a curve with one weight a part in a million million off is another curve, and the comparison sees it
    off = BSplineCurve(degree, curve.points, knots, curve.cw[:, 3] * np.where(np.arange(count) == count // 2, 1 + 1e-12, 1.0))
    assert iges._spline_at(off, t).tobytes() != curve.evaluate(t, wrap=False).tobytes()


def dropped_one_by_one(at, flat, points, reach, close, count=65):
    """How the reader found the parameters of the points of one edge before it looked for all the edges
    of a face together (as at 058ce50): each piece of the curve, each half of it, by nearest_param."""
    n = len(points)
    best, along, uv = np.full(n, np.inf), np.zeros(n), np.zeros((n, 2))
    for k, c in enumerate(flat):
        def lifted(t, c=c):
            return at(c.f(t)[:, :2])

        middle = (c.lo + c.hi) / 2
        for lo, hi in ((c.lo, middle), (middle, c.hi)):
            t = nearest_param(lifted, lo, hi, points, np.linspace(lo, hi, 17 if c.kind == "line" else count))
            off = np.linalg.norm(lifted(t) - points, axis=1)
            nearer = off < best
            best[nearer], along[nearer], uv[nearer] = off[nearer], k + (t[nearer] - c.lo) / (c.hi - c.lo), c.f(t[nearer])[:, :2]
    if not (best <= reach).all():
        return None
    if n > 2:
        ends = np.stack([flat[0].f(np.array([flat[0].lo]))[0, :2], flat[-1].f(np.array([flat[-1].hi]))[0, :2]])
        start, end = at(ends)
        for i, j in ((0, 1), (n - 1, n - 2)):
            if np.linalg.norm(points[i] - start) <= close and np.linalg.norm(points[i] - end) <= close:
                uv[i] = ends[0] if along[j] < len(flat) / 2 else ends[1]
    return uv


def test_the_points_of_a_face_are_looked_for_together_and_come_to_the_same_places():
    """The points of every edge of a face are dropped on their curves in the surface's parameters all
    at once: each by the same steps as when it was looked for by itself, so each comes to the same
    place, to the last bit. A torus as a B-spline surface; curves in its parameters of degree 8 with
    many pieces (as gmsh writes them), straight lines, a line once round that ends where it starts, a
    curve of two pieces; and a point too far from its curve."""
    rng = np.random.default_rng(7)
    ring = [(13.0, 0.0), (13.0, 3.0), (10.0, 3.0), (7.0, 3.0), (7.0, 0.0), (7.0, -3.0), (10.0, -3.0), (13.0, -3.0), (13.0, 0.0)]
    net, weights = turned(ring, [1.0, math.sqrt(0.5)] * 4 + [1.0])
    around = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 4.0])
    torus = BSplineSurface(2, 2, net, around, around, weights)

    def spline(degree, points, old):
        knots = np.concatenate([np.zeros(degree + 1), np.linspace(0, 1, len(points) - degree + 1)[1:-1], np.ones(degree + 1)])
        s = BSplineCurve(degree, points, knots)
        f = (lambda t: s.evaluate(t, wrap=False)) if old else (lambda t: iges._spline_at(s, t))
        return iges._Curve(f, 0.0, 1.0, marks=np.linspace(0, 1, 9), spline=s)

    def line(a, b):
        a, b = np.array([*a, 0.0]), np.array([*b, 0.0])
        return iges._Curve(lambda t: a + t[:, None] * (b - a), 0.0, 1.0, "line", (a, b))

    path = np.stack([np.linspace(0.3, 3.6, 60), 1.0 + 0.6 * np.sin(np.linspace(0, 6, 60)), np.zeros(60)], axis=1)
    shapes = [lambda old: [spline(8, path, old)], lambda old: [line((0.5, 2.5), (3.5, 3.2))], lambda old: [line((0.0, 3.5), (4.0, 3.5))],
              lambda old: [line((1.0, 0.2), (2.0, 0.6)), spline(3, path[::-6][:8], old)]]
    jobs_new, jobs_old = [], []
    for k, shape in enumerate(shapes):
        flat_old, flat_new = shape(True), shape(False)
        along = [(c, np.sort(rng.random(40))) for c in flat_old]
        points = np.concatenate([torus.evaluate(c.f(t)[:, :2]) for c, t in along]) + rng.normal(0.0, 1e-4, (40 * len(flat_old), 3))
        if k == 2:   # (a line once round: its first and last point at the place where it starts and ends)
            points = np.concatenate([torus.evaluate(np.array([[0.0, 3.5]])), points, torus.evaluate(np.array([[4.0, 3.5]]))])
        jobs_old.append((flat_old, points))
        jobs_new.append((flat_new, points))
    far = jobs_new[1][1].copy()
    far[5] += 9.0
    jobs_old.append((jobs_old[1][0], far))
    jobs_new.append((jobs_new[1][0], far))
    reach, close = 1.0, 1e-3
    got = iges._dropped(lambda uv: iges._surface_at(torus, uv), jobs_new, reach, close)
    was = [dropped_one_by_one(torus.evaluate, flat, points, reach, close) for flat, points in jobs_old]
    assert got[-1] is None and was[-1] is None
    assert all(a.tobytes() == b.tobytes() for a, b in zip(got[:-1], was[:-1]))
    assert (got[2][0] == [0.0, 3.5]).all() and (got[2][-1] == [4.0, 3.5]).all()
    coarser = [dropped_one_by_one(torus.evaluate, flat, points, reach, close, count=33) for flat, points in jobs_old[:1]]
    assert coarser[0].tobytes() != got[0].tobytes()   # control: a search by other steps comes to other places, and is seen to


def facing_at_058ce50(positions, tri, owners):
    """iges._facing as it was at 058ce50 (every side's sort key kept to the end, the corners of every
    triangle as one table for the closed check): what the leaner one is held to."""
    n = int(tri.max()) + 1
    a, b = tri.ravel(), tri[:, [1, 2, 0]].ravel()
    key = np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    start = np.flatnonzero(np.concatenate([[True], ks[1:] != ks[:-1]]))
    count = np.diff(np.concatenate([start, [len(ks)]]))
    two = start[count == 2]
    h1, h2 = order[two], order[two + 1]
    f1, f2 = owners[h1 // 3], owners[h2 // 3]
    against = (a[h1] < b[h1]) == (a[h2] < b[h2])
    differ = f1 != f2
    links = np.unique(np.stack([f1[differ], f2[differ], against[differ]], axis=1), axis=0)
    next_to: dict = {}
    for p, q, turn in links.tolist():
        next_to.setdefault(p, []).append((q, turn))
        next_to.setdefault(q, []).append((p, turn))
    turned_: dict = {}
    for first in np.unique(owners).tolist():
        if first in turned_:
            continue
        turned_[first] = False
        todo = [first]
        while todo:
            p = todo.pop()
            for q, turn in next_to.get(p, ()):
                if q not in turned_:
                    turned_[q] = turned_[p] != bool(turn)
                    todo.append(q)
    flip = np.zeros(int(owners.max()) + 1, bool)
    for face, state in turned_.items():
        flip[face] = state
    tri = tri.copy()
    rows = flip[owners]
    tri[rows] = tri[rows][:, ::-1]
    if (count == 2).all():
        p = positions[tri] - positions.mean(0)
        if float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum()) < 0:
            tri = tri[:, ::-1]
    return tri


def globe(rows: int, cols: int):
    """A closed mesh of a ball: rows x cols quads (and fans at the poles), in 12 faces, half of them
    turned over, the whole inside out."""
    lat = np.linspace(-np.pi / 2, np.pi / 2, rows + 1)[1:-1]
    lon = np.linspace(0, 2 * np.pi, cols, endpoint=False)
    pts = np.concatenate([[[0.0, 0.0, -1.0]], np.stack([np.cos(lat)[:, None] * np.cos(lon), np.cos(lat)[:, None] * np.sin(lon),
                                                       np.repeat(np.sin(lat)[:, None], cols, 1)], axis=-1).reshape(-1, 3), [[0.0, 0.0, 1.0]]])
    def ring(r, c):
        return 1 + r * cols + c % cols

    tri = [[0, ring(0, c + 1), ring(0, c)] for c in range(cols)]
    for r in range(rows - 2):
        for c in range(cols):
            tri += [[ring(r, c), ring(r, c + 1), ring(r + 1, c + 1)], [ring(r, c), ring(r + 1, c + 1), ring(r + 1, c)]]
    tri += [[len(pts) - 1, ring(rows - 2, c), ring(rows - 2, c + 1)] for c in range(cols)]
    tri = np.array(tri, np.int32)
    owners = (np.arange(len(tri)) * 12 // len(tri)).astype(np.int32)
    turned_over = owners % 2 == 1
    tri[turned_over] = tri[turned_over][:, ::-1]
    return pts, tri[:, ::-1].copy(), owners


def test_a_spline_surface_gives_the_same_points_a_few_thousand_at_a_time():
    """The mesher asks a face's surface for 16,384 places (with their normals) at a time; a spline
    surface of an IGES file works them out 4,096 at a time, each place by the same arithmetic: the
    same numbers to the last bit, while what it holds at once is a third or less (on generated-nurbs/
    sphere_flat at fine that was the reader's peak: 61 MB against gmsh's 57, 53 MB now)."""
    import tracemalloc
    net, weights = turned([[7.0, -7.0], [7.0, 0.0], [7.0, 7.0]], [1.0, math.sqrt(0.5), 1.0])
    ku, kv = [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4], [0, 0, 0, 1, 1, 1]
    lots = iges._Spline(2, 2, net, np.array(ku, float), np.array(kv, float), weights)
    whole = BSplineSurface(2, 2, net, np.array(ku, float), np.array(kv, float), weights)
    uv = np.random.default_rng(5).random((16384, 2)) * [4.0, 1.0]
    for a, b in zip((lots.evaluate(uv), *lots.slopes(uv), *lots.point_normal(uv)),
                    (whole.evaluate(uv), *whole.slopes(uv), *whole.point_normal(uv))):
        assert a.tobytes() == b.tobytes()
    peaks = []
    for surface in (lots, whole):
        tracemalloc.start()
        surface.point_normal(uv)
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    assert peaks[0] * 3 < peaks[1]   # (control: all 16,384 at once hold three times as much or more)
    assert lots.evaluate(uv[:10]).tobytes() == whole.evaluate(uv[:10]).tobytes()   # a few: asked for at once, as before


def test_faces_are_turned_as_before_with_a_fraction_of_the_memory():
    """Turning a mesh's faces to agree and to face out of the solid gives the same triangles as it did
    at 058ce50, while what it holds at once stays below 48 bytes a triangle (it was over 250 at
    058ce50, where on a file of 280,000 triangles the reader's peak was 140 MB, and 80 after that,
    with a list of the order of every side and the sides sorted by it)."""
    import tracemalloc
    positions, tri, owners = globe(300, 400)
    assert open_edges(positions[tri]) == 0
    iges._facing(positions, tri, owners)   # (once, unmeasured: what numpy loads at its first use isn't the mesh's)
    peaks = {}
    for name, how in (("now", iges._facing), ("before", facing_at_058ce50)):
        tracemalloc.start()
        before = tracemalloc.get_traced_memory()[0]
        got = how(positions, tri, owners)
        peaks[name] = (tracemalloc.get_traced_memory()[1] - before) / len(tri)
        tracemalloc.stop()
        peaks[name + " tri"] = got
    assert peaks["now tri"].tobytes() == peaks["before tri"].tobytes()
    assert volume(positions[peaks["now tri"]]) > 0 and peaks["now"] < 48
    assert peaks["before"] > 250   # control: the way it was is over the mark, so the mark can be missed
    open_ = tri[np.any(tri == 0, axis=1) == 0]   # (and on an open mesh, the pole fan left out: faces agree, nothing more)
    assert iges._facing(positions, open_, owners[np.any(tri == 0, axis=1) == 0]).tobytes() == \
        facing_at_058ce50(positions, open_, owners[np.any(tri == 0, axis=1) == 0]).tobytes()


@pytest.mark.parametrize("points", [300, 2**31])  # (the second: too many for an edge and a side in one number)
def test_edge_pairs_are_the_edges_of_exactly_two_triangles(points):
    """Over more sides than are worked on at once, with edges of one, two and more triangles."""
    tri = np.random.default_rng(3).integers(0, 300, (20_000, 3)).astype(np.int32)
    sides: dict = {}
    for n, row in enumerate(tri.tolist()):
        for k in range(3):
            a, b = row[k], row[(k + 1) % 3]
            sides.setdefault((min(a, b), max(a, b)), []).append(3 * n + k)
    expected = [tuple(sides[edge]) for edge in sorted(sides) if len(sides[edge]) == 2]
    got = [pair for h1, h2 in _edge_pairs(tri, points) for pair in zip(h1.tolist(), h2.tolist())]
    assert got == expected and len(expected) > 1000
    assert {len(s) for s in sides.values()} >= {1, 2, 3}   # (control: there are edges that must be left out)
    assert not iges._closed(tri) and iges._closed(globe(20, 30)[1])


@pytest.mark.parametrize("make, most", [(brep_torus, 97.0), (brep_ball, 107.0)])
def test_the_mesher_finishes_a_dense_mesh_in_little_room(make, most, monkeypatch):
    """What Mesher.finish holds at once beyond what it was given, per triangle made, at the finest
    setting: 106 bytes (torus) and 115 (ball) before the sides were sorted where they lie and the
    triangles turned to the points' numbers where they lie; 89 and 100 since."""
    import tracemalloc
    data, extra = in_a_solid(make), []
    iges.read(data, detail="fine")   # (once, unmeasured)
    real = stepmesh.Mesher.finish

    def finish(self):
        held = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        out = real(self)
        extra.append((tracemalloc.get_traced_memory()[1] - held) / len(out[1]))
        assert len(out[1]) > 100_000
        return out

    monkeypatch.setattr(stepmesh.Mesher, "finish", finish)
    tracemalloc.start()
    iges.read(data, detail="fine")
    tracemalloc.stop()
    assert extra and max(extra) < most


def flaps_at_058ce50(positions, tri, owners, last_first=False):
    """iges._without_flaps as it was at 058ce50 (the three corners sorted one after the other); last_first:
    triangles with the same corners taken in the other order (a control)."""
    low = tri.argmin(1)
    turned_ = np.stack([tri[np.arange(len(tri)), (low + k) % 3] for k in range(3)], axis=1)
    key = np.stack([turned_[:, 0], np.minimum(turned_[:, 1], turned_[:, 2]), np.maximum(turned_[:, 1], turned_[:, 2])], axis=1)
    order = np.lexsort(np.vstack([-np.arange(len(tri)), key.T[::-1]]) if last_first else key.T[::-1])
    alike = np.flatnonzero((key[order][1:] == key[order][:-1]).all(1))
    drop = np.zeros(len(tri), bool)
    for h in alike.tolist():
        a, b = order[h], order[h + 1]
        if not drop[a] and not drop[b] and turned_[a, 1] != turned_[b, 1]:
            drop[a] = drop[b] = True
    tri, owners = tri[~drop], owners[~drop]
    used = np.zeros(len(positions), bool)
    used[tri] = True
    return positions[used], (np.cumsum(used) - 1).astype(tri.dtype)[tri], owners


def test_flaps_are_found_as_before():
    """Pairs of triangles back to back are found by one number for their three corners, sorted as the
    three one after the other were: the same pairs go as before."""
    rng = np.random.default_rng(3)
    tri = np.array([t for t in itertools.combinations(range(25), 3)])   # 2,300 triangles, no two with the same corners
    tri = rng.permuted(tri, axis=1)
    pick = rng.choice(len(tri), 300, replace=False)
    tri = np.concatenate([tri, tri[pick][:, ::-1], tri[pick[:50]]])   # turned copies (flaps) and plain copies (kept)
    positions, owners = rng.random((25, 3)), rng.integers(0, 5, len(tri))
    got, was = iges._without_flaps(positions, tri, owners), flaps_at_058ce50(positions, tri, owners)
    assert all(np.array_equal(x, y) for x, y in zip(got, was))
    assert len(got[1]) == len(tri) - 2 * 300   # (each turned copy went with the triangle it is back to back with)
    other = flaps_at_058ce50(positions, tri, owners, last_first=True)   # control: another pairing of the same triangles is seen
    assert not all(np.array_equal(x, y) for x, y in zip(got, other))


@pytest.mark.parametrize("detail", ["coarse", "normal", "fine"])
def test_a_spline_surface_straight_one_way_is_cut_along_its_straight_lines(detail):
    """A cylinder written as a B-spline surface is straight along its second parameter, as a cylinder is
    along its axis: it is laid out as a cylinder is, triangles from rim to rim along the straight lines,
    about as many as the same cylinder written as a surface of revolution takes (its rims, B-spline
    curves, are cut into a few more points than arcs are), not tens of times more; and it is as close to
    its formula as that one."""
    plain = meshes(iges.read(made(cylinder), detail=detail))[0]
    as_spline = meshes(iges.read(made(spline_cylinder), detail=detail))[0]
    assert solid(as_spline, math.pi * 25 * 20, 2e-3) and solid(plain, math.pi * 25 * 20, 2e-3)
    assert len(as_spline) <= 2 * len(plain)
    # control: a side that bulges (a middle control point off the line) is not straight, and is cut finer
    barrel = meshes(iges.read(made(spline_cylinder, profile=[(5.0, 0.0), (5.5, 10.0), (5.0, 20.0)]), detail=detail))[0]
    assert open_edges(barrel) == 0 and len(barrel) > 10 * len(plain)
    net, weights = turned([(5.0, 0.0), (5.0, 7.0), (5.0, 20.0)])
    assert iges._straight(net, weights) and not iges._straight(net.transpose(1, 0, 2), weights.T)
    net[3, 1, 0] += 0.5   # (one control point off its line: not straight)
    assert not iges._straight(net, weights)
    net[3, 1, 0] -= 0.5
    weights[3, 1] *= 1.5   # (the weights along one line out of proportion with the others': not straight)
    assert not iges._straight(net, weights)
    # its straight lines are parallel, a cone's run through one point: both are cut along them; lines
    # that twist past each other (a saddle, the top turned about the axis) are not, the surface between
    # two of them not being flat
    assert iges._unbent(net) and iges._unbent(turned([(5.0, 0.0), (3.0, 7.0), (2.0, 10.0)])[0])
    turn = np.radians(20.0)
    net[:, -1, :2] = net[:, -1, :2] @ np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
    net[:, 1] = net[:, 0] + 0.35 * (net[:, -1] - net[:, 0])
    weights[3, 1] /= 1.5
    assert iges._straight(net, weights) and not iges._unbent(net)


# ---- solids with topology, bounded surfaces, subfigures, names

def in_a_solid(make, **how):
    return made(lambda w: solid_of(w, make(w, **how)))


@pytest.mark.parametrize("make, how, exact", [
    (brep_box, {}, 6000.0), (brep_box, {"planes": 108}, 6000.0), (brep_box, {"inward": (0, 3)}, 6000.0), (brep_box, {"wrong": (1, 4)}, 6000.0),
    (brep_cylinder, {}, math.pi * 25 * 20), (brep_cylinder, {"loose_ends": True}, math.pi * 25 * 20), (brep_cone, {}, CONE),
    (brep_ball, {}, BALL), (brep_torus, {}, TORUS), (brep_spline_cone, {}, CONE), (brep_spline_cone, {"flat": False}, CONE)])
def test_a_solid_with_topology(make, how, exact, monkeypatch):
    """A solid given with its topology (186: a shell of faces, each with loops of edges between
    vertices): which faces share an edge is said by the file, nothing is looked for. Its faces lie on
    planes (as 190 or 108), a cylinder (192), a cone (194), a sphere (196), a torus (198) or a
    B-spline surface (128, its edges with or without their curves in the surface's parameters)."""
    monkeypatch.setattr(iges, "_along", lambda one, other, tol: None)   # (no edge is ever taken for another by where it lies)
    data = in_a_solid(make, **how)
    found = iges.report(data)["meshes"]
    assert len(found) == 1 and found[0]["closed"] and found[0]["free_edges"] == 0 and found[0]["name"] == "solid 1"
    tri = meshes(iges.read(data))
    assert len(tri) == 1 and solid(tri[0], exact, 2e-3)
    assert not iges.report(made(box))["meshes"][0]["closed"]   # control: loose faces, whose shared edges have to be found, stay apart


def test_a_solid_with_a_void_and_a_shell_left_open():
    def hollow(w, as_void=True):
        outer, inner = brep_box(w), brep_box(w, lo=(2.0, 2.0, 2.0), hi=(8.0, 18.0, 28.0))
        if as_void:
            solid_of(w, outer, [inner])
        else:
            solid_of(w, outer), solid_of(w, inner)

    tri = meshes(iges.read(made(hollow)))
    assert len(tri) == 1 and open_edges(tri[0]) == 0 and len(tri[0]) == 24
    assert volume(tri[0]) == pytest.approx(6000.0 - 6 * 16 * 26, rel=1e-9)   # the void's faces look into the void
    apart = meshes(iges.read(made(hollow, as_void=False)))   # control: as a solid of its own the inner box counts as material
    assert sorted(round(volume(t)) for t in apart) == [2496, 6000]
    data = in_a_solid(brep_box, skip=(5,))
    found = iges.report(data)["meshes"]
    assert [(m["name"], m["faces"], m["free_edges"], m["closed"]) for m in found] == [("surface 1", 5, 4, False)]
    assert open_edges(meshes(iges.read(data))[0]) == 4


@pytest.mark.parametrize("how, up", [({}, True), ({"inward": (5,)}, True), ({"wrong": (5,)}, False), ({"inward": (5,), "wrong": (5,)}, False)])
def test_an_open_shell_faces_the_way_its_flags_say(how, up):
    """A shell that stands by itself and is not closed (514 form 2) has no inside to face away from:
    each face looks the way its surface does, or the other way where the shell says so. (The lid of
    a box alone, its plane looking up or down.)"""
    data = made(brep_box, skip=(0, 1, 2, 3, 4), form=2, dependent=False, **how)
    tri = meshes(iges.read(data))
    assert len(tri) == 1 and len(tri[0]) == 2
    normals = np.cross(tri[0][:, 1] - tri[0][:, 0], tri[0][:, 2] - tri[0][:, 0])
    assert ((normals[:, 2] > 0) == up).all()


def test_bounded_surfaces():
    """Bounded surfaces (143) with their boundaries (141): loose faces like trimmed surfaces, their
    curves in space each turned round where the file says so, with or without the curves in the
    surface's parameters that go with them."""
    for how in ({}, {"backwards": ((0, 1), (5, 2))}):
        found = iges.report(made(bounded_box, **how))["meshes"]
        assert [(m["faces"], m["shared_edges"], m["free_edges"]) for m in found] == [(6, 12, 0)]
        assert solid(meshes(iges.read(made(bounded_box, **how)))[0], 6000.0, 1e-9)
    for how in ({}, {"flat": False}, {"backwards": (1, 3)}):
        tri = meshes(iges.read(made(bounded_spline_cone, **how)))
        assert len(tri) == 1 and solid(tri[0], CONE, 2e-3)
    w = IgesWriter()   # control: a boundary of a bounded surface that is another kind of entity
    bounded_box(w)
    next(e for e in w.entries if e["kind"] == 143)["params"][3] = 1
    with pytest.raises(MeshportError, match="damaged .*entity 1 is used as a boundary and is a line"):
        iges.read(w.file())


def test_subfigures_are_placed_and_their_meshes_made_once():
    """A subfigure definition (308) holds entities that are drawn wherever an instance (408) places
    them: by the definition's matrix, the instance's scale, its matrix and its shift, in that order.
    Instances may be parts of other definitions. What a definition holds is made into triangles once."""
    w = IgesWriter()
    block = subfigure(w, "block", box(w))
    quarter = w.matrix([[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    instance(w, block)
    instance(w, block, at=(100.0, 0.0, 0.0), scale=2.0)
    instance(w, block, at=(0.0, 0.0, 200.0), matrix=quarter, label="TURNED")
    pair = subfigure(w, "pair", [instance(w, block), instance(w, block, at=(0.0, 0.0, 50.0))], depth=1)
    instance(w, pair, at=(0.0, 300.0, 0.0))
    scene = iges.read(w.file())
    top = scene.roots[0].children
    assert [n.name for n in top] == ["block", "block", "TURNED", "pair"]
    assert [c.name for c in top[3].children] == ["block", "block"]
    made_ = {id(node.mesh) for node, _ in scene.walk() if node.mesh is not None}
    assert len(made_) == 1 and sum(1 for node, _ in scene.walk() if node.mesh is not None) == 5
    tri = mm(scene)
    assert open_edges(tri) == 0 and volume(tri) == pytest.approx(6000.0 * (1 + 8 + 1 + 2), rel=1e-9)
    boxes = sorted((tuple(np.round(t.reshape(-1, 3).min(0), 6)), tuple(np.round(t.reshape(-1, 3).max(0), 6))) for t in np.split(tri, 5))
    assert boxes == [((-20.0, 0.0, 200.0), (0.0, 10.0, 230.0)), ((0.0, 0.0, 0.0), (10.0, 20.0, 30.0)), ((0.0, 300.0, 0.0), (10.0, 320.0, 30.0)),
                     ((0.0, 300.0, 50.0), (10.0, 320.0, 80.0)), ((100.0, 0.0, 0.0), (120.0, 40.0, 60.0))]
    assert len(iges.report(w.file())["meshes"]) == 1   # (the report counts a definition's meshes once)
    w = IgesWriter()   # control: a definition that nothing places is not drawn
    subfigure(w, "block", box(w))
    with pytest.raises(MeshportError, match="no surfaces in it"):
        iges.read(w.file())
    w = IgesWriter()   # ... and one that holds itself is refused
    faces = box(w)
    own = w.add(408, 2 * len(w.entries) + 3, 0.0, 0.0, 0.0, 1.0)
    subfigure(w, "ring", [*faces, own])
    instance(w, own + 2)
    with pytest.raises(MeshportError, match="a subfigure that holds itself"):
        iges.read(w.file())


def test_names_from_labels_and_name_properties():
    w = IgesWriter()
    solid_of(w, brep_box(w), label="BLOCK")
    named(w, solid_of(w, brep_box(w, lo=(20.0, 0.0, 0.0), hi=(30.0, 20.0, 30.0)), label="SHORT"), "a name longer than eight characters")
    box(w, lo=(40.0, 0.0, 0.0), hi=(50.0, 20.0, 30.0), label="LID")
    box(w, lo=(60.0, 0.0, 0.0), hi=(70.0, 20.0, 30.0))
    names = [node.name for node, _ in iges.read(w.file()).walk() if node.mesh is not None]
    assert sorted(names) == ["BLOCK", "LID", "a name longer than eight characters", "solid 2"]
    w = IgesWriter()   # control: loose faces that don't all carry one name are numbered
    box(w, label="LID")
    w.entries[-1]["label"] = "OTHER"
    assert [node.name for node, _ in iges.read(w.file()).walk() if node.mesh is not None] == ["solid 1"]


# ---- ruled, offset and parametric spline surfaces, offset curves

FRUSTUM = math.pi * 8 * (25 + 15 + 9) / 3


def ruled_frustum(w, form=1, whole=True, tip=False, turned=False):
    """Circles of radius 5 below and 3 above (or a point above: a cone), 8 apart, and the ruled surface
    (118) between them; turned: the upper circle written the other way round, and the surface told so."""
    low, start = w.arc((0.0, 0.0), (5.0, 0.0), (5.0, 0.0)), (3.0, 0.0)
    over = [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 8.0]]   # (a circle turned over and lifted: it runs the other way round)
    if tip:
        high = w.add(116, 0.0, 0.0, 8.0, 0, status="00010000")
    elif turned:
        high = w.arc((0.0, 0.0), start, start, matrix=w.matrix(over))
    else:
        high = w.arc((0.0, 0.0), start, start, z=8.0)
    side = w.add(118, low, high, int(turned), 0, form=form, status="00010000")
    if whole:
        w.trimmed(side, 0)
    else:
        loop = [w.arc((0.0, 0.0), (5.0, 0.0), (5.0, 0.0)), w.line((5.0, 0.0, 0.0), (0.0 if tip else 3.0, 0.0, 8.0))]
        loop += [] if tip else [w.arc((0.0, 0.0), start, start, matrix=w.matrix(over))]
        w.face(side, [[*loop, w.line((0.0 if tip else 3.0, 0.0, 8.0), (5.0, 0.0, 0.0))]])
    w.face(w.plane((0.0, 0.0, 1.0), 0.0), [[w.arc((0.0, 0.0), (5.0, 0.0), (5.0, 0.0))]])
    if not tip:
        w.face(w.plane((0.0, 0.0, 1.0), 8.0), [[w.arc((0.0, 0.0), start, start, z=8.0)]])


@pytest.mark.parametrize("how, exact", [({}, FRUSTUM), ({"form": 0}, FRUSTUM), ({"whole": False}, FRUSTUM), ({"turned": True}, FRUSTUM),
                                        ({"tip": True}, math.pi * 25 * 8 / 3), ({"tip": True, "whole": False}, math.pi * 25 * 8 / 3)])
def test_a_ruled_surface(how, exact):
    """Straight lines between two curves (118), joined at equal shares of their parameters or of their
    lengths, start to start or start to end; one of the two may be a point."""
    tri = meshes(iges.read(made(ruled_frustum, **how)))
    assert len(tri) == 1 and solid(tri[0], exact, 2e-3)
    if how.get("turned"):   # control: the same circles joined start to start cross over: another solid
        def crossed(w):
            ruled_frustum(w, turned=True)
            next(e for e in w.entries if e["kind"] == 118)["params"][2] = 0
        assert not solid(np.concatenate(meshes(iges.read(made(crossed)))), exact, 2e-3)


def test_a_ruled_surface_between_two_lines_in_one_plane_is_a_plane():
    def build(w):
        faces = box(w)
        entry = w.entries[(faces[5] - 1) // 2]
        entry["params"][0] = w.add(118, w.line((0.0, 0.0, 30.0), (10.0, 0.0, 30.0)), w.line((0.0, 20.0, 30.0), (10.0, 20.0, 30.0)), 0, 1,
                                   form=1, status="00010000")

    tri = meshes(iges.read(made(build)))
    assert len(tri) == 1 and len(tri[0]) == 12 and solid(tri[0], 6000.0, 1e-9)


@pytest.mark.parametrize("arrow, distance, radius", [((-1.0, 0.0, 0.0), 2.0, 5.0), ((1.0, 0.0, 0.0), -2.0, 5.0), ((-1.0, 0.0, 0.0), -1.0, 2.0)])
def test_an_offset_surface(arrow, distance, radius):
    """A surface a distance off another (140): the side the distance is measured to is the one the
    file's arrow points to at the middle of the surface (here a cylinder of radius 3, whose middle
    is at angle pi: outward there is -x)."""
    def build(w):
        axis = w.line((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        side = w.add(140, *arrow, distance, w.revolution(axis, w.line((3.0, 0.0, 0.0), (3.0, 0.0, 20.0))), status="00010000")
        start = (radius, 0.0)
        top = w.matrix([[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 20.0]])
        w.face(side, [[w.arc((0.0, 0.0), start, start), w.line((radius, 0.0, 0.0), (radius, 0.0, 20.0)),
                       w.arc((0.0, 0.0), start, start, matrix=top), w.line((radius, 0.0, 20.0), (radius, 0.0, 0.0))]])
        w.face(w.plane((0.0, 0.0, 1.0), 0.0), [[w.arc((0.0, 0.0), start, start)]])
        w.face(w.plane((0.0, 0.0, 1.0), 20.0), [[w.arc((0.0, 0.0), start, start, z=20.0)]])

    tri = meshes(iges.read(made(build)))
    assert len(tri) == 1 and solid(tri[0], math.pi * radius ** 2 * 20, 2e-3)
    assert area(tri[0]) == pytest.approx(2 * math.pi * radius * (radius + 20), rel=2e-3)   # (the side's own area: the surface is where it should be)


def test_a_parametric_spline_surface():
    """A grid of bicubic patches (114): the free-form top of the block, written as two patches by one,
    each with its 48 coefficients (and the placeholders the specification keeps after each row and
    after the last column)."""
    heights = np.array([[4.0, 5.0, 4.0], [6.0, 10.0, 3.0], [4.0, 7.0, 5.0]])
    to_powers = np.array([[1.0, -2.0, 1.0], [0.0, 2.0, -2.0], [0.0, 0.0, 1.0]])   # the three shares of a Bezier curve of degree 2, by powers

    def build(w, swapped=False):
        bump(w, heights=heights)
        top = next(e for e in w.entries if e["kind"] == 128)
        z = to_powers.T @ heights @ to_powers   # z[i][j]: the coefficient of u^i v^j over the unit square
        patches = []
        for u0 in (0.0, 0.5):   # two patches along u, each in its own s = u - u0
            shifted = np.zeros((4, 4))
            for i in range(3):
                for k in range(i + 1):
                    shifted[k, :3] += z[i] * math.comb(i, k) * u0 ** (i - k)
            x, y = np.zeros((4, 4)), np.zeros((4, 4))
            x[0, 0], x[1, 0], y[0, 1] = 12.0 * u0, 12.0, 8.0
            for c in (x, y, shifted):
                patches += (c if swapped else c.T).ravel().tolist()   # the powers of the first parameter run fastest
            patches += [0.0] * 48   # (the placeholder after each row of patches)
        top.update(kind=114, params=[3, 1, 2, 1, 0.0, 0.5, 1.0, 0.0, 1.0, *patches, *([0.0] * 96)])

    tri = meshes(iges.read(made(build)))
    assert len(tri) == 1 and solid(tri[0], bump_volume(heights=heights), 2e-3)
    wrong = meshes(iges.read(made(build, swapped=True)))   # control: the coefficients in the other order are another surface
    assert not (len(wrong) == 1 and solid(wrong[0], bump_volume(heights=heights), 2e-3))


@pytest.mark.parametrize("by_length", [False, True])
def test_an_offset_curve(by_length):
    """A curve a distance off another in its plane (130): the upper circle of a cylinder as a circle of
    radius 3 moved outward by 2, and one side of a plate as a line moved off by 4 at one end and 6
    at the other (measured along the line's parameter or along its length)."""
    def lid(w):
        faces = cylinder(w)
        off = w.add(130, w.arc((0.0, 0.0), (3.0, 0.0), (3.0, 0.0), z=20.0), 1, 0, 0, 0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 7.0,
                    status="00010000")
        bound = w.entries[(faces[2] - 1) // 2]["params"][3]
        w.entries[(bound - 1) // 2]["params"][3] = off

    tri = meshes(iges.read(made(lid)))
    assert len(tri) == 1 and solid(tri[0], math.pi * 25 * 20)

    def plate(w, far=-6.0):
        def slope(z):
            return w.add(130, w.line((10.0, 0.0, z), (0.0, 0.0, z)), 2, 0, 0, 1 if by_length else 2, -4.0, 0.0, far, 10.0 if by_length else 1.0,
                         0.0, 0.0, 1.0, 0.0, 1.0, status="00010000")

        prism(w, [(lambda z: w.line((0.0, 0.0, z), (10.0, 0.0, z)), (0.0, 0.0), (10.0, 0.0)),
                  (lambda z: w.line((10.0, 0.0, z), (10.0, 4.0, z)), (10.0, 0.0), (10.0, 4.0)), (slope, (10.0, 4.0), (0.0, -far)),
                  (lambda z: w.line((0.0, -far, z), (0.0, 0.0, z)), (0.0, -far), (0.0, 0.0))])

    tri = meshes(iges.read(made(plate)))
    assert len(tri) == 1 and solid(tri[0], 50.0 * 6, 1e-6)
    assert solid(meshes(iges.read(made(plate, far=-9.0)))[0], 65.0 * 6, 1e-6)   # control: another distance at the far end, another plate
