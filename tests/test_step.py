"""STEP reading: Part 21 text, solids made of planes, cylinders, cones, spheres, tori and B-spline
surfaces, units, placed copies, the detail levels, what gets refused, and STL writing. The files are
written by hand in stepfile.py, each with a volume or area known from its formula."""

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from stepfile import (
    StepWriter,
    ball_less_cap,
    bicone,
    box,
    bump,
    cone,
    cut_cone,
    cut_cone_volume,
    cylinder,
    half_ring,
    hyperboloid,
    parabola_prism,
    paraboloid,
    pitted_cylinder,
    sphere,
    torn_sheet,
    torus,
    turned_spline,
    turned_spline_volume,
    windowed_torus,
    windowed_torus_volume,
)

import meshport
from meshport import MeshportError, step, step21

TESTS = Path(__file__).parent


def triangles(scene) -> np.ndarray:
    """(T, 3, 3) corners in world space."""
    out = []
    for node, world in scene.walk():
        if node.mesh is not None:
            p = node.mesh.positions @ world[:3, :3].T + world[:3, 3]
            out.append(p[node.mesh.corners.reshape(-1, 3)])
    return np.concatenate(out)


def open_edges(tri: np.ndarray) -> int:
    """Edges not shared by exactly two triangles, corners welded where they are equal."""
    _, index = np.unique(tri.reshape(-1, 3).round(12), axis=0, return_inverse=True)
    f = index.reshape(-1, 3)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    return int(np.count_nonzero(np.unique(e, axis=0, return_counts=True)[1] != 2))


def volume(tri: np.ndarray) -> float:
    """Signed: positive when the triangles face outward."""
    return float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6)


def area(tri: np.ndarray) -> float:
    return float(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() / 2)


def solid(make, *args, unit="mm", **more) -> bytes:
    w = StepWriter()
    return w.file([make(w, *args, **more)], unit)


def test_part21_values():
    text = (b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('CONFIG_CONTROL_DESIGN'));\nENDSEC;\nDATA; /* a note; with a semicolon */\n"
            b"#1=THING('it''s; here',(1,2.5,-3.E-2),.T.,$,*,#2,LENGTH_MEASURE(25.4),((#2,#3),()));\n"
            b"#2 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );\n#3=OTHER();\nENDSEC;\nEND-ISO-10303-21;\n")
    f = step21.File(text)
    assert f.schema == "CONFIG_CONTROL_DESIGN" and sorted(f.raw) == [1, 2, 3]
    thing = f[1]
    assert thing.name == "THING"
    assert thing.args == ["it's; here", [1, 2.5, -0.03], "T", None, None, 2, ("LENGTH_MEASURE", [25.4]), [[2, 3], []]]
    assert isinstance(thing.args[2], step21.Enum) and isinstance(thing.args[5], step21.Ref) and isinstance(thing.args[1][0], int)
    assert f[2].parts == {"LENGTH_UNIT": [], "NAMED_UNIT": [None], "SI_UNIT": ["MILLI", "METRE"]}
    assert f.named("SI_UNIT") == [2] and f.named("THING", "OTHER") == [1, 3]
    with pytest.raises(KeyError):
        f[9]


def test_box_is_twelve_triangles():
    scene = step.read(solid(box, 30, 20, 10))
    tri = triangles(scene)
    assert len(tri) == 12 and open_edges(tri) == 0
    assert volume(tri) == pytest.approx(6000e-9, rel=1e-12)   # outward, in cubic meters
    assert area(tri) == pytest.approx(2200e-6, rel=1e-12)
    assert np.allclose(np.ptp(tri.reshape(-1, 3), axis=0), [0.030, 0.010, 0.020])  # Y is up in a scene


@pytest.mark.parametrize("seam", [True, False])
def test_cylinder_with_and_without_a_seam(seam):
    tri = triangles(step.read(solid(cylinder, 5, 20, seam=seam)))
    assert open_edges(tri) == 0
    assert volume(tri) == pytest.approx(math.pi * 25 * 20 * 1e-9, rel=1e-3)
    assert area(tri) == pytest.approx(2 * math.pi * 5 * 25 * 1e-6, rel=1e-3)


@pytest.mark.parametrize("make, args, exact, surface", [
    (sphere, (7,), 4 / 3 * math.pi * 343, 4 * math.pi * 49),
    (cone, (6, 10), math.pi * 36 * 10 / 3, math.pi * 6 * math.hypot(6, 10) + math.pi * 36),
    (torus, (10, 3), 2 * math.pi ** 2 * 10 * 9, 4 * math.pi ** 2 * 30),
])
def test_surfaces_that_close_or_end_in_a_point(make, args, exact, surface):
    tri = triangles(step.read(solid(make, *args)))
    assert open_edges(tri) == 0
    assert volume(tri) == pytest.approx(exact * 1e-9, rel=2e-3)
    assert area(tri) == pytest.approx(surface * 1e-6, rel=2e-2)


def test_bspline_surface_is_followed():
    w = StepWriter()
    tri = triangles(step.read(w.file([bump(w, 0.4)], kind="MANIFOLD_SURFACE_SHAPE_REPRESENTATION")))
    n = 1500  # the sheet is z = 4 h u (1 - u) v (1 - v): its area by the midpoint rule
    u = (np.arange(n) + 0.5) / n
    zx = 1.6 * (1 - 2 * u)[:, None] * (u * (1 - u))[None, :]
    exact = float(np.sqrt(1 + zx ** 2 + zx.T ** 2).mean())
    assert area(tri) == pytest.approx(exact * 1e-6, rel=1e-3)
    assert len(tri) > 50 and exact > 1.02   # two flat triangles from corner to corner would be 2% short


@pytest.mark.parametrize("unit, meters", [("mm", 0.001), ("inch", 0.0254), ("metre", 1.0)])
def test_units_are_honoured(unit, meters):
    tri = triangles(step.read(solid(box, 3, 2, 1, unit=unit)))
    assert np.allclose(np.ptp(tri.reshape(-1, 3), axis=0), np.array([3, 1, 2]) * meters)


def test_detail_levels():
    data = solid(sphere, 7)
    exact = 4 / 3 * math.pi * 343e-9
    counts, errors = [], []
    for detail in ("coarse", "normal", "fine"):
        tri = triangles(step.read(data, detail=detail))
        assert open_edges(tri) == 0
        counts.append(len(tri))
        errors.append(abs(volume(tri) - exact) / exact)
    assert counts[0] < counts[1] < counts[2] and errors[0] > errors[1] > errors[2]
    assert errors[1] < 1e-3 and errors[2] < 2e-4
    with pytest.raises(MeshportError, match="Detail"):
        step.read(data, detail="finest")


def test_copies_are_placed():
    w = StepWriter()
    tri = triangles(step.read(w.file([box(w, 1, 1, 1)], places=[(0, 0, 0), (10, 0, 0), (0, 0, 5)])))
    assert len(tri) == 36 and volume(tri) == pytest.approx(3e-9)
    assert np.allclose(np.ptp(tri.reshape(-1, 3), axis=0), [0.011, 0.006, 0.001])


def test_a_solid_the_file_keeps_twice_is_read_once():
    w = StepWriter()
    body = box(w, 1, 1, 1)
    data = w.file([body])
    again = data.replace(b"ENDSEC;\nEND-ISO", b"#9000=SHAPE_REPRESENTATION('view',(" + body.encode() + b"),#9001);\n"
                         b"#9001=(GEOMETRIC_REPRESENTATION_CONTEXT(3) REPRESENTATION_CONTEXT('','3D'));\nENDSEC;\nEND-ISO")
    assert again != data and len(triangles(step.read(again))) == 12


@pytest.mark.parametrize("old, new, name", [
    (b"CYLINDRICAL_SURFACE('',", b"DEGENERATE_TOROIDAL_SURFACE('',", "DEGENERATE_TOROIDAL_SURFACE"),
    (b"CIRCLE('',", b"OFFSET_CURVE_3D('',", "OFFSET_CURVE_3D"),
    (b"MANIFOLD_SOLID_BREP(", b"CSG_SOLID(", "CSG_SOLID"),
    (b"EDGE_LOOP(", b"EDGE_BASED_LOOP(", "EDGE_BASED_LOOP"),
])
def test_unknown_entities_are_refused_by_name(old, new, name):
    data = solid(cylinder, 5, 20)
    assert old in data
    with pytest.raises(MeshportError, match=name):
        step.read(data.replace(old, new))


def test_stl_is_binary_millimetres_z_up(tmp_path):
    path = tmp_path / "part.stp"
    path.write_bytes(solid(box, 30, 20, 10))
    scene = meshport.load(path)   # found by its first line, whatever the extension
    assert len(triangles(scene)) == 12
    out = tmp_path / "part.stl"
    meshport.save(scene, out)
    raw = out.read_bytes()
    assert len(raw) == 84 + 50 * 12 and int.from_bytes(raw[80:84], "little") == 12
    rec = np.frombuffer(raw, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84)
    assert np.allclose(np.ptp(rec["v"].reshape(-1, 3), axis=0), [30, 20, 10])
    assert np.allclose(np.linalg.norm(rec["n"], axis=1), 1)
    assert volume(rec["v"].astype(np.float64)) == pytest.approx(6000)
    assert len(triangles(meshport.load(out))) == 12  # and read back
    with pytest.raises(MeshportError, match="STEP"):
        meshport.write(scene, "step")


def test_the_watertight_check_can_fail():
    tri = triangles(step.read(solid(cylinder, 5, 20)))
    assert open_edges(tri) == 0 and open_edges(tri[1:]) == 3


@pytest.mark.parametrize("damage, why", [
    (lambda d: d.replace(b"ISO-10303-21;", b"ISO-10303-99;"), "ISO-10303-21"),
    (lambda d: d[:d.index(b"DATA;")], "DATA"),
    (lambda d: d.replace(b"CLOSED_SHELL('',(", b"CLOSED_SHELL('',(#99999,"), "#99999"),
    (lambda d: d.replace(b"DIRECTION('',(0.0,0.0,1.0))", b"DIRECTION('',(0.0,0.0,0.0))"), "direction"),
    (lambda d: d.replace(b"CIRCLE('',", b"CIRCLE(" + b"(" * 200 + b"'',"), "bracket"),
    (lambda d: d.replace(b",5.0)", b",1.E400)"), "damaged"),
])
def test_damaged_files_give_a_clear_error(damage, why):
    with pytest.raises(MeshportError, match=why):
        step.read(damage(solid(cylinder, 5, 20)))


def test_hostile_files_are_bounded():
    data = solid(cylinder, 5, 20)
    huge = data.replace(b"CIRCLE('',", b"CIRCLE('',", 1).replace(b",5.0)", b",5.E12)")  # circles of 5e12, a tolerance of nothing
    try:
        step.read(huge, detail="fine")
    except MeshportError:
        pass
    looped = data.replace(b"EDGE_CURVE('',#", b"EDGE_CURVE('',#", 1)
    line = next(ln for ln in looped.split(b"\n") if b"=CIRCLE(" in ln)
    ref = line.split(b"=")[0]
    looped = looped.replace(line, ref + b"=SURFACE_CURVE(''," + ref + b",(),.CURVE_3D.);")  # a curve that stands for itself
    with pytest.raises(MeshportError):
        step.read(looped)


_DAMAGE = r"""
import random, sys, time
import meshport
from meshport import MeshportError, step
from stepfile import StepWriter, box, bump, cone, cylinder, sphere, torus
rounds = int(sys.argv[1])
files = []
for make, args in ((box, (3, 2, 1)), (cylinder, (5, 20)), (sphere, (7,)), (cone, (6, 10)), (torus, (10, 3))):
    w = StepWriter()
    files.append(w.file([make(w, *args)]))
w = StepWriter()
files.append(w.file([bump(w, 0.4)], kind="MANIFOLD_SURFACE_SHAPE_REPRESENTATION"))
w = StepWriter()  # an assembly: a part used three times (one mirrored and hidden), colours, an override, a layer
body = box(w, 3, 2, 1)
block = w.part([body], "block")
base = w.colour(body, (0.2, 0.4, 0.8), transparency=0.25)
w.colour(w.faces_of(body)[5], (1.0, 1.0, 0.0), overrides=base)
top = w.part([], "machine")
w.use(top, block, (0, 0, 0), name="a")
w.colour(body, (1.0, 0.0, 0.0), overrides=base, context=[w.use(top, block, (10, 0, 0), name="b")["shape"]])
w.hide(w.colour(w.use(top, block, (20, 0, 0), name="c", how="both", target=w.operator(y=(0, -1, 0)))["mapped"], named="green"))
w.layer("on", [body])
files.append(w.text())
w = StepWriter()  # assemblies inside assemblies, in three units
pin = w.part([cylinder(w, 0.003, 0.002)], "pin", unit="metre")
head = w.part([box(w, 1, 1, 1)], "head", unit="inch")
top = w.part([], "machine")
w.use(head, pin, (1, 2, 3), name="pin:1")
w.use(top, head, (100, 0, 0), name="head:1", parent_first=True)
w.use(top, head, (0, 200, 0), x=(0, 1, 0), name="head:2", how="mapped")
files.append(w.text())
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
            b[at] = b[at] ^ (1 << rng.randrange(8)) if r < 0.7 else rng.choice(b"0123456789#(),.-E'")
    t = time.perf_counter()
    try:
        step.read(bytes(b), detail="coarse")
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
    proc = subprocess.Popen([sys.executable, "-c", _DAMAGE, "560"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, cwd=TESTS, env=env)
    try:
        out, _ = proc.communicate(timeout=300)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        pytest.fail("still running after 300 s")
    assert proc.returncode == 0, out
    assert " crashed 0 " in out, out


def welded_open_edges(scene) -> int:
    """Open edges as an STL reader sees them: corners welded where their 32-bit positions are equal."""
    rec = np.frombuffer(meshport.write(scene, "stl"), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84)
    _, index = np.unique(rec["v"].reshape(-1, 3), axis=0, return_inverse=True)
    f = index.reshape(-1, 3)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    return int(np.count_nonzero(np.unique(e, axis=0, return_counts=True)[1] != 2))


@pytest.mark.parametrize("side", [1, -1])
def test_a_face_that_runs_over_a_cones_tip(side):
    from stepfile import half_cone
    scene = step.read(solid(half_cone, 6, 10, side))
    tri = triangles(scene)
    assert welded_open_edges(scene) == 0
    assert volume(tri) == pytest.approx(math.pi * 36 * 10 / 6 * 1e-9, rel=1e-3)
    assert area(tri) == pytest.approx((math.pi * 6 * math.hypot(6, 10) / 2 + math.pi * 18 + 60) * 1e-6, rel=1e-3)


def test_an_outline_that_is_off_its_surface():
    """Files are only so exact: here the circles of a cylinder are 0.6% wider than its surface."""
    data = solid(cylinder, 5, 20)
    assert b"CYLINDRICAL_SURFACE" in data
    head, tail = data.split(b"CYLINDRICAL_SURFACE", 1)
    scene = step.read(head + b"CYLINDRICAL_SURFACE" + tail.replace(b",5.0)", b",4.97)", 1))
    tri = triangles(scene)
    assert welded_open_edges(scene) == 0 and len(tri) < 3000
    assert volume(tri) == pytest.approx(math.pi * 25 * 20 * 1e-9, rel=1e-2)


def test_a_torus_band_between_two_circles():
    from stepfile import bullnose
    big, small, height = 10.0, 3.0, 5.0
    scene = step.read(solid(bullnose, big, small, height))
    tri = triangles(scene)
    exact = math.pi * big ** 2 * small + math.pi * small ** 2 / 4 * 2 * math.pi * (big + 4 * small / (3 * math.pi)) \
        + math.pi * (big + small) ** 2 * height
    surface = math.pi * big ** 2 + math.pi * small / 2 * 2 * math.pi * (big + 2 * small / math.pi) \
        + 2 * math.pi * (big + small) * height + math.pi * (big + small) ** 2
    assert welded_open_edges(scene) == 0
    assert volume(tri) == pytest.approx(exact * 1e-9, rel=1e-3)
    assert area(tri) == pytest.approx(surface * 1e-6, rel=1e-3)


@pytest.mark.parametrize("make, args, surface", [
    (sphere, (7,), 4 * math.pi * 49),
    (cone, (6, 10), math.pi * 6 * math.hypot(6, 10) + math.pi * 36),
    (torus, (10, 3), 4 * math.pi ** 2 * 30),
])
def test_no_triangle_lies_folded_over(make, args, surface):
    """Triangles folded back over their neighbours show as area the surface doesn't have."""
    scene = step.read(solid(make, *args))
    assert welded_open_edges(scene) == 0
    assert area(triangles(scene)) == pytest.approx(surface * 1e-6, rel=1e-3)


def test_shapes_held_as_triangles():
    from stepfile import tessellated_box
    w = StepWriter()
    tri = triangles(step.read(w.file([tessellated_box(w, 30, 20, 10)], kind="TESSELLATED_SHAPE_REPRESENTATION")))
    assert len(tri) == 12 and open_edges(tri) == 0
    assert volume(tri) == pytest.approx(6000e-9)   # every face outward, the one wound backwards too


def test_faceted_solid():
    from stepfile import faceted_box
    tri = triangles(step.read(solid(faceted_box, 30, 20, 10)))
    assert len(tri) == 12 and open_edges(tri) == 0 and volume(tri) == pytest.approx(6000e-9)


def test_offset_surface():
    scene = step.read(solid(cylinder, 5, 20, offset=1.5))
    tri = triangles(scene)
    assert welded_open_edges(scene) == 0
    assert volume(tri) == pytest.approx(math.pi * 25 * 20 * 1e-9, rel=1e-3)


def test_a_solid_is_read_before_its_triangles():
    """AP242 files often hold a part both ways: the exact one is the one read."""
    from stepfile import tessellated_box
    w = StepWriter()
    both = w.file([box(w, 30, 20, 10), tessellated_box(w, 60, 40, 20)])
    assert volume(triangles(step.read(both))) == pytest.approx(6000e-9)


def test_a_cone_needs_no_points_inside():
    """Triangles from the base up to the tip lie in a cone: nothing is gained by cutting them up."""
    scene = step.read(solid(cone, 6, 10))
    tri = triangles(scene)
    assert welded_open_edges(scene) == 0 and len(tri) < 500
    assert volume(tri) == pytest.approx(math.pi * 36 * 10 / 3 * 1e-9, rel=1e-3)


def test_fine_detail_does_not_overdo_it():
    """Fine keeps a sphere within a 45,000th of its size: not the triangles of twice as close."""
    tri = triangles(step.read(solid(sphere, 7), detail="fine"))
    assert open_edges(tri) == 0 and len(tri) < 150_000
    assert volume(tri) == pytest.approx(4 / 3 * math.pi * 343 * 1e-9, rel=2e-4)


def test_neighbours_are_worked_out_once(monkeypatch):
    """Which triangles share an edge is kept up through every cut and swap, not found again each round."""
    from meshport import stepmesh

    calls = []
    pairs = stepmesh._edge_pairs
    monkeypatch.setattr(stepmesh, "_edge_pairs", lambda tri, n: calls.append(len(tri)) or pairs(tri, n))
    tri = triangles(step.read(solid(torus, 10, 3)))
    assert len(calls) == 1 and open_edges(tri) == 0
    assert volume(tri) == pytest.approx(2 * math.pi ** 2 * 10 * 9 * 1e-9, rel=1e-3)


def test_memory_stays_near_the_size_of_the_result():
    """Edges are measured and triangles written a part at a time: a fine sphere of about 100,000
    triangles (5 MB as STL) is read and written within 30 MB."""
    import tracemalloc

    data = solid(sphere, 7)
    tracemalloc.start()
    try:
        raw = meshport.write(step.read(data, detail="fine"), "stl")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert 80_000 * 50 < len(raw) < 150_000 * 50
    assert peak < 30 * 2 ** 20, f"{peak / 2 ** 20:.0f} MB"


def test_composite_curves():
    """Edges given as curves joined end to end, some pieces written back to front."""
    data = solid(cylinder, 5, 20, pieces=True)
    tri = triangles(step.read(data))
    assert open_edges(tri) == 0
    assert volume(tri) == pytest.approx(math.pi * 25 * 20 * 1e-9, rel=1e-3)
    assert area(tri) == pytest.approx(2 * math.pi * 5 * 25 * 1e-6, rel=1e-3)
    wrong = data.replace(b"COMPOSITE_CURVE_SEGMENT(.CONTINUOUS.,.F.,", b"COMPOSITE_CURVE_SEGMENT(.CONTINUOUS.,.T.,")
    assert wrong != data
    with pytest.raises(MeshportError):  # a piece gone along the wrong way no longer meets the next: refused, not guessed at
        step.read(wrong)


def test_coarse_is_not_too_coarse():
    """Coarse keeps a triangle within a 4,000th of the part's size of the surface: a cylinder loses a 600th of its volume, not a 250th."""
    tri = triangles(step.read(solid(cylinder, 5, 20), detail="coarse"))
    assert open_edges(tri) == 0 and len(tri) < 400
    assert volume(tri) == pytest.approx(math.pi * 25 * 20 * 1e-9, rel=2.5e-3)


@pytest.mark.parametrize("how", ["plain", "trimmed", "composite"])
@pytest.mark.parametrize("detail, close", [("coarse", 3e-3), ("normal", 1e-3), ("fine", 3e-4)])
def test_a_cone_cut_by_a_plane_along_a_hyperbola(how, detail, close):
    exact = cut_cone_volume(6, 10, 2.5) * 1e-9
    scene = step.read(solid(cut_cone, 6, 10, 2.5, how), detail=detail)
    tri = triangles(scene)
    assert welded_open_edges(scene) == 0
    assert volume(tri) == pytest.approx(exact, rel=close)
    # the control: the same check against a cone cut a little further out must fail
    assert volume(tri) != pytest.approx(cut_cone_volume(6, 10, 2.6) * 1e-9, rel=close)
    assert np.ptp(tri.reshape(-1, 3), axis=0) == pytest.approx([0.0085, 0.010, 0.012], rel=1e-3)


@pytest.mark.parametrize("how", ["plain", "trimmed", "composite"])
@pytest.mark.parametrize("detail, close", [("coarse", 3e-3), ("normal", 1e-3), ("fine", 3e-4)])
def test_a_parabola_swept_into_a_solid(how, detail, close):
    exact = 2 / 3 * (8 * 4 * math.sqrt(1.5 * 8) * 5) * 1e-9  # two thirds of the box around it: 8 by 4 * sqrt(12) by 5
    scene = step.read(solid(parabola_prism, 1.5, 8, 5, how), detail=detail)
    tri = triangles(scene)
    assert welded_open_edges(scene) == 0
    assert volume(tri) == pytest.approx(exact, rel=close)
    # the control: the same check against the volume of a parabola a little wider must fail
    assert volume(tri) != pytest.approx(exact * 1.01, rel=close)



def test_a_saved_stl_costs_little_memory_a_triangle(tmp_path):
    """Numbers of points and triangles are held in four bytes each, nothing is tabled for the whole
    mesh at once, and the file is written a part at a time: under 150 bytes a triangle at the worst
    moment (it was 214), which is what keeps a part with many round faces below gmsh's memory."""
    import tracemalloc

    data = solid(torus, 10, 3)
    tracemalloc.start()
    try:
        meshport.save(step.read(data, detail="fine"), tmp_path / "torus.stl")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    raw = (tmp_path / "torus.stl").read_bytes()
    count = (len(raw) - 84) // 50
    assert count > 100_000 and raw == meshport.write(step.read(data, detail="fine"), "stl")  # the same file either way
    assert peak < 150 * count, f"{peak / count:.0f} bytes a triangle"


def test_detail_on_the_command_line(tmp_path, capsys):
    from meshport.__main__ import main

    part = tmp_path / "part.step"
    part.write_bytes(solid(cylinder, 5, 20))
    sizes = {}
    for detail in ("coarse", "normal", "fine"):
        assert main([str(part), str(tmp_path / f"{detail}.stl"), "--detail", detail]) == 0
        sizes[detail] = (tmp_path / f"{detail}.stl").stat().st_size
    assert sizes["coarse"] < sizes["normal"] < sizes["fine"]
    assert main([str(part), str(tmp_path / "plain.stl")]) == 0  # normal when nothing is said
    assert (tmp_path / "plain.stl").read_bytes() == (tmp_path / "normal.stl").read_bytes()
    assert (tmp_path / "plain.stl").read_bytes() != (tmp_path / "fine.stl").read_bytes()
    # controls: a level there isn't, and a file that holds triangles already
    with pytest.raises(SystemExit) as stop:
        main([str(part), str(tmp_path / "x.stl"), "--detail", "finest"])
    assert stop.value.code == 2 and not (tmp_path / "x.stl").exists()
    meshport.save(meshport.load(part), tmp_path / "part.glb")
    capsys.readouterr()
    assert main([str(tmp_path / "part.glb"), str(tmp_path / "y.stl"), "--detail", "fine"]) == 1
    assert "STEP" in capsys.readouterr().err and not (tmp_path / "y.stl").exists()
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "--detail" in capsys.readouterr().out
    assert len(triangles(meshport.load(part, detail="fine"))) > len(triangles(meshport.load(part)))


@pytest.mark.parametrize("detail, close", [("coarse", 3e-3), ("normal", 1e-3), ("fine", 3e-4)])
def test_a_cone_shaped_pit(detail, close):
    """A cone's tip reached up a seam and back, on a face that looks the other way than its cone."""
    exact = math.pi * (25 * 10 - 9 * 4 / 3) * 1e-9
    scene = step.read(solid(pitted_cylinder, 5, 10, 3, 4), detail=detail)
    tri = triangles(scene)
    assert welded_open_edges(scene) == 0
    assert volume(tri) == pytest.approx(exact, rel=close)
    assert volume(tri) != pytest.approx(math.pi * 250 * 1e-9, rel=close)  # the control: the cylinder without its pit


def test_a_face_that_would_lie_over_itself_is_found():
    """A loop that walks a seam both ways covers its surface all the way round: one that still reaches
    past a whole turn (a hole on the seam, drawn outside it) is found, to be laid out again (the torus
    below) or refused, never meshed with the hole added."""
    from meshport.stepmesh import _overlaps

    turn = 2 * math.pi
    seam, rim, hole = np.array([1, 2, 3]), np.array([3, 4, 5, 3]), np.array([2, 9, 2])
    square = np.array([[0, 0], [turn, 0], [turn, 5], [0, 5.0]])
    bulge = np.array([[0, 0], [turn, 0], [turn, 2], [turn + 0.5, 2.5], [turn, 3], [turn, 5], [0, 5.0]])
    assert _overlaps(bulge, (turn, None), [rim, seam, hole, seam[::-1]])
    assert not _overlaps(square, (turn, None), [rim, seam, seam[::-1]])  # the control: a whole turn and no more
    assert not _overlaps(bulge, (turn, None), [rim, seam, hole])  # no seam walked both ways: a band may wind on (a thread)
    assert not _overlaps(bulge, (None, None), [rim, seam, hole, seam[::-1]])  # nothing to go round


def test_a_face_that_cannot_be_laid_out_again_is_still_refused():
    """Laying such a loop out again needs both seams of a surface closed both ways, each walked a
    whole period from its other walk: anything else is given up (and refused by name), not guessed."""
    from meshport.scene import Budget
    from meshport.stepgeom import Cylinder, Quality, Torus
    from meshport.stepmesh import Mesher, _Loop, _overlaps

    axes = (np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]))
    mesher = Mesher(Quality(0.01, 24, 0.01), Budget(10 ** 6, "too much"), 10 ** 6)
    # up a seam, round a hole that reaches 7 along u, and straight back down the same seam
    uv = np.array([[0, 0], [0, 1], [0, 2], [7, 2.5], [0, 2], [0, 1.0]])
    gid = np.array([1, 2, 3, 9, 3, 2])
    loop = _Loop(uv, gid, np.zeros((6, 3)), (0, 0), (0, 2, 4))
    torus_, cylinder_ = Torus(axes, 10, 3), Cylinder(axes, 5)
    assert _overlaps(uv, torus_.period, [gid[:3], np.array([3, 9, 3]), gid[[4, 5, 0]]])
    assert mesher._refolded(torus_, loop) is None      # the seam's two walks are not a period apart
    assert mesher._refolded(cylinder_, loop) is None   # closed one way only
    assert mesher._refolded(torus_, _Loop(uv, gid, np.zeros((6, 3)))) is None   # not laid out edge by edge


@pytest.mark.parametrize("detail, close", [("coarse", 3e-3), ("normal", 1e-3), ("fine", 3e-4)])
@pytest.mark.parametrize("other_way", [False, True])
def test_a_hole_on_the_seam_of_a_torus(detail, close, other_way):
    """The whole torus less a hole that sits on its seam, in one loop along both seams and around the
    hole. The seams may be walked either way round; the face lies to the left of its loop both
    times: the torus less the hole. Walked the other way, the hole's edges lie outside the
    rectangle of the seams, and are folded back into it."""
    exact = windowed_torus_volume(10, 3, 0.7, 2.1, 0.9) * 1e-9
    scene = step.read(solid(windowed_torus, 10, 3, 0.7, 2.1, 0.9, other_way=other_way), detail=detail)
    tri = triangles(scene)
    assert welded_open_edges(scene) == 0
    assert volume(tri) == pytest.approx(exact, rel=close)
    # controls: the torus without its pocket (3.6% more), and a pocket a hundredth of a turn wider
    assert volume(tri) != pytest.approx(2 * math.pi ** 2 * 10 * 9 * 1e-9, rel=close)
    wider = triangles(step.read(solid(windowed_torus, 10, 3, 0.7, 2.1 + 0.0628, 0.9, other_way=other_way), detail=detail))
    assert volume(wider) != pytest.approx(exact, rel=close)
    if detail == "normal":   # the same triangles, to a few, whichever way round it was written
        other = triangles(step.read(solid(windowed_torus, 10, 3, 0.7, 2.1, 0.9, other_way=not other_way)))
        assert abs(len(other) - len(tri)) <= 0.02 * len(tri) and area(other) == pytest.approx(area(tri), rel=1e-4)


VOIDS = [
    ("cone, its tip a bound of its own", lambda w, r=4.0: cone(w, r, 6, (10, 10, 2)), math.pi * 16 * 6 / 3),
    ("cone, its tip up a seam and back", lambda w, r=4.0: cone(w, r, 6, (10, 10, 2), tip="seam"), math.pi * 16 * 6 / 3),
    ("cone, its tip not said", lambda w, r=4.0: cone(w, r, 6, (10, 10, 2), tip="bare"), math.pi * 16 * 6 / 3),
    ("two cones base to base", lambda w, r=4.0: bicone(w, r, 4, 2, (10, 10, 6)), math.pi * 16 * 6 / 3),
    ("the lower of two cones on one surface", lambda w, r=4.0: bicone(w, r, 4, 2, (10, 10, 6), both=False), math.pi * 16 * 4 / 3),
    ("the outer half of a ring", lambda w, r=4.0: half_ring(w, r, 1.5, (10, 10, 5)), math.pi ** 2 * 2.25 * 4 + 4 / 3 * math.pi * 3.375),
    ("sphere", lambda w, r=4.0: sphere(w, r, (10, 10, 5)), 4 / 3 * math.pi * 64),
    ("torus", lambda w, r=4.0: torus(w, r, 1.5, (10, 10, 5)), 2 * math.pi ** 2 * 4 * 2.25),
    ("cylinder", lambda w, r=4.0: cylinder(w, r, 6, origin=(10, 10, 2)), math.pi * 16 * 6),
]


@pytest.mark.parametrize("name, make, gone", VOIDS, ids=[v[0] for v in VOIDS])
def test_a_block_with_a_void(name, make, gone):
    """A solid with a void: the void's shell is written as its own solid's would be and turned inside
    out. Where a face of it ends in a point (a cone's tip), it is still the tip on the face's own side
    of its loop that the face goes to."""
    w = StepWriter()
    scene = step.read(w.file([w.hollow(lambda w: box(w, 20, 20, 10), make)]))
    tri = triangles(scene)
    assert welded_open_edges(scene) == 0
    close = 3e-3 * gone * 1e-9   # (three thousandths of the void: it is small in its block, and cut as coarsely as the block is)
    assert volume(tri) == pytest.approx((4000 - gone) * 1e-9, abs=close)
    # controls: the void alone as a solid has the volume taken away, a void one hundredth wider is told
    # apart, and without its void the block is whole
    w = StepWriter()
    alone = step.read(w.file([make(w)]))
    assert welded_open_edges(alone) == 0 and volume(triangles(alone)) == pytest.approx(gone * 1e-9, rel=3e-3)
    w = StepWriter()
    wider = triangles(step.read(w.file([w.hollow(lambda w: box(w, 20, 20, 10), lambda w: make(w, 4.04))])))
    assert volume(wider) != pytest.approx((4000 - gone) * 1e-9, abs=close)
    assert volume(triangles(step.read(solid(box, 20, 20, 10)))) == pytest.approx(4000e-9, rel=1e-12)


@pytest.mark.parametrize("lift, shift", [(0.01, 0.0), (0.0, 0.01), (0.01, 0.03)])
@pytest.mark.parametrize("detail", ["normal", "fine"])
def test_a_free_form_face_whose_edges_are_off_it(lift, shift, detail):
    """Files are only so exact: a rounded corner's edges can lie many tolerances off its surface. The
    face is brought as close to its surface as its own edges are and no closer (it used to be cut
    for ever, towards the edge points), and no two points come out in one place."""
    w = StepWriter()
    scene = step.read(w.file([bump(w, 0.4, lift, shift)], kind="MANIFOLD_SURFACE_SHAPE_REPRESENTATION"), detail=detail)
    mesh = next(node.mesh for node, _ in scene.walk() if node.mesh is not None)
    places = (mesh.positions * 1000).astype(np.float32)  # as an STL file holds them
    assert len(np.unique(places, axis=0)) == len(places) > 100
    plain = StepWriter()
    true = triangles(step.read(plain.file([bump(plain, 0.4)], kind="MANIFOLD_SURFACE_SHAPE_REPRESENTATION")))
    assert area(triangles(scene)) == pytest.approx(area(true), rel=0.1)


@pytest.mark.parametrize("detail, close", [("coarse", 3e-3), ("normal", 1e-3), ("fine", 3e-4)])
def test_a_parabola_turned_into_a_bowl(detail, close):
    exact = math.pi * 36 * 6 / 2 * 1e-9  # f = 1.5, rim radius 6: 6 deep, half of the cylinder around it
    scene = step.read(solid(paraboloid, 1.5, 6), detail=detail)
    tri = triangles(scene)
    assert welded_open_edges(scene) == 0
    assert volume(tri) == pytest.approx(exact, rel=close)
    assert volume(tri) != pytest.approx(math.pi * 36 * 6 / 3 * 1e-9, rel=close)  # the control: a cone of that rim and depth


@pytest.mark.parametrize("detail, close", [("coarse", 3e-3), ("normal", 1e-3), ("fine", 3e-4)])
def test_a_hyperbola_turned_into_a_tower(detail, close):
    exact = math.pi * 16 * 12 * (1 + 36 / (3 * 25)) * 1e-9  # a = 4, b = 5, from z = -6 to 6
    scene = step.read(solid(hyperboloid, 4, 5, 6), detail=detail)
    tri = triangles(scene)
    assert welded_open_edges(scene) == 0
    assert volume(tri) == pytest.approx(exact, rel=close)
    assert volume(tri) != pytest.approx(math.pi * 16 * 12 * 1e-9, rel=close)  # the control: the cylinder through its waist


def test_a_parabola_turned_about_an_axis_outside_its_plane_is_refused_by_name():
    with pytest.raises(MeshportError, match="PARABOLA turned about an axis outside its plane"):
        step.read(solid(paraboloid, 1.5, 6, (0, 0.6, 0.8)))


# A vase whose profile runs straight for a stretch (where it stops bending one way and starts bending
# the other): there the triangles are long one way, and cutting one makes its neighbour need a cut.
VASE = ((4.9, 0.0), (4.0, 6.5), (9.0, 13.7), (6.7, 19.3))


def test_the_vase_is_what_its_formula_says():
    straight = ((5.0, 0.0), (5.0, 20 / 3), (5.0, 40 / 3), (5.0, 20.0))
    assert turned_spline_volume(straight) == pytest.approx(math.pi * 25 * 20, rel=1e-12)
    slanted = ((3.0, 0.0), (4.0, 2.0), (5.0, 4.0), (6.0, 6.0))
    assert turned_spline_volume(slanted) == pytest.approx(math.pi * 6 * (9 + 18 + 36) / 3, rel=1e-12)
    # the vase itself, by the midpoint rule on 200,000 slices of its profile
    t = (np.arange(200_000) + 0.5) / 200_000
    b = np.stack([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3])
    d = np.stack([-3 * (1 - t) ** 2, 3 * (1 - t) ** 2 - 6 * t * (1 - t), 6 * t * (1 - t) - 3 * t * t, 3 * t * t])
    r, dz = np.array([p[0] for p in VASE]) @ b, np.array([p[1] for p in VASE]) @ d
    assert turned_spline_volume(VASE) == pytest.approx(math.pi * float((r * r * dz).mean()), rel=1e-9)


@pytest.mark.parametrize("detail, close", [("coarse", 3e-3), ("normal", 1e-3), ("fine", 3e-4)])
def test_a_spline_turned_into_a_vase(detail, close):
    """At fine the cutting walks round the vase a cell a round, from the seam both ways: about a
    hundred rounds, where every other test part is done in thirty. It used to be refused after 80."""
    exact = turned_spline_volume(VASE)
    scene = step.read(solid(turned_spline, VASE, unit="metre"), detail=detail)
    tri = triangles(scene)
    assert welded_open_edges(scene) == 0
    assert volume(tri) == pytest.approx(exact, rel=close)
    r0, r1, h = VASE[0][0], VASE[-1][0], VASE[-1][1]
    assert volume(tri) != pytest.approx(math.pi * h * (r0 * r0 + r0 * r1 + r1 * r1) / 3, rel=close)  # the control: straight from rim to rim


def test_a_vase_at_a_finer_setting_than_fine(monkeypatch):
    """The walk round the vase is as long as the ring has cells: at a gap of a 200,000th of the size
    it takes about 280 rounds. Rounds that get somewhere are not what the limit is for."""
    monkeypatch.setitem(step.GAP, "fine", 1 / 200_000)
    scene = step.read(solid(turned_spline, VASE, unit="metre"), detail="fine")
    tri = triangles(scene)
    assert open_edges(tri) == 0
    assert volume(tri) == pytest.approx(turned_spline_volume(VASE), rel=1e-4)
    monkeypatch.setitem(step.GAP, "fine", 1 / 45_000)  # the control: fine as it is stands further off
    fine = triangles(step.read(solid(turned_spline, VASE, unit="metre"), detail="fine"))
    assert len(fine) < len(tri) / 3
    assert abs(volume(fine) - turned_spline_volume(VASE)) > 2 * abs(volume(tri) - turned_spline_volume(VASE))


def test_a_torn_surface_is_still_refused(monkeypatch):
    """Rounds without number are for cutting that gets somewhere. Along a tear the surface stays as
    far from an edge however short the edge is cut: a face that has cut edges of no length is
    refused after the rounds it always had."""
    from meshport import stepmesh

    w = StepWriter()
    torn = w.file([torn_sheet(w, 0.01)], kind="MANIFOLD_SURFACE_SHAPE_REPRESENTATION")
    with pytest.raises(MeshportError, match="B-spline surface.*couldn't be brought within the tolerance"):
        step.read(torn)
    # controls: the same sheet without the tear is read, and with no edge counted as too short the
    # torn one is cut on and on until nothing more of it can be cut, and passed
    w = StepWriter()
    whole = triangles(step.read(w.file([torn_sheet(w, 0.0)], kind="MANIFOLD_SURFACE_SHAPE_REPRESENTATION")))
    assert area(whole) == pytest.approx(1e-6, rel=1e-9)
    monkeypatch.setattr(stepmesh, "NO_LENGTH", 0.0)
    assert len(triangles(step.read(torn))) > 5000


def test_a_sphere_face_said_to_lie_on_the_wrong_side_of_its_loop():
    """A loop on a sphere has sphere on both sides. A file that says the face looks the other way
    and leaves its loop as it was says the other side of the loop; but the loop also runs down the
    seam and straight back, and an edge walked both ways has the face on both its sides, so the
    seam says where the face is. The seam is believed."""
    r, latitude = 7.0, 0.5
    h = r * (1 - math.sin(latitude))
    cap = math.pi * h * h * (3 * r - h) / 3
    exact = (4 / 3 * math.pi * r ** 3 - cap) * 1e-9
    for record in ("right", "turned"):
        scene = step.read(solid(ball_less_cap, r, latitude, record))
        assert welded_open_edges(scene) == 0
        assert volume(triangles(scene)) == pytest.approx(exact, rel=1e-3), record
    # controls, where the flags are believed: the cap itself, whose loop is the circle alone; the same face
    # looking in with its loop walked the other way too (its seam lies in it: the sphere's share of the
    # volume changes sign, the disc's stays); and a ball cut a hundredth of a radian higher is told apart
    assert volume(triangles(step.read(solid(ball_less_cap, r, latitude, "cap")))) == pytest.approx(cap * 1e-9, rel=1e-3)
    disc = math.pi * (r * math.cos(latitude)) ** 2 * r * math.sin(latitude) / 3 * 1e-9
    assert volume(triangles(step.read(solid(ball_less_cap, r, latitude, "inside out")))) == pytest.approx(2 * disc - exact, rel=1e-3)
    assert volume(triangles(step.read(solid(ball_less_cap, r, latitude + 0.01, "turned")))) != pytest.approx(exact, rel=1e-3)
