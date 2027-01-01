"""STEP assemblies: every use of a part a node of its own in the right place, the file's names on nodes and
meshes, its colours as materials, hidden items left out, and what is refused. The files are written by
hand in stepfile.py; every expected box, volume and colour comes from the numbers the file was written
with. Each check has a control: the same check on a file changed in one place must fail."""

import math

import numpy as np
import pytest
from stepfile import StepWriter, box, bump, cylinder

import meshport
from meshport import MeshportError, step, stepmesh


def placed(scene) -> list:
    """Every mesh in the scene as (the names of the nodes from the top down to it, its node, its corners
    in the file's own millimetres with Z up, the world matrix it is shown by)."""
    out = []
    todo = [(root, None, ()) for root in reversed(scene.roots)]
    while todo:
        node, above, names = todo.pop()
        world = node.matrix if above is None else above @ node.matrix
        names = (*names, node.name)
        if node.mesh is not None:
            p = (node.mesh.positions @ world[:3, :3].T + world[:3, 3]) * 1000.0
            p = np.stack([p[:, 0], -p[:, 2], p[:, 1]], axis=1)
            out.append((names, node, p[node.mesh.corners.reshape(-1, 3)], world))
        todo.extend((child, world, names) for child in reversed(node.children))
    return out


def volume(tri: np.ndarray) -> float:
    return float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6)


def boxes(scene) -> list:
    return [(names, np.round(tri.reshape(-1, 3).min(0), 6).tolist(), np.round(tri.reshape(-1, 3).max(0), 6).tolist())
            for names, _, tri, _ in placed(scene)]


def same(got: list, expected: list) -> bool:
    """Whether the meshes found are the ones expected: the same names on the way down and the same box."""
    def key(row):
        return (row[0], tuple(row[1]), tuple(row[2]))
    return len(got) == len(expected) and all(
        a[0] == b[0] and np.allclose(a[1], b[1], atol=1e-6) and np.allclose(a[2], b[2], atol=1e-6)
        for a, b in zip(sorted(got, key=key), sorted(expected, key=key)))


def colours(node) -> np.ndarray:
    """(T, 4): the colour of each triangle of a node's mesh, by its material."""
    mesh = node.mesh
    slots = mesh.face_materials if mesh.face_materials is not None else np.zeros(len(mesh.face_sizes), np.int64)
    return np.array([node.materials[s].base_color for s in slots])


def normals(tri: np.ndarray) -> np.ndarray:
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return np.round(n / np.linalg.norm(n, axis=1, keepdims=True), 6)


def machine(how="relationship", parent_first=False, moved=(10, 0, 0)) -> bytes:
    """A block 3 x 2 x 1 used four times in a machine: at the origin, moved, lifted, and turned a quarter."""
    w = StepWriter()
    block = w.part([w.rename(box(w, 3, 2, 1), "body")], "block")
    top = w.part([], "machine")
    for k, origin in enumerate(((0, 0, 0), moved, (0, 0, 5))):
        w.use(top, block, origin, name=f"block:{k + 1}", how=how, parent_first=parent_first)
    w.use(top, block, (20, 0, 0), x=(0, 1, 0), name="block:4", how=how, parent_first=parent_first)
    return w.text()


MACHINE = [(("STEP", "machine", "block"), lo, hi) for lo, hi in (
    ([0, 0, 0], [3, 2, 1]), ([10, 0, 0], [13, 2, 1]), ([0, 0, 5], [3, 2, 6]), ([18, 0, 0], [20, 3, 1]))]


# ---- structure

def test_two_solids_of_one_part_are_two_nodes_under_it():
    w = StepWriter()
    w.part([w.rename(box(w, 3, 2, 1), "left"), w.rename(box(w, 1, 1, 1, (10, 0, 0)), "right")], "bracket")
    scene = step.read(w.text())
    expected = [(("STEP", "bracket", "left"), [0, 0, 0], [3, 2, 1]), (("STEP", "bracket", "right"), [10, 0, 0], [11, 1, 1])]
    assert same(boxes(scene), expected)
    assert not same(boxes(scene), [expected[0], (("STEP", "bracket", "right"), [10, 0, 0], [11, 1, 2])])  # the control
    assert [node.mesh.name for _, node, _, _ in placed(scene)] == ["left", "right"]
    assert [volume(tri) for _, _, tri, _ in placed(scene)] == pytest.approx([6, 1])


@pytest.mark.parametrize("how, parent_first", [("relationship", False), ("relationship", True), ("mapped", False), ("both", False)])
def test_every_use_of_a_part_is_a_node_in_its_place(how, parent_first):
    scene = step.read(machine(how, parent_first))
    assert same(boxes(scene), MACHINE)
    assert not same(boxes(step.read(machine(how, parent_first, moved=(10, 0, 1)))), MACHINE)  # the control: one use moved
    rows = placed(scene)
    assert [volume(tri) for _, _, tri, _ in rows] == pytest.approx([6, 6, 6, 6])
    assert len({id(node.mesh) for _, node, _, _ in rows}) == 1 and len(scene.meshes) == 1   # one mesh, shown four times
    assert rows[0][1].mesh.name == "body"
    top = scene.roots[0].children
    assert len(scene.roots) == 1 and [n.name for n in top] == ["machine"] and len(top[0].children) == 4
    # the placement stays on the node, as the file gives it (millimetres, Z up, under the root that turns it)
    assert [n.matrix[:3, 3].tolist() for n in top[0].children] == [[0, 0, 0], [10, 0, 0], [0, 0, 5], [20, 0, 0]]
    assert np.allclose(top[0].children[3].matrix[:3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]])


def nested() -> bytes:
    """A machine (mm) with a head (inches) used twice, the head holding a cube of its own and a pin (metres)."""
    w = StepWriter()
    pin = w.part([box(w, 0.003, 0.002, 0.001)], "pin", unit="metre")
    head = w.part([box(w, 1, 1, 1)], "head", unit="inch")
    top = w.part([], "machine")
    w.use(head, pin, (1, 2, 3), name="pin:1")
    w.use(top, head, (100, 0, 0), name="head:1")
    w.use(top, head, (0, 200, 0), x=(0, 1, 0), name="head:2")
    return w.text()


def test_assemblies_inside_assemblies_with_other_units():
    scene = step.read(nested())
    i = 25.4
    expected = [
        (("STEP", "machine", "head", "head"), [100, 0, 0], [100 + i, i, i]),
        (("STEP", "machine", "head", "pin"), [100 + i, 2 * i, 3 * i], [103 + i, 2 * i + 2, 3 * i + 1]),
        (("STEP", "machine", "head", "head"), [-i, 200, 0], [0, 200 + i, i]),              # turned a quarter about Z
        (("STEP", "machine", "head", "pin"), [-2 * i - 2, 200 + i, 3 * i], [-2 * i, 203 + i, 3 * i + 1]),
    ]
    assert same(boxes(scene), expected)
    wrong = [expected[0], (expected[1][0], [101, 2, 3], [104, 4, 4]), *expected[2:]]   # the control: the pin's place taken as mm
    assert not same(boxes(scene), wrong)
    assert sorted(volume(tri) for _, _, tri, _ in placed(scene)) == pytest.approx([6, 6, i ** 3, i ** 3])
    assert len(scene.meshes) == 2
    heads = scene.roots[0].children[0].children
    assert [n.name for n in heads] == ["head", "head"] and [len(n.children) for n in heads] == [2, 2]
    assert heads[0].children[1].matrix[:3, 3].tolist() == pytest.approx([i, 2 * i, 3 * i])  # the pin's place in the head, in mm


def mirror(scale=1.0, kind="uniform") -> bytes:
    w = StepWriter()
    block = w.part([box(w, 3, 2, 1, (1, 1, 1))], "block")
    top = w.part([], "machine")
    w.use(top, block, name="plain", how="both")
    w.use(top, block, name="mirrored", how="both", target=w.operator((0, 0, 0), y=(0, -1, 0), scale=scale, kind=kind))
    return w.text()


def stl_triangles(scene) -> np.ndarray:
    rec = np.frombuffer(meshport.write(scene, "stl"), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84)
    return rec["v"].astype(np.float64)


def test_a_mirrored_use_is_mirrored_and_still_faces_out():
    scene = step.read(mirror())
    name = ("STEP", "machine", "block")
    assert same(boxes(scene), [(name, [1, 1, 1], [4, 3, 2]), (name, [1, -3, 1], [4, -1, 2])])
    assert not same(boxes(scene), [(name, [1, 1, 1], [4, 3, 2]), (name, [1, 1, 1], [4, 3, 2])])  # the control: not mirrored
    assert len(scene.meshes) == 1
    assert sorted(np.linalg.det(world[:3, :3]) * 1e9 for _, _, _, world in placed(scene)) == pytest.approx([-1, 1])
    tri = stl_triangles(scene)   # what a file made from it holds: both copies facing out
    assert len(tri) == 24 and volume(tri[:12]) == pytest.approx(6) and volume(tri[12:]) == pytest.approx(6)


def test_a_use_scaled_evenly_is_read_that_size_and_an_uneven_one_refused_by_name():
    scene = step.read(mirror(scale=2.0))
    name = ("STEP", "machine", "block")
    assert same(boxes(scene), [(name, [1, 1, 1], [4, 3, 2]), (name, [2, -6, 2], [8, -2, 4])])
    assert sorted(abs(volume(tri)) for _, _, tri, _ in placed(scene)) == pytest.approx([6, 48])
    with pytest.raises(MeshportError, match="CARTESIAN_TRANSFORMATION_OPERATOR_3D_NON_UNIFORM"):
        step.read(mirror(kind="non-uniform"))
    with pytest.raises(MeshportError, match="damaged"):
        step.read(mirror(scale=0.0))


# ---- names

@pytest.mark.parametrize("name, ident, shape_name, solid, node, mesh", [
    ("housing", "P-1", "", "", "housing", "housing"),
    ("housing", "P-1", "", "PartBody", "housing", "PartBody"),
    ("", "P-1", "", "", "P-1", "P-1"),
    ("", "", "the shape", "", "the shape", "the shape"),
    ("", "", "", "", "solid 1", "solid 1"),
    ("Fl\\X2\\00E4\\X0\\che 5''", "P-1", "", "", "Fläche 5'", "Fläche 5'"),
    ("gro\\X\\DFe \\S\\Dpfel \\\\ ok", "P-1", "", "", "große Äpfel \\ ok", "große Äpfel \\ ok"),
])
def test_names_come_from_the_file_and_are_never_empty(name, ident, shape_name, solid, node, mesh):
    w = StepWriter()
    body = box(w, 1, 1, 1)
    if solid:
        w.rename(body, solid)
    w.part([body], name, ident=ident, shape_name=shape_name)
    (names, found, _, _), = placed(step.read(w.text()))
    assert names == ("STEP", node) and found.mesh.name == mesh
    assert all(n.name for n, _ in step.read(w.text()).walk())


def test_unnamed_solids_of_one_part_are_told_apart():
    w = StepWriter()
    w.part([box(w, 1, 1, 1), box(w, 1, 1, 1, (5, 0, 0)), w.rename(box(w, 1, 1, 1, (9, 0, 0)), "lid")], "case")
    assert [names for names, _, _, _ in placed(step.read(w.text()))] == [
        ("STEP", "case", "case 1"), ("STEP", "case", "case 2"), ("STEP", "case", "lid")]


# ---- colours

def painted() -> bytes:
    w = StepWriter()
    a = box(w, 3, 2, 1)
    blue = w.colour(a, (0.2, 0.4, 0.8), name="Medium Royal")
    w.colour(w.faces_of(a)[5], (1.0, 0.0, 0.0), overrides=blue)       # the top face (+z)
    w.colour(w.faces_of(a)[0], named="green")                         # the -x face, a styled item of its own
    b = box(w, 1, 1, 1, (10, 0, 0))
    w.colour(b, (0.5, 0.5, 0.5), transparency=0.25)
    c = box(w, 1, 1, 1, (20, 0, 0))                                   # no colour at all
    d = box(w, 1, 1, 1, (30, 0, 0))
    w.colour(d, (0.1, 0.9, 0.1), rendering=True)                      # only a rendering style
    w.part([a, b, c, d], "painted")
    return w.text()


def test_colours_of_a_solid_and_of_single_faces_are_on_the_right_triangles():
    rows = placed(step.read(painted()))
    assert len(rows) == 4
    _, a, tri, _ = rows[0]
    got, n = colours(a), normals(tri)
    top, left = n[:, 2] == 1, n[:, 0] == -1
    assert top.sum() == 2 and left.sum() == 2
    assert (got[top] == [1.0, 0.0, 0.0, 1.0]).all() and (got[left] == [0.0, 1.0, 0.0, 1.0]).all()
    assert (got[~top & ~left] == [0.2, 0.4, 0.8, 1.0]).all()
    assert not (got[top] == [0.2, 0.4, 0.8, 1.0]).all()   # the control: the face's own colour is not the solid's
    assert sorted(m.name for m in a.materials) == ["Medium Royal", "colour 1 0 0", "green"]
    assert all(m.alpha_mode == "OPAQUE" for m in a.materials)
    _, b, _, _ = rows[1]
    assert (colours(b) == [0.5, 0.5, 0.5, 0.75]).all() and b.materials[0].alpha_mode == "BLEND"   # a quarter see-through
    assert rows[2][1].materials == [] and rows[2][1].mesh.face_materials is None   # no colour in the file: none made up
    assert (colours(rows[3][1]) == [0.1, 0.9, 0.1, 1.0]).all()


def recoloured(way: str) -> bytes:
    """A blue block used twice; the second use is made red: by an override in the context of that use
    (named in one of four ways), or by a style on the mapped item that is the use."""
    w = StepWriter()
    body = box(w, 3, 2, 1)
    block = w.part([body], "block")
    base = w.colour(body, (0.2, 0.4, 0.8))
    w.colour(w.faces_of(body)[5], (1.0, 1.0, 0.0), overrides=base)   # its top is yellow in every use
    top = w.part([], "machine")
    how = "mapped" if way.startswith("mapped") else "relationship"
    w.use(top, block, (0, 0, 0), name="block:1", how=how)
    second = w.use(top, block, (10, 0, 0), name="block:2", how=how)
    if way == "mapped, overriding":
        w.colour(second["mapped"], (1.0, 0.0, 0.0), overrides=base)
    elif way == "nothing":
        pass
    else:
        w.colour(body, (1.0, 0.0, 0.0), overrides=base, context=[second[way]])
    return w.text()


@pytest.mark.parametrize("way", ["shape", "occurrence", "relationship", "placed", "mapped, overriding"])
def test_a_colour_given_to_one_use_of_a_part_shows_on_that_use_only(way):
    scene = step.read(recoloured(way))
    first, second = placed(scene)
    assert first[1].mesh is second[1].mesh   # still one mesh
    for (_, node, tri, _), side in ((first, [0.2, 0.4, 0.8, 1.0]), (second, [1.0, 0.0, 0.0, 1.0])):
        top = normals(tri)[:, 2] == 1
        assert (colours(node)[~top] == side).all() and (colours(node)[top] == [1.0, 1.0, 0.0, 1.0]).all()
    plain = placed(step.read(recoloured("nothing")))   # the control: without the override both uses are blue
    assert (colours(plain[1][1])[normals(plain[1][2])[:, 2] != 1] == [0.2, 0.4, 0.8, 1.0]).all()


def test_a_plain_colour_on_a_use_fills_in_only_what_has_none():
    w = StepWriter()
    bare, blue = box(w, 1, 1, 1), box(w, 1, 1, 1, (5, 0, 0))
    w.colour(blue, (0.2, 0.4, 0.8))
    pair = w.part([bare, blue], "pair")
    top = w.part([], "machine")
    w.use(top, pair, name="as it is", how="mapped")
    w.colour(w.use(top, pair, (0, 9, 0), name="painted", how="mapped")["mapped"], (1.0, 0.0, 0.0))
    rows = placed(step.read(w.text()))
    assert [n.materials == [] for _, n, _, _ in rows] == [True, False, False, False]
    assert [colours(n)[0].tolist() for _, n, _, _ in rows[1:]] == [[0.2, 0.4, 0.8, 1.0], [1.0, 0.0, 0.0, 1.0], [0.2, 0.4, 0.8, 1.0]]


def test_a_colour_the_reader_cannot_follow_leaves_the_part_uncoloured():
    data = painted()
    assert b"FILL_AREA_STYLE_COLOUR(" in data
    scene = step.read(data.replace(b"FILL_AREA_STYLE_COLOUR(", b"FILL_AREA_STYLE_HATCHING("))
    rows = placed(scene)
    assert len(rows) == 4 and rows[0][1].materials == [] and [volume(t) for _, _, t, _ in rows] == pytest.approx([6, 1, 1, 1])


# ---- hidden items, layers

def three(which: str) -> bytes:
    w = StepWriter()
    a, b, c = box(w, 3, 2, 1), box(w, 1, 1, 1, (10, 0, 0)), box(w, 1, 1, 1, (20, 0, 0))
    w.part([w.rename(a, "a"), w.rename(b, "b"), w.rename(c, "c")], "three")
    sa, sb = w.colour(a, (0.2, 0.4, 0.8)), w.colour(b, (1, 0, 0))
    if which == "styled":
        w.hide(sb)
    elif which == "layer":
        w.hide(w.layer("off", [b]))
    elif which == "item":
        w.hide(b)
    elif which == "all":
        w.hide(sa, sb, w.layer("off", [c]))
    elif which == "layer shown":
        w.layer("on", [b])
    return w.text()


@pytest.mark.parametrize("which, left", [("styled", "ac"), ("layer", "ac"), ("item", "ac"), ("layer shown", "abc"), ("nothing", "abc")])
def test_hidden_solids_are_left_out(which, left):
    assert [names[-1] for names, _, _, _ in placed(step.read(three(which)))] == list(left)


def test_a_file_with_everything_hidden_is_refused_in_plain_words():
    with pytest.raises(MeshportError, match="hidden"):
        step.read(three("all"))


def test_a_hidden_use_is_left_out():
    w = StepWriter()
    block = w.part([box(w, 3, 2, 1)], "block")
    top = w.part([], "machine")
    w.use(top, block, name="shown", how="mapped")
    second = w.use(top, block, (10, 0, 0), name="hidden", how="mapped")
    styled = w.colour(second["mapped"], (1, 0, 0))
    assert len(placed(step.read(w.text()))) == 2   # the control: not hidden yet
    w.hide(styled)
    assert same(boxes(step.read(w.text())), [(("STEP", "machine", "block"), [0, 0, 0], [3, 2, 1])])


# ---- bodies that are not solids

def test_a_surface_body_is_an_open_mesh_and_a_part_of_its_own_in_an_assembly():
    w = StepWriter()
    skin = w.part([bump(w, 0.4)], "skin", kind="MANIFOLD_SURFACE_SHAPE_REPRESENTATION")
    block = w.part([box(w, 3, 2, 1)], "block")
    top = w.part([], "machine")
    w.use(top, skin, (0, 0, 10), name="skin:1")
    w.use(top, block, name="block:1")
    rows = placed(step.read(w.text()))
    assert [names for names, _, _, _ in rows] == [("STEP", "machine", "skin"), ("STEP", "machine", "block")]
    sheet = rows[0][2].reshape(-1, 3)
    assert np.allclose(sheet.min(0), [0, 0, 10]) and np.allclose(sheet.max(0), [1, 1, 10.1], atol=5e-3)


def test_a_surface_beside_a_solid_in_the_same_part_is_left_out():
    w = StepWriter()
    w.part([box(w, 3, 2, 1, (5, 0, 0)), bump(w, 0.4)], "both")
    assert same(boxes(step.read(w.text())), [(("STEP", "both"), [5, 0, 0], [8, 2, 1])])


def test_a_surface_written_as_a_product_of_its_own_beside_the_solid_is_left_out():
    """As some programs write a part: its solid and its construction surfaces as two products side by
    side, with no assembly to tie them (and no names). Only the solid is the part."""
    w = StepWriter()
    w.part([box(w, 3, 2, 1, (5, 0, 0))], "", ident="")
    w.part([bump(w, 0.4)], "", ident="", kind="MANIFOLD_SURFACE_SHAPE_REPRESENTATION")
    assert same(boxes(step.read(w.text())), [(("STEP", "solid 1"), [5, 0, 0], [8, 2, 1])])
    v = StepWriter()   # the control: a file of the surface alone is read
    v.part([bump(v, 0.4)], "", ident="", kind="MANIFOLD_SURFACE_SHAPE_REPRESENTATION")
    assert len(placed(step.read(v.text()))) == 1


def wire(beside_a_solid: bool) -> bytes:
    w = StepWriter()
    q = "''"
    a, b = w.point((0, 0, 0)), w.point((1, 0, 0))
    vector = w.add(f"VECTOR({q},{w.direction((1, 0, 0))},1.)")
    line = w.add(f"TRIMMED_CURVE({q},{w.add(f'LINE({q},{a},{vector})')},({a}),({b}),.T.,.CARTESIAN.)")
    curves = w.add(f"GEOMETRIC_CURVE_SET({q},({line}))")
    if beside_a_solid:
        w.part([box(w, 3, 2, 1), curves], "block")
    else:
        w.part([curves], "sketch", kind="GEOMETRICALLY_BOUNDED_WIREFRAME_SHAPE_REPRESENTATION")
    return w.text()


def test_curves_without_surfaces_are_left_out_and_a_file_of_only_those_says_so():
    assert same(boxes(step.read(wire(True))), [(("STEP", "block"), [0, 0, 0], [3, 2, 1])])
    with pytest.raises(MeshportError, match="curves"):
        step.read(wire(False))


# ---- what is refused, and what is read all the same

def odd(which: str) -> bytes:
    w = StepWriter()
    block = w.part([box(w, 3, 2, 1)], "block")
    top = w.part([], "machine")
    if which == "no geometry":
        v = StepWriter()
        a, b = v.part([], "empty part"), v.part([], "empty machine")
        v.use(b, a, name="nothing")
        return v.text()
    if which == "cycle":
        sub = w.part([], "sub")
        w.use(top, sub, name="sub:1")
        w.use(sub, top, (1, 0, 0), name="machine again")
        w.use(sub, block, name="block:1")
    elif which == "itself":
        w.use(top, top, (1, 0, 0), name="itself")
        w.use(top, block, name="block:1")
    elif which == "part without shape":
        w.use(top, w.part([], "ghost"), (5, 0, 0), name="ghost:1")
        w.use(top, block, name="block:1")
    elif which == "nothing there":
        w.use(top, block, name="block:1")
        return w.text().replace(b"ENDSEC;\nEND-ISO", b"#9000=NEXT_ASSEMBLY_USAGE_OCCURRENCE('x','x','',#9100,#9101,$);\n"
                                b"#9001=MAPPED_ITEM('',#9102,#9103);\nENDSEC;\nEND-ISO")
    return w.text()


def test_a_structure_without_geometry_and_one_that_holds_itself_are_refused():
    with pytest.raises(MeshportError, match="no solids or surfaces"):
        step.read(odd("no geometry"))
    with pytest.raises(MeshportError, match="holds itself"):
        step.read(odd("cycle"))


@pytest.mark.parametrize("which", ["itself", "part without shape", "nothing there"])
def test_a_use_that_leads_nowhere_is_left_out_and_the_rest_read(which):
    assert same(boxes(step.read(odd(which))), [(("STEP", "machine", "block"), [0, 0, 0], [3, 2, 1])])


def test_a_use_that_points_at_an_instance_not_in_the_file_is_damaged():
    data = machine()
    line = next(ln for ln in data.split(b"\n") if b"=NEXT_ASSEMBLY_USAGE_OCCURRENCE(" in ln)
    part = line.rsplit(b",", 2)[1]
    with pytest.raises(MeshportError, match="damaged"):
        step.read(data.replace(b"REPRESENTATION_RELATIONSHIP('','',#", b"REPRESENTATION_RELATIONSHIP('','',#99", 1))
    assert same(boxes(step.read(data.replace(line, line.replace(part, b"#99999")))), MACHINE)   # the occurrence only names it


# ---- how fine: each part by its own size, and each part made once

def plate_and_screws(count: int = 3) -> bytes:
    w = StepWriter()
    screw = w.part([cylinder(w, 1, 4)], "screw")
    plate = w.part([box(w, 1000, 600, 20)], "plate")
    top = w.part([], "machine")
    w.use(top, plate, name="plate:1")
    for k in range(count):
        w.use(top, screw, (100 + 3 * k, 300, 20), name=f"screw:{k + 1}")
    return w.text()


@pytest.mark.parametrize("detail, mark", [("coarse", 3e-3), ("normal", 1e-3), ("fine", 1e-3)])
def test_a_small_part_in_a_large_assembly_is_as_round_as_it_would_be_alone(detail, mark):
    exact = math.pi * 4
    rows = placed(step.read(plate_and_screws(), detail=detail))
    screws = [tri for names, _, tri, _ in rows if names[-1] == "screw"]
    assert len(screws) == 3
    for tri in screws:
        assert abs(volume(tri) - exact) / exact < mark
    w = StepWriter()
    alone = placed(step.read(w.file([cylinder(w, 1, 4)]), detail=detail))[0][2]
    assert len(screws[0]) == len(alone) and volume(screws[0]) == pytest.approx(volume(alone), rel=1e-9)
    # the control: 24 flat sides, which is what the whole machine's size would give it at normal, is 1.1% short
    assert abs(24 * math.sin(2 * math.pi / 24) / 2 * 4 - exact) / exact > 1e-2


def test_a_part_used_many_times_is_made_into_triangles_once(monkeypatch):
    made = []

    class Counting(stepmesh.Mesher):
        def __init__(self, *args, **kwargs):
            made.append(1)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(step, "Mesher", Counting)
    scene = step.read(plate_and_screws(200))
    assert len(made) == 2 and len(scene.meshes) == 2 and len(placed(scene)) == 201


# ---- what a file written from the scene keeps

def everything() -> bytes:
    """A machine with a blue block (its top yellow) used twice, the second use made red, and a head in
    inches used twice (once turned) that holds a cube of its own and a pin in metres, a quarter see-through."""
    w = StepWriter()
    body = w.rename(box(w, 3, 2, 1), "body")
    block = w.part([body], "block")
    base = w.colour(body, (0.2, 0.4, 0.8), name="Medium Royal")
    w.colour(w.faces_of(body)[5], (1.0, 1.0, 0.0), overrides=base)
    needle = box(w, 0.003, 0.002, 0.001)
    w.colour(needle, (0.5, 0.5, 0.5), transparency=0.25)
    pin = w.part([needle], "pin", unit="metre")
    head = w.part([box(w, 1, 1, 1)], "head", unit="inch")
    top = w.part([], "machine")
    w.use(head, pin, (1, 2, 3), name="pin:1")
    w.use(top, block, (0, 0, 0), name="block:1")
    w.colour(body, (1.0, 0.0, 0.0), overrides=base, context=[w.use(top, block, (10, 0, 0), name="block:2")["shape"]])
    w.use(top, head, (100, 0, 0), name="head:1")
    w.use(top, head, (0, 200, 0), x=(0, 1, 0), name="head:2")
    return w.text()


def by_place(scene) -> dict:
    """Every triangle of a scene by where its middle is (in the STEP file's millimetres): its colour, or
    None where it has no material."""
    out = {}
    for _, node, tri, _ in placed(scene):
        shade = colours(node) if node.materials else [None] * len(tri)
        for middle, colour in zip(np.round(tri.mean(1), 3), shade):
            out[tuple(middle.tolist())] = None if colour is None else tuple(np.round(colour, 4).tolist())
    return out


def test_what_the_scene_of_an_assembly_holds():
    scene = step.read(everything())
    found = by_place(scene)
    assert len(found) == 12 * 6 and len(scene.meshes) == 3
    blocks = {k: c for k, c in found.items() if -0.01 < k[0] < 14 and k[1] < 3}   # the two blocks: 0..3 and 10..13 along x
    assert len(blocks) == 24
    for (x, _, z), colour in blocks.items():   # both tops yellow, the rest blue on the first and red on the second
        assert colour == ((1.0, 1.0, 0.0, 1.0) if z == 1.0 else (0.2, 0.4, 0.8, 1.0) if x < 4 else (1.0, 0.0, 0.0, 1.0))
    assert sum(z == 1.0 for _, _, z in blocks) == 4
    assert sum(c == (0.5, 0.5, 0.5, 0.75) for c in found.values()) == 24 and sum(c is None for c in found.values()) == 24


@pytest.mark.parametrize("kind", ["glb", "gltf", "obj"])
def test_names_places_and_colours_come_through_a_written_file(kind, tmp_path):
    scene = step.read(everything())
    if kind == "obj":
        meshport.save(scene, tmp_path / "machine.obj")
        back = meshport.load(tmp_path / "machine.obj")
    else:
        back = meshport.read(meshport.write(scene, kind))
    was, now = by_place(scene), by_place(back)
    plain = (0.8, 0.8, 0.8, 1.0)  # (what a file's default material reads back as)
    assert set(now) == set(was)                                             # every triangle where it was
    assert all(now[k] == was[k] or (was[k] is None and now[k] in (None, plain)) for k in was)   # and the colour it had
    names = [names[-1] for names, _, _, _ in placed(scene)]
    got = [names[-1] for names, _, _, _ in placed(back)]
    if kind == "obj":   # one object for each node, a number after a name used before
        assert len(got) == len(names) and all(g.startswith(n) for g, n in zip(got, names))
    else:               # the whole tree of nodes; one mesh for each part however often it is used, and one more
        assert [n for n, _, _, _ in placed(back)] == [n for n, _, _, _ in placed(scene)]   # for the use in another colour
        assert len(scene.meshes) == 3 and len(back.meshes) == 4   # (a glTF mesh holds its materials itself)
        assert sorted(m.name for m in back.meshes) == ["body", "body", "head", "pin"]
    kinds = {m.name: (tuple(np.round(m.base_color, 4)), m.alpha_mode) for _, node, _, _ in placed(back) for m in node.materials}
    assert kinds["Medium_Royal" if kind == "obj" else "Medium Royal"] == ((0.2, 0.4, 0.8, 1.0), "OPAQUE")   # (OBJ names have no spaces)
    assert ((0.5, 0.5, 0.5, 0.75), "BLEND") in kinds.values()
    # the control: the same comparison against the scene of a file with one use moved fails
    w = everything().replace(b"CARTESIAN_POINT('',(10.0,0.0,0.0))", b"CARTESIAN_POINT('',(10.0,0.0,1.0))")
    assert w != everything() and set(by_place(step.read(w))) != set(now)


def test_stl_has_every_part_in_its_place_facing_out():
    scene = step.read(everything())
    tri = stl_triangles(scene)
    assert len(tri) == 72
    each = np.split(tri, 6)
    i = 25.4
    expected = [([0, 0, 0], [3, 2, 1]), ([10, 0, 0], [13, 2, 1]),
                ([100, 0, 0], [100 + i, i, i]), ([100 + i, 2 * i, 3 * i], [103 + i, 2 * i + 2, 3 * i + 1]),
                ([-i, 200, 0], [0, 200 + i, i]), ([-2 * i - 2, 200 + i, 3 * i], [-2 * i, 203 + i, 3 * i + 1])]
    got = sorted((np.round(t.reshape(-1, 3).min(0), 3).tolist(), np.round(t.reshape(-1, 3).max(0), 3).tolist()) for t in each)
    assert len(got) == 6
    for lo, hi in expected:
        assert any(np.allclose(a, lo, atol=2e-3) and np.allclose(b, hi, atol=2e-3) for a, b in got), (lo, hi)
    assert not any(np.allclose(a, [10, 0, 1], atol=2e-3) for a, _ in got)   # the control: no part where none was put
    assert sorted(round(volume(t), 2) for t in each) == [6, 6, 6, 6, round(i ** 3, 2), round(i ** 3, 2)]
