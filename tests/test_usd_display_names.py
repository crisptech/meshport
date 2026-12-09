"""USD prim names hold ASCII letters, digits and underscores; the real name goes in ``displayName``."""

import numpy as np
import pytest

import meshport
from meshport import Material, Mesh, Node, Scene

USD = ["usda", "usdc", "usdz"]
NAMES = ["Plain", "Ünï cödé", "日本語", "ドア", "Tür 1", "Tür 2"]


def _triangle(name="M"):
    return Mesh(name, np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.0]]), np.array([3]), np.array([0, 1, 2]),
                face_materials=np.array([0]))


def _scene(names):
    return Scene([Node("Root", np.eye(4), None, [],
                       [Node(n, np.eye(4), _triangle(), [Material(n)]) for n in names])])


def _mesh_nodes(scene):
    return [node for node, _world in scene.walk() if node.mesh is not None]


@pytest.mark.parametrize("fmt", USD)
def test_names_a_prim_path_cannot_hold_survive_a_round_trip(fmt):
    back = meshport.read(meshport.write(_scene(NAMES), fmt), fmt)

    assert [node.name for node in _mesh_nodes(back)] == NAMES
    assert [node.materials[0].name for node in _mesh_nodes(back)] == NAMES


@pytest.mark.parametrize("fmt", USD)
def test_two_nodes_with_one_name_keep_it(fmt):
    back = meshport.read(meshport.write(_scene(["door", "door", "door"]), fmt), fmt)

    assert [node.name for node in _mesh_nodes(back)] == ["door", "door", "door"]


def test_a_name_that_is_already_a_prim_name_gets_no_display_name():
    text = meshport.write(_scene(["Plain", "wall_2"]), "usda").decode()

    assert "displayName" not in text
    assert 'def Mesh "Plain"' in text and 'def Mesh "wall_2"' in text


def test_the_prim_path_stays_ascii_and_the_name_is_written_beside_it():
    text = meshport.write(_scene(["Tür 1"]), "usda").decode()

    assert 'def Mesh "T_r_1"' in text
    assert 'displayName = "Tür 1"' in text
    assert 'def Material "T_r_1"' in text


@pytest.mark.parametrize("fmt", USD)
def test_a_mesh_under_a_node_with_children_keeps_its_own_name(fmt):
    child = Node("Griff", np.eye(4), _triangle("Griff Netz"), [Material("Holz")])
    parent = Node("Tür", np.eye(4), _triangle("Türblatt"), [Material("Holz")], [child])
    back = meshport.read(meshport.write(Scene([parent]), fmt), fmt)

    by_mesh = {node.mesh.name: node.name for node in _mesh_nodes(back)}
    assert "Türblatt" in by_mesh
    assert "Tür" in [node.name for node, _world in back.walk()]


def test_display_name_from_another_writer_is_read(tmp_path):
    path = tmp_path / "named.usda"
    path.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Root"\n)\n\n'
        'def Xform "Root"\n{\n'
        '    def Mesh "Mesh_001" (\n        displayName = "扉"\n    )\n    {\n'
        "        int[] faceVertexCounts = [3]\n        int[] faceVertexIndices = [0, 1, 2]\n"
        "        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]\n    }\n"
        '    def Mesh "Mesh_002" (\n        displayName = ""\n    )\n    {\n'
        "        int[] faceVertexCounts = [3]\n        int[] faceVertexIndices = [0, 1, 2]\n"
        "        point3f[] points = [(0, 0, 1), (1, 0, 1), (0, 1, 1)]\n    }\n}\n",
        encoding="utf-8",
    )

    assert [node.name for node in _mesh_nodes(meshport.load(path))] == ["扉", "Mesh_002"]


@pytest.mark.parametrize("fmt", USD)
def test_a_nul_in_a_name_is_dropped_and_the_names_after_it_stay_in_place(fmt):
    # In the crate formats a NUL split the string table, so every later string read one place off.
    names = ["A", "x\x00y", "B", "\x00", "C"]
    scene = Scene([Node("Root", np.eye(4), None, [],
                        [Node(n, np.eye(4), _triangle(), [Material("mat " + n)]) for n in names])])

    back = meshport.read(meshport.write(scene, fmt), fmt)

    nodes = _mesh_nodes(back)
    assert [node.name for node in nodes] == ["A", "xy", "B", "_", "C"]
    assert [node.materials[0].name for node in nodes] == ["mat A", "mat xy", "mat B", "mat ", "mat C"]
    assert all("\x00" not in node.name + node.materials[0].name for node in nodes)

