"""USD keeps ``doubleSided`` on the geometry; meshport keeps it on the material."""

import numpy as np
import pytest

import meshport
from meshport import Material, Mesh, Node, Scene

USD = ["usda", "usdc", "usdz"]


def _triangle(materials, slots=None):
    mesh = Mesh("M", np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.0]]), np.array([3]), np.array([0, 1, 2]),
                face_materials=np.array(slots if slots is not None else [0]))
    return Node("N", np.eye(4), mesh, list(materials))


def _materials(scene, node="N"):
    return next(n.materials for n, _world in scene.walk() if n.name == node)


@pytest.mark.parametrize("fmt", USD)
def test_a_two_sided_material_reads_back_two_sided(fmt):
    scene = Scene([_triangle([Material("leaf", double_sided=True)])])

    back = meshport.read(meshport.write(scene, fmt), fmt)

    assert [(m.name, m.double_sided) for m in _materials(back)] == [("leaf", True)]


@pytest.mark.parametrize("fmt", USD)
def test_a_one_sided_material_stays_one_sided(fmt):
    scene = Scene([_triangle([Material("wall")])])

    back = meshport.read(meshport.write(scene, fmt), fmt)

    assert [(m.name, m.double_sided) for m in _materials(back)] == [("wall", False)]


def test_double_sided_false_from_another_writer_reads_one_sided(tmp_path):
    text = meshport.write(Scene([_triangle([Material("leaf", double_sided=True)])]), "usda").decode()
    assert "doubleSided = true" in text
    path = tmp_path / "single.usda"
    path.write_text(text.replace("doubleSided = true", "doubleSided = false"))

    assert [m.double_sided for m in _materials(meshport.load(path))] == [False]


SHARED = """#usda 1.0
(
    defaultPrim = "Root"
    metersPerUnit = 1
    upAxis = "Y"
)

def Xform "Root"
{
    def Mesh "Leaf" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        uniform bool doubleSided = true
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        rel material:binding = </Root/Materials/cloth>
    }

    def Mesh "Wall" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 1), (1, 0, 1), (0, 1, 1)]
        rel material:binding = </Root/Materials/cloth>
    }

    def Sphere "Ball" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        uniform bool doubleSided = true
        rel material:binding = </Root/Materials/cloth>
    }

    def Scope "Materials"
    {
        def Material "cloth"
        {
            token outputs:surface.connect = </Root/Materials/cloth/PreviewSurface.outputs:surface>

            def Shader "PreviewSurface"
            {
                uniform token info:id = "UsdPreviewSurface"
                token outputs:surface
                color3f inputs:diffuseColor = (0.2, 0.4, 0.6)
            }
        }
    }
}
"""


def test_a_material_shared_with_a_one_sided_prim_is_not_changed(tmp_path):
    # Three prims bind one material; Leaf and Ball say doubleSided, Wall does not.
    path = tmp_path / "shared.usda"
    path.write_text(SHARED)

    back = meshport.load(path)

    leaf, wall, ball = (_materials(back, name) for name in ("Leaf", "Wall", "Ball"))
    assert [m.double_sided for m in leaf] == [True]
    assert [m.double_sided for m in wall] == [False]
    assert [m.double_sided for m in ball] == [True]
    assert leaf[0] is ball[0], "the two-sided copy is made once"
    assert {m.name for m in (*leaf, *wall, *ball)} == {"cloth"}
    assert leaf[0].base_color[:3] == pytest.approx((0.2, 0.4, 0.6))


def test_many_two_sided_meshes_each_keep_their_own_material(tmp_path):
    # A<i> has no binding of its own and one GeomSubset, so the reader makes a "default" material
    # for it that nothing else keeps. B<i> binds Y<i>. A two-sided copy made for one of those
    # short-lived defaults must not be handed to a later material that happens to get its id.
    pairs = 200
    mesh = (
        "        uniform bool doubleSided = true\n"
        "        int[] faceVertexCounts = [3, 3]\n"
        "        int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]\n"
        "        point3f[] points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]\n"
    )
    prims, looks = [], []
    for i in range(pairs):
        prims.append(
            f'    def Mesh "A{i}"\n    {{\n{mesh}'
            f'        def GeomSubset "part" (\n            prepend apiSchemas = ["MaterialBindingAPI"]\n        )\n'
            "        {\n"
            '            uniform token elementType = "face"\n'
            "            int[] indices = [1]\n"
            f"            rel material:binding = </Root/Looks/X{i}>\n"
            "        }\n    }\n"
        )
        prims.append(
            f'    def Mesh "B{i}" (\n        prepend apiSchemas = ["MaterialBindingAPI"]\n    )\n    {{\n{mesh}'
            f"        rel material:binding = </Root/Looks/Y{i}>\n    }}\n"
        )
        looks.append(f'        def Material "X{i}"\n        {{\n        }}\n')
        looks.append(f'        def Material "Y{i}"\n        {{\n        }}\n')
    path = tmp_path / "pairs.usda"
    path.write_text(
        '#usda 1.0\n(\n    defaultPrim = "Root"\n)\n\ndef Xform "Root"\n{\n' + "".join(prims)
        + '    def Scope "Looks"\n    {\n' + "".join(looks) + "    }\n}\n"
    )

    back = meshport.load(path)

    by_node = {node.name: [m.name for m in node.materials] for node, _world in back.walk() if node.mesh is not None}
    assert len(by_node) == 2 * pairs
    for i in range(pairs):
        assert by_node[f"B{i}"] == [f"Y{i}"]
        assert by_node[f"A{i}"] == ["default", f"X{i}"]
    assert all(m.double_sided for node, _world in back.walk() for m in node.materials)


def test_a_cache_entry_left_by_a_freed_material_is_not_reused():
    # What id reuse does, made certain: the cache holds an entry under this material's id that
    # belongs to another material (one that was freed, in the file above).
    from meshport.usd import _Builder, _Stage

    builder = _Builder(_Stage(SHARED.encode(), None))
    gone, here = Material("default"), Material("Y7")
    stale = builder._sided("/Root/Leaf", [gone])[0]
    builder.two_sided[id(here)] = builder.two_sided.pop(id(gone))

    got = builder._sided("/Root/Leaf", [here])[0]

    assert got is not stale
    assert (got.name, got.double_sided) == ("Y7", True)
    assert builder._sided("/Root/Leaf", [here])[0] is got, "the copy is still made once"

