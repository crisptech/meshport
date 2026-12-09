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
