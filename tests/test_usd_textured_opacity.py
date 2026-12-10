"""USD: the opacity of a textured material is the texture's alpha factor, not its red one."""

import io

import numpy as np
import pytest

import meshport
from meshport import Image, Material, Mesh, Node, Scene

USD = ["usda", "usdc", "usdz"]


def _png():
    from PIL import Image as PILImage

    out = io.BytesIO()
    PILImage.new("RGB", (4, 4), (255, 0, 0)).save(out, "PNG")
    return out.getvalue()


def _round_trip(material, fmt):
    mesh = Mesh("M", np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.0]]), np.array([3]), np.array([0, 1, 2]),
                uvs=[np.array([[0, 0], [1, 0], [0, 1.0]])], face_materials=np.array([0]))
    scene = Scene([Node("N", np.eye(4), mesh, [material])])
    back = meshport.read(meshport.write(scene, fmt), fmt)
    return next(m for n, _world in back.walk() for m in n.materials if m.name == material.name)


@pytest.mark.parametrize("fmt", USD)
@pytest.mark.parametrize("color", [(0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.25, 0.5, 0.75)])
def test_a_textured_see_through_material_keeps_its_opacity(fmt, color):
    material = Material("glass", base_color=(*color, 0.5), alpha_mode="BLEND",
                        base_color_texture=Image("t", _png()))

    back = _round_trip(material, fmt)

    assert back.base_color == pytest.approx((*color, 0.5))
    assert back.alpha_mode == "BLEND" and back.base_color_texture is not None


@pytest.mark.parametrize("fmt", USD)
def test_a_textured_cutout_material_keeps_its_opacity(fmt):
    material = Material("leaf", base_color=(0.0, 1.0, 0.0, 0.5), alpha_mode="MASK",
                        base_color_texture=Image("t", _png()))

    back = _round_trip(material, fmt)

    assert back.base_color == pytest.approx((0.0, 1.0, 0.0, 0.5)) and back.alpha_mode == "MASK"


@pytest.mark.parametrize("fmt", USD)
def test_control_an_untextured_see_through_material_keeps_its_opacity(fmt):
    back = _round_trip(Material("glass", base_color=(0.0, 1.0, 0.0, 0.5), alpha_mode="BLEND"), fmt)

    assert back.base_color == pytest.approx((0.0, 1.0, 0.0, 0.5)) and back.alpha_mode == "BLEND"


def test_opacity_from_another_writers_single_channel_output(tmp_path):
    # another exporter may feed opacity from the red channel: then the red factor is the right one
    (tmp_path / "t.png").write_bytes(_png())
    path = tmp_path / "scene.usda"
    path.write_text('''#usda 1.0
def Mesh "M" (prepend apiSchemas = ["MaterialBindingAPI"])
{
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    rel material:binding = </Mat>
}
def Material "Mat"
{
    token outputs:surface.connect = </Mat/Surface.outputs:surface>
    def Shader "Surface"
    {
        uniform token info:id = "UsdPreviewSurface"
        float inputs:opacity.connect = </Mat/Tex.outputs:r>
        token outputs:surface
    }
    def Shader "Tex"
    {
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @t.png@
        float4 inputs:scale = (0.25, 1, 1, 0.75)
        float outputs:r
    }
}
''')

    material = next(m for n, _world in meshport.load(path).walk() for m in n.materials if m.name == "Mat")

    assert material.base_color[3] == pytest.approx(0.25)
