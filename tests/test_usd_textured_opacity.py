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


def _material_of(tmp_path, inputs: str, scale: str = "float4 inputs:scale = (0.2, 0.4, 0.6, 0.5)"):
    """The material of a hand-written USDA, as another exporter may write it: ``inputs`` are the
    surface shader's connections, ``scale`` the texture's."""
    (tmp_path / "t.png").write_bytes(_png())
    path = tmp_path / "scene.usda"
    path.write_text(f'''#usda 1.0
def Mesh "M" (prepend apiSchemas = ["MaterialBindingAPI"])
{{
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    rel material:binding = </Mat>
}}
def Material "Mat"
{{
    token outputs:surface.connect = </Mat/Surface.outputs:surface>
    def Shader "Surface"
    {{
        uniform token info:id = "UsdPreviewSurface"
        {inputs}
        token outputs:surface
    }}
    def Shader "Tex"
    {{
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @t.png@
        {scale}
        float outputs:r
        float outputs:g
        float outputs:b
        float outputs:a
        float3 outputs:rgb
    }}
}}
''')
    scene = meshport.load(path)
    return next(m for n, _world in scene.walk() for m in n.materials if m.name == "Mat"), scene


def test_opacity_from_another_writers_single_channel_output(tmp_path):
    # another exporter may feed opacity from the red channel: then the red factor is the right one
    material, _scene = _material_of(tmp_path, "float inputs:opacity.connect = </Mat/Tex.outputs:r>")

    assert material.base_color[3] == pytest.approx(0.2)


def test_opacity_from_the_alpha_output_takes_the_alpha_factor(tmp_path):
    material, _scene = _material_of(tmp_path, "float inputs:opacity.connect = </Mat/Tex.outputs:a>")

    assert material.base_color[3] == pytest.approx(0.5)


def test_metallic_and_roughness_take_the_factor_of_their_channel(tmp_path):
    material, _scene = _material_of(tmp_path, "float inputs:metallic.connect = </Mat/Tex.outputs:b>\n"
                                              "        float inputs:roughness.connect = </Mat/Tex.outputs:g>")

    assert (material.metallic, material.roughness) == pytest.approx((0.6, 0.4))


def test_a_colour_fed_by_one_channel_keeps_the_whole_scale(tmp_path):
    # a colour input stays three numbers whatever output feeds it: this file loaded before, and must still
    material, _scene = _material_of(tmp_path, "color3f inputs:diffuseColor.connect = </Mat/Tex.outputs:r>")

    assert material.base_color == pytest.approx((0.2, 0.4, 0.6, 1.0))


def test_an_emissive_colour_fed_by_one_channel_stays_three_numbers(tmp_path):
    material, scene = _material_of(tmp_path, "color3f inputs:emissiveColor.connect = </Mat/Tex.outputs:g>")

    assert material.emissive == pytest.approx((0.2, 0.4, 0.6))
    back = meshport.read(meshport.write(scene, "glb"), "glb")  # a one-number emissiveFactor is not valid glTF
    emissive = next(m.emissive for n, _world in back.walk() for m in n.materials if m.name == "Mat")
    assert emissive == pytest.approx((0.2, 0.4, 0.6))


def test_a_three_number_scale_leaves_opacity_from_alpha_unscaled(tmp_path):
    # a float3 scale has no factor for alpha: the texture's alpha is used as it is, a factor of 1
    material, _scene = _material_of(tmp_path, "float inputs:opacity.connect = </Mat/Tex.outputs:a>",
                                    scale="float3 inputs:scale = (0.2, 0.4, 0.6)")

    assert material.base_color[3] == pytest.approx(1.0) and material.alpha_mode == "BLEND"
