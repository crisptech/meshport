import json

import pytest
from conftest import nodes_by_name, png
from test_gltf import _glb

from meshport import Image, TextureSampler, gltf


def _red(doc):
    return next(m for m in doc["materials"] if m["name"] == "red")


@pytest.mark.parametrize("binary", [True, False])
def test_one_image_can_have_different_samplers(scene, binary):
    # Supply the input settings in the GLB JSON, independently of the writer.
    doc, blob = gltf._split_glb(gltf.write(scene))
    nearest = {"wrapS": 33071, "wrapT": 33648, "magFilter": 9728, "minFilter": 9728}
    mipmapped = {"wrapS": 33648, "wrapT": 33071, "magFilter": 9729, "minFilter": 9984}
    doc["samplers"] = [mipmapped, nearest, nearest.copy()]
    doc["textures"] = [{"source": 0, "sampler": i} for i in (1, 0.0, 2)]
    red = _red(doc)
    red["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
    red["normalTexture"] = {"index": 1}
    red["emissiveTexture"] = {"index": 2}

    out = gltf.write(gltf.read(_glb(doc, blob)), binary=binary)
    saved = gltf._split_glb(out)[0] if binary else json.loads(out)
    red = _red(saved)
    base = red["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    normal = red["normalTexture"]["index"]
    assert red["emissiveTexture"]["index"] == base
    assert len(saved["images"]) == 1
    assert len(saved["textures"]) == len(saved["samplers"]) == 2
    assert saved["textures"][base]["source"] == saved["textures"][normal]["source"] == 0
    assert saved["samplers"][saved["textures"][base]["sampler"]] == nearest
    assert saved["samplers"][saved["textures"][normal]["sampler"]] == mipmapped


def test_unspecified_filters_stay_automatic(scene):
    doc, blob = gltf._split_glb(gltf.write(scene))
    doc["samplers"] = [{"wrapT": 33071}]
    doc["textures"] = [{"source": 0, "sampler": 0}, {"source": 0}]
    _red(doc)["emissiveTexture"] = {"index": 1}
    saved, _ = gltf._split_glb(gltf.write(gltf.read(_glb(doc, blob))))
    red = _red(saved)
    base = red["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    sampler = saved["samplers"][saved["textures"][base]["sampler"]]
    assert sampler.get("wrapS", 10497) == 10497
    assert sampler["wrapT"] == 33071
    assert "magFilter" not in sampler and "minFilter" not in sampler
    assert "sampler" not in saved["textures"][red["emissiveTexture"]["index"]]


def test_distinct_images_share_the_existing_export_default(scene):
    red = nodes_by_name(scene)["box"][0].materials[0]
    red.normal_texture = Image("normal", png((128, 128, 255)))
    doc, _ = gltf._split_glb(gltf.write(scene))
    assert doc["samplers"] == [{"wrapS": 10497, "wrapT": 10497, "magFilter": 9729, "minFilter": 9987}]
    assert len(doc["textures"]) == 2
    assert {t["source"] for t in doc["textures"]} == {0, 1}
    assert {t["sampler"] for t in doc["textures"]} == {0}


@pytest.mark.parametrize("index", [-1, 1, 0.5, False])
def test_an_invalid_sampler_index_gives_the_default(scene, index):
    doc, blob = gltf._split_glb(gltf.write(scene))
    doc["textures"][0]["sampler"] = index
    red = nodes_by_name(gltf.read(_glb(doc, blob)))["box"][0].materials[0]
    assert red.base_color_texture is not None and red.base_color_sampler == TextureSampler()


def test_a_setting_gltf_does_not_know_stays_at_its_default(scene):
    doc, blob = gltf._split_glb(gltf.write(scene))
    doc["samplers"][0] = {"wrapS": 10496, "wrapT": 33071, "magFilter": 9984, "minFilter": [1]}  # 9984 is for minFilter only
    red = nodes_by_name(gltf.read(_glb(doc, blob)))["box"][0].materials[0]
    assert red.base_color_sampler == TextureSampler(wrap_t=33071)
