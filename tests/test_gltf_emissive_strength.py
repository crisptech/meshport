import json

import pytest
from conftest import nodes_by_name

import meshport
from meshport import gltf


@pytest.mark.parametrize(("strength", "expected"), [(None, (1, 0.5, 0)), (5, (5, 2.5, 0)), (0, (0, 0, 0))])
def test_read_emissive_strength(scene, tmp_path, strength, expected):
    path = tmp_path / "glow.gltf"
    gltf.write_file(scene, path)
    doc = json.loads(path.read_text())
    mat = next(m for m in doc["materials"] if m["name"] == "red")
    mat["emissiveFactor"] = [1, 0.5, 0]
    if strength is not None:
        name = "KHR_materials_emissive_strength"
        mat["extensions"] = {name: {"emissiveStrength": strength}}
        doc.setdefault("extensionsUsed", []).append(name)
    path.write_text(json.dumps(doc))
    back = meshport.load(path)
    assert nodes_by_name(back)["box"][0].materials[0].emissive == pytest.approx(expected)


@pytest.mark.parametrize("strength", [1, 5])
def test_write_emissive_strength(scene, tmp_path, strength):
    mats = nodes_by_name(scene)["box"][0].materials
    for mat in mats:
        mat.emissive = (strength, strength / 2, 0)
    path = tmp_path / "glow.gltf"
    gltf.write_file(scene, path)
    doc = json.loads(path.read_text())
    name = "KHR_materials_emissive_strength"
    assert doc.get("extensionsUsed", []).count(name) == int(strength > 1)
    for mat in doc["materials"]:
        if mat["name"] not in {"red", "blue"}:
            continue
        assert mat["emissiveFactor"] == [1, 0.5, 0]
        extensions = mat.get("extensions", {})
        if strength > 1:
            assert extensions[name] == {"emissiveStrength": strength}
        else:
            assert name not in extensions
    back = gltf.read(gltf.write(scene))
    for mat in nodes_by_name(back)["box"][0].materials:
        assert mat.emissive == pytest.approx((strength, strength / 2, 0))
