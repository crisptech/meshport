import json

import pytest
from conftest import nodes_by_name

from meshport import gltf


@pytest.mark.parametrize("cutoff", [0.0, 0.1, 1.1])
def test_mask_cutoff_survives_glb_round_trip(scene, cutoff):
    # Supply the field independently of the writer so a dropped value is visible.
    doc = json.loads(gltf.write(scene, binary=False))
    red = next(m for m in doc["materials"] if m["name"] == "red")
    red.update(alphaMode="MASK", alphaCutoff=cutoff)
    loaded = gltf.read(json.dumps(doc).encode())
    assert nodes_by_name(loaded)["box"][0].materials[0].alpha_cutoff == cutoff

    back = gltf.read(gltf.write(loaded))
    mat = nodes_by_name(back)["box"][0].materials[0]
    assert mat.alpha_mode == "MASK"
    assert mat.alpha_cutoff == cutoff


@pytest.mark.parametrize(("mode", "cutoff"), [("MASK", 0.5), ("BLEND", 0.1), ("OPAQUE", 0.1)])
def test_omit_default_or_unused_cutoff(scene, mode, cutoff):
    mat = nodes_by_name(scene)["box"][0].materials[0]
    mat.alpha_mode = mode
    mat.alpha_cutoff = cutoff
    doc = json.loads(gltf.write(scene, binary=False))
    red = next(m for m in doc["materials"] if m["name"] == "red")
    assert "alphaCutoff" not in red
    back = gltf.read(json.dumps(doc).encode())
    assert nodes_by_name(back)["box"][0].materials[0].alpha_cutoff == 0.5
