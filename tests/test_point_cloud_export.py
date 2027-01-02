"""Surface-only formats must not silently discard point clouds."""

import json
import struct
import subprocess
import sys

import numpy as np
import pytest

import meshport
from meshport import Light, MeshportError, Node, Scene

CLOUD = (b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\n"
         b"property float z\nend_header\n0 0 0\n1 0 0\n0 1 0\n")
FORMATS = [
    pytest.param("glb", "GLB", False, id="glb"),
    pytest.param("gltf", "glTF", False, id="gltf"),
    pytest.param("fbx", "FBX", False, id="fbx-binary"),
    pytest.param("fbx", "FBX", True, id="fbx-ascii"),
    pytest.param("usd", "USD", False, id="usd"),
    pytest.param("usda", "USD", False, id="usda"),
    pytest.param("usdc", "USD", False, id="usdc"),
    pytest.param("usdz", "USD", False, id="usdz"),
    pytest.param("abc", "Alembic", False, id="alembic"),
]


def _cloud(coloured=False) -> Scene:
    scene = meshport.read(CLOUD, "ply")
    mesh = scene.meshes[0]
    assert len(mesh.positions) == 3 and not len(mesh.face_sizes)
    assert mesh.point_colors is None
    if coloured:
        mesh.point_colors = np.array([[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]], float)
    return scene


def _snapshot(folder):
    return {p.relative_to(folder): p.read_bytes() if p.is_file() else None for p in folder.rglob("*")}


@pytest.mark.parametrize("fmt,label,as_ascii", FORMATS)
@pytest.mark.parametrize("coloured", [False, True])
def test_unsupported_point_cloud_bytes(fmt, label, as_ascii, coloured):
    with pytest.raises(MeshportError, match=rf"point clouds as {label}"):
        meshport.write(_cloud(coloured), fmt, ascii=as_ascii)


@pytest.mark.parametrize("fmt,label,as_ascii", FORMATS)
def test_unsupported_point_cloud_save_writes_nothing(tmp_path, fmt, label, as_ascii):
    path = tmp_path / f"cloud.{fmt}"
    with pytest.raises(MeshportError, match=rf"point clouds as {label}"):
        meshport.save(_cloud(), path, ascii=as_ascii)
    assert _snapshot(tmp_path) == {}
    path.write_bytes(b"keep existing output")
    before = _snapshot(tmp_path)
    with pytest.raises(MeshportError, match=rf"point clouds as {label}"):
        meshport.save(_cloud(), path, ascii=as_ascii)
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("fmt,label,as_ascii", FORMATS)
def test_uncoloured_point_cloud_in_a_scene_with_faces_is_not_dropped(scene, fmt, label, as_ascii):
    assert any(len(mesh.face_sizes) for mesh in scene.meshes)
    scene.roots[0].children.append(Node("cloud", mesh=_cloud().meshes[0]))
    with pytest.raises(MeshportError, match=rf"point clouds as {label}"):
        meshport.write(scene, fmt, ascii=as_ascii)


@pytest.mark.parametrize("fmt,label,as_ascii", FORMATS)
def test_mixed_scene_save_preserves_output_and_sidecars(scene, tmp_path, fmt, label, as_ascii):
    # The existing textured surface fixture must actually write its sidecars for a USD layer.
    control = tmp_path / "surface"
    control.mkdir()
    original = control / f"model.{fmt}"
    written = meshport.save(scene, original, ascii=as_ascii)
    assert original in written
    if fmt in ("usd", "usda", "usdc"):
        assert any(p != original and p.parent == control / "textures" for p in written)

    scene.roots[0].children.append(Node("cloud", mesh=_cloud().meshes[0]))
    destination = tmp_path / "mixed"
    destination.mkdir()
    path = destination / original.name
    with pytest.raises(MeshportError, match=rf"point clouds as {label}"):
        meshport.save(scene, path, ascii=as_ascii)
    assert _snapshot(destination) == {}

    for output in written:
        existing = destination / output.relative_to(control)
        existing.parent.mkdir(parents=True, exist_ok=True)
        existing.write_bytes(b"keep " + output.name.encode())
    before = _snapshot(destination)
    with pytest.raises(MeshportError, match=rf"point clouds as {label}"):
        meshport.save(scene, path, ascii=as_ascii)
    assert _snapshot(destination) == before


@pytest.mark.parametrize("fmt,label,as_ascii", FORMATS)
def test_point_cloud_conversion_cli(tmp_path, fmt, label, as_ascii):
    source = tmp_path / "source.ply"
    output = tmp_path / f"output.{fmt}"
    source.write_bytes(CLOUD)
    command = [sys.executable, "-B", "-m", "meshport", str(source), str(output)]
    if as_ascii:
        command.append("--ascii")
    result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=20)
    assert result.returncode == 1, result.stdout + result.stderr
    assert f"point clouds as {label}" in result.stderr
    assert not output.exists() and source.read_bytes() == CLOUD
    assert set(tmp_path.iterdir()) == {source}


@pytest.mark.parametrize("fmt", ["ply", "off"])
@pytest.mark.parametrize("coloured", [False, True])
def test_point_cloud_supported_formats_round_trip(tmp_path, fmt, coloured):
    scene = _cloud(coloured)
    path = tmp_path / f"cloud.{fmt}"
    meshport.save(scene, path)
    for result in (meshport.read(meshport.write(scene, fmt), fmt), meshport.load(path)):
        mesh = result.meshes[0]
        np.testing.assert_array_equal(mesh.positions, scene.meshes[0].positions)
        assert not len(mesh.face_sizes)
        if coloured:
            np.testing.assert_allclose(mesh.point_colors, scene.meshes[0].point_colors)
        else:
            assert mesh.point_colors is None


@pytest.mark.parametrize("fmt", ["glb", "gltf"])
def test_light_only_scene_is_not_a_point_cloud(fmt):
    scene = Scene([Node("lamp", light=Light("lamp", intensity=2.0))])
    data = meshport.write(scene, fmt)
    # The reader currently requires geometry, so inspect the writer's light document directly.
    if fmt == "glb":
        assert data[:4] == b"glTF"
        length, chunk_type = struct.unpack_from("<II", data, 12)
        assert chunk_type == 0x4E4F534A  # JSON
        data = data[20:20 + length]
    doc = json.loads(data)
    assert not doc.get("meshes")
    assert doc["nodes"][0]["extensions"]["KHR_lights_punctual"]["light"] == 0
    light = doc["extensions"]["KHR_lights_punctual"]["lights"][0]
    assert light["name"] == "lamp" and light["type"] == "point"
    assert light["intensity"] == pytest.approx(2.0)
