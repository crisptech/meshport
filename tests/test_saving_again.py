"""Saving over a file: a save that fails leaves it as it was, and colours stay the same however often it is saved."""

import numpy as np
import pytest

import meshport

TRIANGLE = "OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n"
RED = "COFF\n3 1 0\n0 0 0 255 0 0 255\n1 0 0 255 0 0 255\n0 1 0 255 0 0 255\n3 0 1 2\n"
CLOUD = "OFF\n3 0 0\n0 0 0\n1 0 0\n0 1 0\n"


@pytest.mark.parametrize("ending", ["3mf", "stl"])
def test_a_failed_save_leaves_the_file_as_it_was(tmp_path, ending):
    path = tmp_path / f"part.{ending}"
    meshport.save(meshport.read(TRIANGLE.encode(), "off"), path)
    before = path.read_bytes()
    with pytest.raises(meshport.MeshportError, match="no mesh"):
        meshport.save(meshport.read(CLOUD.encode(), "off"), path)
    assert path.read_bytes() == before


def test_a_failed_alembic_save_leaves_the_file_as_it_was(tmp_path, monkeypatch):
    from meshport import alembic

    path = tmp_path / "part.abc"
    scene = meshport.read(TRIANGLE.encode(), "off")
    meshport.save(scene, path)
    before = path.read_bytes()

    def fail(_scene):
        raise meshport.MeshportError("no")

    monkeypatch.setattr(alembic, "write", fail)
    for save in (meshport.save, alembic.write_file):
        with pytest.raises(meshport.MeshportError):
            save(scene, path)
        assert path.read_bytes() == before


@pytest.mark.parametrize("ending", ["ply", "off"])
def test_colours_stay_the_same_however_often_a_mesh_is_saved(tmp_path, ending):
    scene = meshport.read(RED.encode(), "off")
    for number in range(4):
        path = tmp_path / f"{number}.{ending}"
        meshport.save(scene, path)
        scene = meshport.load(path)
        np.testing.assert_allclose(scene.meshes[0].colors, np.tile([1, 0, 0, 1], (3, 1)), atol=0.005)


@pytest.mark.parametrize("ending", ["ply", "off"])
def test_a_mesh_without_colours_beside_a_coloured_one_is_still_grey(tmp_path, ending):
    scene = meshport.read(RED.encode(), "off")
    scene.roots.extend(meshport.read(TRIANGLE.encode(), "off").roots)
    path = tmp_path / f"two.{ending}"
    meshport.save(scene, path)
    seen = np.unique(np.round(meshport.load(path).meshes[0].colors, 1), axis=0)
    np.testing.assert_allclose(seen, [[0.8, 0.8, 0.8, 1], [1, 0, 0, 1]], atol=0.01)
