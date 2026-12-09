"""OBJ faces whose corners are written different ways (``1/1/1`` beside plain ``2``)."""

import numpy as np
import pytest

import meshport

HEAD = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\n"
SQUARE = [[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0)], [(0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]]


def _mesh(tmp_path, faces):
    path = tmp_path / "model.obj"
    path.write_text(HEAD + faces)
    return next(node.mesh for node, _world in meshport.load(path).walk() if node.mesh is not None)


def _triangles(mesh):
    out, start = [], 0
    for size in mesh.face_sizes:
        out.append([tuple(mesh.positions[i].tolist()) for i in mesh.corners[start:start + size]])
        start += size
    return out


@pytest.mark.parametrize("faces", [
    "f 1/1/1 2/2/1 3/3/1\nf 1 3 4\n",      # six corners, six slashes: the total a v/vt file has
    "f 1 2 3\nf 1/1/1 3/3/1 4/4/1\n",
    "f 1/1/1 2 3\nf 1 3/3/1 4\n",          # mixed inside one face
    "f 1/1 2/2 3/3\nf 1/1/1 3 4/4\n",      # v/vt beside v/vt/vn and plain: six corners, six slashes
    "f 1//1 2//1 3//1\nf 1/1 3/3 4/4\n",   # v//vn beside v/vt
    "f 1/1/1 2/2/1 3/3/1\nf 1//1 3//1 4//1\n",
], ids=["full-then-plain", "plain-then-full", "inside-one-face", "three-styles", "normals-then-uvs",
        "full-then-normals"])
def test_mixed_corner_styles_give_the_same_triangles(tmp_path, faces):
    assert _triangles(_mesh(tmp_path, faces)) == SQUARE


def test_a_corner_without_a_texture_coordinate_gets_none_of_its_neighbours(tmp_path):
    mesh = _mesh(tmp_path, "f 1/1/1 2/2/1 3/3/1\nf 1 3 4\n")

    by_corner = {(tuple(mesh.positions[v].tolist()), face): tuple(mesh.uvs[0][corner].tolist())
                 for corner, (v, face) in enumerate(zip(mesh.corners, np.repeat([0, 1], 3)))}
    assert by_corner[((1.0, 0.0, 0.0), 0)] == (1.0, 0.0)
    assert by_corner[((1.0, 1.0, 0.0), 0)] == (1.0, 1.0)
    assert {uv for (_position, face), uv in by_corner.items() if face == 1} == {(0.0, 0.0)}


@pytest.mark.parametrize(("faces", "has_uvs"), [
    ("f 1 2 3\nf 1 3 4\n", False),
    ("f 1/1 2/2 3/3\nf 1/1 3/3 4/4\n", True),
    ("f 1//1 2//1 3//1\nf 1//1 3//1 4//1\n", False),
    ("f 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n", True),
], ids=["plain", "uvs", "normals", "full"])
def test_uniform_corner_styles_still_read(tmp_path, faces, has_uvs):
    mesh = _mesh(tmp_path, faces)

    assert _triangles(mesh) == SQUARE
    assert bool(mesh.uvs) == has_uvs
