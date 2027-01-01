"""STL reading (binary and text), against files written here from the format's description."""

import struct
from pathlib import Path

import numpy as np
import pytest
from conftest import world_triangles

import meshport
from meshport import Mesh, MeshportError, Morph, Node, Scene, stl
from meshport.geometry import unique_rows

RECORD = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])


def binary(corners, header=b"", attributes=None) -> bytes:
    corners = np.asarray(corners, np.float32).reshape(-1, 3, 3)
    rows = np.zeros(len(corners), RECORD)
    rows["v"] = corners
    if attributes is not None:
        rows["a"] = attributes
    return header.ljust(80, b" ")[:80] + struct.pack("<I", len(corners)) + rows.tobytes()


def text(solids: dict, number="{:.9g}") -> bytes:
    lines = []
    for name, corners in solids.items():
        lines.append(f"solid {name}".rstrip())
        for tri in np.asarray(corners).reshape(-1, 3, 3):
            lines += ["facet normal 0 0 1", " outer loop"]
            lines += ["  vertex " + " ".join(number.format(float(v)) for v in p) for p in tri]
            lines += [" endloop", "endfacet"]
        lines.append(f"endsolid {name}".rstrip())
    return ("\n".join(lines) + "\n").encode()


def box(at=(0, 0, 0)) -> np.ndarray:
    """A 10 mm box's 12 triangles, (12, 3, 3), wound outward."""
    p = np.array([[x, y, z] for x in (0, 10) for y in (0, 10) for z in (0, 10)], float) + at
    f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4],
         [1, 5, 7], [1, 7, 3]]
    return p[np.array(f)]


def file_corners(scene) -> np.ndarray:
    """The scene's triangles where an STL file has them: millimetres, Z up, float32, (T, 3, 3)."""
    out = []
    for node, world in scene.walk():
        if node.mesh is not None:
            p = node.mesh.positions @ world[:3, :3].T + world[:3, 3]
            p = np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1) * 1000
            out.append(p[node.mesh.corners].reshape(-1, 3, 3))
    return np.concatenate(out).astype(np.float32)


def test_binary_keeps_every_corner_to_the_last_bit():
    rng = np.random.default_rng(1)
    corners = np.concatenate([box(), box((20, 0, 0))]) + rng.normal(0, 1e-3, (24, 3, 3)).round(3)
    data = binary(corners)
    scene = meshport.read(data, "stl")
    (node,) = [n for n, _ in scene.walk() if n.mesh is not None]
    assert len(node.mesh.face_sizes) == 24
    np.testing.assert_array_equal(file_corners(scene), corners.astype(np.float32))
    # and written back: the same corners, bit for bit
    back = np.frombuffer(meshport.write(scene, "stl"), RECORD, offset=84)["v"]
    np.testing.assert_array_equal(back, corners.astype(np.float32))
    with pytest.raises(MeshportError, match="cut short"):  # control: the count says one more than there is
        meshport.read(data[:80] + struct.pack("<I", 25) + data[84:], "stl")


def test_corners_at_the_same_place_are_one_point():
    corners = box().astype(np.float32)
    scene = stl.read(binary(corners))
    mesh = scene.roots[0].mesh
    assert len(mesh.positions) == 8 and len(mesh.corners) == 36
    nudged = corners.copy()
    nudged[0, 0, 0] = np.nextafter(nudged[0, 0, 0], np.float32(1))  # one corner a float apart: its own point
    assert len(stl.read(binary(nudged)).roots[0].mesh.positions) == 9
    negative = corners.copy()
    negative[corners == 0] = -0.0  # -0.0 and 0.0 are the same place
    assert len(stl.read(binary(negative)).roots[0].mesh.positions) == 8


def test_weld_numbers_points_as_unique_rows_does():
    rng = np.random.default_rng(7)
    table = rng.integers(0, 50, (20_000, 3)).astype(np.float32)  # many repeats
    first, index = stl._weld(table)
    want_first, want_index = unique_rows(table)
    np.testing.assert_array_equal(first, want_first)
    np.testing.assert_array_equal(index, want_index)
    first, index = stl._weld(table.astype(np.float64))
    np.testing.assert_array_equal(index, want_index)


def test_weld_falls_back_when_two_corners_share_a_hash(monkeypatch):
    table = np.array([[1, 2, 3], [4, 5, 6], [1, 2, 3], [7, 8, 9]], np.float32)
    monkeypatch.setattr(stl.np, "not_equal", lambda x, y, out: out.fill(False))  # every hash alike: one run
    first, index = stl._weld(table)
    assert index.tolist() == [0, 1, 0, 2] and first.tolist() == [0, 1, 3]


def test_text_solids_are_parts_with_their_names():
    data = text({"first": box(), "second box": box((20, 0, 0))})
    scene = stl.read(data)
    assert [n.name for n in scene.roots] == ["first", "second box"]
    assert [len(n.mesh.positions) for n in scene.roots] == [8, 8]
    np.testing.assert_array_equal(file_corners(scene), np.concatenate([box(), box((20, 0, 0))]).astype(np.float32))
    assert stl.read(text({"": box()})).roots[0].name == "mesh"


def test_text_numbers_keep_their_full_precision():
    corners = box() + 1 / 3
    scene = stl.read(text({"x": corners}, "{!r}"))
    p = scene.roots[0].mesh.positions * 1000
    got = np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1)[scene.roots[0].mesh.corners].reshape(-1, 3, 3)
    np.testing.assert_allclose(got, corners, rtol=1e-15, atol=0)  # float64, not float32 (2e-8 off)


def test_text_laid_out_unusually_reads_the_same():
    plain = stl.read(text({"x": box()}))
    odd = text({"x": box()}).replace(b"facet normal", b"facet   normal").replace(b"\n", b"\r\n")
    odd = odd.replace(b"vertex ", b"vertex\n\t")
    shouting = text({"x": box()}).upper()
    for data in (odd, shouting):
        got = stl.read(data)
        assert world_triangles(got) == world_triangles(plain)
    with pytest.raises(MeshportError, match="damaged"):  # control: a facet of two corners
        stl.read(text({"x": box()}).replace(b"  vertex 10 10 10\n", b"", 1))


def test_binary_whose_header_says_solid_is_read_by_its_size():
    corners = box()
    data = binary(corners, b"solid but binary")
    scene = meshport.read(data)  # found as STL, and as binary, by its size
    np.testing.assert_array_equal(file_corners(scene), corners.astype(np.float32))
    padded = stl.read(data + b"\0" * 7)  # padded after its triangles: read by its count
    np.testing.assert_array_equal(file_corners(padded), corners.astype(np.float32))
    with pytest.raises(MeshportError, match="cut short"):  # control: one byte short
        stl.read(data[:-1])


def test_colours_in_the_attribute_bytes():
    corners = np.concatenate([box(), box((20, 0, 0))])
    viscam = stl.read(binary(corners, b"x", [0x8000 | 31 << 10] * 12 + [0x8000 | 31] * 12)).roots[0].mesh
    np.testing.assert_allclose(viscam.colors[:36], [[1, 0, 0, 1]] * 36)
    np.testing.assert_allclose(viscam.colors[36:], [[0, 0, 1, 1]] * 36)
    magics = stl.read(binary(corners, b"COLOR=\xff\xff\xff\xff", [31] * 12 + [0x8000] * 12)).roots[0].mesh
    np.testing.assert_allclose(magics.colors[:36], [[1, 0, 0, 1]] * 36)  # its own colour: red in the low bits
    np.testing.assert_allclose(magics.colors[36:], [[1, 1, 1, 1]] * 36)  # the part's colour
    one_valid = stl.read(binary(corners, b"x", [0x8000 | 31 << 5] + [0] * 23)).roots[0].mesh
    np.testing.assert_allclose(one_valid.colors[:3], [[0, 1, 0, 1]] * 3)
    np.testing.assert_allclose(one_valid.colors[3:], 1.0)  # no colour: white
    assert stl.read(binary(corners, b"x", [17] * 24)).roots[0].mesh.colors is None  # control: no flag, no colour


def test_write_facet_colours(tmp_path, monkeypatch):
    monkeypatch.setattr(stl, "_STEP", 2)
    attrs = [0x8000 | (31 << 10), 0x8000 | (12 << 5) | 7, 0x8000]
    scene = stl.read(binary(box()[:3], attributes=attrs))
    path = tmp_path / "part.stl"
    meshport.save(scene, path)
    data = meshport.write(scene, "stl")
    assert path.read_bytes() == data
    assert np.frombuffer(data, RECORD, offset=84)["a"].tolist() == attrs
    np.testing.assert_allclose(meshport.load(path).meshes[0].colors, scene.meshes[0].colors)


def test_write_coloured_polygon_and_plain_triangle():
    mesh = Mesh("square", np.array([[0., 0, 0], [1., 0, 0], [1., 1, 0], [0., 1, 0]]),
                np.array([4]), np.arange(4), colors=np.tile([0., 0, 1, 1], (4, 1)))
    plain = stl.read(binary(box()[:1]))
    scene = Scene([Node("square", mesh=mesh), *plain.roots])
    data = stl.write(scene)
    assert np.frombuffer(data, RECORD, offset=84)["a"].tolist() == [0x801F, 0x801F, 0]
    assert data[-50:] == stl.write(plain)[-50:]


def test_files_that_are_not_stl_or_are_damaged_are_refused():
    tri = box()[:1]
    for data, words in [(b"", "isn't an STL"), (b"solid x\nendsolid x\n", "no triangles"),
                        (binary(tri)[:84 + 25], "cut short"), (binary(np.zeros((0, 3, 3))), "no triangles"),
                        (text({"x": tri}).replace(b"10", b"1e999", 1), "real number"),
                        (binary(np.full((1, 3, 3), np.nan)), "real number"),
                        (binary(tri)[:80] + b"\xff\xff\xff\xff" + binary(tri)[84:], "cut short"),
                        (b"solid x\nfacet normal 0 0 1\nouter loop\nvertex 1 2\nendloop\nendfacet\n", "damaged")]:
        with pytest.raises(MeshportError, match=words):
            stl.read(data)


def test_load_save_and_command_line(tmp_path, capsys):
    from meshport.__main__ import main
    src = tmp_path / "part.stl"
    src.write_bytes(text({"part": box()}))
    assert main([str(src)]) == 0
    assert "part: 8 vertices, 12 faces" in capsys.readouterr().out
    assert main([str(src), str(tmp_path / "part.glb")]) == 0
    back = meshport.load(tmp_path / "part.glb")
    np.testing.assert_allclose(back.bounds(), [[0, 0, -0.01], [0.01, 0.01, 0]], atol=1e-7)  # Z up -> Y up, mm -> m
    assert meshport.FORMATS["stl"] == "STL"
    bare = tmp_path / "no_extension"
    bare.write_bytes(binary(box()))
    assert len(meshport.load(bare).roots[0].mesh.positions) == 8


def test_stl_written_and_read_again_is_the_same_scene(scene):
    once = meshport.read(meshport.write(scene, "stl"), "stl")
    twice = meshport.read(meshport.write(once, "stl"), "stl")
    np.testing.assert_array_equal(file_corners(once), file_corners(twice))
    assert len(world_triangles(once)) == len(world_triangles(scene))


@pytest.mark.parametrize("name", ["skin.blend", "bones.blend"])
def test_a_rigged_file_is_written_bent_as_the_obj_writer_has_it(tmp_path, name):
    def triangles(scene):
        out = []
        for node, world in scene.walk():
            m = node.mesh
            if m is not None and len(m.face_sizes):
                out.append((m.positions @ world[:3, :3].T + world[:3, 3])[m.corners[m.triangles()]])
        return np.concatenate(out)

    scene = meshport.load(Path(__file__).parent / "data" / name)
    meshport.save(scene, tmp_path / "a.stl")
    meshport.save(scene, tmp_path / "a.obj")
    bent = triangles(meshport.load(tmp_path / "a.stl"))
    np.testing.assert_allclose(bent, triangles(meshport.load(tmp_path / "a.obj")), atol=1e-5)
    assert meshport.write(scene, "stl") == (tmp_path / "a.stl").read_bytes()
    if name == "skin.blend":  # control: the rig does move this mesh from where its points are stored
        assert np.abs(bent - triangles(scene)).max() > 0.1


def test_blend_shapes_are_applied():
    p = box().reshape(-1, 3) / 1000
    mesh = Mesh("box", p, np.full(12, 3), np.arange(36))
    mesh.targets, mesh.target_weights = [Morph("Up", np.tile([0.0, 0.01, 0.0], (36, 1)))], np.array([0.5])
    written = np.frombuffer(meshport.write(Scene([Node("box", mesh=mesh)]), "stl"), RECORD, offset=84)["v"]
    np.testing.assert_allclose(written[..., 2], box()[..., 1] + 5, atol=1e-5)  # +5 mm along the scene's Y, the file's Z
    np.testing.assert_allclose(written[..., 0], box()[..., 0], atol=1e-5)
