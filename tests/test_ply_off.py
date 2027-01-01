"""PLY and OFF reading and writing, against files written here from their descriptions."""

import struct
import time

import numpy as np
import pytest
from conftest import world_triangles

import meshport
from meshport import Mesh, MeshportError, Node, Scene, off, ply

QUAD = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0.5, 1.5, 0)]


def srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def ply_ascii(extra_face_number="9") -> bytes:
    return ("ply\nformat ascii 1.0\ncomment hand-written\nobj_info more words\nelement vertex 5\n"
            "property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\n"
            "property uchar blue\nproperty float quality\nproperty float s\nproperty float t\n"
            "element face 2\nproperty list uchar int vertex_indices\nproperty int flags\n"
            "element edge 1\nproperty int vertex1\nproperty int vertex2\nend_header\n"
            + "".join(f"{x} {y} {z} {40 * i} {200 - 40 * i} 7 0.5 {x} {y}\n" for i, (x, y, z) in enumerate(QUAD))
            + f"4 0 1 2 3 {extra_face_number}\n3 3 2 4 1\n0 1\n").encode()


def ply_binary(order: str) -> bytes:
    tag = "binary_little_endian" if order == "<" else "binary_big_endian"
    head = (f"ply\nformat {tag} 1.0\nelement vertex 5\nproperty double x\nproperty double y\nproperty double z\n"
            "property float nx\nproperty float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\n"
            "property uchar blue\nproperty uchar alpha\nproperty float texture_u\nproperty float texture_v\n"
            "element face 2\nproperty list uchar int vertex_indices\nproperty list uchar float texcoord\nend_header\n").encode()
    v = np.zeros(5, [("p", order + "f8", 3), ("n", order + "f4", 3), ("c", "u1", 4), ("uv", order + "f4", 2)])
    v["p"], v["n"], v["c"], v["uv"] = QUAD, (0, 0, 1), (255, 0, 0, 128), np.array(QUAD)[:, :2]
    body = v.tobytes() + struct.pack(order + "B4iB8f", 4, 0, 1, 2, 3, 8, 0, 0, .5, 0, .5, .5, 0, .5)
    return head + body + struct.pack(order + "B3iB6f", 3, 3, 2, 4, 6, 0, 1, 1, 1, .25, .75)


def test_ply_ascii_with_extra_elements_and_properties():
    mesh = ply.read(ply_ascii()).roots[0].mesh
    np.testing.assert_array_equal(mesh.positions, QUAD)
    assert mesh.face_sizes.tolist() == [4, 3] and mesh.corners.tolist() == [0, 1, 2, 3, 3, 2, 4]
    np.testing.assert_allclose(mesh.colors[:, 0], srgb_to_linear(np.array([0, 40, 80, 120, 120, 80, 160]) / 255))
    np.testing.assert_array_equal(mesh.uvs[0], np.array(QUAD)[mesh.corners][:, :2])
    with pytest.raises(MeshportError, match="more or fewer numbers"):  # control: a face line one number short
        ply.read(ply_ascii(extra_face_number=""))


@pytest.mark.parametrize("order", ["<", ">"])
def test_ply_binary_either_byte_order(order):
    mesh = ply.read(ply_binary(order)).roots[0].mesh
    np.testing.assert_array_equal(mesh.positions, QUAD)
    assert mesh.face_sizes.tolist() == [4, 3]
    np.testing.assert_array_equal(mesh.normals, np.tile([0, 0, 1.0], (7, 1)))
    np.testing.assert_allclose(mesh.colors[0], [1, 0, 0, 128 / 255])
    np.testing.assert_array_equal(mesh.uvs[0][:4], [[0, 0], [.5, 0], [.5, .5], [0, .5]])  # the faces' own, per corner
    swapped = ply_binary(order).replace(b"binary_big_endian" if order == ">" else b"binary_little_endian",
                                        b"binary_little_endian" if order == ">" else b"binary_big_endian")
    with pytest.raises(MeshportError):  # control: read in the other byte order, the counts make no sense
        ply.read(swapped)


def test_ply_faces_of_mixed_sizes_read_as_their_text_twin():
    rng = np.random.default_rng(2)
    sizes = rng.integers(3, 7, 5000)
    points = rng.normal(size=(100, 3)).astype(np.float32)
    corners = rng.integers(0, 100, int(sizes.sum()))
    head = "ply\nformat {}\nelement vertex 100\nproperty float x\nproperty float y\nproperty float z\n" \
           "element face 5000\nproperty list uchar int vertex_indices\nend_header\n"
    body, at = [], 0
    text = [" ".join(repr(float(v)) for v in p) for p in points]
    for n in sizes:
        body.append(struct.pack(f"<B{n}i", n, *corners[at:at + n]))
        text.append(" ".join(map(str, [n, *corners[at:at + n]])))
        at += n
    binary = head.format("binary_little_endian 1.0").encode() + points.tobytes() + b"".join(body)
    plain = head.format("ascii 1.0").encode() + ("\n".join(text) + "\n").encode()
    start = time.perf_counter()
    a = ply.read(binary).roots[0].mesh
    assert time.perf_counter() - start < 2
    b = ply.read(plain).roots[0].mesh
    np.testing.assert_array_equal(a.face_sizes, sizes)
    np.testing.assert_array_equal(a.corners, corners)
    np.testing.assert_array_equal(b.corners, corners)
    np.testing.assert_array_equal(a.positions, b.positions)
    damaged = bytearray(binary)
    damaged[len(binary) - len(b"".join(body)) + 0] = 200  # control: the first face claims 200 corners
    with pytest.raises(MeshportError):
        ply.read(bytes(damaged))


def test_ply_point_clouds_and_their_colours(tmp_path):
    cloud = (b"ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\n"
             b"property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
             b"0 0 0 255 0 0\n1 0 0 0 255 0\n0 1 0 0 0 255\n0 0 1 255 255 255\n")
    mesh = ply.read(cloud).roots[0].mesh
    assert not len(mesh.face_sizes) and len(mesh.positions) == 4
    np.testing.assert_allclose(mesh.point_colors, [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 1, 1]])
    scene = Scene([Node("cloud", mesh=mesh)])
    back = ply.read(ply.write(scene)).roots[0].mesh
    np.testing.assert_array_equal(back.positions, mesh.positions)
    np.testing.assert_allclose(back.point_colors, mesh.point_colors)
    back = off.read(off.write(scene)).roots[0].mesh
    np.testing.assert_array_equal(back.positions, mesh.positions)
    np.testing.assert_allclose(back.point_colors, mesh.point_colors)
    for fmt in ("glb", "stl", "3mf", "obj", "fbx"):  # formats without points say there is no mesh, cleanly
        try:
            meshport.save(scene, tmp_path / f"cloud.{fmt}")
        except MeshportError:
            pass


def _signed_volume(scene):
    """The volume the triangles enclose as wound, a mirrored node's counted as written out (turned)."""
    out = 0.0
    for node, w in scene.walk():
        if node.mesh is not None and len(node.mesh.face_sizes):
            m = node.mesh
            p = (m.positions @ w[:3, :3].T + w[:3, 3])[m.corners[m.triangles()]]
            out += np.sign(np.linalg.det(w[:3, :3])) * np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6
    return out


@pytest.mark.parametrize("fmt", ["ply", "off"])
def test_written_and_read_again(scene, fmt):
    mod = ply if fmt == "ply" else off
    back = mod.read(mod.write(scene))
    assert world_triangles(back) == world_triangles(scene)  # every triangle, where the scene placed it
    assert _signed_volume(back) == pytest.approx(_signed_volume(scene))  # the mirrored box still faces out
    mesh = back.roots[0].mesh
    assert mesh.colors is not None and (mesh.face_sizes == 3).all()  # mixed sizes: made into triangles


@pytest.mark.parametrize("fmt", ["ply", "off"])
def test_positions_come_back_to_the_last_bit(fmt):
    mod = ply if fmt == "ply" else off
    rng = np.random.default_rng(4)
    quads = Mesh("q", rng.normal(size=(400, 3)), np.full(100, 4), np.arange(400))
    single = Mesh("s", quads.positions.astype(np.float32).astype(np.float64), np.full(100, 4), np.arange(400))
    for mesh in (quads, single):
        back = mod.read(mod.write(Scene([Node("n", mesh=mesh)]))).roots[0].mesh
        assert (back.face_sizes == 4).all()  # quads stay quads
        np.testing.assert_array_equal(back.positions, mesh.positions)
    assert b"property float x" in ply.write(Scene([Node("n", mesh=single)]))  # 32 bits where that is exact
    assert b"property double x" in ply.write(Scene([Node("n", mesh=quads)]))


def test_off_variants():
    plain = off.read(b"OFF\n# a comment\n5 2 0\n" + b"".join(f"{x} {y} {z}\n".encode() for x, y, z in QUAD)
                     + b"4 0 1 2 3 255 0 0\n3 3 2 4 0.0 0.0 1.0 0.5  # a coloured face\n").roots[0].mesh
    assert plain.face_sizes.tolist() == [4, 3]
    np.testing.assert_allclose(plain.colors[[0, 4]], [[1, 0, 0, 1], [0, 0, 1, 0.5]])
    coff = off.read(b"COFF\n5 2 7\n" + b"".join(f"{x} {y} {z} {40 * i} 0 0 255\n".encode() for i, (x, y, z) in enumerate(QUAD))
                    + b"4 0 1 2 3\n3 3 2 4\n").roots[0].mesh
    np.testing.assert_allclose(coff.colors[:, 0], srgb_to_linear(np.array([0, 40, 80, 120, 120, 80, 160]) / 255))
    noff = off.read(b"NOFF\n3 1 0\n0 0 0 0 0 1\n1 0 0 0 0 1\n0 1 0 0 0 1\n3 0 1 2\n").roots[0].mesh
    np.testing.assert_array_equal(noff.normals, np.tile([0, 0, 1.0], (3, 1)))
    stoff = off.read(b"STOFF\n3 1 0\n0 0 0 0 0\n1 0 0 1 0\n0 1 0 0 1\n3 0 1 2\n").roots[0].mesh
    np.testing.assert_array_equal(stoff.uvs[0], [[0, 0], [1, 0], [0, 1]])
    one_line = off.read(b"OFF 3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n").roots[0].mesh
    assert one_line.face_sizes.tolist() == [3]
    for data, words in [(b"OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2 7 7\n", "more or fewer"),  # control
                        (b"OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 5\n", "doesn't have"),
                        (b"OFF\n30 1 0\n0 0 0\n", "cut short"), (b"4OFF\n1 0 0\n0 0 0 0\n", "four or more"),
                        (b"OFF BINARY\n", "binary"), (b"OFF\n", "how many"),
                        (b"OFF\n3 1 0\n0 0 nan\n1 0 0\n0 1 0\n3 0 1 2\n", "real number")]:
        with pytest.raises(MeshportError, match=words):
            off.read(data)


def test_ply_damaged_and_hostile_files_are_refused():
    head = b"ply\nformat binary_little_endian 1.0\nelement vertex 1000000000000\nproperty float x\nproperty float y\n" \
           b"property float z\nend_header\n"
    start = time.perf_counter()
    for data, words in [(head + bytes(24), "cut short"), (b"ply\nformat ascii 1.0\nelement vertex 1\n", "end_header"),
                        (b"ply\nformat zip 1.0\nend_header\n", "format"), (b"not a ply", "isn't a PLY"),
                        (ply_ascii().replace(b"4 0 1 2 3", b"4 0 1 2 9"), "doesn't have"),
                        (ply_ascii().replace(b"element vertex 5", b"element vertex 50"), "cut short"),
                        (ply_ascii().replace(b"0.5 0 0", b"0.5 nan 0", 1), "real number"),
                        (ply_ascii().replace(b"property float x", b"property quad x"), "can't read")]:
        with pytest.raises(MeshportError, match=words):
            ply.read(data)
    assert time.perf_counter() - start < 1


def test_load_save_command_line_and_trimesh(tmp_path, scene, capsys):
    from meshport.__main__ import main
    for fmt in ("ply", "off"):
        assert fmt in meshport.FORMATS
        files = meshport.save(scene, tmp_path / f"s.{fmt}")
        bare = tmp_path / f"no_extension_{fmt}"
        bare.write_bytes(files[0].read_bytes())
        assert len(world_triangles(meshport.load(bare))) == len(world_triangles(scene))
        assert main([str(files[0])]) == 0 and "mesh: " in capsys.readouterr().out
    trimesh = pytest.importorskip("trimesh")
    for fmt in ("ply", "off"):
        theirs = trimesh.load_scene(str(tmp_path / f"s.{fmt}"))
        g = next(iter(theirs.geometry.values()))
        assert len(g.faces) == len(world_triangles(scene))
        np.testing.assert_allclose(theirs.bounds, scene.bounds(), atol=1e-9)


def test_ply_text_numbers_are_of_their_property_type():
    text = ("ply\nformat ascii 1.0\nelement vertex 3\nproperty {t} x\nproperty {t} y\nproperty {t} z\n"
            "element face 1\nproperty list uchar int vertex_indices\nend_header\n0.1 0 0\n1 0 0\n0 1 0\n3 0 1 2\n")
    single = ply.read(text.format(t="float").encode()).roots[0].mesh.positions[0, 0]
    assert single == float(np.float32(0.1))  # as a binary file holds it
    assert ply.read(text.format(t="double").encode()).roots[0].mesh.positions[0, 0] == 0.1  # control: 64 bits
    with pytest.raises(MeshportError, match="isn't one"):
        ply.read(text.format(t="float").replace("3 0 1 2", "3 0 1 2.5").encode())
