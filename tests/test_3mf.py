"""3MF reading and writing, against packages written here from the specification."""

import io
import time
import zipfile

import numpy as np
import pytest
from conftest import png, world_triangles

import meshport
from meshport import MeshportError, threemf

CORE = 'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"'
MAT = 'xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02"'
PROD = 'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06"'
RELS = ('<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="r0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
        '</Relationships>')


def package(model: str, **parts) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("_rels/.rels", RELS)
        z.writestr("3D/3dmodel.model", model)
        for name, data in parts.items():
            z.writestr(name.replace("__", "/"), data)
    return out.getvalue()


def box_object(oid, name="box", extra="", triangle=lambda k: "") -> str:
    """A unit box (in the file's units, corner at the origin) as a mesh object."""
    p = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4],
         [1, 5, 7], [1, 7, 3]]
    v = "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in p)
    t = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"{triangle(k)}/>' for k, (a, b, c) in enumerate(f))
    return f'<object id="{oid}" name="{name}" type="model"{extra}><mesh><vertices>{v}</vertices><triangles>{t}</triangles></mesh></object>'


def model(resources: str, build: str, unit="millimeter", spaces=f"{CORE} {MAT}") -> str:
    return f'<?xml version="1.0" encoding="UTF-8"?><model unit="{unit}" {spaces}><resources>{resources}</resources><build>{build}</build></model>'


def meshes(scene):
    return [(n, w) for n, w in scene.walk() if n.mesh is not None]


def file_points(node, world) -> np.ndarray:
    """A node's points where the file has them: millimetres, Z up."""
    p = node.mesh.positions @ world[:3, :3].T + world[:3, 3]
    return np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1) * 1000


def test_objects_components_items_units_and_colours():
    res = ('<basematerials id="1"><base name="Red PLA" displaycolor="#FF0000"/><base name="Clear" displaycolor="#0000FF80"/>'
           '</basematerials><m:colorgroup id="2"><m:color color="#00FF00"/><m:color color="#FFFF00FF"/>'
           '<m:color color="#00FFFF"/></m:colorgroup>'
           + box_object(3, "red box", ' pid="1" pindex="0"')
           + box_object(4, "lid", ' pid="1" pindex="1"', lambda k: ' pid="2" p1="0" p2="1" p3="2"' if k < 2 else "")
           + '<object id="5" name="assembly" type="model"><components><component objectid="3" transform="1 0 0 0 1 0 0 0 1 0 0 2"/>'
           '<component objectid="4"/></components></object>' + box_object(6, "plain box"))
    build = ('<item objectid="3" transform="1 0 0 0 1 0 0 0 1 10 0 0"/><item objectid="5" transform="0 1 0 -1 0 0 0 0 1 0 10 0"/>'
             '<item objectid="6" transform="-1 0 0 0 1 0 0 0 1 -10 0 0"/>')
    scene = threemf.read(package(model(res, build, "inch")))
    assert [r.name for r in scene.roots] == ["red box", "assembly", "plain box"]
    assert [c.name for c in scene.roots[1].children] == ["red box", "lid"]
    placed = {n.name + str(i): (n, w) for i, (n, w) in enumerate(meshes(scene))}
    assert len(placed) == 4
    assert scene.roots[0].mesh is scene.roots[1].children[0].mesh  # one object used twice: one mesh
    inch = 25.4
    np.testing.assert_allclose(file_points(*placed["red box0"]).min(0), [10 * inch, 0, 0], atol=1e-9)
    # the component's (0, 0, 2) then the item's quarter turn: x' = -y, y' = x + 10 (a point is a row vector times it)
    np.testing.assert_allclose(file_points(*placed["red box1"]).min(0), [-1 * inch, 10 * inch, 2 * inch], atol=1e-9)
    n, w = placed["plain box3"]
    assert np.linalg.det(w[:3, :3]) < 0  # a mirrored item stays mirrored
    np.testing.assert_allclose(file_points(n, w).min(0), [-11 * inch, 0, 0], atol=1e-9)
    red, = placed["red box0"][0].materials
    assert red.name == "Red PLA" and red.base_color == (1.0, 0.0, 0.0, 1.0)
    lid = placed["lid2"][0]
    assert [m.name for m in lid.materials] == ["Clear", "colours"]
    assert lid.materials[0].alpha_mode == "BLEND" and lid.materials[0].base_color[3] == pytest.approx(128 / 255)
    np.testing.assert_allclose(lid.mesh.colors[:6, :3], [[0, 1, 0], [1, 1, 0], [0, 1, 1]] * 2)
    assert lid.mesh.face_materials.tolist() == [1, 1] + [0] * 10
    mm = threemf.read(package(model(res, build)))  # the same file in millimetres
    np.testing.assert_allclose(mm.bounds() * inch, scene.bounds(), rtol=1e-12)


def test_written_and_read_again_keeps_positions_names_and_colours(scene):
    back = threemf.read(threemf.write(scene))
    assert world_triangles(back) == world_triangles(scene)
    assert [r.name for r in back.roots] == ["root"]  # the item's part number
    assert [n.name for n, _ in meshes(back)] == ["cube", "cube", "ell"]  # a shared mesh is named after the mesh
    for (a, wa), (b, wb) in zip(meshes(scene), meshes(back)):
        np.testing.assert_array_equal(a.mesh.positions[a.mesh.corners[a.mesh.triangles()]] @ wa[:3, :3].T + wa[:3, 3],
                                      b.mesh.positions[b.mesh.corners] .reshape(-1, 3, 3) @ wb[:3, :3].T + wb[:3, 3])
    ell = [n for n, _ in meshes(back)][-1]
    assert ell.materials[0].name == "blue"
    np.testing.assert_allclose(ell.materials[0].base_color, (0.1, 0.2, 0.9, 0.5), atol=0.004)  # 8 bits a channel
    box = next(n for n, _ in meshes(back))
    src = next(n for n, _ in meshes(scene))
    want = src.mesh.colors[src.mesh.triangles().ravel()] * np.repeat(
        np.array([m.base_color for m in src.materials])[src.mesh.face_materials[src.mesh.triangle_faces()]], 3, axis=0)
    np.testing.assert_allclose(box.mesh.colors, want, atol=0.004)


def _numbers_written(data: bytes) -> list[str]:
    import re
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        text = z.read("3D/3dmodel.model").decode()
    return [v for xyz in re.findall(r'x="([^"]*)" y="([^"]*)" z="([^"]*)"', text) for v in xyz]


def test_numbers_read_from_a_file_are_written_back_as_they_were(monkeypatch):
    rng = np.random.default_rng(5)
    numbers = [f"{v:.9g}" for v in rng.normal(0, 50, 9000)]
    verts = "".join(f'<vertex x="{a}" y="{b}" z="{c}"/>' for a, b, c in zip(*[iter(numbers)] * 3))
    tris = "".join(f'<triangle v1="{k}" v2="{k + 1}" v3="{k + 2}"/>' for k in range(0, 3000, 3))
    data = package(model(f'<object id="1" name="n" type="model"><mesh><vertices>{verts}</vertices>'
                         f'<triangles>{tris}</triangles></mesh></object>', '<item objectid="1"/>'))
    scene = threemf.read(data)
    again = threemf.write(scene)
    assert _numbers_written(again) == numbers  # the same text, number for number
    np.testing.assert_array_equal(threemf.read(again).roots[0].mesh.positions, scene.roots[0].mesh.positions)
    # control: written with all their digits (the plain product), some come out as other numbers' text
    monkeypatch.setattr(threemf, "file_numbers", lambda p, scale=1e-3: [repr(float(v)) for v in threemf.to_file_units(p).ravel()])
    assert sum(a != b for a, b in zip(_numbers_written(threemf.write(scene)), numbers)) > 50


def test_other_positions_come_back_within_a_unit_in_the_last_place():
    from meshport import Mesh, Node, Scene
    points = np.random.default_rng(6).normal(0, 0.05, (3000, 3))
    scene = Scene([Node("cloudy", mesh=Mesh("cloudy", points, np.full(1000, 3), np.arange(3000)))])
    back = threemf.read(threemf.write(scene)).roots[0].mesh.positions
    off = np.abs(back - points)
    assert (off <= np.spacing(np.abs(points))).all()
    assert (off == 0).mean() > 0.95  # a millimetre is not a power of two: 1 number in 40 can't be reached exactly


def test_objects_in_other_model_parts():
    root = model('<object id="2" name="outer" type="model"><components>'
                 '<component p:path="/3D/Objects/part.model" objectid="1" transform="1 0 0 0 1 0 0 0 1 5 5 0"/>'
                 '</components></object>', '<item objectid="2"/>', spaces=f"{CORE} {PROD}")
    part = model(box_object(1, "inner"), "")
    scene = threemf.read(package(root, **{"3D__Objects__part.model": part}))
    (n, w), = meshes(scene)
    assert n.name == "inner" and scene.roots[0].name == "outer"
    np.testing.assert_allclose(file_points(n, w).min(0), [5, 5, 0], atol=1e-12)
    with pytest.raises(MeshportError, match="part it doesn't have"):  # control: the part isn't there
        threemf.read(package(root))


def test_textures_and_their_coordinates():
    res = ('<m:texture2d id="1" path="/3D/Textures/wood.png" contenttype="image/png"/>'
           '<m:texture2dgroup id="2" texid="1"><m:tex2coord u="0" v="0"/><m:tex2coord u="1" v="0"/>'
           '<m:tex2coord u="1" v="1"/></m:texture2dgroup>' + box_object(3, "crate", ' pid="2" pindex="0"',
                                                                         lambda k: ' p1="0" p2="1" p3="2"'))
    data = package(model(res, '<item objectid="3"/>'), **{"3D__Textures__wood.png": png((120, 80, 40))})
    node = threemf.read(data).roots[0]
    assert node.materials[0].base_color_texture.data == png((120, 80, 40))
    np.testing.assert_allclose(node.mesh.uvs[0][:3], [[0, 0], [1, 0], [1, 1]])
    bare = threemf.read(package(model(res, '<item objectid="3"/>'))).roots[0]  # control: no picture in the package
    assert bare.materials[0].base_color_texture is None and len(bare.mesh.uvs) == 1


def test_lists_written_another_way_read_the_same():
    plain = threemf.read(package(model(box_object(1), '<item objectid="1"/>')))
    odd = box_object(1).replace('<vertex x="1" y="0" z="0"/>', "<vertex z='0' y='0' x='&#49;'/>")
    odd = odd.replace('<triangle v1="0" v2="1" v3="3"/>', '<triangle v3="3" v2="1" v1="0"></triangle>')
    got = threemf.read(package(model(odd, '<item objectid="1"/>')))
    assert world_triangles(got) == world_triangles(plain)


def test_damaged_and_hostile_packages_are_refused():
    good = model(box_object(1), '<item objectid="1"/>')
    cases = [(b"not a zip at all", "isn't a 3MF"),
             (package(good)[:200], "damaged"),
             (package(good.replace('v3="3"', 'v3="8"', 1)), "doesn't have"),
             (package(good.replace('<item objectid="1"/>', '<item objectid="7"/>')), "doesn't have"),
             (package(good.replace('<item objectid="1"/>', '<item objectid="1" transform="1 0 0"/>')), "twelve numbers"),
             (package(good.replace('x="1"', 'x="nan"', 1)), "real number"),
             (package(good.replace('x="1"', 'x="one"', 1)), "isn't one"),
             (package(good.replace('unit="millimeter"', 'unit="furlong"')), "unit"),
             (package(good.replace("<build>", "<build>").replace("</vertices>", "")), "damaged"),
             (package(model("", "")), "nothing to make")]
    for data, words in cases:
        with pytest.raises(MeshportError, match=words):
            threemf.read(data)
    loop = model('<object id="1" type="model"><components><component objectid="2"/></components></object>'
                 '<object id="2" type="model"><components><component objectid="1"/></components></object>',
                 '<item objectid="1"/>')
    with pytest.raises(MeshportError, match="hold themselves"):
        threemf.read(package(loop))


def test_model_xml_damaged_at_random_raises_only_meshport_error(scene):
    import random
    with zipfile.ZipFile(io.BytesIO(threemf.write(scene))) as z:
        text = z.read("3D/3dmodel.model")
    rng = random.Random(3)
    refused = 0
    for _ in range(300):
        b = bytearray(text)
        for _ in range(rng.randint(1, 6)):
            b[rng.randrange(len(b))] = rng.choice(b'<>"=/ 0123456789-.e#abcxyz')
        if rng.random() < 0.2:
            b = b[:rng.randrange(len(b))]
        try:
            threemf.read(package(bytes(b).decode("latin-1")))
        except MeshportError:
            refused += 1
    assert refused > 100  # most of them; the rest still read


def test_entities_are_never_expanded():
    lol = ('<?xml version="1.0"?><!DOCTYPE model [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">'
           '<!ENTITY c "&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;"><!ENTITY d "&c;&c;&c;&c;&c;&c;&c;&c;&c;&c;">]>')
    good = model(box_object(1, "&d;"), '<item objectid="1"/>')
    with pytest.raises(MeshportError, match="document type"):
        threemf.read(package(lol + good.split("?>", 1)[1]))
    external = '<?xml version="1.0"?><!DOCTYPE model SYSTEM "file:///etc/passwd">'
    with pytest.raises(MeshportError, match="document type"):
        threemf.read(package(external + good.split("?>", 1)[1].replace("&d;", "box")))
    assert threemf.read(package(good.replace("&d;", "box"))).roots[0].name == "box"  # control: the same file, no DTD


def test_a_package_that_would_unpack_to_fill_the_memory_is_refused(monkeypatch):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("_rels/.rels", RELS)
        with z.open("3D/3dmodel.model", "w") as f:
            f.write(model(box_object(1), '<item objectid="1"/>').replace("</model>", "").encode())
            for _ in range(64):
                f.write(b" " * (1 << 20))  # 64 MB of spaces: under 100 KB packed
            f.write(b"</model>")
    data = out.getvalue()
    assert len(data) < 1 << 20
    start = time.perf_counter()
    with pytest.raises(MeshportError, match="unpack"):
        threemf.read(data)
    assert time.perf_counter() - start < 0.5  # refused before unpacking
    monkeypatch.setattr(threemf, "MAX_RATIO", 10 ** 6)  # control: let it unpack and it is read
    assert len(meshes(threemf.read(data))) == 1


def test_components_nested_to_make_too_many_objects_are_refused():
    def nest(levels):
        objs = [box_object(1)]
        for k in range(2, levels + 2):
            objs.append(f'<object id="{k}" type="model"><components><component objectid="{k - 1}"/>'
                        f'<component objectid="{k - 1}" transform="1 0 0 0 1 0 0 0 1 2 0 0"/></components></object>')
        return package(model("".join(objs), f'<item objectid="{levels + 1}"/>'))
    assert len(meshes(threemf.read(nest(5)))) == 32
    start = time.perf_counter()
    with pytest.raises(MeshportError, match="too many objects|nest too deep"):
        threemf.read(nest(40))  # 2**40 boxes
    assert time.perf_counter() - start < 30


def test_load_save_command_line_and_trimesh(tmp_path, scene, capsys):
    from meshport.__main__ import main
    src = tmp_path / "box.3mf"
    src.write_bytes(package(model(box_object(1, "cube"), '<item objectid="1"/>')))
    assert meshport.FORMATS["3mf"] and main([str(src)]) == 0 and "cube: 8 vertices, 12 faces" in capsys.readouterr().out
    assert main([str(src), str(tmp_path / "box.glb")]) == 0
    files = meshport.save(scene, tmp_path / "scene.3mf")
    assert files == [tmp_path / "scene.3mf"] and meshport.load(files[0]).roots
    bare = tmp_path / "no_extension"
    bare.write_bytes(files[0].read_bytes())
    assert len(meshes(meshport.load(bare))) == 3
    trimesh = pytest.importorskip("trimesh")
    theirs = trimesh.load_scene(str(files[0]))
    assert sum(len(theirs.geometry[theirs.graph[n][1]].faces) for n in theirs.graph.nodes_geometry) == len(world_triangles(scene))
    b = scene.bounds() * 1000
    np.testing.assert_allclose(theirs.bounds, [[b[0][0], -b[1][2], b[0][1]], [b[1][0], -b[0][2], b[1][1]]], atol=1e-6)
