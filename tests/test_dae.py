"""COLLADA reading and writing, against documents written here from the specification."""

import numpy as np
import pytest
from conftest import png, world_triangles

import meshport
from meshport import MeshportError, dae

HEAD = ('<?xml version="1.0" encoding="utf-8"?>\n<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">'
        '<asset><unit name="{unit}" meter="{meter}"/><up_axis>{up}</up_axis></asset>')


def source(sid, values, params="XYZ"):
    flat = " ".join(map(str, np.ravel(values)))
    n = len(np.ravel(values)) // len(params)
    names = "".join(f'<param name="{p}" type="float"/>' for p in params)
    return (f'<source id="{sid}"><float_array id="{sid}-a" count="{n * len(params)}">{flat}</float_array><technique_common>'
            f'<accessor source="#{sid}-a" count="{n}" stride="{len(params)}">{names}</accessor></technique_common></source>')


def document(up="Z_UP", unit="centimeter", meter="0.01", nodes=None, extra="") -> bytes:
    quad = source("quad-pos", [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0])
    tri = source("tri-pos", [0, 0, 0, 2, 0, 0, 0, 2, 0])
    geos = (f'<library_geometries><geometry id="quad" name="Quad"><mesh>{quad}<vertices id="quad-v">'
            '<input semantic="POSITION" source="#quad-pos"/></vertices><polylist count="1" material="mat">'
            '<input semantic="VERTEX" source="#quad-v" offset="0"/><vcount>4</vcount><p>0 1 2 3</p></polylist></mesh></geometry>'
            f'<geometry id="tri" name="Tri"><mesh>{tri}<vertices id="tri-v"><input semantic="POSITION" source="#tri-pos"/>'
            '</vertices><triangles count="1" material="mat"><input semantic="VERTEX" source="#tri-v" offset="0"/><p>0 1 2</p>'
            '</triangles><polygons count="1"><input semantic="VERTEX" source="#tri-v" offset="0"/><p>0 2 1</p></polygons>'
            '</mesh></geometry></library_geometries>')
    effects = ('<library_effects><effect id="red-fx"><profile_COMMON><technique sid="common"><lambert><diffuse>'
               '<color>1 0 0 1</color></diffuse></lambert></technique></profile_COMMON></effect></library_effects>'
               '<library_materials><material id="red" name="Red"><instance_effect url="#red-fx"/></material></library_materials>')
    bind = '<bind_material><technique_common><instance_material symbol="mat" target="#red"/></technique_common></bind_material>'
    nodes = nodes or ('<node id="root" name="Root"><translate>0 0 100</translate>'
                      f'<node id="a" name="QuadA"><instance_geometry url="#quad">{bind}</instance_geometry></node>'
                      '<node id="b" name="QuadB"><matrix>1 0 0 5 0 1 0 0 0 0 1 0 0 0 0 1</matrix>'
                      f'<instance_geometry url="#quad">{bind}</instance_geometry></node>'
                      '<node id="c" name="TriC"><rotate>0 0 1 90</rotate><scale>1 1 1</scale><instance_geometry url="#tri"/></node>'
                      '</node>')
    return (HEAD.format(up=up, unit=unit, meter=meter) + effects + geos + extra
            + f'<library_visual_scenes><visual_scene id="s">{nodes}</visual_scene></library_visual_scenes>'
            '<scene><instance_visual_scene url="#s"/></scene></COLLADA>').encode()


def placed(scene):
    return {n.name: (n, n.mesh.positions @ w[:3, :3].T + w[:3, 3]) for n, w in scene.walk() if n.mesh is not None}


def test_node_tree_instances_materials_units_and_up_axis():
    scene = dae.read(document())
    got = placed(scene)
    assert list(got) == ["QuadA", "QuadB", "TriC"] and scene.roots[0].name == "Root"
    assert got["QuadA"][0].mesh is got["QuadB"][0].mesh  # one geometry, one mesh
    assert got["QuadA"][0].mesh.face_sizes.tolist() == [4]
    assert got["TriC"][0].mesh.face_sizes.tolist() == [3, 3]  # triangles and polygons of one geometry
    # file (x, y, z) in centimetres, Z up -> scene (x, z, -y) in meters; the root is 100 cm up
    np.testing.assert_allclose(got["QuadA"][1], [[0, 1, 0], [0.01, 1, 0], [0.01, 1, -0.01], [0, 1, -0.01]], atol=1e-12)
    np.testing.assert_allclose(got["QuadB"][1][0], [0.05, 1, 0], atol=1e-12)
    np.testing.assert_allclose(got["TriC"][1][1], [0, 1, -0.02], atol=1e-12)  # (2, 0, 0) turned 90 degrees about Z: (0, 2, 0)
    assert got["QuadA"][0].materials[0].name == "Red" and got["QuadA"][0].materials[0].base_color == (1, 0, 0, 1)
    assert got["TriC"][0].materials[0].name == "default"  # bound to nothing
    y_up = placed(dae.read(document(up="Y_UP", unit="meter", meter="1")))  # control: the same numbers, Y up, meters
    np.testing.assert_allclose(y_up["QuadA"][1][2], [1, 1, 100], atol=1e-12)


def test_written_and_read_again(scene, tmp_path):
    files = meshport.save(scene, tmp_path / "s.dae")
    assert [f.name for f in files] == ["s.dae", "checker.png"]  # the texture next to it
    back = meshport.load(files[0])
    assert world_triangles(back) == world_triangles(scene)
    for (a, wa), (b, wb) in zip([(n, w) for n, w in scene.walk() if n.mesh is not None],
                                [(n, w) for n, w in back.walk() if n.mesh is not None]):
        assert a.name == b.name
        np.testing.assert_array_equal(a.mesh.positions @ wa[:3, :3].T + wa[:3, 3], b.mesh.positions @ wb[:3, :3].T + wb[:3, 3])
        np.testing.assert_array_equal(a.mesh.face_sizes, b.mesh.face_sizes)  # polygons stay polygons
        for x, y in ((a.mesh.colors, b.mesh.colors), (a.mesh.normals, b.mesh.normals)):
            assert (x is None) == (y is None)
            if x is not None:
                np.testing.assert_allclose(x, y, atol=1e-15)
        assert [m.name for m in a.materials] == [m.name for m in b.materials]
        np.testing.assert_allclose([m.base_color for m in b.materials], [m.base_color for m in a.materials])
    box = next(n for n, _ in back.walk() if n.name == "box")
    assert box.mesh is next(n for n, _ in back.walk() if n.name == "box_mirror").mesh  # still shared
    assert box.materials[0].base_color_texture.data == png()


def test_skins_and_morphs_are_read_as_the_geometry_they_bend():
    ctrl = ('<library_controllers><controller id="skin"><skin source="#quad"><bind_shape_matrix>1 0 0 0 0 1 0 0 0 0 1 3 '
            '0 0 0 1</bind_shape_matrix></skin></controller></library_controllers>')
    nodes = '<node id="n" name="Skinned"><instance_controller url="#skin"/></node>'
    (n, p), = placed(dae.read(document(up="Y_UP", unit="meter", meter="1", nodes=nodes, extra=ctrl))).values()
    np.testing.assert_allclose(p[:, 2], 3)  # the bind shape matrix lifts it
    assert n.mesh.face_sizes.tolist() == [4]


def test_textures_are_found_next_to_the_file(tmp_path):
    tmp_path = tmp_path / "models" / "crate"  # textures are looked for under the folder above: keep it to this test
    tmp_path.mkdir(parents=True)
    (tmp_path / "wood.png").write_bytes(png((10, 20, 30)))
    fx = ('<library_images><image id="img"><init_from>wood.png</init_from></image></library_images>'
          '<library_effects><effect id="wood-fx"><profile_COMMON><newparam sid="surf"><surface type="2D"><init_from>img'
          '</init_from></surface></newparam><newparam sid="samp"><sampler2D><source>surf</source></sampler2D></newparam>'
          '<technique sid="common"><phong><diffuse><texture texture="samp" texcoord="UV"/></diffuse></phong></technique>'
          '</profile_COMMON></effect></library_effects><library_materials><material id="wood"><instance_effect url="#wood-fx"/>'
          '</material></library_materials>')
    bind = '<bind_material><technique_common><instance_material symbol="mat" target="#wood"/></technique_common></bind_material>'
    nodes = f'<node id="n" name="Crate"><instance_geometry url="#quad">{bind}</instance_geometry></node>'
    (tmp_path / "crate.dae").write_bytes(document(nodes=nodes, extra=fx))
    (n, _), = placed(meshport.load(tmp_path / "crate.dae")).values()
    assert n.materials[0].base_color_texture.data == png((10, 20, 30))
    (tmp_path / "wood.png").unlink()  # control: no picture, no texture data (and no failure)
    (n, _), = placed(meshport.load(tmp_path / "crate.dae")).values()
    assert n.materials[0].base_color_texture.data is None


def test_damaged_and_hostile_documents_are_refused():
    good = document()
    lol = b'<?xml version="1.0"?><!DOCTYPE COLLADA [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;">]>'
    cases = [(lol + good.split(b"?>", 1)[1].replace(b'name="Root"', b'name="&b;"'), "document type"),
             (b'<?xml version="1.0"?><!DOCTYPE c SYSTEM "file:///etc/passwd">' + good.split(b"?>", 1)[1], "document type"),
             (good.replace(b"<p>0 1 2 3</p>", b"<p>0 1 2 9</p>"), "doesn't have"),
             (good.replace(b"<vcount>4</vcount>", b"<vcount>5</vcount>"), "add up"),
             (good.replace(b'count="4" stride="3"', b'count="40" stride="3"'), "fewer numbers"),
             (good.replace(b"<translate>0 0 100</translate>", b"<translate>0 0</translate>"), "numbers"),
             (good.replace(b"1 0 0 1</color>", b"1 0 nan 1</color>"), "real number"),
             (good.replace(b"</COLLADA>", b""), "damaged"), (b"<other/>", "isn't a COLLADA"),
             (good.replace(b"<up_axis>Z_UP", b"<up_axis>W_UP"), "up axis")]
    for data, words in cases:
        with pytest.raises(MeshportError, match=words):
            dae.read(data)
    loop = ('<node id="a" name="A"><instance_geometry url="#tri"/><instance_node url="#b"/></node>')
    lib = '<library_nodes><node id="b" name="B"><instance_node url="#a"/></node></library_nodes>'
    with pytest.raises(MeshportError, match="hold themselves|too many"):
        dae.read(document(nodes=loop, extra=lib))
    assert len(placed(dae.read(good))) == 3  # control: the document undamaged


def test_load_command_line_and_trimesh(tmp_path, scene, capsys):
    from meshport.__main__ import main
    assert meshport.FORMATS["dae"] == "COLLADA"
    src = tmp_path / "doc.dae"
    src.write_bytes(document())
    assert main([str(src)]) == 0 and "QuadA: 4 vertices, 1 faces" in capsys.readouterr().out
    bare = tmp_path / "no_extension"
    bare.write_bytes(document())
    assert len(placed(meshport.load(bare))) == 3
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("collada")
    meshport.save(scene, tmp_path / "s.dae")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # pycollada's own, under NumPy 2.5
        theirs = trimesh.load_scene(str(tmp_path / "s.dae"))
    assert sum(len(theirs.geometry[theirs.graph[n][1]].faces) for n in theirs.graph.nodes_geometry) == \
        len(world_triangles(scene))
    np.testing.assert_allclose(theirs.bounds, scene.bounds(), atol=1e-9)
