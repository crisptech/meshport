"""Make the plain mesh formats' corpus: STL, PLY, OFF, 3MF and COLLADA files of known content.

    python benchmarks/make_mesh_corpus.py OUT [--big | --big-only]

Generated shapes (numbers only, no other program's geometry) of about 1k, 100k and 1M triangles,
and with --big a sphere of 5M (--big-only adds just that to a corpus made before, written by
trimesh as STL and PLY and by meshport as STL and 3MF: trimesh's 3MF writer would pass 2 GB): a sphere, a torus knot and a part of many separate boxes, each
written by trimesh in every format it writes (STL binary and ASCII, PLY binary and ASCII, OFF,
3MF, COLLADA) and as STL by meshport; scenes with named, coloured and mirrored parts, vertex
colours, texture coordinates and a point cloud; and hand-written edge cases of each format
(edge/), written here byte by byte from the formats' descriptions. OUT/truth.json says what each
file holds: triangles, points, parts and their names, and colours. Needs trimesh (and pycollada
for COLLADA); meshport is taken from src/.
"""

from __future__ import annotations

import json
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

SIZES = {"1k": 1_000, "100k": 100_000, "1m": 1_000_000, "5m": 5_000_000}


# ---- shapes

def sphere(target: int) -> tuple[np.ndarray, np.ndarray]:
    """A UV sphere of radius 10 with about target triangles: (points, triangles)."""
    rings = max(round(float(np.sqrt(target / 4))), 3)
    seg = 2 * rings
    lat = np.linspace(0, np.pi, rings + 1)[1:-1]
    lon = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    ring = np.stack([np.sin(la) * np.cos(lo), np.sin(la) * np.sin(lo), np.cos(la)], -1).reshape(-1, 3)
    points = np.vstack([[0, 0, 1], ring, [0, 0, -1]]) * 10.0
    tris = []
    j = np.arange(seg)
    k = (j + 1) % seg
    tris.append(np.stack([np.zeros(seg, int), 1 + j, 1 + k], 1))  # top cap
    for r in range(rings - 2):
        a, b = 1 + r * seg, 1 + (r + 1) * seg
        tris.append(np.stack([a + j, b + j, b + k], 1))
        tris.append(np.stack([a + j, b + k, a + k], 1))
    last = 1 + (rings - 2) * seg
    tris.append(np.stack([last + j, np.full(seg, len(points) - 1), last + k], 1))  # bottom cap
    return points, np.vstack(tris)


def torus_knot(target: int, p: int = 2, q: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """A (2, 3) torus knot tube with about target triangles."""
    around = max(round(float(np.sqrt(target / 40))), 3)
    along = max(target // (2 * around), 3)
    t = np.linspace(0, 2 * np.pi, along, endpoint=False)
    r = 2 + np.cos(q * t)
    c = np.stack([r * np.cos(p * t), r * np.sin(p * t), -np.sin(q * t)], -1) * 5.0
    tangent = np.roll(c, -1, 0) - np.roll(c, 1, 0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normal = np.cross(tangent, [0, 0, 1.0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    binormal = np.cross(tangent, normal)
    a = np.linspace(0, 2 * np.pi, around, endpoint=False)
    points = (c[:, None] + 1.2 * (np.cos(a)[None, :, None] * normal[:, None] + np.sin(a)[None, :, None] * binormal[:, None]))
    points = points.reshape(-1, 3)
    i, j = np.meshgrid(np.arange(along), np.arange(around), indexing="ij")
    i2, j2 = (i + 1) % along, (j + 1) % around
    v = lambda x, y: (x * around + y).ravel()
    tris = np.vstack([np.stack([v(i, j), v(i2, j), v(i2, j2)], 1), np.stack([v(i, j), v(i2, j2), v(i, j2)], 1)])
    return points, tris


def pieces(target: int) -> tuple[np.ndarray, np.ndarray]:
    """Separate unit boxes on a grid, 12 triangles each, about target triangles in all."""
    n = max(target // 12, 1)
    side = int(np.ceil(np.cbrt(n)))
    cells = np.stack(np.unravel_index(np.arange(n), (side, side, side)), 1) * 2.0
    corner = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                      [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    points = (cells[:, None] + corner[None]).reshape(-1, 3)
    tris = (faces[None] + 8 * np.arange(n)[:, None, None]).reshape(-1, 3)
    return points, tris


SHAPES = {"sphere": sphere, "knot": torus_knot, "pieces": pieces}


# ---- writing with trimesh and meshport

def trimesh_files(out: Path, stem: str, points, tris, formats, truth: dict, **facts) -> None:
    import trimesh
    mesh = trimesh.Trimesh(points, tris, process=False)
    for fmt in formats:
        name = f"{stem}.tm{'-ascii' if fmt.endswith('-ascii') else ''}.{fmt.split('-')[0]}"
        path = out / name
        if fmt == "stl-ascii":
            data = trimesh.exchange.stl.export_stl_ascii(mesh).encode()
        elif fmt == "ply-ascii":
            data = mesh.export(file_type="ply", encoding="ascii")
        else:
            data = mesh.export(file_type=fmt)
        path.write_bytes(data.encode() if isinstance(data, str) else data)
        truth[name] = {"triangles": len(tris), "points": len(points), "parts": 1, **facts}


def meshport_stl(out: Path, stem: str, points, tris, truth: dict) -> None:
    import meshport
    from meshport import Mesh, Node, Scene
    y_up = np.stack([points[:, 0], points[:, 2], -points[:, 1]], 1) / 1000.0  # what the STL writer turns back
    mesh = Mesh(stem, y_up, np.full(len(tris), 3), tris.ravel().astype(np.int64))
    name = f"{stem}.mp.stl"
    meshport.save(Scene([Node(stem, mesh=mesh)]), out / name)
    truth[name] = {"triangles": len(tris), "points": len(points), "parts": 1}


def meshport_3mf(out: Path, stem: str, points, tris, truth: dict) -> None:
    import meshport
    from meshport import Mesh, Node, Scene
    y_up = np.stack([points[:, 0], points[:, 2], -points[:, 1]], 1) / 1000.0
    mesh = Mesh(stem, y_up, np.full(len(tris), 3), tris.ravel().astype(np.int64))
    name = f"{stem}.mp.3mf"
    meshport.save(Scene([Node(stem, mesh=mesh)]), out / name)
    truth[name] = {"triangles": len(tris), "points": len(points), "parts": 1}


def scenes(out: Path, truth: dict) -> None:
    """Scenes trimesh writes: named coloured parts, a mirrored part, vertex colours, UVs, a point cloud."""
    import trimesh
    from PIL import Image
    colours = {"Body": (200, 30, 30, 255), "Lid": (30, 200, 30, 255), "Knob": (30, 30, 200, 255), "Screws": (220, 200, 40, 255)}
    shapes = {"Body": pieces(120), "Lid": sphere(400), "Knob": torus_knot(500), "Screws": pieces(48)}
    scene = trimesh.Scene()
    for k, (name, (p, t)) in enumerate(shapes.items()):
        m = trimesh.Trimesh(p + (30.0 * k, 0, 0), t, process=False)
        m.visual.face_colors = np.tile(colours[name], (len(t), 1))
        scene.add_geometry(m, node_name=name, geom_name=name)
    tri_count = sum(len(t) for _, t in shapes.values())
    for fmt in ("3mf", "dae", "ply", "stl", "glb"):
        name = f"parts.tm.{fmt}"
        try:
            data = scene.export(file_type=fmt)
        except ValueError:  # formats trimesh writes from one mesh only
            data = scene.to_mesh().export(file_type=fmt)
        (out / name).write_bytes(data.encode() if isinstance(data, str) else data)
        truth[name] = {"triangles": tri_count, "parts": 4, "names": list(shapes), "colours": colours}
    for size in ("1k", "100k"):
        p, t = torus_knot(SIZES[size])
        scene = trimesh.Scene()
        scene.add_geometry(trimesh.Trimesh(p, t, process=False), node_name="right", geom_name="knot")
        mirror = np.diag([-1.0, 1, 1, 1])
        mirror[0, 3] = -40
        scene.add_geometry(trimesh.Trimesh(p, t, process=False), node_name="left", geom_name="knot_mirrored",
                           transform=mirror)
        for fmt in ("3mf", "glb"):
            name = f"mirrored-{size}.tm.{fmt}"
            (out / name).write_bytes(scene.export(file_type=fmt))
            truth[name] = {"triangles": 2 * len(t), "parts": 2, "names": ["right", "left"], "mirrored": "left"}
    p, t = sphere(SIZES["1k"])
    rgb = np.clip((p - p.min(0)) / np.ptp(p, 0) * 255, 0, 255).astype(np.uint8)
    m = trimesh.Trimesh(p, t, vertex_colors=np.hstack([rgb, np.full((len(p), 1), 255, np.uint8)]), process=False)
    for fmt in ("ply", "off", "3mf", "dae"):
        name = f"vertex-colours.tm.{fmt}"
        data = m.export(file_type=fmt)
        (out / name).write_bytes(data.encode() if isinstance(data, str) else data)
        truth[name] = {"triangles": len(t), "points": len(p), "parts": 1, "vertex_colours": True}
    uv = np.stack([np.arctan2(p[:, 1], p[:, 0]) / (2 * np.pi) + 0.5, np.arccos(np.clip(p[:, 2] / 10, -1, 1)) / np.pi], 1)
    m = trimesh.Trimesh(p, t, process=False)
    m.visual = trimesh.visual.TextureVisuals(uv=uv, image=Image.new("RGB", (8, 8), "orange"))
    for fmt in ("ply", "dae"):
        name = f"uv.tm.{fmt}"
        data = m.export(file_type=fmt)
        (out / name).write_bytes(data.encode() if isinstance(data, str) else data)
        truth[name] = {"triangles": len(t), "points": len(p), "parts": 1, "uvs": True}
    rng = np.random.default_rng(13)
    cloud = rng.normal(size=(5000, 3))
    colour = rng.integers(0, 256, (5000, 4), dtype=np.uint8)
    colour[:, 3] = 255
    pc = trimesh.PointCloud(cloud, colors=colour)
    for enc in ("binary", "ascii"):
        name = f"cloud.tm{'-ascii' if enc == 'ascii' else ''}.ply"
        (out / name).write_bytes(pc.export(file_type="ply", encoding=enc))
        truth[name] = {"triangles": 0, "points": 5000, "parts": 1, "point_colours": True}


# ---- hand-written edge cases

def _stl_binary(tris: np.ndarray, header: bytes = b"", attributes=None) -> bytes:
    rec = np.zeros(len(tris), [("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["v"] = tris
    if attributes is not None:
        rec["a"] = attributes
    return header.ljust(80, b" ")[:80] + struct.pack("<I", len(tris)) + rec.tobytes()


def _stl_ascii(solids: dict) -> bytes:
    lines = []
    for name, tris in solids.items():
        lines.append(f"solid {name}")
        for t in tris:
            lines += ["  facet normal 0 0 0", "    outer loop"]
            lines += [f"      vertex {x:.6e} {y:.6e} {z:.6e}" for x, y, z in t]
            lines += ["    endloop", "  endfacet"]
        lines.append(f"endsolid {name}")
    return ("\n".join(lines) + "\n").encode()


def edge_cases(out: Path, truth: dict) -> None:
    e = out / "edge"
    e.mkdir(exist_ok=True)
    p, t = pieces(24)  # two boxes
    boxes = p[t]
    one, two = boxes[:12], boxes[12:] + 5
    files = {
        "stl-ascii-two-solids.stl": (_stl_ascii({"first": one, "second": two}),
                                     {"triangles": 24, "points": 16, "parts": 2, "names": ["first", "second"]}),
        "stl-binary.stl": (_stl_binary(boxes, b"made by hand"), {"triangles": 24, "points": 16, "parts": 1}),
        "stl-solid-header-binary.stl": (_stl_binary(boxes, b"solid but binary"), {"triangles": 24, "points": 16, "parts": 1}),
        "stl-trailing-bytes.stl": (_stl_binary(boxes, b"x") + b"\0" * 7, {"triangles": 24, "points": 16, "parts": 1}),
        # VisCAM/SolidView: bit 15 set means the colour is valid; red in bits 10-14
        "stl-colour-viscam.stl": (_stl_binary(boxes, b"viscam", [0x8000 | 31 << 10] * 12 + [0x8000 | 31] * 12),
                                  {"triangles": 24, "points": 16, "parts": 1, "face_colours": {"red": 12, "blue": 12}}),
        # Materialise Magics: COLOR= in the header; bit 15 clear means the facet's own colour, red in bits 0-4
        "stl-colour-magics.stl": (_stl_binary(boxes, b"COLOR=\x80\x80\x80\xff MATERIAL=", [31] * 12 + [0x8000] * 12),
                                  {"triangles": 24, "points": 16, "parts": 1, "face_colours": {"red": 12, "grey": 12}}),
        "stl-ascii-crlf-tabs.stl": (_stl_ascii({"crlf": one}).replace(b"\n", b"\r\n").replace(b"  ", b"\t"),
                                    {"triangles": 12, "points": 8, "parts": 1, "names": ["crlf"]}),
    }
    quad = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0.5, 1.5, 0)]
    ply_ascii = ("ply\nformat ascii 1.0\ncomment hand-written\nobj_info extra line\nelement vertex 5\n"
                 "property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\n"
                 "property uchar blue\nproperty float quality\nproperty float s\nproperty float t\n"
                 "element face 2\nproperty list uchar int vertex_indices\nproperty int flags\n"
                 "element edge 1\nproperty int vertex1\nproperty int vertex2\nend_header\n"
                 + "".join(f"{x} {y} {z} {40 * i} {200 - 40 * i} 7 0.5 {x} {y}\n" for i, (x, y, z) in enumerate(quad))
                 + "4 0 1 2 3 9\n3 3 2 4 1\n0 1\n").encode()
    files["ply-ascii-extra.ply"] = (ply_ascii, {"triangles": 3, "points": 5, "parts": 1, "faces": [4, 3],
                                                "vertex_colours": True, "uvs": True})
    for order, tag in (("<", "binary_little_endian"), (">", "binary_big_endian")):
        head = (f"ply\nformat {tag} 1.0\nelement vertex 5\nproperty double x\nproperty double y\nproperty double z\n"
                "property float nx\nproperty float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\n"
                "property uchar blue\nproperty uchar alpha\nproperty float texture_u\nproperty float texture_v\n"
                "element face 2\nproperty list uchar int vertex_indices\nproperty list uchar float texcoord\n"
                "end_header\n").encode()
        vdt = np.dtype([("p", order + "f8", 3), ("n", order + "f4", 3), ("c", "u1", 4), ("uv", order + "f4", 2)])
        v = np.zeros(5, vdt)
        v["p"], v["n"], v["c"] = quad, (0, 0, 1), [(255, 0, 0, 255)] * 5
        v["uv"] = np.array(quad)[:, :2]
        body = v.tobytes()
        body += struct.pack(order + "B4i", 4, 0, 1, 2, 3) + struct.pack(order + "B8f", 8, 0, 0, 1, 0, 1, 1, 0, 1)
        body += struct.pack(order + "B3i", 3, 3, 2, 4) + struct.pack(order + "B6f", 6, 0, 1, 1, 1, 0.5, 1.5)
        files[f"ply-{tag}.ply"] = (head + body, {"triangles": 3, "points": 5, "parts": 1, "faces": [4, 3],
                                                 "vertex_colours": True, "uvs": True, "normals": True})
    cloud = (b"ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\n"
             b"property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
             b"0 0 0 255 0 0\n1 0 0 0 255 0\n0 1 0 0 0 255\n0 0 1 255 255 255\n")
    files["ply-point-cloud.ply"] = (cloud, {"triangles": 0, "points": 4, "parts": 1, "point_colours": True})
    off = (b"OFF\n# a comment line\n5 2 0\n" + b"".join(f"{x} {y} {z}\n".encode() for x, y, z in quad)
           + b"4 0 1 2 3 255 0 0\n3 3 2 4 0.0 0.0 1.0 0.5  # a face with a colour and a comment\n")
    files["off-face-colours.off"] = (off, {"triangles": 3, "points": 5, "parts": 1, "faces": [4, 3], "face_colours": True})
    coff = (b"COFF\n5 2 7\n" + b"".join(f"{x} {y} {z} {40 * i} 0 0 255\n".encode() for i, (x, y, z) in enumerate(quad))
            + b"4 0 1 2 3\n3 3 2 4\n")
    files["off-coff.off"] = (coff, {"triangles": 3, "points": 5, "parts": 1, "vertex_colours": True})
    noff = (b"NOFF\n3 1 0\n0 0 0 0 0 1\n1 0 0 0 0 1\n0 1 0 0 0 1\n3 0 1 2\n")
    files["off-noff.off"] = (noff, {"triangles": 1, "points": 3, "parts": 1, "normals": True})
    files["off-header-on-one-line.off"] = (b"OFF 3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n", {"triangles": 1, "points": 3, "parts": 1})
    files["3mf-everything.3mf"] = (three_mf_everything(), {
        "triangles": 12 * 4, "parts": 4, "names": ["red box", "assembly", "plain box"],
        "unit": "inch", "colours": True, "components": True, "mirrored": "plain box"})
    files["3mf-production-path.3mf"] = (three_mf_production(), {"triangles": 12, "parts": 1, "names": ["outer"]})
    for name, data in collada_cases().items():
        files[name] = data
    for name, (data, facts) in files.items():
        (e / name).write_bytes(data)
        truth["edge/" + name] = facts


_CT = ('<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
       '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
       '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
_RELS = ('<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
         '<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
         '</Relationships>')


def _box_xml(oid: int, name: str, extra: str = "", tri_extra=lambda k: "") -> str:
    p, t = pieces(12)
    verts = "".join(f'<vertex x="{x:g}" y="{y:g}" z="{z:g}"/>' for x, y, z in p)
    tris = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"{tri_extra(k)}/>' for k, (a, b, c) in enumerate(t))
    return f'<object id="{oid}" name="{name}" type="model"{extra}><mesh><vertices>{verts}</vertices><triangles>{tris}</triangles></mesh></object>'


def three_mf_everything() -> bytes:
    """Several objects, components, build items with transforms (one mirrored), base materials,
    a colour group with a colour per corner, inches."""
    model = ('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="inch" xml:lang="en-US" '
             'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
             'xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02">'
             '<metadata name="Title">everything</metadata><resources>'
             '<basematerials id="1"><base name="Red PLA" displaycolor="#FF0000"/><base name="Clear" displaycolor="#0000FF80"/></basematerials>'
             '<m:colorgroup id="2"><m:color color="#00FF00"/><m:color color="#FFFF00FF"/><m:color color="#00FFFF"/></m:colorgroup>'
             + _box_xml(3, "red box", ' pid="1" pindex="0"')
             + _box_xml(4, "lid", ' pid="1" pindex="1"', lambda k: ' pid="2" p1="0" p2="1" p3="2"' if k < 2 else "")
             + '<object id="5" name="assembly" type="model"><components><component objectid="3" transform="1 0 0 0 1 0 0 0 1 0 0 2"/>'
             '<component objectid="4"/></components></object>'
             + _box_xml(6, "plain box")
             + '</resources><build><item objectid="3" transform="1 0 0 0 1 0 0 0 1 10 0 0"/>'
             '<item objectid="5" transform="0 1 0 -1 0 0 0 0 1 0 10 0" partnumber="A-5"/>'
             '<item objectid="6" transform="-1 0 0 0 1 0 0 0 1 -10 0 0"/></build></model>')
    return _zip({"[Content_Types].xml": _CT, "_rels/.rels": _RELS, "3D/3dmodel.model": model})


def three_mf_production() -> bytes:
    """The production extension's layout (as some slicers write): the mesh in a model part of its own."""
    root = ('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" '
            'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
            'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06"><resources>'
            '<object id="2" name="outer" type="model"><components>'
            '<component p:path="/3D/Objects/object_1.model" objectid="1" transform="1 0 0 0 1 0 0 0 1 5 5 0"/>'
            '</components></object></resources><build><item objectid="2"/></build></model>')
    part = ('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" '
            'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources>'
            + _box_xml(1, "inner") + '</resources><build/></model>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Target="/3D/Objects/object_1.model" Id="rel1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
            '</Relationships>')
    return _zip({"[Content_Types].xml": _CT, "_rels/.rels": _RELS, "3D/3dmodel.model": root,
                 "3D/_rels/3dmodel.model.rels": rels, "3D/Objects/object_1.model": part})


def _zip(entries: dict) -> bytes:
    import io
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in entries.items():
            z.writestr(name, text)
    return buf.getvalue()


def collada_cases() -> dict:
    """A node tree with instanced geometry and materials, Z up in centimetres; polylist, triangles and polygons."""
    quad = "0 0 0 1 0 0 1 1 0 0 1 0"
    geo = (f'<geometry id="quad" name="Quad"><mesh><source id="quad-pos"><float_array id="quad-pos-a" count="12">{quad}</float_array>'
           '<technique_common><accessor source="#quad-pos-a" count="4" stride="3"><param name="X" type="float"/>'
           '<param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>'
           '<vertices id="quad-v"><input semantic="POSITION" source="#quad-pos"/></vertices>'
           '<polylist count="1" material="mat"><input semantic="VERTEX" source="#quad-v" offset="0"/>'
           '<vcount>4</vcount><p>0 1 2 3</p></polylist></mesh></geometry>')
    tri = ('<geometry id="tri" name="Tri"><mesh><source id="tri-pos"><float_array id="tri-pos-a" count="9">0 0 0 2 0 0 0 2 0</float_array>'
           '<technique_common><accessor source="#tri-pos-a" count="3" stride="3"><param name="X" type="float"/>'
           '<param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>'
           '<vertices id="tri-v"><input semantic="POSITION" source="#tri-pos"/></vertices>'
           '<triangles count="1" material="mat"><input semantic="VERTEX" source="#tri-v" offset="0"/><p>0 1 2</p></triangles>'
           '<polygons count="1"><input semantic="VERTEX" source="#tri-v" offset="0"/><p>0 2 1</p></polygons></mesh></geometry>')
    effects = ('<library_effects><effect id="red-fx"><profile_COMMON><technique sid="common"><lambert><diffuse>'
               '<color>1 0 0 1</color></diffuse></lambert></technique></profile_COMMON></effect></library_effects>'
               '<library_materials><material id="red" name="Red"><instance_effect url="#red-fx"/></material></library_materials>')
    bind = ('<bind_material><technique_common><instance_material symbol="mat" target="#red"/></technique_common></bind_material>')
    scene = ('<library_visual_scenes><visual_scene id="s"><node id="root" name="Root"><translate>0 0 100</translate>'
             f'<node id="a" name="QuadA"><instance_geometry url="#quad">{bind}</instance_geometry></node>'
             f'<node id="b" name="QuadB"><matrix>1 0 0 5 0 1 0 0 0 0 1 0 0 0 0 1</matrix><instance_geometry url="#quad">{bind}</instance_geometry></node>'
             '<node id="c" name="TriC"><rotate>0 0 1 90</rotate><scale>1 1 1</scale><instance_geometry url="#tri"/></node>'
             '</node></visual_scene></library_visual_scenes><scene><instance_visual_scene url="#s"/></scene>')
    head = ('<?xml version="1.0" encoding="utf-8"?>\n<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">'
            '<asset><unit name="centimeter" meter="0.01"/><up_axis>{up}</up_axis></asset>')
    body = f'{effects}<library_geometries>{geo}{tri}</library_geometries>{scene}</COLLADA>'
    facts = {"triangles": 2 + 2 + 2, "parts": 3, "names": ["QuadA", "QuadB", "TriC"], "instanced": True, "colours": True}
    return {f"dae-{up.lower()}.dae": ((head.format(up=up) + body).encode(), dict(facts, up=up)) for up in ("Z_UP", "Y_UP")}


def main() -> int:
    out = Path(sys.argv[1])
    big = "--big" in sys.argv or "--big-only" in sys.argv
    out.mkdir(parents=True, exist_ok=True)
    truth: dict = {}
    every = ["stl", "stl-ascii", "ply", "ply-ascii", "off", "3mf", "dae"]
    if "--big-only" in sys.argv:  # add the 5M sphere to a corpus made before (the rest left as it is)
        truth = json.loads((out / "truth.json").read_text(encoding="utf-8"))
        points, tris = sphere(SIZES["5m"])
        trimesh_files(out, "sphere-5m", points, tris, ["stl", "ply"], truth)  # trimesh's 3MF writer would pass 2 GB
        meshport_stl(out, "sphere-5m", points, tris, truth)
        meshport_3mf(out, "sphere-5m", points, tris, truth)
        (out / "truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
        print(len(truth), "files")
        return 0
    for size in ("1k", "100k", "1m") + (("5m",) if big else ()):
        for shape, make in SHAPES.items():
            if size == "5m" and shape != "sphere":
                continue
            points, tris = make(SIZES[size])
            stem = f"{shape}-{size}"
            formats = every if size != "5m" else ["stl", "ply", "3mf"]
            if size == "1m" and shape != "sphere":
                formats = ["stl", "ply", "3mf"]
            trimesh_files(out, stem, points, tris, formats, truth)
            if shape == "sphere" or size == "100k":
                meshport_stl(out, stem, points, tris, truth)
            print(stem, len(tris), "triangles", flush=True)
    scenes(out, truth)
    edge_cases(out, truth)
    (out / "truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    print(len(truth), "files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
