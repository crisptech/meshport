"""3MF, read and written: the 3D Manufacturing Format, as slicers and CAD programs exchange printable parts.

A .3mf file is a zip package. Its start part (named by the package's relationships, usually
3D/3dmodel.model) is XML: a unit (millimetres unless it says otherwise), resources and a build.
The resources are objects, each either a mesh (vertices, and triangles of three of them, wound
outward) or components (other objects, each placed by a transform); the build lists the items
to make, each an object placed by a transform. A transform is twelve numbers, the first three
rows of a 4x4 matrix that a point times it as a row vector [x y z 1] moves (the last column is
0 0 0 1). Z is up.

Reading: each build item becomes a root node, named after its object (else its part number),
and components become child nodes; an object used several times is made into a mesh once and
shared. Colours come from base materials (a name and an sRGB colour each: materials of the
scene), colour groups of the materials extension (a colour for each corner of a triangle:
corner colours), composite materials (their base colours mixed) and texture coordinate groups
(texture coordinates for each corner, and the texture picture as the material's). A triangle
takes the object's property unless it names its own. Objects in other model parts of the
package (the production extension's path attribute, as some slicers save) are read from
there. Positions come out in meters with Y up. Only the parts named are unpacked, each at most
MAX_PART bytes and never more than MAX_RATIO times its packed size, so a package can't unpack
to fill the memory; XML with a document type declaration is refused, as the specification
says it may be (so no entity can be declared to expand, and nothing outside the file is read).

Writing: every mesh in the scene becomes an object (shared meshes once), the node tree becomes
components and build items with their transforms, in millimetres with Z up; materials become
base materials and corner colours a colour group. Numbers are written so that reading the
file again gives the same positions to the last bit.
"""

from __future__ import annotations

import io
import os
import re
import zipfile
import zlib
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree as ET
from xml.parsers import expat

import numpy as np

from .scene import (
    DAMAGED,
    Image,
    Material,
    Mesh,
    MeshportError,
    Node,
    Scene,
    node_budget,
)

CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
MATERIAL = "http://schemas.microsoft.com/3dmanufacturing/material/2015/02"
PRODUCTION = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"
START = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"
TEXTURE = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dtexture"
RELATIONSHIPS = "http://schemas.openxmlformats.org/package/2006/relationships"
UNITS = {"micron": 1e-6, "millimeter": 1e-3, "centimeter": 1e-2, "inch": 0.0254, "foot": 0.3048, "meter": 1.0}
MAX_PART = 2 << 30   # bytes one part may unpack to
MAX_RATIO = 200      # unpacked to packed, for parts over 16 MB: deflate can reach 1,032; XML of meshes reaches 5 to 15
MAX_DEPTH = 64       # components inside components
_PIECE = 1 << 22     # bytes of a vertex or triangle list read at once
_Y_UP = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])  # file (x, y, z) -> scene (x, z, -y)


def detect(data: bytes) -> bool:
    """Whether data is a zip package holding a 3D model part."""
    if data[:4] != b"PK\x03\x04":
        return False
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            return any(n.lower().endswith(".model") for n in z.namelist())
    except (zipfile.BadZipFile, ValueError, OSError, EOFError):
        return False


# ============================================================================ reading


def read(data: bytes, base_dir: str | os.PathLike | None = None) -> Scene:
    """Parse 3MF bytes into a Scene in meters, Y up."""
    try:
        return _Reader(_Package(data)).scene()
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError, ET.ParseError, expat.ExpatError,
            UnicodeError, LookupError, *DAMAGED) as e:
        if isinstance(e, MemoryError):
            raise MeshportError("This 3MF file is too big to read in the memory there is") from None
        raise MeshportError(f"This 3MF file is damaged ({type(e).__name__}: {e})") from None


class _Package:
    """The zip package: its parts by name, unpacked only when asked for, within limits."""

    def __init__(self, data: bytes):
        if data[:4] != b"PK\x03\x04" and data[:4] != b"PK\x05\x06":
            raise MeshportError("This isn't a 3MF file (a 3MF file is a zip package)")
        self.zip = zipfile.ZipFile(io.BytesIO(data))
        self.names = {n.lstrip("/").lower(): n for n in self.zip.namelist()}  # part names don't go by case

    def has(self, name: str) -> bool:
        return unquote(name).lstrip("/").lower() in self.names

    def read(self, name: str) -> bytes:
        key = unquote(name).lstrip("/").lower()
        if key not in self.names:
            raise MeshportError(f"This 3MF file is damaged (it names a part it doesn't have: {name})")
        info = self.zip.getinfo(self.names[key])
        if info.file_size > MAX_PART or info.file_size > 16 << 20 and info.file_size > MAX_RATIO * max(info.compress_size, 1):
            raise MeshportError(f"This 3MF file's part {name} would unpack to {info.file_size:,} bytes from "
                                f"{info.compress_size:,}: refused, as a file made to fill the memory may be")
        with self.zip.open(info) as f:
            out = f.read(info.file_size + 1)
        if len(out) != info.file_size:
            raise MeshportError(f"This 3MF file is damaged (its part {name} isn't the size it says)")
        return out


def _xml(data: bytes) -> bytes:
    """XML bytes as UTF-8, refused when they declare a document type (and so could declare entities)."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff") or data[:2] in (b"<\0", b"\0<"):
        text = data.decode("utf-16")
        data = re.sub(r"^\s*<\?xml[^>]*\?>", "", text.lstrip("﻿"), count=1).encode("utf-8")
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        raise MeshportError("This 3MF file declares a document type, which 3MF files may not: refused (it "
                            "could expand entities without end)")
    return data


def _rgba(text: str | None) -> tuple[float, float, float, float] | None:
    """'#RRGGBB' or '#RRGGBBAA' (sRGB) -> linear RGBA, or None when it isn't a colour."""
    text = (text or "").strip().lstrip("#")
    if len(text) not in (6, 8):
        return None
    try:
        v = [int(text[i:i + 2], 16) / 255.0 for i in range(0, len(text), 2)]
    except ValueError:
        return None
    c = np.array(v[:3])
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return (*map(float, lin), v[3] if len(v) == 4 else 1.0)


def _colour_table(texts: list[bytes]) -> np.ndarray:
    """(N, 4) linear RGBA of '#RRGGBB[AA]' colours."""
    out = np.ones((len(texts), 4))
    for i, t in enumerate(texts):
        c = _rgba(t.decode("ascii", "replace"))
        if c is None:
            raise MeshportError(f"This 3MF file is damaged (a colour isn't one: {t[:20]!r})")
        out[i] = c
    return out


def _matrix(text: str | None) -> np.ndarray:
    """A 3MF transform as a 4x4 matrix for column vectors (in the file's own units and axes)."""
    m = np.eye(4)
    if text is None or not text.strip():
        return m
    v = [float(x) for x in text.split()]
    if len(v) != 12 or not np.isfinite(v).all():
        raise MeshportError("This 3MF file is damaged (a transform isn't twelve numbers)")
    m[:3, :3] = np.array(v[:9]).reshape(3, 3).T
    m[:3, 3] = v[9:]
    return m


class _Model:
    """One model part: its unit, objects and property groups. The long lists (vertices, triangles,
    colour and texture coordinate groups) are cut out of the XML and read with patterns, by pieces;
    the rest is small and read as a tree."""

    def __init__(self, path: str, data: bytes):
        self.path = path
        data = _xml(data)
        start = re.search(rb"<(?![?!])", data)
        if start is None:
            raise MeshportError("This 3MF file is damaged (a model part has no XML in it)")
        head = data[start.start():data.find(b">", start.start()) + 1]
        spaces = {uri: prefix for prefix, uri in re.findall(rb'xmlns(?::([\w.-]+))?\s*=\s*["\']([^"\']*)["\']', head)}
        core = spaces.get(CORE.encode())
        if core is None:
            raise MeshportError("This isn't a 3MF model (its XML isn't in 3MF's namespace)")
        mat = spaces.get(MATERIAL.encode())
        self.core = core + b":" if core else b""
        kinds = [(self.core + b"vertices", "v"), (self.core + b"triangles", "t")]
        if mat is not None:
            m = mat + b":" if mat else b""
            self.mat = m
            kinds += [(m + b"colorgroup", "c"), (m + b"texture2dgroup", "u")]
        else:
            self.mat = None
        found = []
        for qname, kind in kinds:
            found += [(a, b, kind) for a, b in _blocks(data, qname)]
        found.sort()
        pieces, at, self.blocks = [], 0, {"v": [], "t": [], "c": [], "u": []}
        for a, b, kind in found:
            pieces.append(data[at:a])
            self.blocks[kind].append(data[a:b])
            at = b
        pieces.append(data[at:])
        root = ET.fromstring(b"".join(pieces))
        if root.tag != f"{{{CORE}}}model":
            raise MeshportError("This isn't a 3MF model (its XML doesn't start with a model)")
        unit = root.get("unit", "millimeter")
        if unit not in UNITS:
            raise MeshportError(f"This 3MF file is damaged (its unit is {unit!r}, not one 3MF has)")
        self.scale = UNITS[unit]
        self.root = root
        self.at = {}  # element -> its long list
        counts = {"v": 0, "t": 0, "c": 0, "u": 0}
        tags = {f"{{{CORE}}}vertices": "v", f"{{{CORE}}}triangles": "t", f"{{{MATERIAL}}}colorgroup": "c",
                f"{{{MATERIAL}}}texture2dgroup": "u"}
        for el in root.iter():
            kind = tags.get(el.tag)
            if kind is not None:
                if counts[kind] < len(self.blocks[kind]):
                    self.at[el] = self.blocks[kind][counts[kind]]
                counts[kind] += 1
        if any(counts[k] != len(self.blocks[k]) for k in counts):
            raise MeshportError("This 3MF file is damaged (its lists of vertices and triangles don't match its XML)")
        self.objects: dict[str, ET.Element] = {}
        self.groups: dict[str, ET.Element] = {}
        res = root.find(f"{{{CORE}}}resources")
        for el in (res if res is not None else []):
            rid = el.get("id")
            if rid is None:
                continue
            if el.tag == f"{{{CORE}}}object":
                self.objects[rid] = el
            else:
                self.groups[rid] = el


def _blocks(data: bytes, qname: bytes) -> list[tuple[int, int]]:
    """(start, end) of what each element named qname holds, in order."""
    out, at = [], 0
    opening, closing = b"<" + qname, re.compile(rb"</" + re.escape(qname) + rb"\s*>")
    while True:
        a = data.find(opening, at)
        if a < 0:
            return out
        after = data[a + len(opening):a + len(opening) + 1]
        if after not in (b" ", b"\t", b"\r", b"\n", b">", b"/"):
            at = a + 1
            continue
        end = data.find(b">", a)
        if end < 0:
            raise MeshportError("This 3MF file is damaged (its XML stops in the middle of an element)")
        if data[end - 1:end] == b"/":
            at = end
            continue
        close = closing.search(data, end)
        if close is None:
            raise MeshportError("This 3MF file is damaged (a list of vertices or triangles has no end)")
        out.append((end + 1, close.start()))
        at = close.end()


def _pieces(text: bytes, size: int = _PIECE):
    """text in pieces of about size bytes, each ending after a '>'."""
    at = 0
    while at < len(text):
        cut = text.find(b">", at + size)
        cut = len(text) if cut < 0 else cut + 1
        yield text[at:cut]
        at = cut


def _attributes(text: bytes, local: bytes, names: tuple[str, ...]) -> list[list[str | None]]:
    """The named attributes of every element called local in text, read by an XML parser: for
    lists written in a way the patterns don't follow (other attribute orders, quotes, entities)."""
    rows: list[list[str | None]] = []
    want = local.decode()

    def start(name, attrs):
        if name.rpartition(":")[2] == want:
            rows.append([attrs.get(n) for n in names])

    parser = expat.ParserCreate()
    parser.StartElementHandler = start
    parser.Parse(b"<list>" + text + b"</list>", True)
    return rows


def _rows(text: bytes, prefix: bytes, local: bytes, pattern: bytes, names: tuple[str, ...]) -> np.ndarray:
    """(N, len(names)) object array of the attributes of each element called local, b"" where
    one isn't given: by pattern, piece by piece, or by an XML parser where the pattern doesn't
    find every element."""
    rx = re.compile(rb"<" + re.escape(prefix) + local + pattern)
    want = text.count(b"<" + prefix + local)
    parts, got = [], 0
    for piece in _pieces(text):
        found = rx.findall(piece)
        got += len(found)
        if found:
            parts.append(np.array(found, dtype=object).reshape(len(found), -1))
    if got == want:
        return np.concatenate(parts) if parts else np.zeros((0, len(names)), object)
    rows = _attributes(text, local, names)
    return np.array([[(v or "").encode() for v in r] for r in rows], dtype=object).reshape(len(rows), len(names))


_VERTEX = rb'\s+x\s*=\s*"([^"]*)"\s+y\s*=\s*"([^"]*)"\s+z\s*=\s*"([^"]*)"\s*/>'
_TRIANGLE = (rb'\s+v1\s*=\s*"([^"]*)"\s+v2\s*=\s*"([^"]*)"\s+v3\s*=\s*"([^"]*)"(?:\s+pid\s*=\s*"([^"]*)")?'
             rb'(?:\s+p1\s*=\s*"([^"]*)")?(?:\s+p2\s*=\s*"([^"]*)")?(?:\s+p3\s*=\s*"([^"]*)")?'
             rb'(?:\s+(?!p(?:id|[123])\s*=)[\w:.-]+\s*=\s*"[^"]*")*\s*/>')
_COLOR = rb'\s+color\s*=\s*"([^"]*)"\s*/>'
_UV = rb'\s+u\s*=\s*"([^"]*)"\s+v\s*=\s*"([^"]*)"\s*/>'


def _numbers(table: np.ndarray, kind=np.float64, missing=None) -> np.ndarray:
    if missing is not None:
        table = np.where(table == b"", missing, table)
    try:
        out = table.astype(kind)
    except ValueError:
        raise MeshportError("This 3MF file is damaged (a number in it isn't one)") from None
    if kind is np.float64 and not np.isfinite(out).all():
        raise MeshportError("This 3MF file is damaged (a number in it isn't a real number)")
    return out


class _Reader:
    def __init__(self, package: _Package):
        self.package = package
        self.models: dict[str, _Model] = {}
        self.meshes: dict[tuple[str, str], tuple[Mesh | None, list[Material]]] = {}
        self.materials: dict[tuple, Material] = {}
        self.images: dict[str, Image | None] = {}
        self.budget = node_budget()

    def start(self) -> str:
        if self.package.has("_rels/.rels"):
            rels = ET.fromstring(_xml(self.package.read("_rels/.rels")))
            for rel in rels.iter(f"{{{RELATIONSHIPS}}}Relationship"):
                if rel.get("Type") == START and rel.get("Target"):
                    return rel.get("Target")
        if self.package.has("3D/3dmodel.model"):
            return "3D/3dmodel.model"
        raise MeshportError("This 3MF file has no 3D model in it")

    def model(self, path: str) -> _Model:
        key = unquote(path).lstrip("/").lower()
        if key not in self.models:
            self.models[key] = _Model(key, self.package.read(path))
        return self.models[key]

    def scene(self) -> Scene:
        top = self.model(self.start())
        build = top.root.find(f"{{{CORE}}}build")
        roots = []
        items = [i for i in (build if build is not None else []) if i.tag == f"{{{CORE}}}item"]
        placed = {}
        total = sum(self.count(self.model(i.get(f"{{{PRODUCTION}}}path")) if i.get(f"{{{PRODUCTION}}}path") else top,
                               i.get("objectid"), placed, ()) for i in items)
        self.budget.need(total)
        for item in items:
            model = self.model(item.get(f"{{{PRODUCTION}}}path")) if item.get(f"{{{PRODUCTION}}}path") else top
            node = self.place(model, item.get("objectid"), item.get("transform"), item.get("partnumber"), 0, ())
            if node is not None:
                roots.append(node)
        if not any(n.mesh is not None for r in roots for n, _ in r.walk()):
            raise MeshportError("This 3MF file has nothing to make in it (no build item is a mesh with triangles)")
        return Scene(roots)

    def count(self, model: _Model, oid: str | None, done: dict, chain: tuple) -> int:
        """How many nodes placing object oid makes, its components and theirs included, worked out
        once an object (so components nested to make billions of copies are refused at once)."""
        key = (model.path, oid)
        if key in done:
            return done[key]
        if oid not in model.objects:
            raise MeshportError(f"This 3MF file is damaged (it places an object it doesn't have: {oid})")
        if len(chain) > MAX_DEPTH or key in chain:
            raise MeshportError("This 3MF file is damaged (its components hold themselves, or nest too deep)")
        n = 1
        comps = model.objects[oid].find(f"{{{CORE}}}components")
        for c in (comps if comps is not None else []):
            if c.tag == f"{{{CORE}}}component":
                path = c.get(f"{{{PRODUCTION}}}path")
                n += self.count(self.model(path) if path else model, c.get("objectid"), done, (*chain, key))
                if n > self.budget.left:
                    raise MeshportError(self.budget.message)
        done[key] = n
        return n

    def place(self, model: _Model, oid: str | None, transform: str | None, partnumber: str | None, depth: int,
              chain: tuple) -> Node | None:
        """The node of object oid placed by transform, with its components under it."""
        if oid not in model.objects:
            raise MeshportError(f"This 3MF file is damaged (it places an object it doesn't have: {oid})")
        if depth > MAX_DEPTH or (model.path, oid) in chain:
            raise MeshportError("This 3MF file is damaged (its components hold themselves, or nest too deep)")
        self.budget.spend()
        obj = model.objects[oid]
        m = _matrix(transform)
        matrix = np.eye(4)
        matrix[:3, :3] = _Y_UP @ m[:3, :3] @ _Y_UP.T
        matrix[:3, 3] = to_scene(m[:3, 3][None], model.scale)[0]
        name = partnumber or obj.get("name") or f"object {oid}"  # an item's part number names it, its object the mesh
        node = Node(name, matrix)
        comps = obj.find(f"{{{CORE}}}components")
        if comps is not None:
            for c in comps:
                if c.tag != f"{{{CORE}}}component":
                    continue
                path = c.get(f"{{{PRODUCTION}}}path")
                child = self.place(self.model(path) if path else model, c.get("objectid"), c.get("transform"), None,
                                   depth + 1, (*chain, (model.path, oid)))
                if child is not None:
                    node.children.append(child)
        else:
            mesh, materials = self.mesh(model, oid, obj)
            node.mesh, node.materials = mesh, list(materials)
        return node if node.mesh is not None or node.children else None

    def mesh(self, model: _Model, oid: str, obj: ET.Element) -> tuple[Mesh | None, list[Material]]:
        key = (model.path, oid)
        if key in self.meshes:
            return self.meshes[key]
        el = obj.find(f"{{{CORE}}}mesh")
        verts = el.find(f"{{{CORE}}}vertices") if el is not None else None
        tris = el.find(f"{{{CORE}}}triangles") if el is not None else None
        if verts is None or tris is None or tris not in model.at:
            self.meshes[key] = (None, [])
            return self.meshes[key]
        points = _numbers(_rows(model.at.get(verts, b""), model.core, b"vertex", _VERTEX, ("x", "y", "z")))
        t = _rows(model.at[tris], model.core, b"triangle", _TRIANGLE, ("v1", "v2", "v3", "pid", "p1", "p2", "p3"))
        corners = _numbers(t[:, :3], np.int64)
        if not len(corners):
            self.meshes[key] = (None, [])
            return self.meshes[key]
        if corners.min() < 0 or corners.max() >= len(points):
            raise MeshportError(f"This 3MF file is damaged (a triangle of object {oid} uses a vertex it doesn't have)")
        positions = to_scene(points, model.scale)
        name = obj.get("name") or f"object {oid}"
        mesh = Mesh(name, positions, np.full(len(corners), 3, np.int64), corners.ravel())
        materials = self.properties(model, obj, mesh, t[:, 3:])
        mesh.validate()
        self.meshes[key] = (mesh, materials)
        return self.meshes[key]

    def properties(self, model: _Model, obj: ET.Element, mesh: Mesh, props: np.ndarray) -> list[Material]:
        """The triangles' colours, texture coordinates and materials, from each one's property
        (its own, or else its object's)."""
        n = len(props)
        if not n or (props == b"").all() and obj.get("pid") is None:
            return []
        own = props[:, 1] != b""  # a triangle with p1 names its own property
        pid = np.where(own, np.where(props[:, 0] != b"", props[:, 0], (obj.get("pid") or "").encode()),
                       (obj.get("pid") or "").encode())
        p1 = _numbers(np.where(own, props[:, 1], (obj.get("pindex") or "0").encode()), np.int64)
        p2 = np.where(own & (props[:, 2] != b""), _numbers(props[:, 2], np.int64, b"-1"), p1)
        p3 = np.where(own & (props[:, 3] != b""), _numbers(props[:, 3], np.int64, b"-1"), p1)
        slots: list[Material] = []
        slot_of: dict = {}
        face = np.zeros(n, np.int64)
        colors = uvs = None

        def slot(key, make) -> int:
            if key not in slot_of:
                if key not in self.materials:
                    self.materials[key] = make()
                slot_of[key] = len(slots)
                slots.append(self.materials[key])
            return slot_of[key]

        for group_id in np.unique(pid):
            rows = np.flatnonzero(pid == group_id)
            gid = group_id.decode()
            group = model.groups.get(gid)
            tag = group.tag if group is not None else None
            if tag == f"{{{CORE}}}basematerials" or tag == f"{{{MATERIAL}}}compositematerials":
                table = self.base(model, gid, group)
                if p1[rows].min() < 0 or p1[rows].max() >= len(table):
                    raise MeshportError("This 3MF file is damaged (a triangle uses a material it doesn't have)")
                for k in np.unique(p1[rows]):
                    s = slot((model.path, gid, int(k)), lambda k=k, table=table: table[int(k)])
                    face[rows[p1[rows] == k]] = s
            elif tag == f"{{{MATERIAL}}}colorgroup" and group in model.at:
                table = self.table(model, gid, group, b"color", _COLOR, ("color",))
                index = np.stack([p1[rows], p2[rows], p3[rows]], 1)
                if index.min() < 0 or index.max() >= len(table):
                    raise MeshportError("This 3MF file is damaged (a triangle uses a colour it doesn't have)")
                if colors is None:
                    colors = np.ones((len(mesh.corners), 4))
                corner = (rows[:, None] * 3 + np.arange(3)).ravel()
                colors[corner] = table[index.ravel()]
                face[rows] = slot(("colours",), lambda: Material("colours", (1.0, 1.0, 1.0, 1.0)))
            elif tag == f"{{{MATERIAL}}}texture2dgroup" and group in model.at:
                coords = self.table(model, gid, group, b"tex2coord", _UV, ("u", "v"))
                index = np.stack([p1[rows], p2[rows], p3[rows]], 1)
                if index.min() < 0 or index.max() >= len(coords):
                    raise MeshportError("This 3MF file is damaged (a triangle uses a texture coordinate it doesn't have)")
                if uvs is None:
                    uvs = np.zeros((len(mesh.corners), 2))
                corner = (rows[:, None] * 3 + np.arange(3)).ravel()
                uvs[corner] = coords[index.ravel()]
                face[rows] = slot((model.path, gid), lambda group=group: self.textured(model, group))
            else:  # no property, or one meshport doesn't read (multiproperties): the default look
                face[rows] = slot(("plain",), lambda: Material("default"))
        if colors is not None:
            mesh.colors = colors
        if uvs is not None:
            mesh.uvs = [uvs]
        if len(slots) == 1 and slots[0].name == "default" and slot_of.get(("plain",)) == 0:
            return []
        mesh.face_materials = face
        return slots

    def table(self, model: _Model, gid: str, group: ET.Element, local: bytes, pattern: bytes, names: tuple) -> np.ndarray:
        """A colour group's colours (linear RGBA) or a texture coordinate group's coordinates, read once."""
        key = (model.path, gid, "list")
        if key not in self.materials:
            rows = _rows(model.at[group], model.mat or b"", local, pattern, names)
            self.materials[key] = _colour_table(list(rows[:, 0])) if local == b"color" else _numbers(rows)
        return self.materials[key]

    def base(self, model: _Model, gid: str, group: ET.Element) -> list[Material]:
        key = (model.path, gid, "table")
        if key not in self.materials:
            if group.tag == f"{{{CORE}}}basematerials":
                table = []
                for k, b in enumerate(group.iter(f"{{{CORE}}}base")):
                    c = _rgba(b.get("displaycolor")) or (0.8, 0.8, 0.8, 1.0)
                    table.append(Material(b.get("name") or f"material {k}", c, alpha_mode="BLEND" if c[3] < 1 else "OPAQUE"))
            else:  # composite materials: their base materials' colours mixed, in linear light
                bases = self.base(model, group.get("matid", ""), model.groups.get(group.get("matid", ""), ET.Element("x")))
                index = [int(i) for i in (group.get("matindices") or "").split()]
                table = []
                for k, comp in enumerate(group.iter(f"{{{MATERIAL}}}composite")):
                    w = np.array([float(x) for x in (comp.get("values") or "").split()][:len(index)] + [0.0] * len(index))[:len(index)]
                    w = w / w.sum() if w.sum() > 0 else np.full(len(index), 1 / max(len(index), 1))
                    c = sum((wi * np.array(bases[i].base_color) for wi, i in zip(w, index) if 0 <= i < len(bases)),
                            np.zeros(4))
                    table.append(Material(f"composite {gid}.{k}", tuple(map(float, c))))
            self.materials[key] = table
        return self.materials[key]

    def textured(self, model: _Model, group: ET.Element) -> Material:
        texture = model.groups.get(group.get("texid", ""))
        image = None
        if texture is not None and texture.get("path"):
            path = texture.get("path")
            if path not in self.images:
                self.images[path] = Image(Path(path).stem or "texture", self.package.read(path), path) \
                    if self.package.has(path) else None
            image = self.images[path]
        return Material(f"texture {group.get('id')}", (1.0, 1.0, 1.0, 1.0), image)


# ============================================================================ writing


_CONTENT_TYPES = ('<?xml version="1.0" encoding="UTF-8"?>\n'
                  '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                  '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                  '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
                  '</Types>')
_RELS = ('<?xml version="1.0" encoding="UTF-8"?>\n'
         f'<Relationships xmlns="{RELATIONSHIPS}">'
         f'<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="{START}"/></Relationships>')
_ROWS = 1 << 16  # vertices or triangles formatted at once
# one row of each list, filled in by % for a whole chunk at once (much faster than a format a row)
_VERTEX_ROW = '<vertex x="%s" y="%s" z="%s"/>\n'
_TRIANGLE_ROW = '<triangle v1="%d" v2="%d" v3="%d"/>\n'
_PROPERTY_ROW = '<triangle v1="%d" v2="%d" v3="%d" pid="{pid}" p1="%d" p2="%d" p3="%d"/>\n'


def write(scene: Scene) -> bytes:
    out = io.BytesIO()
    _write(_Plan(scene.deformed()), out)
    return out.getvalue()


def write_file(scene: Scene, path: str | os.PathLike) -> list[Path]:
    """Write path (.3mf), the model streamed into the package rather than held in memory."""
    path = Path(path)
    plan = _Plan(scene.deformed())  # first: a scene 3MF can't hold raises here, before the file is touched
    with open(path, "wb") as f:
        _write(plan, f)
    return [path]


def _write(plan: _Plan, stream) -> None:
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.writestr("[Content_Types].xml", _CONTENT_TYPES)
        z.writestr("_rels/.rels", _RELS)
        with z.open("3D/3dmodel.model", "w", force_zip64=True) as f:
            plan.stream(f)


def _escape(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
            .replace("\n", "&#10;").replace("\r", "&#13;").replace("\t", "&#9;"))


def _srgb8(c: np.ndarray) -> np.ndarray:
    """(N, 4) linear RGBA -> (N, 4) uint8 sRGB with alpha."""
    c = np.clip(np.asarray(c, np.float64).reshape(-1, 4), 0, 1)
    out = c.copy()
    out[:, :3] = np.where(c[:, :3] <= 0.0031308, c[:, :3] * 12.92, 1.055 * c[:, :3] ** (1 / 2.4) - 0.055)
    return np.ascontiguousarray(np.round(out * 255).astype(np.uint8))


def _srgb_hex(c) -> str:
    rgba = (*c[:3], c[3] if len(c) > 3 else 1.0)
    return "#" + "".join(f"{v:02X}" for v in _srgb8(np.array(rgba, np.float64))[0].tolist())


def to_scene(points: np.ndarray, scale: float) -> np.ndarray:
    """File numbers (Z up, in the file's unit) -> scene points (meters, Y up): each number times the
    scale on its own, as to_file_units counts on."""
    return np.stack([points[:, 0] * scale, points[:, 2] * scale, -(points[:, 1] * scale)], 1)


def to_file_units(scene_points: np.ndarray, scale: float = 1e-3) -> np.ndarray:
    """Scene points (meters, Y up) -> the numbers to write (millimetres, Z up), each the one whose
    reading (number * scale, axes turned back) gives the scene's number to the last bit, where
    there is such a number next to the plain product."""
    p = np.stack([scene_points[:, 0], -scene_points[:, 2], scene_points[:, 1]], 1)
    out = p / scale
    for step in (np.inf, -np.inf):
        wrong = out * scale != p
        if not wrong.any():
            break
        near = np.nextafter(out, step)
        out = np.where(wrong & (near * scale == p), near, out)
    return out


def file_numbers(scene_points: np.ndarray, scale: float = 1e-3) -> list[str]:
    """Scene points as the text of the numbers to write, three a point: to 15 significant digits
    where that reads back as the same scene number (a number read from a file with no more digits
    always does, so it comes back as it was written), else to all the digits it takes."""
    want = np.stack([scene_points[:, 0], -scene_points[:, 2], scene_points[:, 1]], 1).ravel()
    out = to_file_units(scene_points, scale).ravel()
    short = ("%.15g " * len(out) % tuple(out.tolist())).split()
    back = np.array(short, dtype=object).astype(np.float64)
    for i in np.flatnonzero(back * scale != want):
        short[i] = repr(float(out[i]))
    return short


def _transform(matrix: np.ndarray) -> str | None:
    """A scene matrix (meters, Y up) as a 3MF transform (millimetres, Z up), or None for none."""
    lin = _Y_UP.T @ matrix[:3, :3] @ _Y_UP
    t = file_numbers(matrix[:3, 3][None])
    if np.array_equal(lin, np.eye(3)) and not matrix[:3, 3].any():
        return None
    return " ".join([repr(float(v)) for v in lin.T.ravel()] + t)


class _Plan:
    """Which objects to write: one per mesh (and set of materials), one per group of nodes."""

    def __init__(self, scene: Scene):
        self.objects: list[tuple] = []   # ("mesh", node) or ("components", name, [(id, matrix)])
        self.mesh_ids: dict[tuple, int] = {}
        self.users: dict[tuple, list[str]] = {}
        self.materials: dict[int, int] = {}  # id(material) -> index in the base materials
        self.material_list: list[Material] = []
        self.items: list[tuple[int, np.ndarray, str]] = []
        for root in scene.roots:
            placed = self._place(root)
            if placed is not None:
                self.items.append((*placed, root.name))
        if not self.items:
            raise MeshportError("There is no mesh in this scene to write as 3MF")

    def _place(self, root: Node) -> tuple[int, np.ndarray] | None:
        """(object id, matrix) for root and everything under it, children before parents (no recursion)."""
        done: dict[int, tuple[int, np.ndarray] | None] = {}
        todo = [(root, False)]
        while todo:
            node, ready = todo.pop()
            if not ready:
                todo.append((node, True))
                todo.extend((c, False) for c in reversed(node.children))
                continue
            parts = []
            mesh = node.mesh
            if mesh is not None and len(mesh.face_sizes) and (mesh.face_sizes >= 3).any():
                parts.append((self._mesh_object(node), np.eye(4)))
            parts += [done[id(c)] for c in node.children if done.get(id(c)) is not None]
            if not parts:
                done[id(node)] = None
            elif len(parts) == 1 and not node.children:
                done[id(node)] = (parts[0][0], node.matrix)
            else:
                self.objects.append(("components", node.name, parts))
                done[id(node)] = (len(self.objects), node.matrix)
        return done[id(root)]

    def _mesh_object(self, node: Node) -> int:
        key = (id(node.mesh), tuple(id(m) for m in node.materials))
        if key not in self.mesh_ids:
            self.objects.append(("mesh", node))
            self.mesh_ids[key] = len(self.objects)
            self.users[key] = []
            for m in node.materials:
                if id(m) not in self.materials:
                    self.materials[id(m)] = len(self.material_list)
                    self.material_list.append(m)
        self.users[key].append(node.name)
        return self.mesh_ids[key]

    def stream(self, f) -> None:
        colours = any(kind == "mesh" and node.mesh.colors is not None for kind, node, *_ in self.objects)
        f.write(('<?xml version="1.0" encoding="UTF-8"?>\n'
                 f'<model unit="millimeter" xml:lang="en-US" xmlns="{CORE}"'
                 + (f' xmlns:m="{MATERIAL}"' if colours else "") + '>\n'
                 '<metadata name="Application">meshport</metadata>\n<resources>\n').encode())
        base_id = len(self.objects) + 1
        if self.material_list:
            f.write(f'<basematerials id="{base_id}">\n'.encode())
            for k, m in enumerate(self.material_list):
                f.write(f'<base name="{_escape(m.name or f"material {k}")}" displaycolor="{_srgb_hex(m.base_color)}"/>\n'.encode())
            f.write(b"</basematerials>\n")
        group_id = base_id + 1
        for oid, entry in enumerate(self.objects, 1):
            if entry[0] == "components":
                _, name, parts = entry
                f.write(f'<object id="{oid}" name="{_escape(name)}" type="model"><components>\n'.encode())
                for cid, matrix in parts:
                    t = _transform(matrix)
                    f.write((f'<component objectid="{cid}"' + (f' transform="{t}"' if t else "") + "/>\n").encode())
                f.write(b"</components></object>\n")
            else:
                group_id = self._mesh(f, oid, entry[1], base_id, group_id)
        f.write(b"</resources>\n<build>\n")
        for oid, matrix, name in self.items:
            t = _transform(matrix)
            f.write((f'<item objectid="{oid}"' + (f' transform="{t}"' if t else "")
                     + f' partnumber="{_escape(name)}"/>\n').encode())
        f.write(b"</build>\n</model>\n")

    def _mesh(self, f, oid: int, node: Node, base_id: int, group_id: int) -> int:
        mesh = node.mesh
        key = (id(mesh), tuple(id(m) for m in node.materials))
        users = self.users[key]
        name = users[0] if len(users) == 1 else mesh.name
        tri = mesh.triangles() if not (mesh.face_sizes == 3).all() else np.arange(len(mesh.corners)).reshape(-1, 3)
        faces = mesh.triangle_faces() if not (mesh.face_sizes == 3).all() else np.arange(len(mesh.face_sizes))
        props = None
        head = f'<object id="{oid}" name="{_escape(name)}" type="model"'
        if mesh.colors is not None:  # a colour group: each corner's colour, times its material's
            c = mesh.colors[tri.ravel()].copy()
            if node.materials:
                slot = mesh.face_materials[faces] if mesh.face_materials is not None else np.zeros(len(tri), np.int64)
                base = np.array([m.base_color for m in node.materials])[np.minimum(slot, len(node.materials) - 1)]
                c *= np.repeat(base, 3, axis=0)
            eight = _srgb8(c)
            table, index = np.unique(eight.view(np.uint32).ravel(), return_inverse=True)
            f.write(f'<m:colorgroup id="{group_id}">\n'.encode())
            f.write("".join(f'<m:color color="#{r:02X}{g:02X}{b:02X}{a:02X}"/>\n'
                            for r, g, b, a in table.view(np.uint8).reshape(-1, 4).tolist()).encode())
            f.write(b"</m:colorgroup>\n")
            props = (group_id, index.reshape(-1, 3))
            head += f' pid="{group_id}" pindex="{int(index[0])}"'
            group_id += 1
        elif node.materials:
            slot = mesh.face_materials[faces] if mesh.face_materials is not None else np.zeros(len(tri), np.int64)
            index = np.array([self.materials[id(m)] for m in node.materials])[np.minimum(slot, len(node.materials) - 1)]
            props = (base_id, np.repeat(index[:, None], 3, axis=1))
            head += f' pid="{base_id}" pindex="{int(index[0])}"'
        f.write((head + "><mesh><vertices>\n").encode())
        for lo in range(0, len(mesh.positions), _ROWS):
            chunk = file_numbers(mesh.positions[lo:lo + _ROWS])
            f.write(((_VERTEX_ROW * (len(chunk) // 3)) % tuple(chunk)).encode())
        f.write(b"</vertices><triangles>\n")
        corners = mesh.corners[tri]
        for lo in range(0, len(corners), _ROWS):
            chunk = corners[lo:lo + _ROWS]
            if props is None:
                text = (_TRIANGLE_ROW * len(chunk)) % tuple(chunk.ravel().tolist())
            else:
                gid, idx = props
                rows = np.hstack([chunk, idx[lo:lo + _ROWS]])
                text = (_PROPERTY_ROW.replace("{pid}", str(gid)) * len(chunk)) % tuple(rows.ravel().tolist())
            f.write(text.encode())
        f.write(b"</triangles></mesh></object>\n")
        return group_id
