"""COLLADA (.dae, versions 1.4 and 1.5), read and written: Khronos' XML scene format.

A COLLADA document keeps its parts in libraries: geometries (meshes: sources of numbers, read
through accessors, and primitives that index them: triangles, polylists, polygons, triangle
fans and strips), materials (each an instance of an effect, whose common profile gives the
colours: diffuse, emission, transparency, and textures through a sampler, a surface and an
image), nodes and visual scenes (trees of nodes, each with its transforms in order: matrix,
translate, rotate, scale, lookat, skew; and instances of geometry, of other nodes, or of
controllers, whose skins and morphs are built on a geometry). The scene names the visual
scene that is the model. Matrices are written row by row and move column vectors. The asset
names the unit (meters per unit) and the up axis (Y, Z or X).

Reading: every node of the visual scene becomes a node, with the instances of other nodes
under it; a geometry used several times is made into a mesh once and shared, each instance with
the materials its bindings choose. Polygons are kept as polygons. Positions come out in meters
with Y up. Skins and morphs are read as the geometry they are built on (the skin's bind shape
applied); animations, cameras and lights are left out. The XML is guarded as 3MF's is: a
document type declaration is refused, so no entity can be declared and expanded, and nothing
outside the file is read but textures next to it (as for the other formats).

Writing: COLLADA 1.4.1, meters, Y up: the node tree with each node's matrix, a geometry for each
mesh (shared ones once), polygons as polylists, normals, the first UV set and colours where
the mesh has them, and a material for each material (its colour, emission and opacity, and
its texture, saved next to the file by save()).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.parsers import expat

import numpy as np

from .geometry import unique_rows
from .scene import (
    DAMAGED,
    Image,
    Material,
    Mesh,
    MeshportError,
    Node,
    Scene,
    TextureFinder,
    node_budget,
)

NAMESPACES = ("http://www.collada.org/2005/11/COLLADASchema", "http://www.collada.org/2008/03/COLLADASchema")
_AXES = {"Y_UP": np.eye(3), "Z_UP": np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]),
         "X_UP": np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])}  # file (x, y, z) -> scene, Y up
MAX_DEPTH = 256


def detect(data: bytes) -> bool:
    head = data[:4096]
    return b"<COLLADA" in head


def read(data: bytes, base_dir: str | os.PathLike | None = None) -> Scene:
    try:
        return _Reader(_root(bytes(data)), Path(base_dir) if base_dir else None).scene()
    except (ET.ParseError, expat.ExpatError, UnicodeError, LookupError, *DAMAGED) as e:
        if isinstance(e, MemoryError):
            raise MeshportError("This COLLADA file is too big to read in the memory there is") from None
        raise MeshportError(f"This COLLADA file is damaged ({type(e).__name__}: {e})") from None


def _root(data: bytes) -> ET.Element:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff") or data[:2] in (b"<\0", b"\0<"):
        text = data.decode("utf-16")
        data = re.sub(r"^\s*<\?xml[^>]*\?>", "", text.lstrip("﻿"), count=1).encode("utf-8")
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        raise MeshportError("This COLLADA file declares a document type, which meshport refuses (it could expand "
                            "entities without end, or read other files)")
    root = ET.fromstring(data)
    if root.tag.rpartition("}")[2] != "COLLADA":
        raise MeshportError("This isn't a COLLADA file (its XML doesn't start with COLLADA)")
    return root


def _numbers(text: str | None, kind=np.float64) -> np.ndarray:
    words = (text or "").split()
    if not words:
        return np.zeros(0, kind)
    try:
        out = np.array(words, dtype=object).astype(kind)
    except (ValueError, OverflowError):
        raise MeshportError("This COLLADA file is damaged (a number in it isn't one)") from None
    if kind is np.float64 and not np.isfinite(out).all():
        raise MeshportError("This COLLADA file is damaged (a number in it isn't a real number)")
    return out


class _Reader:
    def __init__(self, root: ET.Element, base_dir: Path | None):
        self.root = root
        self.ns = root.tag[1:].partition("}")[0] if root.tag.startswith("{") else ""
        self.ids: dict[str, ET.Element] = {}
        for el in root.iter():
            i = el.get("id")
            if i is not None:
                self.ids.setdefault(i, el)
        asset = self.child(root, "asset")
        unit = self.child(asset, "unit") if asset is not None else None
        up = self.child(asset, "up_axis") if asset is not None else None
        self.scale = float(unit.get("meter", "1")) if unit is not None else 1.0
        if not (np.isfinite(self.scale) and self.scale > 0):
            raise MeshportError("This COLLADA file is damaged (its unit isn't a positive number of meters)")
        axis = (up.text or "Y_UP").strip() if up is not None else "Y_UP"
        if axis not in _AXES:
            raise MeshportError(f"This COLLADA file is damaged (its up axis is {axis!r})")
        self.axes = _AXES[axis]
        self.meshes: dict[str, tuple[Mesh, list[str]] | None] = {}
        self.materials: dict[str, Material] = {}
        self.images: dict[str, Image | None] = {}
        self.finder = TextureFinder(base_dir)
        self.budget = node_budget()

    def tag(self, name: str) -> str:
        return f"{{{self.ns}}}{name}" if self.ns else name

    def child(self, el: ET.Element | None, name: str) -> ET.Element | None:
        return None if el is None else el.find(self.tag(name))

    def children(self, el: ET.Element | None, name: str) -> list[ET.Element]:
        return [] if el is None else el.findall(self.tag(name))

    def ref(self, url: str | None) -> ET.Element | None:
        if not url or not url.startswith("#"):
            return None  # another file's: never opened
        return self.ids.get(url[1:])

    def scene(self) -> Scene:
        scene = self.child(self.root, "scene")
        visual = self.ref(self.child(scene, "instance_visual_scene").get("url")) \
            if scene is not None and self.child(scene, "instance_visual_scene") is not None else None
        if visual is None:
            scenes = self.children(self.child(self.root, "library_visual_scenes"), "visual_scene")
            visual = scenes[0] if scenes else None
        if visual is None:
            raise MeshportError("This COLLADA file has no visual scene")
        roots = [n for n in (self.node(el, 0, ()) for el in self.children(visual, "node")) if n is not None]
        if not any(n.mesh is not None for r in roots for n, _ in r.walk()):
            raise MeshportError("This COLLADA file has no geometry in its scene")
        return Scene(roots)

    def matrix(self, el: ET.Element) -> np.ndarray:
        """The node's transforms, in order, in the file's own units and axes."""
        m = np.eye(4)
        for t in el:
            kind = t.tag.rpartition("}")[2]
            if kind not in ("matrix", "translate", "rotate", "scale", "lookat", "skew"):
                continue
            v = _numbers(t.text)
            need = {"matrix": 16, "translate": 3, "rotate": 4, "scale": 3, "lookat": 9, "skew": 7}[kind]
            if len(v) != need:
                raise MeshportError(f"This COLLADA file is damaged (a {kind} hasn't {need} numbers)")
            step = np.eye(4)
            if kind == "matrix":
                step = v.reshape(4, 4)
            elif kind == "translate":
                step[:3, 3] = v
            elif kind == "scale":
                step = np.diag([*v, 1.0])
            elif kind == "rotate":
                axis, angle = v[:3], np.radians(v[3])
                n = np.linalg.norm(axis)
                if n > 0:
                    x, y, z = axis / n
                    c, s = np.cos(angle), np.sin(angle)
                    step[:3, :3] = [[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                                    [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                                    [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]]
            elif kind == "lookat":  # eye, target, up: the camera's place, looking down its -Z
                eye, target, up = v[:3], v[3:6], v[6:]
                f = target - eye
                f /= np.linalg.norm(f) or 1.0
                r = np.cross(f, up)
                r /= np.linalg.norm(r) or 1.0
                step[:3, :3] = np.stack([r, np.cross(r, f), -f], 1)
                step[:3, 3] = eye
            else:  # skew: an angle, an axis to turn about and an axis to slide along (RenderMan's)
                angle, a, b = np.radians(v[0]), v[1:4], v[4:7]
                b = b / (np.linalg.norm(b) or 1.0)
                a = a - b * np.dot(a, b)
                a = a / (np.linalg.norm(a) or 1.0)
                step[:3, :3] += np.tan(angle) * np.outer(b, a)
            m = m @ step
        return m

    def node(self, el: ET.Element, depth: int, chain: tuple) -> Node | None:
        if depth > MAX_DEPTH or id(el) in chain:
            raise MeshportError("This COLLADA file is damaged (its nodes hold themselves, or nest too deep)")
        self.budget.spend()
        m = self.matrix(el)
        local = np.eye(4)
        local[:3, :3] = self.axes @ m[:3, :3] @ self.axes.T
        local[:3, 3] = self.axes @ m[:3, 3] * self.scale
        node = Node(el.get("name") or el.get("id") or "node", local)
        meshes = []
        for inst in self.children(el, "instance_geometry") + self.children(el, "instance_controller"):
            got = self.instance(inst)
            if got is not None:
                meshes.append(got)
        if len(meshes) == 1:
            node.mesh, node.materials = meshes[0]
        else:  # several geometries on one node: a child node each
            for k, (mesh, mats) in enumerate(meshes):
                self.budget.spend()
                node.children.append(Node(f"{node.name} {k + 1}", np.eye(4), mesh, mats))
        for c in self.children(el, "node"):
            child = self.node(c, depth + 1, (*chain, id(el)))
            if child is not None:
                node.children.append(child)
        for inst in self.children(el, "instance_node"):
            target = self.ref(inst.get("url"))
            if target is not None:
                child = self.node(target, depth + 1, (*chain, id(el)))
                if child is not None:
                    node.children.append(child)
        return node if node.mesh is not None or node.children else None

    def instance(self, inst: ET.Element) -> tuple[Mesh, list[Material]] | None:
        target = self.ref(inst.get("url"))
        bind = np.eye(4)
        for _ in range(8):  # a controller (a skin or a morph) is built on a geometry, or on another controller
            if target is None or target.tag != self.tag("controller"):
                break
            skin = self.child(target, "skin")
            morph = self.child(target, "morph")
            if skin is not None:
                shape = self.child(skin, "bind_shape_matrix")
                if shape is not None:
                    v = _numbers(shape.text)
                    if len(v) == 16:
                        bind = bind @ v.reshape(4, 4)
                target = self.ref(skin.get("source"))
            elif morph is not None:
                target = self.ref(morph.get("source"))
            else:
                target = None
        if target is None or target.tag != self.tag("geometry"):
            return None
        key = (target.get("id") or str(id(target))) + ("" if np.array_equal(bind, np.eye(4)) else repr(bind.tolist()))
        if key not in self.meshes:
            self.meshes[key] = self.geometry(target, bind)
        if self.meshes[key] is None:
            return None
        mesh, symbols = self.meshes[key]
        binding = {}
        for im in inst.iter(self.tag("instance_material")):
            binding[im.get("symbol")] = im.get("target")
        return mesh, [self.material(binding.get(s)) for s in symbols]  # a symbol bound to nothing: the default look

    def source(self, url: str | None, cache: dict) -> np.ndarray:
        """A source's values, (count, width) as its accessor reads them."""
        if url in cache:
            return cache[url]
        src = self.ref(url)
        if src is not None and src.tag == self.tag("vertices"):
            pos = next((i for i in self.children(src, "input") if i.get("semantic") == "POSITION"), None)
            return self.source(pos.get("source") if pos is not None else None, cache)
        if src is None or src.tag != self.tag("source"):
            raise MeshportError(f"This COLLADA file is damaged (it uses a source it doesn't have: {url})")
        array = self.child(src, "float_array")
        values = _numbers(array.text if array is not None else "")
        acc = self.child(self.child(src, "technique_common"), "accessor")
        if acc is None:
            raise MeshportError("This COLLADA file is damaged (a source has no accessor)")
        count, stride, offset = int(acc.get("count", "0")), int(acc.get("stride", "1")), int(acc.get("offset", "0"))
        params = self.children(acc, "param")
        used = [k for k, p in enumerate(params) if p.get("name")] or list(range(len(params)))
        if count < 0 or stride < 1 or offset < 0 or not used or max(used) >= stride:
            raise MeshportError("This COLLADA file is damaged (a source's accessor doesn't fit it)")
        if offset + (count - 1) * stride + max(used) >= len(values) and count:
            raise MeshportError("This COLLADA file is damaged (a source has fewer numbers than its accessor says)")
        rows = values[offset:offset + count * stride]
        if len(rows) < count * stride:
            rows = np.concatenate([rows, np.zeros(count * stride - len(rows))])
        cache[url] = rows.reshape(count, stride)[:, used] if count else np.zeros((0, len(used)))
        return cache[url]

    def geometry(self, geo: ET.Element, bind: np.ndarray) -> tuple[Mesh, list[str]] | None:
        mesh_el = self.child(geo, "mesh")
        if mesh_el is None:
            return None  # splines and convex meshes: no faces
        cache: dict = {}
        positions = None
        sizes, corners, normals, uvs, colors, slots, symbols = [], [], [], [], [], [], []
        for prim in mesh_el:
            kind = prim.tag.rpartition("}")[2]
            if kind not in ("triangles", "polylist", "polygons", "trifans", "tristrips"):
                continue  # lines and line strips have no surface
            inputs = self.children(prim, "input")
            if not inputs:
                continue
            width = max(int(i.get("offset", "0")) for i in inputs) + 1
            ps = self.children(prim, "p")
            if kind == "polygons":
                ps = ps + [p for ph in self.children(prim, "ph") for p in self.children(ph, "p")[:1]]
            lists = [_numbers(p.text, np.int64) for p in ps]
            if kind in ("triangles", "polylist"):
                flat = lists[0] if lists else np.zeros(0, np.int64)
                n = len(flat) // width
                if kind == "triangles":
                    count = np.full(n // 3, 3, np.int64)
                else:
                    count = _numbers(self.child(prim, "vcount").text if self.child(prim, "vcount") is not None else "",
                                     np.int64)
                if count.sum() != n or (count < 0).any():
                    raise MeshportError(f"This COLLADA file is damaged (a {kind}'s indices don't add up to its corners)")
                idx = flat[:n * width].reshape(n, width)
            elif kind == "polygons":
                rows = [p.reshape(-1, width) for p in lists if len(p) >= width]
                count = np.array([len(r) for r in rows], np.int64)
                idx = np.concatenate(rows) if rows else np.zeros((0, width), np.int64)
            else:  # fans and strips, each <p> one of them: made into triangles
                tris = []
                for p in lists:
                    r = p[:len(p) // width * width].reshape(-1, width)
                    k = np.arange(len(r) - 2)
                    if kind == "trifans":
                        tris.append(np.stack([np.zeros_like(k), k + 1, k + 2], 1))
                    else:
                        odd = k % 2 == 1
                        tris.append(np.stack([np.where(odd, k + 1, k), np.where(odd, k, k + 1), k + 2], 1))
                    tris[-1] = r[tris[-1].ravel()]
                idx = np.concatenate(tris) if tris else np.zeros((0, width), np.int64)
                count = np.full(len(idx) // 3, 3, np.int64)
            if not len(idx):
                continue
            columns = {}
            for i in inputs:
                sem, off = i.get("semantic"), int(i.get("offset", "0"))
                if sem == "VERTEX":
                    vert = self.ref(i.get("source"))
                    if vert is None:
                        raise MeshportError("This COLLADA file is damaged (a primitive's vertices aren't there)")
                    for vi in self.children(vert, "input"):  # attributes kept with the vertices: per point
                        if vi.get("semantic") in ("POSITION", "NORMAL", "TEXCOORD", "COLOR"):
                            columns.setdefault(vi.get("semantic"), (vi.get("source"), off))
                elif sem in ("NORMAL", "TEXCOORD", "COLOR") and (sem != "TEXCOORD" or sem not in columns):
                    columns[sem] = (i.get("source"), off)
            if "POSITION" not in columns:
                continue
            table = self.source(columns["POSITION"][0], cache)
            if positions is None:
                positions = table
            elif table is not positions:
                raise MeshportError("This COLLADA file is damaged (one mesh's primitives use different points)")
            got = {}
            for sem, (url, off) in columns.items():
                values = self.source(url, cache)
                which = idx[:, off]
                if len(which) and (which.min() < 0 or which.max() >= len(values)):
                    raise MeshportError(f"This COLLADA file is damaged (a corner uses a {sem.lower()} it doesn't have)")
                got[sem] = values[which]
            keep = count >= 3
            corner_keep = np.repeat(keep, count)
            sizes.append(count[keep])
            corners.append(idx[corner_keep, columns["POSITION"][1]])
            normals.append(got["NORMAL"][corner_keep] if "NORMAL" in got else None)
            uvs.append(got["TEXCOORD"][corner_keep, :2] if "TEXCOORD" in got else None)
            colors.append(got["COLOR"][corner_keep] if "COLOR" in got else None)
            symbol = prim.get("material") or ""
            if symbol not in symbols:
                symbols.append(symbol)
            slots.append(np.full(int(keep.sum()), symbols.index(symbol), np.int64))
        if positions is None or not sum(len(s) for s in sizes):
            return None
        if positions.shape[1] < 3:
            raise MeshportError("This COLLADA file is damaged (its points have fewer than three numbers)")
        a = self.axes * self.scale
        p = positions[:, :3] @ bind[:3, :3].T + bind[:3, 3]
        mesh = Mesh(geo.get("name") or geo.get("id") or "mesh", p @ a.T, np.concatenate(sizes), np.concatenate(corners))
        if all(n is not None for n in normals):
            n = np.concatenate(normals)[:, :3] @ bind[:3, :3].T @ self.axes.T
            mesh.normals = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
        if all(u is not None for u in uvs):
            u = np.concatenate([x if x.shape[1] == 2 else np.hstack([x, np.zeros((len(x), 1))]) for x in uvs])
            mesh.uvs = [u[:, :2]]
        if any(c is not None for c in colors):  # primitives without colours: white
            mesh.colors = np.concatenate([np.ones((len(k), 4)) if c is None else np.hstack(
                [c[:, :3], c[:, 3:4] if c.shape[1] > 3 else np.ones((len(c), 1))]) for c, k in zip(colors, corners)])
        if len(symbols) > 1:
            mesh.face_materials = np.concatenate(slots)
        mesh.validate()
        return mesh, symbols

    def material(self, url: str | None) -> Material:
        key = url or ""
        if key in self.materials:
            return self.materials[key]
        mat_el = self.ref(url) if url and url.startswith("#") else self.ids.get(url or "")
        mat = Material((mat_el.get("name") or mat_el.get("id") or "material") if mat_el is not None else "default")
        effect = self.ref(self.child(mat_el, "instance_effect").get("url")) \
            if mat_el is not None and self.child(mat_el, "instance_effect") is not None else None
        profile = self.child(effect, "profile_COMMON")
        technique = self.child(profile, "technique")
        shading = next((c for c in (technique if technique is not None else [])
                        if c.tag.rpartition("}")[2] in ("phong", "lambert", "blinn", "constant")), None)
        if shading is not None:
            diffuse = self.child(shading, "diffuse")
            colour = self.child(diffuse, "color")
            if colour is not None:
                v = _numbers(colour.text)
                if len(v) >= 3:
                    mat.base_color = tuple(float(x) for x in np.clip([*v[:3], v[3] if len(v) > 3 else 1.0], 0, 1))
            texture = self.child(diffuse, "texture")
            if texture is not None:
                mat.base_color_texture = self.texture(profile, texture.get("texture"))
                if colour is None:
                    mat.base_color = (1.0, 1.0, 1.0, 1.0)
            emission = self.child(self.child(shading, "emission"), "color")
            if emission is not None:
                v = _numbers(emission.text)
                if len(v) >= 3:
                    mat.emissive = tuple(float(x) for x in np.clip(v[:3], 0, None))
            transparent = self.child(shading, "transparent")
            amount = self.child(self.child(shading, "transparency"), "float")
            if transparent is not None and self.child(transparent, "color") is not None:
                t = _numbers(self.child(transparent, "color").text)
                f = float(_numbers(amount.text)[0]) if amount is not None and amount.text else 1.0
                opaque = transparent.get("opaque", "A_ONE")
                alpha = (t[3] if len(t) > 3 else 1.0) * f if opaque in ("A_ONE", "A_ZERO") else 1.0 - float(np.mean(t[:3])) * f
                if opaque == "A_ZERO":
                    alpha = 1.0 - alpha
                if 0.0 < alpha < 1.0:  # 0 is a known way of writing "opaque" the other way round: left opaque
                    mat.base_color = (*mat.base_color[:3], float(alpha))
            if mat.base_color[3] < 1.0:
                mat.alpha_mode = "BLEND"
        self.materials[key] = mat
        return mat

    def texture(self, profile: ET.Element | None, sampler: str | None) -> Image | None:
        """The image a texture's sampler stands for: sampler -> surface -> image in 1.4, sampler -> image in
        1.5, or (as some programs write) the image itself."""
        params = {p.get("sid"): p for p in self.children(profile, "newparam")}
        image_id = sampler
        for _ in range(3):
            p = params.get(image_id)
            if p is None:
                break
            inner = next(iter(p), None)
            if inner is None:
                break
            source = self.child(inner, "source")
            init = self.child(inner, "init_from")
            inst = self.child(inner, "instance_image")
            if source is not None:
                image_id = (source.text or "").strip()
            elif init is not None:
                image_id = (init.text or "").strip()
            elif inst is not None:
                image_id = (inst.get("url") or "").lstrip("#")
            else:
                break
        image = self.ids.get(image_id or "")
        if image is None:
            return None
        if image_id not in self.images:
            init = self.child(image, "init_from")
            ref = self.child(init, "ref") if init is not None else None
            name = ((ref.text if ref is not None else init.text if init is not None else "") or "").strip()
            if name.startswith("file:"):
                name = re.sub(r"^file:/*", "", name)
            from urllib.parse import unquote
            name = unquote(name)
            data = self.finder.find([name]) if name else None
            self.images[image_id] = Image(Path(name.replace("\\", "/")).stem or image_id, data, name or None) \
                if name else None
        return self.images[image_id]


# ============================================================================ writing


def _escape(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;"))


def _ids(name: str, taken: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9_.-]", "_", name) or "id"
    if not re.match(r"[A-Za-z_]", base):
        base = "_" + base
    out, n = base, 1
    while out in taken:
        out, n = f"{base}_{n}", n + 1
    taken.add(out)
    return out


def _floats(values: np.ndarray) -> str:
    flat = np.asarray(values, np.float64).ravel().tolist()
    return ("%r " * len(flat) % tuple(flat)).rstrip() if flat else ""


def _ints(values: np.ndarray) -> str:
    flat = np.asarray(values, np.int64).ravel().tolist()
    return ("%d " * len(flat) % tuple(flat)).rstrip() if flat else ""


def write(scene: Scene) -> bytes:
    return _Writer(scene, None).document()


def write_file(scene: Scene, path: str | os.PathLike) -> list[Path]:
    """Write path (.dae), and the textures next to it. Returns every file written."""
    path = Path(path)
    writer = _Writer(scene, path.parent)
    data = writer.document()
    path.write_bytes(data)
    return [path, *writer.written]


class _Writer:
    def __init__(self, scene: Scene, folder: Path | None):
        self.scene = scene.deformed()
        self.folder = folder
        self.written: list[Path] = []
        self.taken: set[str] = set()
        self.geometries: dict[int, str] = {}
        self.materials: dict[int, str] = {}
        self.images: dict[int, str] = {}
        self.parts: dict[str, list[str]] = {"images": [], "effects": [], "materials": [], "geometries": []}

    def document(self) -> bytes:
        nodes = []
        todo = [(r, 0) for r in reversed(self.scene.roots)]
        depth_open: list[int] = []
        while todo:  # a loop, not recursion: any depth of nodes
            node, depth = todo.pop()
            while depth_open and depth_open[-1] >= depth:
                depth_open.pop()
                nodes.append("</node>")
            nodes.append(self._node_open(node))
            depth_open.append(depth)
            todo.extend((c, depth + 1) for c in reversed(node.children))
        nodes += ["</node>"] * len(depth_open)
        if not self.geometries:
            raise MeshportError("There is no mesh in this scene to write as COLLADA")
        out = [('<?xml version="1.0" encoding="utf-8"?>\n<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" '
                'version="1.4.1">\n<asset><contributor><authoring_tool>meshport</authoring_tool></contributor>'
                '<unit name="meter" meter="1"/><up_axis>Y_UP</up_axis></asset>\n')]
        for lib, key in (("library_images", "images"), ("library_effects", "effects"), ("library_materials", "materials"),
                         ("library_geometries", "geometries")):
            if self.parts[key]:
                out += [f"<{lib}>\n", *self.parts[key], f"</{lib}>\n"]
        out += ['<library_visual_scenes>\n<visual_scene id="scene" name="scene">\n', *nodes,
                '</visual_scene>\n</library_visual_scenes>\n<scene><instance_visual_scene url="#scene"/></scene>\n</COLLADA>\n']
        return "".join(out).encode("utf-8")

    def _node_open(self, node: Node) -> str:
        nid = _ids(node.name or "node", self.taken)
        text = f'<node id="{nid}" name="{_escape(node.name or "node")}" type="NODE">'
        if not np.array_equal(node.matrix, np.eye(4)):
            text += f'<matrix sid="transform">{_floats(node.matrix)}</matrix>'
        mesh = node.mesh
        if mesh is not None and len(mesh.face_sizes):
            gid = self._geometry(mesh, max(len(node.materials), 1))
            text += f'<instance_geometry url="#{gid}">'
            if node.materials:
                text += "<bind_material><technique_common>"
                for k, m in enumerate(node.materials):
                    text += f'<instance_material symbol="m{k}" target="#{self._material(m)}">' \
                            '<bind_vertex_input semantic="UVSET0" input_semantic="TEXCOORD" input_set="0"/></instance_material>'
                text += "</technique_common></bind_material>"
            text += "</instance_geometry>"
        return text + "\n"

    def _geometry(self, mesh: Mesh, slots: int) -> str:
        if id(mesh) in self.geometries:
            return self.geometries[id(mesh)]
        gid = _ids(f"{mesh.name or 'mesh'}-mesh", self.taken)
        self.geometries[id(mesh)] = gid
        parts = [f'<geometry id="{gid}" name="{_escape(mesh.name or "mesh")}"><mesh>\n']
        inputs = [("VERTEX", f"#{gid}-vertices", mesh.corners)]
        parts.append(self._source(f"{gid}-positions", mesh.positions, "XYZ"))
        for sem, values, params in (("NORMAL", mesh.normals, "XYZ"), ("TEXCOORD", mesh.uvs[0] if mesh.uvs else None, "ST"),
                                    ("COLOR", mesh.colors, "RGBA")):
            if values is None:
                continue
            first, index = unique_rows(np.ascontiguousarray(values, np.float64) + 0.0)
            sid = f"{gid}-{sem.lower()}"
            parts.append(self._source(sid, values[first], params))
            inputs.append((sem, f"#{sid}", index))
        parts.append(f'<vertices id="{gid}-vertices"><input semantic="POSITION" source="#{gid}-positions"/></vertices>\n')
        slot = mesh.face_materials if mesh.face_materials is not None else np.zeros(len(mesh.face_sizes), np.int64)
        slot = np.minimum(slot, slots - 1)
        starts = mesh.face_starts
        for s in np.unique(slot):
            faces = np.flatnonzero(slot == s)
            cs = np.repeat(starts[faces], mesh.face_sizes[faces]) + (
                np.arange(int(mesh.face_sizes[faces].sum())) - np.repeat(np.concatenate(
                    ([0], np.cumsum(mesh.face_sizes[faces])[:-1])), mesh.face_sizes[faces]))
            p = np.stack([values[cs] for _, _, values in inputs], 1)
            heads = "".join(f'<input semantic="{sem}" source="{src}" offset="{k}"' + (' set="0"' if sem == "TEXCOORD" else "")
                            + "/>" for k, (sem, src, _) in enumerate(inputs))
            if (mesh.face_sizes[faces] == 3).all():
                parts.append(f'<triangles material="m{s}" count="{len(faces)}">{heads}<p>{_ints(p)}</p></triangles>\n')
            else:
                parts.append(f'<polylist material="m{s}" count="{len(faces)}">{heads}<vcount>{_ints(mesh.face_sizes[faces])}'
                             f'</vcount><p>{_ints(p)}</p></polylist>\n')
        parts.append("</mesh></geometry>\n")
        self.parts["geometries"].append("".join(parts))
        return gid

    def _source(self, sid: str, values: np.ndarray, params: str) -> str:
        values = np.asarray(values, np.float64)
        width = values.shape[1]
        names = "".join(f'<param name="{n}" type="float"/>' for n in params[:width])
        return (f'<source id="{sid}"><float_array id="{sid}-array" count="{values.size}">{_floats(values)}</float_array>'
                f'<technique_common><accessor source="#{sid}-array" count="{len(values)}" stride="{width}">{names}'
                "</accessor></technique_common></source>\n")

    def _material(self, mat: Material) -> str:
        if id(mat) in self.materials:
            return self.materials[id(mat)]
        mid = _ids(mat.name or "material", self.taken)
        self.materials[id(mat)] = mid
        eid = _ids(f"{mid}-effect", self.taken)
        r, g, b, a = mat.base_color
        image = self._image(mat.base_color_texture)
        params = diffuse = ""
        if image:
            params = (f'<newparam sid="{eid}-surface"><surface type="2D"><init_from>{image}</init_from></surface></newparam>'
                      f'<newparam sid="{eid}-sampler"><sampler2D><source>{eid}-surface</source></sampler2D></newparam>')
            diffuse = f'<texture texture="{eid}-sampler" texcoord="UVSET0"/>'
        else:
            diffuse = f"<color>{_floats([r, g, b, 1.0])}</color>"
        self.parts["effects"].append(
            f'<effect id="{eid}"><profile_COMMON>{params}<technique sid="common"><lambert>'
            f'<emission><color>{_floats([*mat.emissive, 1.0])}</color></emission><diffuse>{diffuse}</diffuse>'
            f'<transparent opaque="A_ONE"><color>1.0 1.0 1.0 {a!r}</color></transparent>'
            '<transparency><float>1.0</float></transparency></lambert></technique></profile_COMMON></effect>\n')
        self.parts["materials"].append(f'<material id="{mid}" name="{_escape(mat.name or "material")}">'
                                       f'<instance_effect url="#{eid}"/></material>\n')
        return mid

    def _image(self, image: Image | None) -> str | None:
        if image is None or not image.data or self.folder is None:
            return None
        if id(image) not in self.images:
            from .obj import _image_file
            names: dict = {}
            file = _image_file(image, self.folder, names, self.written)
            iid = _ids(f"{Path(file).stem}-image", self.taken)
            self.parts["images"].append(f'<image id="{iid}" name="{_escape(image.name or iid)}"><init_from>'
                                        f"{_escape(file)}</init_from></image>\n")
            self.images[id(image)] = iid
        return self.images[id(image)]
