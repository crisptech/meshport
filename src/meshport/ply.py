"""PLY (the Stanford polygon file format), read and written.

A PLY file is a header and a body. The header, text in every kind of PLY, starts "ply", names
the format of the body (ascii, binary_little_endian or binary_big_endian) and lists elements
("element vertex 8"), each with its properties in order: one number of a type ("property float
x"), or a list (a count, then that many numbers: "property list uchar int vertex_indices"); then
"end_header". The body holds each element's rows in that order, one row a line in ascii files,
packed in binary ones.

Reading: the vertex element's x, y and z are the points; nx, ny and nz their normals; red,
green, blue and alpha their colours (whole numbers out of 255, or of 65,535 for 16-bit ones, or
0 to 1 as floats; sRGB, as every program writes them); s and t, u and v, or texture_u and
texture_v their texture coordinates. The face element's vertex_indices (or vertex_index) are
polygons of any number of corners (kept as polygons; anything that needs triangles makes them),
with a colour (red, green, blue, alpha) or texture coordinates for each corner (texcoord, as
MeshLab writes them) where the file has them. A file without faces is a point cloud: a mesh of
points only, each with its colour. Other elements and properties are read past. PLY has no unit
or up direction: a unit is a meter and Y is up, as for OBJ.

Writing: every mesh where the scene places it, as one mesh (PLY has no parts), mirrored ones
turned to face out, as binary little-endian PLY. Points are 32-bit floats where that holds
every one of them exactly, else 64-bit. Normals, texture coordinates and colours are per point
in PLY, so a point whose corners differ in them is written once for each; colours are its
corners' times their material's (a colour for each face where every face is one colour).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from .geometry import unique_rows
from .scene import DAMAGED, Material, Mesh, MeshportError, Node, Scene

_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2", "ushort": "u2",
          "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4", "float": "f4", "float32": "f4",
          "double": "f8", "float64": "f8"}
MAX_HEADER = 1 << 20  # bytes of header looked through for end_header
_UV_NAMES = (("s", "t"), ("u", "v"), ("texture_u", "texture_v"), ("texture_s", "texture_t"))
_CHUNK = 1 << 24


@dataclass
class _Property:
    name: str
    kind: str                  # numpy type code, e.g. "f4"
    count: str | None = None   # the count's type code, for a list


@dataclass
class _Element:
    name: str
    count: int
    props: list[_Property] = field(default_factory=list)


def detect(data: bytes) -> bool:
    return data[:4] in (b"ply\n", b"ply\r") and b"format " in data[:256]


def read(data: bytes, base_dir: str | os.PathLike | None = None) -> Scene:
    """Parse PLY bytes into a Scene (one mesh, or one cloud of points)."""
    try:
        fmt, elements, start = _header(data)
        rows = _ascii(data, start, elements) if fmt == "ascii" else _binary(data, start, elements, fmt)
        return Scene([_node(rows)])
    except DAMAGED as e:
        if isinstance(e, MemoryError):
            raise MeshportError("This PLY file is too big to read in the memory there is") from None
        raise MeshportError(f"This PLY file is damaged ({type(e).__name__}: {e})") from None


def _header(data: bytes) -> tuple[str, list[_Element], int]:
    if not detect(data):
        raise MeshportError("This isn't a PLY file (it doesn't start with \"ply\" and a format)")
    end = data.find(b"end_header", 0, MAX_HEADER)
    if end < 0:
        raise MeshportError("This PLY file is damaged (its header has no end_header)")
    start = end + len(b"end_header")
    if data[start:start + 2] == b"\r\n":
        start += 2
    elif data[start:start + 1] in (b"\n", b"\r"):
        start += 1
    fmt, elements = None, []
    for line in data[:end].decode("latin-1").splitlines()[1:]:
        words = line.split()
        if not words or words[0] in ("comment", "obj_info"):
            continue
        if words[0] == "format" and len(words) >= 2:
            fmt = words[1]
        elif words[0] == "element" and len(words) == 3:
            count = int(words[2])
            if count < 0:
                raise MeshportError("This PLY file is damaged (an element has a negative count)")
            elements.append(_Element(words[1], count))
        elif words[0] == "property" and elements:
            if len(words) == 5 and words[1] == "list" and words[2] in _TYPES and words[3] in _TYPES:
                elements[-1].props.append(_Property(words[4], _TYPES[words[3]], _TYPES[words[2]]))
            elif len(words) == 3 and words[1] in _TYPES:
                elements[-1].props.append(_Property(words[2], _TYPES[words[1]]))
            else:
                raise MeshportError(f"This PLY file is damaged (a property it can't read: {line.strip()[:60]})")
        else:
            raise MeshportError(f"This PLY file is damaged (a header line it can't read: {line.strip()[:60]})")
    if fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
        raise MeshportError(f"This PLY file has a format meshport doesn't know: {fmt}")
    return fmt, elements, start


# ---- the body: each element's columns ({name: values} for numbers, {name: (counts, values)} for lists)

def _binary(data: bytes, at: int, elements: list[_Element], fmt: str) -> dict:
    order = "<" if fmt == "binary_little_endian" else ">"
    out = {}
    for el in elements:
        if not el.props:
            continue
        if all(p.count is None for p in el.props):
            dt = np.dtype([(f"p{i}", order + p.kind) for i, p in enumerate(el.props)])
            if at + el.count * dt.itemsize > len(data):
                raise MeshportError(f"This PLY file is cut short (its {el.name} element needs "
                                    f"{el.count * dt.itemsize:,} bytes, it has {max(len(data) - at, 0):,})")
            rows = np.frombuffer(data, dt, el.count, at)
            at += el.count * dt.itemsize
            out[el.name] = {p.name: rows[f"p{i}"] for i, p in enumerate(el.props)}
        else:
            out[el.name], at = _binary_lists(data, at, el, order)
    return out


def _row_type(el: _Element, order: str, counts: list[int]) -> np.dtype:
    fields, k = [], 0
    for i, p in enumerate(el.props):
        if p.count is None:
            fields.append((f"p{i}", order + p.kind))
        else:
            fields.append((f"n{i}", order + p.count))
            if counts[k]:
                fields.append((f"p{i}", order + p.kind, (counts[k],)))
            k += 1
    return np.dtype(fields)


def _first_counts(data: bytes, at: int, el: _Element, order: str) -> list[int]:
    """The list counts of the row starting at at, read one property at a time."""
    counts = []
    for p in el.props:
        if p.count is None:
            at += np.dtype(p.kind).itemsize
            continue
        size = np.dtype(p.count).itemsize
        if at + size > len(data):
            raise MeshportError("This PLY file is cut short (in the middle of a list)")
        n = int(np.frombuffer(data, order + p.count, 1, at)[0])
        if n < 0:
            raise MeshportError("This PLY file is damaged (a list has a negative count)")
        counts.append(n)
        at += size + n * np.dtype(p.kind).itemsize
    return counts


def _binary_lists(data: bytes, at: int, el: _Element, order: str) -> tuple[dict, int]:
    """Rows with lists: runs of rows whose lists are as long as the run's first row's are read as one
    block of fixed-size rows (all of a mesh's faces, usually), the rest a few at a time."""
    pieces, done, window = [], 0, 4096
    lists = [i for i, p in enumerate(el.props) if p.count is not None]
    while done < el.count:
        counts = _first_counts(data, at, el, order)
        dt = _row_type(el, order, counts)
        m = min(window, el.count - done, (len(data) - at) // dt.itemsize)
        if m <= 0:
            raise MeshportError(f"This PLY file is cut short (in its {el.name} element)")
        rows = np.frombuffer(data, dt, m, at)
        same = np.ones(m, bool)
        for k, i in enumerate(lists):
            same &= rows[f"n{i}"] == counts[k]
        take = m if same.all() else int(np.argmin(same))
        pieces.append((counts, rows[:take]))
        at += take * dt.itemsize
        done += take
        window = min(window * 2, 1 << 20) if take == m else max(64, take * 2)
    columns: dict = {}
    for i, p in enumerate(el.props):
        if p.count is None:
            columns[p.name] = np.concatenate([r[f"p{i}"] for _, r in pieces])
        else:
            k = lists.index(i)
            sizes = np.concatenate([np.full(len(r), c[k], np.int64) for c, r in pieces])
            values = np.concatenate([r[f"p{i}"].reshape(-1) if c[k] else np.zeros(0, p.kind) for c, r in pieces])
            columns[p.name] = (sizes, values)
    return columns, at


def number_lines(text: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Every whitespace-separated number of text as float64, and how many words each line has
    (lines counted by their "\\n"), a few megabytes at a time."""
    numbers, per_line, at = [], [], 0
    space = np.zeros(256, bool)
    space[[9, 10, 11, 12, 13, 32]] = True
    while at < len(text):
        cut = text.find(b"\n", at + _CHUNK)
        cut = len(text) if cut < 0 else cut + 1
        piece = text[at:cut]
        words = piece.split()
        try:
            numbers.append(np.array(words, dtype=object).astype(np.float64) if words else np.zeros(0))
        except ValueError:
            raise MeshportError("This file is damaged (a word in it that should be a number isn't one)") from None
        b = np.frombuffer(piece, np.uint8)
        blank = space[b]
        starts = np.flatnonzero(~blank & np.concatenate(([True], blank[:-1])))
        ends = np.flatnonzero(b == 10)
        lines = len(ends) + (1 if not len(ends) or ends[-1] != len(b) - 1 else 0)
        per_line.append(np.bincount(np.searchsorted(ends, starts), minlength=lines)[:lines])
        at = cut
    if not numbers:
        return np.zeros(0), np.zeros(0, np.int64)
    return np.concatenate(numbers), np.concatenate(per_line)


def _typed(values: np.ndarray, kind: str) -> np.ndarray:
    """Numbers of a text file as the type their property names: a float property's are 32-bit
    floats, as they are in a binary file (so both read the same), a whole number's whole numbers."""
    dt = np.dtype(kind)
    if dt.kind == "f":
        return values.astype(dt)
    info = np.iinfo(dt)
    if len(values) and ((values != np.round(values)).any() or values.min() < info.min or values.max() > info.max):
        raise MeshportError(f"This PLY file is damaged (a {dt.name} property has a number that isn't one)")
    return values.astype(dt)


def _ascii(data: bytes, at: int, elements: list[_Element]) -> dict:
    numbers, per_line = number_lines(data[at:])
    if not np.isfinite(numbers).all():
        raise MeshportError("This PLY file is damaged (a number in it isn't a real number)")
    words = per_line[per_line > 0]
    first = np.concatenate(([0], np.cumsum(words)[:-1])).astype(np.int64)
    out, line = {}, 0
    for el in elements:
        if line + el.count > len(words):
            raise MeshportError(f"This PLY file is cut short (its {el.name} element has {len(words) - line:,} of "
                                f"its {el.count:,} lines)")
        pos = first[line:line + el.count].copy()
        end = pos + words[line:line + el.count]
        line += el.count
        columns = {}
        for p in el.props:
            if pos.size and pos.max() >= len(numbers):
                raise MeshportError(f"This PLY file is damaged (a line of its {el.name} element is too short)")
            if p.count is None:
                columns[p.name] = _typed(numbers[pos], p.kind)
                pos = pos + 1
            else:
                sizes = numbers[pos]
                if (sizes < 0).any() or (sizes != np.round(sizes)).any():
                    raise MeshportError("This PLY file is damaged (a list's count isn't a whole number)")
                sizes = sizes.astype(np.int64)
                if ((pos + 1 + sizes) > end).any():
                    raise MeshportError(f"This PLY file is damaged (a list runs past its line in its {el.name} element)")
                take = np.repeat(pos + 1 - np.concatenate(([0], np.cumsum(sizes)[:-1])), sizes) + np.arange(int(sizes.sum()))
                columns[p.name] = (sizes, _typed(numbers[take], p.kind))
                pos = pos + 1 + sizes
        if (pos != end).any():
            raise MeshportError(f"This PLY file is damaged (a line of its {el.name} element has more or fewer numbers "
                                "than its properties)")
        out[el.name] = columns
    return out


# ---- columns -> mesh

def _scalar(columns: dict, name: str) -> np.ndarray | None:
    v = columns.get(name)
    return None if v is None or isinstance(v, tuple) else v


def _colour(columns: dict, names) -> np.ndarray | None:
    """(N, 4) linear RGBA from colour columns (8 or 16-bit whole numbers, or 0 to 1), or None."""
    for rgb in names:
        cols = [_scalar(columns, n) for n in rgb]
        if all(c is not None for c in cols[:3]):
            break
    else:
        return None
    out = np.ones((len(cols[0]), 4))
    for k, c in enumerate(cols):
        if c is None:
            continue
        kind = c.dtype
        top = 255.0 if kind.kind in "iu" and kind.itemsize == 1 else 65535.0 if kind.kind in "iu" else 1.0
        if kind.kind == "f" and len(c) and np.nanmax(c) > 1.0:  # whole numbers in an ascii file, or floats out of 255
            top = 255.0 if np.nanmax(c) <= 255.0 else 65535.0
        out[:, k] = np.clip(c.astype(np.float64) / top, 0.0, 1.0)
    out[:, :3] = np.where(out[:, :3] <= 0.04045, out[:, :3] / 12.92, ((out[:, :3] + 0.055) / 1.055) ** 2.4)
    return out


_COLOURS = (("red", "green", "blue", "alpha"), ("r", "g", "b", "a"),
            ("diffuse_red", "diffuse_green", "diffuse_blue", "diffuse_alpha"))


def _node(rows: dict) -> Node:
    vertex = rows.get("vertex")
    if vertex is None or any(_scalar(vertex, k) is None for k in "xyz"):
        raise MeshportError("This PLY file has no points (no vertex element with x, y and z)")
    positions = np.stack([_scalar(vertex, k).astype(np.float64) for k in "xyz"], 1)
    if not np.isfinite(positions).all():
        raise MeshportError("This PLY file is damaged (a point isn't a real number)")
    colours = _colour(vertex, _COLOURS)
    face = rows.get("face", {})
    lists = face.get("vertex_indices") or face.get("vertex_index")
    if not isinstance(lists, tuple) or not len(lists[0]):
        mesh = Mesh("points", positions, np.zeros(0, np.int64), np.zeros(0, np.int64), point_colors=colours)
        return Node("points", mesh=mesh)
    sizes, flat = lists
    if flat.dtype.kind == "f" and (flat != np.round(flat)).any():
        raise MeshportError("This PLY file is damaged (a face's corner isn't a whole number)")
    corners = flat.astype(np.int64)
    if len(corners) and (corners.min() < 0 or corners.max() >= len(positions)):
        raise MeshportError("This PLY file is damaged (a face uses a point it doesn't have)")
    keep = sizes >= 3  # two corners or fewer: an edge or a point, not a face
    corner_keep = np.repeat(keep, sizes)
    mesh = Mesh("mesh", positions, sizes[keep].astype(np.int64), corners[corner_keep])
    if not len(mesh.face_sizes):
        raise MeshportError("This PLY file has no faces of three corners or more")
    if all(_scalar(vertex, k) is not None for k in ("nx", "ny", "nz")):
        normals = np.stack([_scalar(vertex, k).astype(np.float64) for k in ("nx", "ny", "nz")], 1)[mesh.corners]
        if np.isfinite(normals).all():
            mesh.normals = normals
    for u, v in _UV_NAMES:
        if _scalar(vertex, u) is not None and _scalar(vertex, v) is not None:
            mesh.uvs = [np.stack([_scalar(vertex, u), _scalar(vertex, v)], 1).astype(np.float64)[mesh.corners]]
            break
    texcoord = face.get("texcoord")
    if isinstance(texcoord, tuple) and (texcoord[0] == 2 * sizes).all():  # two numbers a corner
        mesh.uvs = [texcoord[1].astype(np.float64).reshape(-1, 2)[corner_keep]]
    face_colours = _colour(face, _COLOURS)
    if face_colours is not None:
        mesh.colors = np.repeat(face_colours[keep], mesh.face_sizes, axis=0)
    elif colours is not None:
        mesh.colors = colours[mesh.corners]
    for a in [mesh.normals, *mesh.uvs]:
        if a is not None and not np.isfinite(a).all():
            raise MeshportError("This PLY file is damaged (a normal or texture coordinate isn't a real number)")
    mesh.validate()
    return Node("mesh", mesh=mesh)


# ============================================================================ writing


def merged(scene: Scene, what: str) -> dict:
    """Every mesh in world space as one: points, face sizes, corners, and per corner its normal, UV
    and colour (its own times its material's) where any mesh has them; points of point clouds
    come along with their colours. Mirrored meshes are turned to face out. Polygons stay polygons
    where every face has as many corners (all triangles, or all quads); faces of mixed sizes are
    made into triangles, since many readers (trimesh's among them) take only lists of one length."""
    from .obj import _reversed_corners
    scene = scene.deformed()
    parts = [(n, w) for n, w in scene.walk() if n.mesh is not None and len(n.mesh.positions)]
    if not parts:
        raise MeshportError(f"There is no mesh in this scene to write as {what}")
    plain = Material("default").base_color
    coloured = any(n.mesh.colors is not None or n.mesh.point_colors is not None or n.materials for n, _ in parts)
    has_n = all(n.mesh.normals is not None for n, _ in parts if len(n.mesh.face_sizes))
    has_uv = all(n.mesh.uvs for n, _ in parts if len(n.mesh.face_sizes)) and any(len(n.mesh.face_sizes) for n, _ in parts)
    kinds = {int(k) for n, _ in parts for k in np.unique(n.mesh.face_sizes)}
    split = len(kinds) > 1
    points, sizes, corners, normals, uvs, colours, point_colours = [], [], [], [], [], [], []
    offset = 0
    for node, world in parts:
        m = node.mesh
        p = m.positions @ world[:3, :3].T + world[:3, 3] if not np.array_equal(world, np.eye(4)) else m.positions
        points.append(p)
        point_colours.append(m.point_colors if m.point_colors is not None else np.tile(plain, (len(p), 1)))
        if not len(m.face_sizes):
            offset += len(p)
            continue
        mirrored = np.linalg.det(world[:3, :3]) < 0
        if split:  # each corner of each triangle, by the polygon corner it is
            tri = m.triangles()
            order = (tri[:, ::-1] if mirrored else tri).ravel()
            face_sizes = np.full(len(tri), 3, np.int64)
            face_of = m.triangle_faces()
        else:
            order = _reversed_corners(m.face_sizes, m.face_starts) if mirrored else np.arange(len(m.corners))
            face_sizes, face_of = m.face_sizes, np.arange(len(m.face_sizes))
        sizes.append(face_sizes)
        corners.append(m.corners[order] + offset)
        offset += len(p)
        if has_n:
            from .geometry import transform_normals
            normals.append(transform_normals(world, m.normals)[order])
        if has_uv:
            uvs.append(m.uvs[0][order])
        if coloured:
            c = m.colors[order] if m.colors is not None else np.ones((len(order), 4))
            if node.materials:
                slot = m.face_materials[face_of] if m.face_materials is not None else np.zeros(len(face_of), np.int64)
                base = np.array([x.base_color for x in node.materials])[np.minimum(slot, len(node.materials) - 1)]
            else:
                # the default grey is for a mesh with no colour at all: its own colours stay as they are
                base = np.tile(plain if m.colors is None else np.ones(4), (len(face_of), 1))
            colours.append(c * np.repeat(base, face_sizes, axis=0))
    out = {"points": np.concatenate(points), "sizes": np.concatenate(sizes) if sizes else np.zeros(0, np.int64),
           "corners": np.concatenate(corners) if corners else np.zeros(0, np.int64),
           "normals": np.concatenate(normals) if has_n and normals else None,
           "uvs": np.concatenate(uvs) if has_uv and uvs else None,
           "colours": np.concatenate(colours) if coloured and colours else None,
           "point_colours": np.concatenate(point_colours) if coloured else None}
    return out


def srgb8(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    rgb = np.where(c[:, :3] <= 0.0031308, c[:, :3] * 12.92, 1.055 * c[:, :3] ** (1 / 2.4) - 0.055)
    return np.round(np.hstack([rgb, c[:, 3:4]]) * 255).astype(np.uint8)


def split_points(m: dict, per_face_colours: bool) -> tuple[np.ndarray, np.ndarray, dict]:
    """(points, corners, per-point attributes): a point written once for each different set of
    attributes its corners have (corner attributes are per point in PLY and OFF)."""
    attrs = {}
    keys = [m["corners"][:, None].astype(np.float64)]
    if m["normals"] is not None:
        attrs["normals"] = m["normals"].astype(np.float32)
        keys.append(attrs["normals"].astype(np.float64))
    if m["uvs"] is not None:
        attrs["uvs"] = m["uvs"].astype(np.float32)
        keys.append(attrs["uvs"].astype(np.float64))
    if m["colours"] is not None and not per_face_colours:
        attrs["colours"] = srgb8(m["colours"])
        keys.append(attrs["colours"].astype(np.float64))
    if len(keys) == 1:
        return m["points"], m["corners"], {}
    first, index = unique_rows(np.hstack(keys) + 0.0)
    points = m["points"][m["corners"][first]]
    attrs = {k: v[first] for k, v in attrs.items()}
    used = np.zeros(len(m["points"]), bool)
    used[m["corners"]] = True
    alone = np.flatnonzero(~used)  # points no face uses (a cloud's among them) come along at the end
    if len(alone):
        points = np.vstack([points, m["points"][alone]])
        for k, v in attrs.items():
            more = srgb8(m["point_colours"][alone]) if k == "colours" else np.zeros((len(alone), v.shape[1]), v.dtype)
            attrs[k] = np.vstack([v, more])
    return points, index.astype(np.int64), attrs


def face_colours(m: dict) -> np.ndarray | None:
    """Each face's 8-bit colour, when every face's corners are one colour; else None."""
    if m["colours"] is None or not len(m["sizes"]):
        return None
    c = srgb8(m["colours"])
    starts = np.concatenate(([0], np.cumsum(m["sizes"])[:-1]))
    per = np.repeat(c[starts], m["sizes"], axis=0)
    return c[starts] if (per == c).all() else None


def write(scene: Scene) -> bytes:
    m = merged(scene, "PLY")
    faces = face_colours(m)
    points, corners, attrs = split_points(m, faces is not None)
    if not len(m["sizes"]) and m["point_colours"] is not None:
        attrs = {"colours": srgb8(m["point_colours"])}
    exact = (points.astype(np.float32).astype(np.float64) == points).all()
    vt = [("x", "<f4" if exact else "<f8"), ("y", "<f4" if exact else "<f8"), ("z", "<f4" if exact else "<f8")]
    head = ["ply", "format binary_little_endian 1.0", "comment meshport", f"element vertex {len(points)}"]
    head += [f"property {'float' if exact else 'double'} {k}" for k in "xyz"]
    if "normals" in attrs:
        vt += [("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
        head += ["property float nx", "property float ny", "property float nz"]
    if "uvs" in attrs:
        vt += [("s", "<f4"), ("t", "<f4")]
        head += ["property float s", "property float t"]
    if "colours" in attrs:
        vt += [("red", "u1"), ("green", "u1"), ("blue", "u1"), ("alpha", "u1")]
        head += [f"property uchar {k}" for k in ("red", "green", "blue", "alpha")]
    rows = np.zeros(len(points), vt)
    for k, axis in enumerate("xyz"):
        rows[axis] = points[:, k]
    if "normals" in attrs:
        for k, axis in enumerate(("nx", "ny", "nz")):
            rows[axis] = attrs["normals"][:, k]
    if "uvs" in attrs:
        rows["s"], rows["t"] = attrs["uvs"][:, 0], attrs["uvs"][:, 1]
    if "colours" in attrs:
        for k, axis in enumerate(("red", "green", "blue", "alpha")):
            rows[axis] = attrs["colours"][:, k]
    sizes = m["sizes"]
    body = [rows.tobytes()]
    if len(sizes):
        count = "uchar" if sizes.max() < 256 else "int"
        head += [f"element face {len(sizes)}", f"property list {count} int vertex_indices"]
        if faces is not None:
            head += [f"property uchar {k}" for k in ("red", "green", "blue", "alpha")]
        body.append(_faces(sizes, corners, count, faces))
    head.append("end_header")
    return ("\n".join(head) + "\n").encode("ascii") + b"".join(body)


def _faces(sizes: np.ndarray, corners: np.ndarray, count: str, colours: np.ndarray | None) -> bytes:
    """The face element's rows: runs of faces of one size packed as one block each."""
    out = []
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    change = np.flatnonzero(np.diff(sizes)) + 1
    for lo, hi in zip(np.concatenate(([0], change)), np.concatenate((change, [len(sizes)]))):
        n = int(sizes[lo])
        fields = [("n", "u1" if count == "uchar" else "<i4"), ("v", "<i4", (n,))]
        if colours is not None:
            fields.append(("c", "u1", (4,)))
        rows = np.zeros(hi - lo, fields)
        rows["n"] = n
        rows["v"] = corners[starts[lo]:starts[lo] + (hi - lo) * n].reshape(-1, n)
        if colours is not None:
            rows["c"] = colours[lo:hi]
        out.append(rows.tobytes())
    return b"".join(out)

