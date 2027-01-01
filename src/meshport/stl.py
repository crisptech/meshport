"""STL, read and written: loose triangles, as 3D printing and CAD programs exchange them.

STL has no units and no up direction of its own; 3D printing reads it as millimetres with Z up,
so that is what is read and written (the scene's meters and Y up, converted).

Reading: a binary file is an 80-byte header, a count of triangles and 50 bytes a triangle (a
normal, three corners as 32-bit floats, two bytes of attributes). Text files start with
"solid", but so do the headers of some binary files, so a file is binary when its size is the
size that count gives, whatever its header says. A text file is "solid name", then facets of
"facet normal", "outer loop", three "vertex x y z" lines, "endloop", "endfacet", then "endsolid":
each solid becomes a node of its own, named after it. Corners at the same place (to the last bit)
become one point, so the mesh is joined where the file's triangles meet. The normals in the file
are left out: the winding says which way each triangle faces. Colours kept in the two attribute
bytes are read as the two known conventions write them (below); other attribute bytes are left
alone.

Writing: the triangles of every mesh where the scene places them, as binary STL, skins and blend
shapes applied as they stand. Triangles keep their winding: the normal of each is worked out from
its corners. When a mesh has corner colours, write their mean per triangle as VisCAM RGB.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np

from .geometry import unique_rows
from .scene import DAMAGED, Mesh, MeshportError, Node, Scene

_RECORD = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("extra", "<u2")])
_STEP = 1 << 14  # triangles worked on at once
_CHUNK = 1 << 24  # bytes of a text file worked on at once
_LAYOUT = ((0, b"facet"), (1, b"normal"), (5, b"outer"), (6, b"loop"), (7, b"vertex"), (11, b"vertex"),
           (15, b"vertex"), (19, b"endloop"), (20, b"endfacet"))  # a facet's words, by place
_CORNERS = (8, 9, 10, 12, 13, 14, 16, 17, 18)  # the places of its corners' numbers

# ============================================================================ reading


def detect(data: bytes) -> bool:
    """Whether data is an STL file: binary by its size, or text starting "solid" with a facet."""
    if len(data) >= 84 and 84 + 50 * int.from_bytes(data[80:84], "little") == len(data):
        return True
    head = data[:1024].lstrip().lower()
    return head.startswith(b"solid") and (b"facet" in head or b"endsolid" in head)


def read(data: bytes, base_dir: str | os.PathLike | None = None) -> Scene:
    """Parse STL bytes (binary or text) into a Scene in meters, Y up."""
    data = bytes(data)
    try:
        count = int.from_bytes(data[80:84], "little") if len(data) >= 84 else -1
        if count >= 0 and 84 + 50 * count == len(data):
            return _binary(data, count)
        text = data[:1024].lstrip().lower().startswith(b"solid")
        if text:
            scene = _text(data)
            if scene is not None:
                return scene
        if count > 0 and 84 + 50 * count < len(data):  # some programs pad binary files: the count says where they end
            return _binary(data, count)
        if text and b"facet" in data[:4096].lower():
            _refuse_text()
        if count >= 0 and 84 + 50 * count > len(data):
            raise MeshportError(f"This STL file is cut short: it says it holds {count:,} triangles, "
                                f"room for {max(len(data) - 84, 0) // 50:,}")
        raise MeshportError("This isn't an STL file (it's neither binary STL nor text starting with \"solid\")")
    except DAMAGED as e:
        raise MeshportError(f"This STL file is damaged ({type(e).__name__}: {e})") from None


def _binary(data: bytes, count: int) -> Scene:
    if not count:
        raise MeshportError("This STL file has no triangles")
    rows = np.frombuffer(data, _RECORD, count, 84)
    corners = rows["corners"].reshape(-1, 3)
    if not np.isfinite(corners).all():
        raise MeshportError("This STL file is damaged (a corner isn't a real number)")
    mesh = _mesh("mesh", corners)
    colors = _colors(data[:80], rows["extra"])
    if colors is not None:
        mesh.colors = np.repeat(colors, 3, axis=0)
    return Scene([Node(mesh.name, mesh=mesh)])


def _colors(header: bytes, extra: np.ndarray) -> np.ndarray | None:
    """Each triangle's colour (linear RGBA) from its attribute bytes, or None when the file has none.
    Materialise Magics writes "COLOR=" and four bytes (RGBA) in the header for the whole part; a
    triangle with bit 15 clear has its own colour, red in bits 0-4, green 5-9, blue 10-14. VisCAM
    and SolidView set bit 15 on a triangle that has a colour, with blue in bits 0-4 and red in
    10-14; the others are left white (they have none)."""
    at = header.find(b"COLOR=")
    if at >= 0 and at + 10 <= len(header):
        whole = np.frombuffer(header[at + 6:at + 10], np.uint8) / 255.0
        own = (extra & 0x8000) == 0
        rgb = np.stack([extra & 31, extra >> 5 & 31, extra >> 10 & 31], 1) / 31.0
        out = np.where(own[:, None], np.hstack([rgb, np.ones((len(extra), 1))]), whole)
    elif (extra & 0x8000).any():
        has = (extra & 0x8000) != 0
        rgb = np.stack([extra >> 10 & 31, extra >> 5 & 31, extra & 31], 1) / 31.0
        out = np.where(has[:, None], np.hstack([rgb, np.ones((len(extra), 1))]), 1.0)
    else:
        return None
    out[:, :3] = _linear(out[:, :3])
    return out


def _linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _text(data: bytes) -> Scene | None:
    """The solids of a text file, or None when it holds no facets (a binary file whose header
    starts with "solid" and whose size is off: the caller reads it as binary then)."""
    low = data if data[:1024].lstrip().startswith(b"solid") else data.lower()  # keywords in capitals: rare
    roots, at = [], 0
    while True:
        start = low.find(b"solid", at)
        if start < 0:
            break
        line_end = low.find(b"\n", start)
        line_end = len(low) if line_end < 0 else line_end
        end = low.find(b"endsolid", line_end)
        stop = len(low) if end < 0 else end
        name = data[start + 5:line_end].strip().decode("utf-8", "replace") or "mesh"
        corners = _facets(low[line_end:stop])
        if corners is None:
            return None if not roots else _refuse_text()
        if len(corners):
            roots.append(Node(name, mesh=_mesh(name, corners)))
        if end < 0:
            break
        at = low.find(b"\n", end)
        if at < 0:
            break
    if not roots:
        if b"facet" in low:
            _refuse_text()
        if b"endsolid" in low:
            raise MeshportError("This STL file has no triangles")
        return None  # no text STL at all: a binary file's header
    return Scene(roots)


def _refuse_text():
    raise MeshportError("This STL file is damaged (its text isn't facets of three corners)")


def _facets(body: bytes) -> np.ndarray | None:
    """(3T, 3) float64 corners of the facets in one solid's text, or None when it isn't facets."""
    out, at = [], 0
    while at < len(body):
        cut = body.find(b"endfacet", at + _CHUNK)
        cut = len(body) if cut < 0 else cut + 8
        corners = _fast_facets(body[at:cut])
        if corners is None:
            low = body[at:cut].lower()
            corners = _fast_facets(low)
            if corners is None:
                corners = _slow_facets(low)
                if corners is None:
                    return None
        out.append(corners)
        at = cut
    if not out:
        return np.zeros((0, 3))
    corners = np.concatenate(out)
    if not np.isfinite(corners).all():
        raise MeshportError("This STL file is damaged (a corner isn't a real number)")
    return corners


def _fast_facets(text: bytes) -> np.ndarray | None:
    """Facets written the usual way, 21 words each ("facet normal" and its three numbers, "outer
    loop", three times "vertex" and its three, "endloop", "endfacet"): every facet's words checked
    at once, and only the corners' numbers read."""
    words = text.split()
    facets = len(words) // 21
    if not facets or facets * 21 != len(words):
        return None
    for k, word in _LAYOUT:
        if words[k::21].count(word) != facets:
            return None
    try:
        numbers = np.array([words[k::21] for k in _CORNERS], dtype=object).astype(np.float64)
    except ValueError:
        return None
    return np.ascontiguousarray(numbers.T).reshape(-1, 3)


def _slow_facets(text: bytes) -> np.ndarray | None:
    """Facets one word at a time: for files spaced or broken over lines unusually. A facet of
    more than three corners is cut into a fan of triangles."""
    words = text.split()
    corners, i, n = [], 0, len(words)
    while i < n:
        if words[i] == b"endsolid":  # its end, in capitals where the start was not
            break
        if words[i] != b"facet" or i + 7 > n or words[i + 1] != b"normal" or words[i + 5] != b"outer" \
                or words[i + 6] != b"loop":
            return None
        i += 7
        loop = []
        while i < n and words[i] == b"vertex":
            loop.append(words[i + 1:i + 4])
            i += 4
        if len(loop) < 3 or words[i:i + 2] != [b"endloop", b"endfacet"]:
            return None
        i += 2
        for k in range(1, len(loop) - 1):
            corners += [loop[0], loop[k], loop[k + 1]]
    try:
        return np.array(corners, dtype=object).astype(np.float64).reshape(-1, 3)
    except ValueError:
        return None


def _mesh(name: str, corners: np.ndarray) -> Mesh:
    """A mesh of triangles from their corners in millimetres with Z up: corners at the same place
    are one point, and the points are in meters with Y up, in the order the file first has them."""
    first, index = _weld(corners)
    points = corners[first].astype(np.float64)
    positions = np.stack([points[:, 0], points[:, 2], -points[:, 1]], axis=-1) / 1000.0
    return Mesh(name, positions, np.full(len(corners) // 3, 3, np.int64), index.astype(np.int64))


def _weld(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(index of each distinct corner's first appearance, corner -> distinct number), numbered in
    order of first appearance, as geometry.unique_rows gives, -0.0 and 0.0 counted as the same.
    Sorting 64-bit hashes of the rows is several times faster than sorting the rows themselves;
    rows that share a hash are checked to be the same, and if any are not, the rows are sorted."""
    rows = np.ascontiguousarray(corners) + 0.0  # -0.0 -> 0.0
    if not len(rows):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    bits = rows.view(np.uint32 if rows.dtype == np.float32 else np.uint64).reshape(len(rows), -1).astype(np.uint64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the hash wraps around on purpose
        key = bits[:, 0] * np.uint64(0x9E3779B97F4A7C15)
        for k in range(1, bits.shape[1]):
            key = (key ^ (key >> np.uint64(29))) * np.uint64(0xBF58476D1CE4E5B9) + bits[:, k] * np.uint64(0x94D049BB133111EB)
    del bits
    order = np.argsort(key)
    sorted_key = key[order]
    del key
    mark = np.empty(len(order), bool)  # where a run of equal hashes starts
    mark[0] = True
    np.not_equal(sorted_key[1:], sorted_key[:-1], out=mark[1:])
    del sorted_key
    in_order = rows[order]
    if not (mark[1:] | (in_order[1:] == in_order[:-1]).all(axis=1)).all():
        return unique_rows(rows)  # two different corners with one hash: sort the rows themselves
    del in_order
    starts = np.flatnonzero(mark)
    group = np.cumsum(mark) - 1
    first = np.minimum.reduceat(order, starts)
    rank = np.empty(len(first), np.int64)
    by_first = np.argsort(first)
    rank[by_first] = np.arange(len(first))
    index = np.empty(len(order), np.int64)
    index[order] = rank[group]
    return first[by_first], index


def _parts(scene: Scene) -> tuple[list, int]:
    """(each mesh as (its points where the scene places them, in millimetres with Z up; triangles; colours;
    triangle corner indices for polygons), how many triangles in all). Skins and blend shapes
    are applied where they stand: STL holds neither."""
    scene = scene.deformed()
    parts = []
    for node, world in scene.walk():
        mesh = node.mesh
        if mesh is None or not len(mesh.face_sizes):
            continue
        indices = None
        if (mesh.face_sizes == 3).all():
            tri = mesh.corners.reshape(-1, 3)
        else:
            indices = mesh.triangles()
            tri = mesh.corners[indices]
        if np.linalg.det(world[:3, :3]) < 0:  # mirrored: keep the outside outside
            tri = tri[:, ::-1]
        points = mesh.positions @ world[:3, :3].T + world[:3, 3]
        points = np.stack([points[:, 0], -points[:, 2], points[:, 1]], axis=-1) * 1000.0  # Y up, meters -> Z up, millimetres
        parts.append((points, tri, mesh.colors, indices if mesh.colors is not None else None))
    if not parts:
        raise MeshportError("There is no mesh in this scene to write as STL")
    count = sum(len(tri) for _, tri, _, _ in parts)
    if count > 0xFFFFFFFF:
        raise MeshportError("Too many triangles for an STL file")
    return parts, count


def _blocks(parts):
    for points, tri, colors, indices in parts:
        for lo in range(0, len(tri), _STEP):
            block = slice(lo, lo + _STEP)
            rgb = None
            if colors is not None:
                # Colours belong to corners, so two faces that share a point can still differ.
                corners = colors.reshape(-1, 3, 4)[block] if indices is None else colors[indices[block]]
                rgb = corners[:, :, :3].mean(axis=1).clip(0, 1)
            yield points[tri[block]], rgb


def _fill(rows: np.ndarray, corners: np.ndarray, rgb: np.ndarray | None) -> None:
    rows["corners"] = corners
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    rows["normal"] = np.divide(normal, length, out=np.zeros_like(normal), where=length > 0)
    if rgb is not None:  # VisCAM: flag, then five bits per sRGB channel
        srgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
        r, g, b = np.rint(31 * srgb).astype(np.uint16).T
        rows["extra"] = 0x8000 | (r << 10) | (g << 5) | b


def write(scene: Scene) -> bytes:
    parts, count = _parts(scene)
    data = bytearray(84 + count * _RECORD.itemsize)
    data[:80] = b"meshport".ljust(80, b" ")
    data[80:84] = count.to_bytes(4, "little")
    out = np.frombuffer(data, _RECORD, offset=84)
    at = 0
    for corners, rgb in _blocks(parts):
        _fill(out[at:at + len(corners)], corners, rgb)
        at += len(corners)
    return bytes(data)


def write_file(scene: Scene, path: str | os.PathLike) -> list[Path]:
    """Write path (.stl) a part at a time, so the file is never held in memory. Returns [path]."""
    path = Path(path)
    parts, count = _parts(scene)
    with open(path, "wb") as f:
        f.write(b"meshport".ljust(80, b" ") + count.to_bytes(4, "little"))
        for corners, rgb in _blocks(parts):
            rows = np.zeros(len(corners), _RECORD)
            _fill(rows, corners, rgb)
            f.write(rows.tobytes())
    return [path]
