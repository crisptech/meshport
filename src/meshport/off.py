"""OFF (the Object File Format of Geomview and the Princeton shape benchmark), read and written.

An OFF file is text: a keyword ("OFF", or with prefixes for what each point has: "ST" texture
coordinates, "C" a colour, "N" a normal), the counts of points, faces and edges, then a line a
point ("x y z", then its normal, colour and texture coordinates where the keyword says so) and a
line a face (the number of its corners, their points counted from 0, then maybe a colour). A
"#" starts a comment, to the end of its line. Colours are 0 to 1, or whole numbers out of 255
(as MeshLab writes them), sRGB.

Reading: one mesh, polygons kept as polygons; a file without faces is a cloud of points. OFF has
no unit or up direction: a unit is a meter and Y is up, as for OBJ and PLY. The binary form and
the 4-dimensional and n-dimensional kinds (4OFF, nOFF) are refused by name.

Writing: every mesh where the scene places it, as one mesh, mirrored ones turned to face out;
numbers with every digit they need to be read back the same; a colour a face (or a point, COFF,
where a face's corners differ) where the scene has colours.
"""

from __future__ import annotations

import os
import re

import numpy as np

from .ply import face_colours, merged, number_lines, split_points, srgb8
from .scene import DAMAGED, Mesh, MeshportError, Node, Scene

_KEYWORD = re.compile(rb"\s*(ST)?(C)?(N)?(4)?(n)?OFF(?=\s|$)")
_POINT = "%r %r %r\n"


def detect(data: bytes) -> bool:
    head = re.sub(rb"#[^\n]*", b"", data[:1024].lstrip(b"\xef\xbb\xbf"))
    return _KEYWORD.match(head) is not None


def read(data: bytes, base_dir: str | os.PathLike | None = None) -> Scene:
    try:
        return Scene([_read(bytes(data))])
    except DAMAGED as e:
        if isinstance(e, MemoryError):
            raise MeshportError("This OFF file is too big to read in the memory there is") from None
        raise MeshportError(f"This OFF file is damaged ({type(e).__name__}: {e})") from None


def _linear(c: np.ndarray) -> np.ndarray:
    """Colour columns (0 to 1, or out of 255 where any is over 1) -> linear RGBA."""
    c = c.astype(np.float64)
    if len(c) and c.max() > 1.0:
        c = c / 255.0
    out = np.ones((len(c), 4))
    out[:, :c.shape[1]] = np.clip(c[:, :4], 0.0, 1.0)
    out[:, :3] = np.where(out[:, :3] <= 0.04045, out[:, :3] / 12.92, ((out[:, :3] + 0.055) / 1.055) ** 2.4)
    return out


def _read(data: bytes) -> Node:
    text = data.lstrip(b"\xef\xbb\xbf")
    if b"#" in text:
        text = re.sub(rb"#[^\n]*", b"", text)
    m = _KEYWORD.match(text)
    if m is None:
        raise MeshportError("This isn't an OFF file (it doesn't start with OFF, COFF, NOFF or the like)")
    st, colour, normal, four, n_dim = m.groups()
    if four or n_dim:
        raise MeshportError("This OFF file has points of four or more dimensions, which meshport doesn't read")
    rest = text[m.end():]
    if rest.lstrip()[:6].upper() == b"BINARY":
        raise MeshportError("This OFF file is the binary kind, which meshport doesn't read")
    numbers, per_line = number_lines(rest)
    if not np.isfinite(numbers).all():
        raise MeshportError("This OFF file is damaged (a number in it isn't a real number)")
    words = per_line[per_line > 0]
    if not len(words) or words[0] < 2:
        raise MeshportError("This OFF file is damaged (it doesn't say how many points and faces it has)")
    first = np.concatenate(([0], np.cumsum(words)[:-1])).astype(np.int64)
    nv, nf = numbers[0], numbers[1]
    if nv != int(nv) or nf != int(nf) or nv < 0 or nf < 0:
        raise MeshportError("This OFF file is damaged (its counts aren't whole numbers)")
    nv, nf = int(nv), int(nf)
    if 1 + nv + nf > len(words):
        raise MeshportError(f"This OFF file is cut short (it says {nv:,} points and {nf:,} faces, it has "
                            f"{max(len(words) - 1, 0):,} lines of them)")
    # the points: x y z, then a normal (N), a colour of 3 or 4 (C), texture coordinates (ST)
    width = words[1:1 + nv]
    fixed = 3 + (3 if normal else 0) + (2 if st else 0)
    if nv and (width.min() != width.max() or width[0] < fixed or (width[0] - fixed) not in ((3, 4) if colour else (0,))):
        raise MeshportError("This OFF file is damaged (its point lines don't all have the numbers its keyword says)")
    w = int(width[0]) if nv else fixed
    table = numbers[first[1]:first[1] + nv * w].reshape(nv, w) if nv else np.zeros((0, w))
    positions = np.ascontiguousarray(table[:, :3])
    col = 3 + (3 if normal else 0)
    point_colours = _linear(table[:, col:col + w - fixed]) if colour else None
    if not nf:
        return Node("points", mesh=Mesh("points", positions, np.zeros(0, np.int64), np.zeros(0, np.int64),
                                        point_colors=point_colours))
    # the faces: n, its n corners, then nothing, a colour map index (left out) or a colour of 3 or 4
    lines = slice(1 + nv, 1 + nv + nf)
    starts, counts = first[lines], words[lines]
    sizes = numbers[starts]
    if (sizes != np.round(sizes)).any() or (sizes < 0).any():
        raise MeshportError("This OFF file is damaged (a face's count isn't a whole number)")
    sizes = sizes.astype(np.int64)
    extra = counts - 1 - sizes
    if (extra < 0).any() or not np.isin(extra, (0, 1, 3, 4)).all():
        raise MeshportError("This OFF file is damaged (a face line has more or fewer numbers than its count says)")
    take = np.repeat(starts + 1 - np.concatenate(([0], np.cumsum(sizes)[:-1])), sizes) + np.arange(int(sizes.sum()))
    corners = numbers[take]
    if (corners != np.round(corners)).any() or len(corners) and (corners.min() < 0 or corners.max() >= nv):
        raise MeshportError("This OFF file is damaged (a face uses a point it doesn't have)")
    corners = corners.astype(np.int64)
    keep = sizes >= 3
    corner_keep = np.repeat(keep, sizes)
    mesh = Mesh("mesh", positions, sizes[keep], corners[corner_keep])
    if not len(mesh.face_sizes):
        raise MeshportError("This OFF file has no faces of three corners or more")
    if normal:
        mesh.normals = table[:, 3:6][mesh.corners]
    if st:
        mesh.uvs = [table[:, w - 2:w][mesh.corners]]
    coloured = (extra >= 3) & keep
    if coloured.any():
        rgba = np.ones((len(sizes), 4))
        for k in (3, 4):
            rows = np.flatnonzero((extra == k) & keep)
            if len(rows):
                at = starts[rows] + 1 + sizes[rows]
                rgba[rows] = _linear(numbers[at[:, None] + np.arange(k)])
        if point_colours is not None:  # faces without their own colour take their points'
            corner = point_colours[mesh.corners]
            own = np.repeat(coloured[keep], mesh.face_sizes)
            corner[own] = np.repeat(rgba[keep], mesh.face_sizes, axis=0)[own]
            mesh.colors = corner
        else:
            mesh.colors = np.repeat(np.where(coloured[:, None], rgba, 1.0)[keep], mesh.face_sizes, axis=0)
    elif point_colours is not None:
        mesh.colors = point_colours[mesh.corners]
    mesh.validate()
    return Node("mesh", mesh=mesh)


# ============================================================================ writing


def write(scene: Scene) -> bytes:
    m = merged(scene, "OFF")
    m["normals"] = m["uvs"] = None  # OFF writers and readers rarely agree on these: left out
    faces = face_colours(m)
    points, corners, attrs = split_points(m, faces is not None)
    if not len(m["sizes"]) and m["point_colours"] is not None:
        attrs = {"colours": srgb8(m["point_colours"])}
    per_point = "colours" in attrs
    out = [f"{'COFF' if per_point else 'OFF'}\n# meshport\n{len(points)} {len(m['sizes'])} 0\n"]
    if per_point:
        rows = np.hstack([points, attrs["colours"]]).tolist()
        out.append(((_POINT[:-1] + " %d %d %d %d\n") * len(rows)) % tuple(v for r in rows for v in r))
    else:
        out.append((_POINT * len(points)) % tuple(points.ravel().tolist()))
    sizes = m["sizes"]
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1])) if len(sizes) else sizes
    lines = []
    change = np.flatnonzero(np.diff(sizes)) + 1 if len(sizes) else np.zeros(0, np.int64)
    for lo, hi in zip(np.concatenate(([0], change)), np.concatenate((change, [len(sizes)]))):
        if hi <= lo:
            continue
        n = int(sizes[lo])
        block = corners[starts[lo]:starts[lo] + (hi - lo) * n].reshape(-1, n)
        if faces is not None:
            block = np.hstack([block, faces[lo:hi].astype(np.int64)])
        row = f"{n}" + " %d" * block.shape[1] + "\n"
        lines.append((row * len(block)) % tuple(block.ravel().tolist()))
    out += lines
    return "".join(out).encode("ascii")
