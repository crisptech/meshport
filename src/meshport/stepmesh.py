"""Triangles from the faces of a solid as STEP and BREP files store it (a boundary representation).

Every edge is cut into points once, and both faces that meet there use those same points, so the
mesh has no gaps. A face is laid out flat in its surface's own parameters (u, v): its edge
loops become outlines there, an outline with holes is cut into triangles, edges are swapped
until the triangles are well shaped, and triangles standing too far off the true surface are
split at points taken from the surface until none are left.

Laying a face out is where surfaces that close on themselves need care. Walking along a loop,
the parameters are carried on without jumps, so a loop that goes once around a cylinder ends
one period from where it began. Two such loops bound a band, one bounds a cap that ends in a
pole (the tip of a cone, the end of a sphere), and either is closed into an outline by a cut
whose points both of its sides share. A loop that reaches a pole gets the pole's line of
parameters added as an edge without length.
"""

from __future__ import annotations

import math

import numpy as np

from .blendcurve import _area, _inside
from .scene import Budget, MeshportError
from .stepgeom import MAX_EDGE_POINTS, TWO_PI, Quality, refine_params

MAX_ROUNDS = 80        # of cutting, for a face that is piling points into one place (see Mesher._refine)
NO_LENGTH = 1e-6       # of a face's width in its layout: an edge this short that is still too far off is such a pile
SLACK = 1.5            # how much rounder than the outline's own steps an edge inside a face may be
NEARBY = 0.1           # of an edge's length: a point this close to its middle is as good as on it
BEND = 0.05            # the sine of the least turn that makes a point of an outline a corner
MAX_OUTLINE = 40_000   # points around one face
CHUNK = 1 << 14        # edges measured in one go: more at once only takes more memory
FEW_FACES = 64         # up to this many, the edges' middles are placed on their surfaces half a CHUNK at a time:
                       # less room on a dense surface, and no time lost (each lot calls every face it holds)


class _Loop:
    __slots__ = ("gid", "parts", "uv", "wind", "xyz")

    def __init__(self, uv, gid, xyz, wind=(0, 0), parts=()):
        self.uv, self.gid, self.xyz, self.wind = uv, gid, xyz, wind
        self.parts = parts  # where each of its edges starts in uv, when it was laid out edge by edge


def _cross(o, a, b):
    return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (a[..., 1] - o[..., 1]) * (b[..., 0] - o[..., 0])


def _blocked(p, q, a, b, eps=1e-13) -> bool:
    """Whether the cut from p to q crosses any of the edges a -> b, or runs through one of their ends."""
    d1, d2 = _cross(p, q, a), _cross(p, q, b)
    d3, d4 = _cross(a, b, p), _cross(a, b, q)
    if ((d1 * d2 < 0) & (d3 * d4 < 0) & (np.abs(d1) > eps) & (np.abs(d2) > eps) & (np.abs(d3) > eps) & (np.abs(d4) > eps)).any():
        return True
    along = q - p
    for pt, d in ((a, d1), (b, d2)):  # an end of an edge lying on the cut, between its two ends
        t = (pt - p) @ along
        if ((np.abs(d) <= eps) & (t > eps) & (t < along @ along - eps)).any():
            return True
    return False


def _nearest_pairs(p: np.ndarray, a: np.ndarray, count: int) -> np.ndarray:
    """The count nearest pairs of a point of p and a point of a, nearest first, each as its place in
    the table of all pairs (row * len(a) + column): found a few rows at a time, the table itself is
    never held."""
    gaps, places = [], []
    rows = max(1, CHUNK // max(len(a), 1))
    for lo in range(0, len(p), rows):
        g = np.linalg.norm(p[lo:lo + rows, None, :] - a[None], axis=2).ravel()
        near = np.flatnonzero(g <= np.partition(g, count - 1)[count - 1]) if count < len(g) else np.arange(len(g))
        gaps.append(g[near])
        places.append(near + lo * len(a))
    gaps, places = np.concatenate(gaps), np.concatenate(places)
    return places[np.lexsort((places, gaps))[:count]]


def _overlaps(uv: np.ndarray, period: tuple, edges: list) -> bool:
    """Whether a loop that walks one of its edges both ways (a seam: the face is cut open there, all
    the way round) still reaches further round than one whole turn. Such a face would lie over itself;
    files have them where a hole sits on the seam and the walk along the seam runs the other way round
    than the surface does, and laid out as it runs the hole would be added to the face, not taken out."""
    both = any(len(a) == len(b) and len(a) > 1 and (a == b[::-1]).all() for i, a in enumerate(edges) for b in edges[i + 1:])
    return both and any(p and float(np.ptp(uv[:, c])) > p * (1 + 1e-6) for c, p in enumerate(period))


def _join_holes(pts: np.ndarray, ring: list, holes: list) -> list:
    """The counter-clockwise ring with every (clockwise) hole joined in by a cut there and back, from
    a point of the hole to a point of the ring that it can see past everything else."""
    left = sorted(holes, key=lambda h: -pts[h, 0].max())
    stuck = 0
    while left:
        hole = left.pop(0)
        r = np.array(ring)
        h = np.array(hole)
        a, b = pts[r], pts[np.roll(r, -1)]
        others = [np.array(o) for o in left] + [h]
        ea = np.concatenate([a] + [pts[o] for o in others])
        eb = np.concatenate([b] + [pts[np.roll(o, -1)] for o in others])
        prev, nxt = pts[np.roll(r, 1)], b
        order = _nearest_pairs(pts[h], a, 48 if stuck <= len(left) else 1)
        found = None
        for flat in order:
            i, j = divmod(int(flat), len(r))
            p, q = pts[h[i]], a[j]
            # the cut must leave the ring's corner on the inside (a point met twice has two corners)
            turn, one, two = _cross(prev[j], q, nxt[j]), _cross(prev[j], q, p), _cross(q, nxt[j], p)
            inside = (one > 0 and two > 0) if turn > 0 else (one > 0 or two > 0)
            if stuck > len(left) or (inside and not _blocked(p, q, ea, eb)):
                found = (i, j)
                break
        if found is None:  # hidden behind the other holes for now: after them
            left.append(hole)
            stuck += 1
            continue
        i, j = found
        stuck = 0
        ring = ring[:j + 1] + hole[i:] + hole[:i] + [hole[i]] + ring[j:]
    return ring


def _clip(pts: np.ndarray, ring: list, xyz: np.ndarray) -> np.ndarray:
    """Triangles of a counter-clockwise ring that may touch itself along cuts to its holes. Every
    point of the ring ends up in a triangle (a point on a straight stretch in one without area), so
    the faces next door still meet this one point for point."""
    idx, out, eps, last = list(ring), [], 1e-13, 0
    while len(idx) > 3:
        n = len(idx)
        q = pts[idx]
        prev, nxt = np.roll(q, 1, axis=0), np.roll(q, -1, axis=0)
        turn = (q[:, 0] - prev[:, 0]) * (nxt[:, 1] - prev[:, 1]) - (q[:, 1] - prev[:, 1]) * (nxt[:, 0] - prev[:, 0])
        if not (turn < -eps).any():  # nothing bends inward: every corner is an ear
            _strip(idx, q, xyz[idx].tolist(), out, eps)
            idx = []
            break
        # a real corner first: an ear cut where the outline only curves is a triangle that is nearly a line
        real = turn > BEND * np.linalg.norm(q - prev, axis=1) * np.linalg.norm(nxt - q, axis=1)
        rq = q[turn <= eps]  # what may block an ear: corners bending inward, and points on a straight stretch
        cut = -1
        for group in (np.flatnonzero(real), np.flatnonzero((turn > eps) & ~real)):
            for i in np.roll(group, -int(np.searchsorted(group, last))):
                a, b, c = prev[i], q[i], nxt[i]
                d1 = (b[0] - a[0]) * (rq[:, 1] - a[1]) - (b[1] - a[1]) * (rq[:, 0] - a[0])
                d2 = (c[0] - b[0]) * (rq[:, 1] - b[1]) - (c[1] - b[1]) * (rq[:, 0] - b[0])
                d3 = (a[0] - c[0]) * (rq[:, 1] - c[1]) - (a[1] - c[1]) * (rq[:, 0] - c[0])
                own = (rq == a).all(1) | (rq == b).all(1) | (rq == c).all(1)
                if not ((d1 >= -eps) & (d2 >= -eps) & (d3 >= -eps) & ~own).any():
                    cut = int(i)
                    break
            if cut >= 0:
                break
        if cut < 0:  # no ear: a flat corner, or else the most convex one, is cut anyway
            flat = np.flatnonzero(np.abs(turn) <= eps)
            cut = int(flat[0]) if len(flat) else int(turn.argmax())
        out.append((idx[cut - 1], idx[cut], idx[(cut + 1) % n]))
        idx.pop(cut)
        # next the corner before the cut or the one after, whichever leaves the shorter cut on the solid:
        # a strip between the two sides, not a fan from one corner
        n -= 1
        a, c = idx[(cut - 2) % n], idx[(cut - 1) % n]
        last = cut - 1 if _norm((xyz[a] - xyz[idx[cut % n]])[None])[0] < _norm((xyz[c] - xyz[idx[(cut + 1) % n]])[None])[0] else cut
    if len(idx) == 3:
        out.append(tuple(idx))
    return np.array(out, np.int64).reshape(-1, 3)


def _strip(idx: list, q: np.ndarray, p: list, out: list, eps: float) -> None:
    """Triangles of a ring with no corner bending inward, appended to out (p: where its points are
    on the solid). After a cut, the corner before it or the one after is cut next, whichever leaves
    the shorter cut on the solid: that makes a strip between two sides rather than a fan, and pairs
    the points of the sides by where they are, not by their count. A corner counts when it really
    turns and when what is left after cutting it still has area: not when the next point along sits
    on the cut. Only when a whole round finds none is a slight turn, then anything, taken."""
    xs, ys = q[:, 0].tolist(), q[:, 1].tolist()
    n = len(idx)
    i, misses = 0, 0
    while n > 3:
        i %= n
        a, c = (i - 1) % n, (i + 1) % n
        level = misses // n
        ax, ay, cx, cy = xs[i] - xs[a], ys[i] - ys[a], xs[c] - xs[i], ys[c] - ys[i]
        ok = ax * cy - ay * cx > (BEND * math.sqrt((ax * ax + ay * ay) * (cx * cx + cy * cy)) if level == 0 else eps)
        for near, far, beyond in ((a, c, (a - 1) % n), (c, a, (c + 1) % n)) if ok else ():
            dx, dy, ex, ey = xs[far] - xs[near], ys[far] - ys[near], xs[beyond] - xs[near], ys[beyond] - ys[near]
            straight = BEND * math.sqrt((dx * dx + dy * dy) * (ex * ex + ey * ey)) if level == 0 else eps
            if abs(dx * ey - dy * ex) <= straight and dx * ex + dy * ey > 0:
                ok = False
        if ok or level >= 2:
            out.append((idx[a], idx[i], idx[c]))
            for seq in (idx, xs, ys, p):
                seq.pop(i)
            n -= 1
            before, a, c, after = p[(i - 2) % n], p[(i - 1) % n], p[i % n], p[(i + 1) % n]
            shorter = math.dist(before, c) < math.dist(a, after)
            i, misses = (i - 1 if shorter else i), 0
        else:
            i += 1
            misses += 1
    if n == 3:
        out.append(tuple(idx))


def _corner(xyz, at, a, b):
    """The angle at one point between two others."""
    u, w = xyz[a] - xyz[at], xyz[b] - xyz[at]
    return np.arctan2(np.linalg.norm(np.cross(u, w), axis=1), np.einsum("ij,ij->i", u, w))


def _area2(p, a, b, c):
    return (p[b, 0] - p[a, 0]) * (p[c, 1] - p[a, 1]) - (p[b, 1] - p[a, 1]) * (p[c, 0] - p[a, 0])


def _norm(v):
    return np.linalg.norm(v, axis=1)


def _edge_pairs(tri: np.ndarray, n: int):
    """The edges of exactly two of these triangles (of n points), a lot at a time: the two sides
    (triangle * 3 + side) of each, the lower number first, in the order of the edges' ends. Each
    side is one 64-bit number, its edge above its own number, sorted where it lies: on a big mesh
    a list of the order, and the edges sorted by it, would take three times the room."""
    sides = tri.size
    bits = sides.bit_length()
    packed = n * n < 1 << (63 - bits)  # (else, past a few hundred million: the edges alone, and their order)
    key = np.empty(sides, np.int64)
    for lo in range(0, len(tri), CHUNK):
        a = tri[lo:lo + CHUNK]
        b = a[:, [1, 2, 0]]
        edge = np.minimum(a, b).astype(np.int64)
        edge *= n
        edge += np.maximum(a, b)
        if packed:
            edge <<= bits
            edge |= np.arange(3 * lo, 3 * lo + edge.size).reshape(-1, 3)
        key[3 * lo:3 * lo + edge.size] = edge.ravel()
    order = None
    if packed:
        key.sort()
    else:
        order = np.argsort(key, kind="stable")
        key = key[order]
    same = np.zeros(sides + 1, bool)  # same[i]: the sides at i - 1 and i are of one edge
    for lo in range(1, sides, CHUNK):
        hi = min(sides, lo + CHUNK)
        differ = key[lo:hi] ^ key[lo - 1:hi - 1]
        same[lo:hi] = differ >> bits == 0 if packed else differ == 0
    for lo in range(0, sides - 1, CHUNK):
        hi = min(sides - 1, lo + CHUNK)
        i = lo + np.flatnonzero(same[lo + 1:hi + 1] & ~same[lo:hi] & ~same[lo + 2:hi + 2])
        if packed:
            yield key[i] & ((1 << bits) - 1), key[i + 1] & ((1 << bits) - 1)
        else:
            yield order[i], order[i + 1]


_ONWARD = np.array([1, 2, 0])  # the corner a side runs to: the next of its triangle's three


def _apart(score, t1, t2, count: int) -> np.ndarray:
    """Of edges between triangles t1 and t2, those that score highest in both their triangles: no
    two of them touch the same triangle."""
    rank = np.empty(len(score), np.int32)
    rank[np.argsort(score, kind="stable")] = np.arange(1, len(score) + 1, dtype=np.int32)
    best = np.zeros(count, np.int32)
    np.maximum.at(best, t1, rank)
    np.maximum.at(best, t2, rank)
    return (best[t1] == rank) & (best[t2] == rank)


def _weld(tri: np.ndarray, positions: np.ndarray, snap: float) -> np.ndarray:
    """tri with the two ends of every edge shorter than snap made one point: a file would hold them
    as one place anyway (its numbers are only so fine), and whatever reads it would find triangles
    there that share no edge with their neighbours."""
    short = []
    for lo in range(0, len(tri), CHUNK):
        t = tri[lo:lo + CHUNK]
        p = positions[t]
        for k in range(3):
            near = np.flatnonzero((t[:, k] != t[:, (k + 1) % 3]) & (_norm(p[:, k] - p[:, (k + 1) % 3]) <= snap))
            if len(near):
                short.append(t[near][:, [k, (k + 1) % 3]])
    if not short:
        return tri
    short = np.concatenate(short).astype(np.int64)
    label = np.arange(len(positions))
    for _ in range(64):  # every point takes the lowest number among those it is joined to, until nothing changes
        low = np.minimum(label[short[:, 0]], label[short[:, 1]])
        was = label[short].copy()
        np.minimum.at(label, short[:, 0], low)
        np.minimum.at(label, short[:, 1], low)
        label[short] = label[label[short]]
        if (label[short] == was).all():
            break
    return label[tri].astype(tri.dtype)


def _drop_lines(tri: np.ndarray, positions: np.ndarray):
    """(tri without the triangles whose three corners lie on one line, wherever taking them out leaves
    every edge they touch with two triangles or none; which rows were kept, or None when all were).
    They cover nothing, but two of them back to back along one edge (up a cone to its tip, say) make
    that edge one that four triangles share."""
    found = []
    for lo in range(0, len(tri), CHUNK):
        p = positions[tri[lo:lo + CHUNK]]
        e = np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 1], p[:, 0] - p[:, 2]], axis=1)
        found.append(lo + np.flatnonzero(_norm(np.cross(e[:, 0], e[:, 2])) <= 1e-6 * np.einsum("ijk,ijk->ij", e, e).max(1)))
        del p, e
    lines = np.concatenate(found) if found else np.zeros(0, np.int64)
    if not len(lines) or len(lines) > 200_000:
        return tri, None
    n = int(tri.max()) + 1

    def edges(t):
        return np.minimum(t, t[:, [1, 2, 0]]).astype(np.int64) * n + np.maximum(t, t[:, [1, 2, 0]])

    own = edges(tri[lines])
    mine = np.unique(own)  # (only the edges of those triangles are ever asked for: how many triangles use each)
    counts = np.zeros(len(mine), np.int64)
    for lo in range(0, len(tri), 4 * CHUNK):
        keys = edges(tri[lo:lo + 4 * CHUNK]).ravel()
        at = np.minimum(np.searchsorted(mine, keys), len(mine) - 1)
        np.add.at(counts, at[mine[at] == keys], 1)
    uses = dict(zip(mine.tolist(), counts.tolist()))
    rows = dict(zip(lines.tolist(), own.tolist()))
    group = {i: i for i in rows}  # the line triangles that share edges go or stay together

    def find(i):
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    first: dict = {}
    for i, edges in rows.items():
        for k in edges:
            if k in first:
                group[find(i)] = find(first[k])
            else:
                first[k] = i
    members: dict = {}
    for i in rows:
        members.setdefault(find(i), []).append(i)
    keep = np.ones(len(tri), bool)
    for together in members.values():
        gone: dict = {}
        for i in together:
            for k in rows[i]:
                gone[k] = gone.get(k, 0) + 1
        if all(uses[k] - d in (0, 2) for k, d in gone.items()):
            for k, d in gone.items():
                uses[k] -= d
            keep[together] = False
    return tri[keep], keep


def _wide(p, a, b, c, d):
    """How much the corners at c and d, facing the edge a to b from either side in the layout, add
    up to more than a half turn: above zero when they do (the sine of their sum, turned over and
    scaled by the lengths of their sides, so no angle has to be worked out)."""
    u, w = p[a] - p[c], p[b] - p[c]
    cross_c, dot_c = np.abs(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]), u[:, 0] * w[:, 0] + u[:, 1] * w[:, 1]
    u, w = p[a] - p[d], p[b] - p[d]
    cross_d, dot_d = np.abs(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]), u[:, 0] * w[:, 0] + u[:, 1] * w[:, 1]
    first, second = cross_c * dot_d, dot_c * cross_d
    return -(first + second) / (np.abs(first) + np.abs(second) + 1e-300)


class _Flat:
    """A face laid flat by stretching its surface's parameters, so that triangles shaped well when
    flat are the ones wanted on the solid. Mostly that means to lengths on the solid. Where the
    surface is straight one way (along a cylinder, up a cone, along an extrusion) that way is
    squeezed until the whole face is about one step of its outline tall: the triangles then run
    from side to side along the straight lines, which lie in the surface. On a torus each way is
    measured in the steps its own roundness asks for."""

    def __init__(self, s, uv):
        self.s = s
        lo, hi = uv.min(0), uv.max(0)
        if s.kind == "plane":
            self.scale = np.ones(2)
        elif s.kind == "torus":
            self.scale = np.sqrt([abs(s.major + s.minor * math.cos(float(uv[:, 1].mean()))), s.minor])
        else:  # how far a step in each parameter goes, measured over the face
            grid = np.stack(np.meshgrid(np.linspace(lo[0], hi[0], 5), np.linspace(lo[1], hi[1], 5)), axis=-1).reshape(-1, 2)
            step = np.where(hi > lo, hi - lo, 1.0) * 1e-4
            self.scale = np.ones(2)
            for c in (0, 1):
                d = np.zeros(2)
                d[c] = step[c]
                far = float(_norm(s.evaluate(grid + d) - s.evaluate(grid - d)).mean()) / (2 * step[c])
                self.scale[c] = far if far > 1e-12 and math.isfinite(far) else 1.0
            if s.kind in ("cylinder", "cone", "surface of linear extrusion") and hi[1] > lo[1]:
                du, dv = np.abs(np.diff(uv[:, 0])) * self.scale[0], np.abs(np.diff(uv[:, 1])) * self.scale[1]
                steps = du[(du > 0) & (dv < 0.2 * du)]
                if len(steps):
                    self.scale[1] = min(self.scale[1], float(np.median(steps)) / (hi[1] - lo[1]))

    def to_xy(self, uv):
        return uv * self.scale

    def to_xyz(self, xy):
        return self.s.evaluate(xy / self.scale)

    def lift(self, xy, chord):
        """(where on the solid the layout points are, how far the surface there is from the chord points
        they stand for)."""
        uv = xy / self.scale
        if self.s.kind == "cone":  # how far the chord is from the cone itself: an edge up to the tip lies
            return self.s.evaluate(uv), self.s.distance(chord, None)  # in it, whichever of the tip's points it was laid out to
        if not self.s.wavy:
            pts = self.s.evaluate(uv)
            return pts, _norm(pts - chord)
        # free-form: only what stands off the surface counts, not what slid along it (its parameters
        # need not run evenly, so the middle of an edge in the layout need not be its middle on the solid)
        pts, normals = self.s.point_normal(uv)
        d = pts - chord
        gap = np.abs(np.einsum("ij,ij->i", d, normals))
        bare = np.einsum("ij,ij->i", normals, normals) < 0.25
        gap[bare] = _norm(d[bare])
        return pts, gap


class _Stereo:
    """A sphere seen from a point of it that the face doesn't reach, thrown onto a plane
    (stereographic projection): circles stay circles, so triangles shaped well on the plane are
    shaped well on the sphere, and the sphere's own poles and seam are points like any other."""

    def __init__(self, s, q):
        self.s, self.q = s, q
        e1 = np.cross(q, [1.0, 0.0, 0.0] if abs(q[0]) < 0.9 else [0.0, 1.0, 0.0])
        self.e1 = e1 / np.linalg.norm(e1)
        self.e2 = np.cross(self.e1, q)  # seen from outside the sphere, the plane keeps the way round

    def points(self, xyz):
        p = (xyz - self.s.o) / self.s.r
        return np.stack([p @ self.e1, p @ self.e2], axis=1) / (1.0 - p @ self.q)[:, None]

    def to_xyz(self, xy):
        d = np.einsum("ij,ij->i", xy, xy)[:, None]
        return self.s.o + self.s.r * (2 * xy[:, :1] * self.e1 + 2 * xy[:, 1:] * self.e2 + (d - 1) * self.q) / (d + 1)

    def lift(self, xy, chord):
        return self.to_xyz(xy), np.abs(self.s.r - _norm(chord - self.s.o))


def _unseamed(loops: list, slits: list) -> list:
    """Loops without the edges they run along and straight back (a sphere's seam): on a surface
    laid out without a seam they bound nothing. The points of each such edge are put in slits."""
    out, todo = [], [list(segs) for segs in loops]
    while todo:
        segs = todo.pop()
        for i in range(len(segs)):
            for j in range(i + 1, len(segs)):
                a, b = segs[i][0], segs[j][0]
                if len(a) == len(b) and a[0] == b[-1] and a[-1] == b[0] and (a == b[::-1]).all():
                    slits.append(segs[i][1])
                    todo += [part for part in (segs[i + 1:j], segs[j + 1:] + segs[:i]) if part]
                    break
            else:
                continue
            break
        else:
            out.append(segs)
    return out


class Mesher:
    """Collects the faces of one solid, then makes its triangles: face() for each, then finish()."""

    def __init__(self, quality: Quality, budget: Budget, max_triangles: int, kind: str = "STEP"):
        self.q, self.budget, self.max_triangles = quality, budget, max_triangles
        self.kind = kind  # what the file is called in a refusal
        self.tag = 0     # set before each face(): the number its triangles are known by afterwards
        self.tags: list = []
        self.owners = None  # after finish(): for each triangle, the tag of the face it was made for
        self.count = 0   # points made so far; a point's number is the same in every face that uses it
        self.pole_tol = quality.shortest * 0.05
        self.reach = 0.0
        self.surfaces, self.flips = [], []
        self._xy, self._nxy, self._gid, self._xyz, self._vface, self._tri, self._tface = [], [], [], [], [], [], []
        self._off = []   # how far each point of an outline is from its face's surface (files are only so exact)
        self._bias = self._biased = 0
        self.charts = []
        self._nv = 0

    def new_points(self, n: int) -> np.ndarray:
        self.budget.spend(n)
        first = self.count
        self.count += n
        return np.arange(first, first + n)

    # ---- one face: its loops laid out in (u, v), then cut into triangles

    def face(self, surface, flip: bool, loops: list, loose=(), same: bool = True) -> None:
        """loops: for each edge loop, its edges in order as (point numbers, positions), each running
        the way the loop does; loose: the (number, position) of bounds that are a single point;
        same: whether the face looks the way its surface does (its loops then run with the face on
        their left, seen from outside)."""
        s = surface
        if s.kind == "cone":  # the widest the cone gets in this face
            every = np.concatenate([x for segs in loops for _, x in segs]) if loops else np.zeros((0, 3))
            d = every - s.o
            self.reach = float(np.hypot(d @ s.x, d @ s.y).max(initial=0.0))
        if s.kind == "sphere":
            self._sphere(s, flip, same, loops)
            return
        made = []
        for segs in loops:
            lp = self._laid(s, segs)
            if lp is not None and lp.wind == (0, 0) and _overlaps(lp.uv, s.period, [g for g, _ in segs]):
                lp = self._refolded(s, lp)
                if lp is None:
                    raise MeshportError(f"A face of this {self.kind} file is cut open along its {s.kind}'s seam and yet runs on past "
                                        "it, over itself: meshport can't lay that out")
            if lp is not None:
                made.append(lp)
        closed = [lp for lp in made if lp.wind == (0, 0)]
        winding = [lp for lp in made if lp.wind != (0, 0)]
        if winding:
            axes = {0 if lp.wind[1] == 0 else 1 for lp in winding}
            if len(axes) != 1 or any(abs(lp.wind[0]) + abs(lp.wind[1]) != 1 for lp in winding):
                raise MeshportError(f"A face of this {self.kind} file winds around its {s.kind} in a way meshport can't lay out")
            outer = self._band(s, axes.pop(), winding, loose, not same)
        elif closed:
            outer = closed.pop(int(np.argmax([abs(_area(lp.uv)) for lp in closed])))
        elif s.full:
            outer = self._whole(s)
        else:
            raise MeshportError(f"A face of this {self.kind} file is a {s.kind} with no edges around it")
        for hole in closed:  # onto the same turn of the surface as the outline
            if not any(s.period):
                break
            for k in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1), (2, 0), (-2, 0), (0, 2), (0, -2)):
                if all(s.period[c] or not k[c] for c in (0, 1)):
                    shift = np.array([k[0] * (s.period[0] or 0.0), k[1] * (s.period[1] or 0.0)])
                    if _inside(hole.uv[0] + shift, outer.uv):
                        hole.uv = hole.uv + shift
                        break
        rings = [outer, *closed]
        chart = _Flat(s, np.concatenate([lp.uv for lp in rings]))
        self._outline(s, chart, flip, [(chart.to_xy(lp.uv), lp.gid, lp.xyz) for lp in rings])

    def _outline(self, s, chart, flip: bool, rings: list) -> None:
        """One face from its loops laid flat as (layout points, numbers, positions), the outer one
        first: cut into triangles and put with the others."""
        kept = []
        for xy, gid, xyz in rings:  # a point met twice running (a pole, laid flat) is one corner
            gid = np.asarray(gid, np.int64)
            apart = (gid != np.roll(gid, 1)) | (_norm(xy - np.roll(xy, 1, axis=0)) > 1e-12 * (1.0 + np.abs(xy).max()))
            if apart.sum() >= 3:
                kept.append((xy[apart], gid[apart], xyz[apart]))
            elif not kept:
                return
        xy = np.concatenate([r[0] for r in kept])
        if len(xy) > MAX_OUTLINE:
            raise MeshportError(f"A face of this {self.kind} file has too many points around it ({len(xy):,})")
        nxy = (xy - xy.min(0)) / (float(np.ptp(xy, axis=0).max()) or 1.0)
        starts = np.cumsum([0] + [len(r[0]) for r in kept])
        ring = list(range(starts[1]))
        if _area(nxy[:starts[1]]) < 0:
            ring.reverse()
        holes = []
        for k in range(1, len(kept)):
            hole = list(range(starts[k], starts[k + 1]))
            if _area(nxy[starts[k]:starts[k + 1]]) > 0:
                hole.reverse()
            holes.append(hole)
        xyz = np.concatenate([r[2] for r in kept])
        tri = _clip(nxy, _join_holes(nxy, ring, holes) if holes else ring, xyz)
        index = len(self.surfaces)
        self._xy.append(xy)
        self._nxy.append(nxy)
        self._gid.append(np.concatenate([r[1] for r in kept]))
        self._xyz.append(xyz)
        self._off.append(_norm(xyz - chart.to_xyz(xy)))
        self._vface.append(np.full(len(xy), index))
        self._tri.append(tri + self._nv)
        self._tface.append(np.full(len(tri), index))
        self._nv += len(xy)
        self.surfaces.append(s)
        self.tags.append(self.tag)
        self.charts.append(chart)
        self.flips.append(bool(flip))

    def _sphere(self, s, flip: bool, same: bool, loops: list) -> None:
        """A face of a sphere: its loops need no laying out along the sphere's own parameters, only a
        point of the sphere that the face leaves free to look at it from.

        A loop on a sphere has the sphere on both its sides, and which side is the face is told by
        the way the loop runs and the way the face looks. An edge the loop runs along and straight
        back says it too: the face is on both sides of such an edge, so the edge lies in the face.
        Where the two disagree (a file that turns a face over and walks its loop the other way to
        match, which gives the other side) the edges are believed: they are geometry, the other is
        two flags. The loop keeps the direction it has, which is the one its neighbours need."""
        rings, slits = [], []
        for segs in _unseamed(loops, slits):
            segs = [(g, x) for g, x in segs if len(g) > 2 or g[0] != g[-1]]
            if segs:
                rings.append((np.concatenate([g[:-1] for g, _ in segs]), np.concatenate([x[:-1] for _, x in segs])))
        rings = [r for r in rings if len(r[0]) >= 3]
        if not rings:  # the whole sphere: two halves that share their rim
            n = max(math.ceil(TWO_PI / self.q.angle(s.r) - 1e-9), 3)
            t = TWO_PI * np.arange(n)[:, None] / n
            rim, gid = s.o + s.r * (np.cos(t) * s.x + np.sin(t) * s.y), self.new_points(n)
            for q in (s.z, -s.z):
                chart = _Stereo(s, q)
                self._outline(s, chart, flip, [(chart.points(rim), gid, rim)])
            return
        unit = (np.concatenate([x for _, x in rings]) - s.o) / s.r
        tries = [np.array(v, np.float64) for v in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
        tries += [np.array([i, j, k]) / math.sqrt(3) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
        for _, x in rings:
            mean = (x - s.o).mean(0)
            if np.linalg.norm(mean) > 1e-6 * s.r:
                tries += [mean / np.linalg.norm(mean), -mean / np.linalg.norm(mean)]

        def seen(same):  # from a point free of the face: from there the loop around all the others runs the right way
            best = None
            for q in tries:
                room = float((1.0 - unit @ q).min())
                if room < 1e-4 or (best is not None and room <= best[0]):
                    continue
                chart = _Stereo(s, q)
                areas = [_area(chart.points(x)) for _, x in rings]
                if (areas[int(np.argmax(np.abs(areas)))] > 0) == same:
                    best = (room, chart, areas)
            return best

        def holds(best, points):  # how many of the points lie in the face as laid out
            _, chart, areas = best
            order = np.argsort(-np.abs(areas))
            outlines = [chart.points(rings[k][1]) for k in order]
            return sum(_inside(p, outlines[0]) and not any(_inside(p, hole) for hole in outlines[1:]) for p in chart.points(points))

        best = seen(same)
        middles = [(x[:-1] + x[1:]) / 2 - s.o for x in slits if len(x) > 1]
        if best is not None and middles:
            inner = np.concatenate(middles)
            inner = s.o + s.r * inner / np.maximum(_norm(inner), 1e-300)[:, None]
            other = seen(not same)
            if other is not None and holds(best, inner) == 0 and holds(other, inner) == len(inner):
                best, flip = other, not flip
        if best is None:
            raise MeshportError(f"A face of this {self.kind} file covers its sphere in a way meshport can't lay out")
        _, chart, areas = best
        order = np.argsort(-np.abs(areas))
        self._outline(s, chart, flip, [(chart.points(rings[k][1]), rings[k][0], rings[k][1]) for k in order])

    def _loop(self, s, segs) -> _Loop | None:
        per = s.period
        if not segs:
            return None
        xyz_all = np.concatenate([x for _, x in segs])
        uv_all = s.invert(xyz_all)
        which = np.full(len(xyz_all), -1)
        for k, (_, _, point) in enumerate(s.poles):
            which[_norm(xyz_all - point) <= self.pole_tol] = k
        pieces, pos = [], 0
        for gid, xyz in segs:
            n = len(gid)
            uv, at = uv_all[pos:pos + n].copy(), which[pos:pos + n]
            pos += n
            if n < 2 or (at >= 0).all() or (n == 2 and gid[0] == gid[1]):
                continue  # an edge without length
            if (at >= 0).any():  # at a pole one parameter means nothing: it takes its neighbour's
                free = np.flatnonzero(at < 0)
                for i in np.flatnonzero(at >= 0):
                    fixed, value, _ = s.poles[at[i]]
                    uv[i, fixed] = value
                    uv[i, 1 - fixed] = uv[free[np.abs(free - i).argmin()], 1 - fixed]
            for c in (0, 1):
                if per[c]:
                    d = np.diff(uv[:, c])
                    uv[1:, c] = uv[0, c] + np.cumsum(d - per[c] * np.round(d / per[c]))
            pieces.append((uv, gid, xyz, int(at[0]), int(at[-1])))
        if not pieces:
            return None
        # how far round the surface the edges take the loop, all told: what a pole's own edge must undo
        self._net = [sum(float(uv[-1, c] - uv[0, c]) for uv, *_ in pieces) if per[c] else 0.0 for c in (0, 1)]
        uvs, gids, xyzs = [], [], []

        def emit(uv, gid, xyz):
            uvs.append(uv)
            gids.append(gid)
            xyzs.append(xyz)

        parts = []
        for i, piece in enumerate(pieces):
            if i:
                self._join(s, pieces[i - 1], piece, emit)
            parts.append(sum(len(uv) for uv in uvs))
            emit(piece[0][:-1], piece[1][:-1], piece[2][:-1])
        first, last = pieces[0], pieces[-1]
        start, end = first[0][0], last[0][-1]
        pole = last[4] if last[4] >= 0 and last[4] == first[3] else -1
        wind = [0, 0]
        for c in (0, 1):
            if per[c] and not (pole >= 0 and c == 1 - s.poles[pole][0]):
                wind[c] = round(float(end[c] - start[c]) / per[c])
        if pole >= 0:
            c = 1 - s.poles[pole][0]
            if abs(end[c] - start[c]) > 1e-9 * s.span[c]:
                emit(end[None], last[1][-1:], last[2][-1:])
                self._pole_run(s, c, end, start, last[1][-1], last[2][-1], emit)
        return _Loop(np.concatenate(uvs), np.concatenate(gids), np.concatenate(xyzs), tuple(wind), tuple(parts))

    def _laid(self, s, segs) -> _Loop | None:
        """One loop laid out. Where it runs over a pole, its two sides may lie half a turn apart, and
        which way round the pole's edge then goes is not given: the way that closes the loop is taken."""
        self._bias = self._biased = 0
        loop = self._loop(s, segs)
        if loop is not None and s.poles and loop.wind != (0, 0):
            self._bias = -(loop.wind[0] or loop.wind[1])
            again = self._loop(s, segs)
            if again is not None and self._biased and again.wind == (0, 0):
                loop = again
        self._bias = 0
        return loop

    def _refolded(self, s, lp: _Loop) -> _Loop | None:
        """A loop that lies over itself, laid out again so that it doesn't; None when that can't be done.

        On a surface closed both ways (a torus) a face that is the whole surface less a hole on a seam
        is one loop: along both seams, there and back, and around the hole. The seams make a rectangle
        one period wide and one high, and a file may walk it either way round. One way the hole's
        edges notch the rectangle, and the face is what is inside the outline. The other way they
        bulge out of it, and the face, which lies to the left of its loop as ever, is everything but
        the bulges: the same face. Here the second is turned into the first. Every stretch of seam
        takes the place of its other walk, one period over, which turns the rectangle round; every
        run of other edges is moved by whole periods to where it bulges into the rectangle; and the
        pieces are joined again, each starting where another ends."""
        period = np.array([p or 0.0 for p in s.period])
        if not lp.parts or not period.all() or s.poles:
            return None
        n = len(lp.uv)
        pieces = []
        for a, b in zip(lp.parts, [*lp.parts[1:], n]):
            at = np.r_[a:b, b % n]  # (with the point it ends at)
            pieces.append((lp.uv[at], lp.gid[at], lp.xyz[at]))
        partner: dict = {}
        for i, (_, a, _) in enumerate(pieces):
            for j in range(i + 1, len(pieces)):
                b = pieces[j][1]
                if i not in partner and j not in partner and len(a) == len(b) and len(a) > 1 and (a == b[::-1]).all():
                    partner[i], partner[j] = j, i
        if not partner:
            return None
        seams = np.concatenate([pieces[i][0] for i in partner])
        lo, hi = seams.min(0), seams.max(0)
        if np.abs(hi - lo - period).max() > 1e-6 * period.min():  # both seams, each a whole period from its other walk
            return None
        moved: list = [None] * len(pieces)
        i, run = next(iter(partner)), []
        for _ in range(len(pieces)):  # from a stretch of seam on, so that each run of other edges comes whole
            if i in partner:
                moved[i] = pieces[i][0] + (pieces[partner[i]][0][-1] - pieces[i][0][0])
                run = []
            else:
                run.append(i)
                if (i + 1) % len(pieces) in partner:
                    uv = np.concatenate([pieces[k][0] for k in run])
                    out = np.maximum(lo - uv, uv - hi).max(1)  # how far outside the rectangle each point is
                    shift = -np.floor((uv[int(out.argmax())] - lo) / period) * period if out.max() > 1e-9 * period.min() else 0.0
                    for k in run:
                        moved[k] = pieces[k][0] + shift
            i = (i + 1) % len(pieces)
        # joined again: after each piece the one that starts where it ends, on the solid and in the layout
        near = 1e-6 * period.min()
        left, order = set(range(1, len(pieces))), [0]
        while left:
            end, gid = moved[order[-1]][-1], pieces[order[-1]][1][-1]
            on = [k for k in left if pieces[k][1][0] == gid and np.abs(moved[k][0] - end).max() <= near]
            if len(on) != 1:
                return None
            order.append(on[0])
            left.discard(on[0])
        if np.abs(moved[order[-1]][-1] - moved[0][0]).max() > near:
            return None
        uv = np.concatenate([moved[k][:-1] for k in order])
        if any(float(np.ptp(uv[:, c])) > period[c] * (1 + 1e-6) for c in (0, 1)):
            return None
        return _Loop(uv, np.concatenate([pieces[k][1][:-1] for k in order]), np.concatenate([pieces[k][2][:-1] for k in order]))

    def _join(self, s, prev, piece, emit) -> None:
        """Put piece where prev ends; when they meet at a pole, add the pole's own edge between them."""
        per = s.period
        end, uv = prev[0][-1], piece[0]
        for c in (0, 1):
            if per[c]:
                uv[:, c] += per[c] * np.round((end[c] - uv[0, c]) / per[c])
        if prev[4] < 0 or prev[4] != piece[3]:
            return
        fixed, value, _ = s.poles[prev[4]]
        c = 1 - fixed
        if per[c] and self._bias and not self._biased:
            uv[:, c] += self._bias * per[c]
            self._biased = 1
        gap = uv[0, c] - end[c]
        if per[c] and abs(gap) < 1e-9 * per[c] and len(prev[1]) == len(piece[1]) and (prev[1] == piece[1][::-1]).all():
            # up a seam to the pole and straight back down it: the face goes all the way around, back the
            # way the rest of the loop came (or, when the rest goes nowhere, the way that keeps the face on the left)
            toward = 1.0 if value >= prev[0][-2, fixed] else -1.0
            gap = -toward * per[c] if c == 0 else toward * per[c]
            if round(self._net[c] / per[c]):
                gap = -round(self._net[c] / per[c]) * per[c]
            uv[:, c] += gap
        if abs(gap) > 1e-9 * s.span[c]:
            emit(end[None], prev[1][-1:], prev[2][-1:])
            self._pole_run(s, c, end, uv[0], prev[1][-1], prev[2][-1], emit)

    def _pole_run(self, s, c, a, b, gid, xyz, emit) -> None:
        """The points between a and b along a pole (not a and b themselves): all the same place."""
        step = s.span[c] / self.q.steps
        if s.kind == "cone":  # as fine as a circle of the cone this far from its tip is cut
            step = self.q.angle(max(abs(float(xyz @ s.z - s.o @ s.z)) * abs(s.slope), self.reach))
        n = math.ceil(abs(float(b[c] - a[c])) / step - 1e-9)
        if n > 1:
            t = np.arange(1, n) / n
            emit(a + t[:, None] * (b - a), np.full(n - 1, gid), np.tile(xyz, (n - 1, 1)))

    def _seam(self, s, a, b):
        """A cut through the face from a to b in (u, v), as new points between them fine enough to
        follow the surface: (uv, positions, numbers)."""
        ts = refine_params(lambda t: s.evaluate(a + np.asarray(t)[:, None] * (b - a)), np.array([0.0, 1.0]), self.q)[1:-1]
        uv = a + ts[:, None] * (b - a)
        return uv, s.evaluate(uv), self.new_points(len(ts))

    def _band(self, s, c: int, loops: list, loose, against: bool) -> _Loop:
        """The outline of a face whose loops go around the surface along parameter c. against: the face
        looks the other way than its surface does. (Its loops go by that, not by which way the triangles
        end up facing: a void's shell is turned inside out as a whole, and its loops stay as they are.)"""
        period = s.period[c]
        e = np.zeros(2)
        e[c] = period
        if len(loops) == 2 and loops[0].wind[c] == -loops[1].wind[c]:  # a band between two loops
            a, b = loops if loops[0].wind[c] > 0 else loops[::-1]
            target = a.uv[0] + e
            j = int(np.abs(np.mod(b.uv[:, c] - target[c] + period / 2, period) - period / 2).argmin())
            buv = b.uv.copy()
            buv[:, c] += period * np.round((target[c] - buv[j, c]) / period)
            other = s.period[1 - c]
            if other:  # closed the other way too (a torus): the band on the side the face lies, left of its loop
                side = 1.0 if (against != (c == 0)) else -1.0
                apart = (buv[:, 1 - c].mean() - a.uv[:, 1 - c].mean()) * side
                buv[:, 1 - c] += side * other * (math.floor(-apart / other) + 1)
            order = np.r_[j:len(buv), 0:j]
            seq = np.concatenate([buv[j:], buv[:j] - e])
            suv, sxyz, sgid = self._seam(s, target, seq[0])
            return _Loop(np.concatenate([a.uv, target[None], suv, seq, (seq[0] - e)[None], suv[::-1] - e]),
                         np.concatenate([a.gid, a.gid[:1], sgid, b.gid[order], b.gid[j:j + 1], sgid[::-1]]),
                         np.concatenate([a.xyz, a.xyz[:1], sxyz, b.xyz[order], b.xyz[j:j + 1], sxyz[::-1]]))
        poles = [p for p in s.poles if p[0] == 1 - c]
        if len(loops) != 1 or not poles:
            raise MeshportError(f"A face of this {self.kind} file is a {s.kind} that is open at one end")
        a = loops[0]
        sign = a.wind[c]
        pole, gid = None, None
        for g, x in loose:  # a bound that is one point says which pole
            for p in poles:
                if np.linalg.norm(x - p[2]) <= 1e3 * self.pole_tol:
                    pole, gid = p, g
        if pole is None:  # the face lies to the left of its loop, seen from outside
            high = ((sign > 0) != against) == (c == 0)
            pole = max(poles, key=lambda p: p[1]) if high else min(poles, key=lambda p: p[1])
        if gid is None:
            gid = self.new_points(1)[0]
        far = a.uv[0] + sign * e
        tip_far, tip_near = far.copy(), a.uv[0].copy()
        tip_far[1 - c] = tip_near[1 - c] = pole[1]
        suv, sxyz, sgid = self._seam(s, far, tip_far)
        uvs, gids, xyzs = [a.uv, far[None], suv, tip_far[None]], [a.gid, a.gid[:1], sgid, [gid]], [a.xyz, a.xyz[:1], sxyz, pole[2][None]]

        def emit(uv, g, xyz):
            uvs.append(uv)
            gids.append(g)
            xyzs.append(xyz)

        self._pole_run(s, c, tip_far, tip_near, gid, pole[2], emit)
        emit(tip_near[None], [gid], pole[2][None])
        emit(suv[::-1] - sign * e, sgid[::-1], sxyz[::-1])
        return _Loop(np.concatenate(uvs), np.concatenate(gids).astype(np.int64), np.concatenate(xyzs))

    def _whole(self, s) -> _Loop:
        """The outline of a surface that is a face all by itself: a whole sphere or torus."""
        u0, u1, v0, v1 = s.full
        uvs, gids, xyzs = [], [], []

        def emit(uv, g, xyz):
            uvs.append(uv)
            gids.append(np.asarray(g, np.int64))
            xyzs.append(xyz)

        if len(s.poles) == 2 and s.period[0] and not s.period[1]:
            (_, _, south), (_, _, north) = sorted(s.poles, key=lambda p: p[1])
            gs, gn = self.new_points(2)
            a, b, c, d = np.array([u0, v0]), np.array([u1, v0]), np.array([u1, v1]), np.array([u0, v1])
            suv, sxyz, sgid = self._seam(s, b, c)
            emit(a[None], [gs], south[None])
            self._pole_run(s, 0, a, b, gs, south, emit)
            emit(b[None], [gs], south[None])
            emit(suv, sgid, sxyz)
            emit(c[None], [gn], north[None])
            self._pole_run(s, 0, c, d, gn, north, emit)
            emit(d[None], [gn], north[None])
            emit(suv[::-1] - [u1 - u0, 0.0], sgid[::-1], sxyz[::-1])
        elif s.period[0] and s.period[1]:
            a, b, c = np.array([u0, v0]), np.array([u1, v0]), np.array([u1, v1])
            corner = s.evaluate(a[None])
            g = self.new_points(1)
            buv, bxyz, bgid = self._seam(s, a, b)
            ruv, rxyz, rgid = self._seam(s, b, c)
            emit(a[None], g, corner)
            emit(buv, bgid, bxyz)
            emit(b[None], g, corner)
            emit(ruv, rgid, rxyz)
            emit(c[None], g, corner)
            emit(buv[::-1] + [0.0, v1 - v0], bgid[::-1], bxyz[::-1])
            emit(np.array([[u0, v1]]), g, corner)
            emit(ruv[::-1] - [u1 - u0, 0.0], rgid[::-1], rxyz[::-1])
        else:
            raise MeshportError(f"A face of this {self.kind} file is a {s.kind} with no edges around it")
        return _Loop(np.concatenate(uvs), np.concatenate(gids), np.concatenate(xyzs))

    # ---- all faces together: better triangles, then enough of them

    def finish(self) -> tuple[np.ndarray, np.ndarray]:
        """(positions, triangles): the triangles wound to face out of the solid."""
        if not self._tri:
            self.owners = np.zeros(0, np.int64)
            return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
        self.xy, self.nxy, self.xyz = np.concatenate(self._xy), np.concatenate(self._nxy), np.concatenate(self._xyz)
        # (numbers of points, triangles and sides of triangles: four bytes each hold them, and they are most of the mesh)
        index = np.int32 if max(self.max_triangles * 3, self.count) < 2 ** 31 - 2 else np.int64
        self.gid, self.vface = np.concatenate(self._gid).astype(index), np.concatenate(self._vface).astype(index)
        self.off = np.concatenate(self._off)
        self.tri, self.tface = np.concatenate(self._tri).astype(index), np.concatenate(self._tface).astype(index)
        self._xy = self._nxy = self._xyz = self._gid = self._vface = self._off = self._tri = self._tface = None
        # Each side of each triangle (triangle * 3 + side) knows the side across it, of the triangle next
        # door in its face (-1 along the outline), and whether its edge was found close enough to the
        # surface: kept up through every cut and swap, so a round only costs what it changes.
        self.twin = np.full(3 * len(self.tri), -1, index)
        corner = self.tri.ravel()
        for h1, h2 in _edge_pairs(self.tri, len(self.xyz)):
            # (the two run the edge's two ways: else the faces don't meet there as a surface does)
            ok = (corner[h1] == corner[h2 - h2 % 3 + _ONWARD[h2 % 3]]) & (corner[h1 - h1 % 3 + _ONWARD[h1 % 3]] == corner[h2])
            h1, h2 = h1[ok], h2[ok]
            self.twin[h1], self.twin[h2] = h2, h1
        del corner
        self.known = np.zeros(3 * len(self.tri), bool)
        self._flip(None)
        self._refine()
        self.twin = self.known = self.xy = self.nxy = self.off = self.vface = None  # (no longer needed: room for the rest)
        tri, flips = self.tri, np.array(self.flips, bool)
        owners = np.asarray(self.tags, index)[self.tface]
        for lo in range(0, len(tri), CHUNK):  # to the points' numbers, where the triangles lie
            part = self.gid[tri[lo:lo + CHUNK]]
            flipped = flips[self.tface[lo:lo + CHUNK]]
            part[flipped] = part[flipped][:, ::-1]
            tri[lo:lo + CHUNK] = part
        self.tri = self.tface = None
        positions = np.zeros((self.count, 3))
        positions[self.gid] = self.xyz
        self.xyz = self.gid = None
        tri = _weld(tri, positions, self.q.snap)
        whole = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 2] != tri[:, 0])
        if not whole.all():
            tri, owners = tri[whole], owners[whole]
        tri, kept = _drop_lines(tri, positions)
        self.owners = owners if kept is None else owners[kept]
        used = np.zeros(len(positions), bool)
        used[tri] = True
        if used.all():
            return positions, tri
        return positions[used], (np.cumsum(used) - 1).astype(tri.dtype)[tri]

    def _rewire(self, old, new) -> None:
        """Sides old of triangles being cut or swapped become sides new: each takes along the side
        across it and what is known of its edge."""
        tw, kn = self.twin, self.known
        across, known = tw[old], kn[old]
        order = np.argsort(old)
        was, now = old[order], new[order]
        ok = np.flatnonzero(across >= 0)
        at = np.minimum(np.searchsorted(was, across[ok]), len(was) - 1)
        too = was[at] == across[ok]  # (the triangle next door is changing in the same go: its side moves as well)
        across[ok[too]] = now[at[too]]
        tw[new], kn[new] = across, known
        tw[across[ok]] = new[ok]

    def _across(self, h):
        """Of the edges with sides h: the triangle and side number on this side and on the other, the
        edge's two ends, and the corners facing it from this side and from the other."""
        g = self.twin[h]
        t1, k1, t2, k2 = h // 3, h % 3, g // 3, g % 3
        tri = self.tri
        return t1, k1, t2, k2, tri[t1, k1], tri[t1, (k1 + 1) % 3], tri[t1, (k1 + 2) % 3], tri[t2, (k2 + 2) % 3]

    def _mates(self, x, y) -> None:
        """Sides x and y are the two sides of new edges."""
        self.twin[x], self.twin[y] = y, x
        self.known[x] = self.known[y] = False

    def _flip(self, hot) -> None:
        """Swap the edge between two triangles for the other diagonal of their four corners wherever
        the corners facing it add up to more than a half turn (Delaunay's rule), in the flat layout
        of the face: there it always comes to an end, and the layouts are made so that what is well
        shaped flat is well shaped on the solid. hot: the triangles whose edges are looked at first
        (None: all); after that only the edges of what was swapped."""
        p, tri, tw = self.nxy, self.tri, self.twin
        listed = np.zeros(len(tw), bool)
        if hot is None:  # each edge by its lower side, gathered a lot at a time
            h = np.concatenate([np.zeros(0, tw.dtype)] + [
                lo + np.flatnonzero(tw[lo:lo + CHUNK] > np.arange(lo, min(len(tw), lo + CHUNK), dtype=tw.dtype)).astype(tw.dtype)
                for lo in range(0, len(tw), CHUNK)])
        else:
            h = (hot.astype(tw.dtype)[:, None] * 3 + np.arange(3, dtype=tw.dtype)).ravel()
        for _ in range(400):
            h = h[tw[h] >= 0]
            g = tw[h]
            listed[h] = True  # each edge once: by its lower side, or by the one side of it that is in the list
            h = np.minimum(h, g)[(h < g) | ~listed[g]]
            listed[h] = listed[tw[h]] = False
            del g
            if not len(h):
                return
            wide, score = [], []
            for lo in range(0, len(h), CHUNK):
                part = h[lo:lo + CHUNK]
                t1, k1, t2, k2, va, vb, vc, vd = self._across(part)
                total = _wide(p, va, vb, vc, vd)
                ci = np.flatnonzero(total > 1e-9)
                ci = ci[(_area2(p, va[ci], vd[ci], vc[ci]) > 1e-15) & (_area2(p, vd[ci], vb[ci], vc[ci]) > 1e-15)]
                wide.append(part[ci])
                score.append(total[ci])
            h, score = np.concatenate(wide), np.concatenate(score)
            if not len(h):
                return
            h = h[_apart(score, h // 3, tw[h] // 3, len(tri))]  # no triangle in two swaps at once
            t1, k1, t2, k2, va, vb, vc, vd = self._across(h)
            # (a, b, c) and (b, a, d) become (a, d, c) and (d, b, c): the four outer sides move
            old = np.concatenate([t2 * 3 + (k2 + 1) % 3, t1 * 3 + (k1 + 2) % 3, t2 * 3 + (k2 + 2) % 3, t1 * 3 + (k1 + 1) % 3])
            h = np.concatenate([t1 * 3, t1 * 3 + 2, t2 * 3, t2 * 3 + 1])
            self._rewire(old, h)
            self._mates(t1 * 3 + 1, t2 * 3 + 2)
            tri[t1] = np.stack([va, vd, vc], axis=1)
            tri[t2] = np.stack([vd, vb, vc], axis=1)

    def _lift(self, faces, xy, chord):
        """(where on the solid the layout points xy are, how far the surface there is from the chord
        points they stand for)."""
        pts, gap = np.empty((len(xy), 3)), np.empty(len(xy))
        order = np.argsort(faces, kind="stable")
        ordered = faces[order]
        cuts = np.flatnonzero(np.diff(ordered)) + 1
        for lo, hi in zip(np.r_[0, cuts], np.r_[cuts, len(order)]):
            if hi > lo:
                idx = order[lo:hi]
                pts[idx], gap[idx] = self.charts[ordered[lo]].lift(xy[idx], chord[idx])
        return pts, gap

    def _refine(self) -> None:
        """Split the edges inside each face at their middles, where the surface there is too far from
        the edge, and put the triangles back in shape, until none is left. Edges of the outline are
        never split: the faces next door share their points.

        The number of rounds is no measure of trouble. A swap knows nothing of the tolerance: next to
        a fresh cut it can trade an edge that was close enough for one that is not, which is cut the
        round after, and the swaps after that cut do the same one triangle on. Where a surface is
        straight one way and round the other (a stretch of a turned profile) the cutting walks round
        the whole ring like that, about a cell a round, and ends when it has been round: no ring has
        more cells round it than an edge may have points, which is the limit on rounds. Trouble is a
        face that cuts edges of no length: no true surface is the tolerance away from an edge that
        short, so the surface is torn there, or is not where the face's edges are. Such a face gets
        MAX_ROUNDS rounds and is then refused."""
        q = self.q
        wavy = np.array([s.wavy for s in self.surfaces], bool)
        active = np.array([not s.flat for s in self.surfaces], bool)
        first = True
        lot = CHUNK // 2 if len(self.surfaces) <= FEW_FACES else CHUNK
        piled = np.zeros(len(self.surfaces), bool)
        for round_ in range(MAX_EDGE_POINTS):
            tri, tw, kn = self.tri, self.twin, self.known
            # the edges inside the faces still at work that aren't known to be close enough, each by its lower side
            todo = []
            for lo in range(0, len(tw), 12 * CHUNK):
                hi = min(len(tw), lo + 12 * CHUNK)
                lower = tw[lo:hi] > np.arange(lo, hi, dtype=tw.dtype)
                todo.append(lo + np.flatnonzero(lower & ~kn[lo:hi] & np.repeat(active[self.tface[lo // 3:hi // 3]], 3)))
            todo = np.concatenate(todo) if todo else np.zeros(0, np.int64)
            kept = [[np.zeros(0, np.int64)], [np.zeros((0, 2))], [np.zeros((0, 3))], [np.zeros(0)], [np.zeros(0, bool)]]
            for lo in range(0, len(todo), lot):
                h = todo[lo:lo + lot]
                g = tw[h]
                t1, k1, t2, k2 = h // 3, h % 3, g // 3, g % 3
                va, vb = tri[t1, k1], tri[t1, (k1 + 1) % 3]
                face = self.tface[t1]
                pa, pb = self.xyz[va], self.xyz[vb]
                mid_xy = (self.xy[va] + self.xy[vb]) / 2
                mid, gap = self._lift(face, mid_xy, (pa + pb) / 2)
                # what the surface adds to the ends' own error: an end that is off its surface (files are only
                # so exact) takes the chord off with it, less the further along the chord one looks
                off_a, off_b = self.off[va], self.off[vb]
                gap -= (off_a + off_b) / 2
                w = np.flatnonzero(wavy[face])
                if len(w):  # a chord may cross such a surface at its middle and still be far off elsewhere
                    for f in (1 / 3, 2 / 3):
                        at, chord = self.xy[va[w]] * (1 - f) + self.xy[vb[w]] * f, pa[w] * (1 - f) + pb[w] * f
                        own = (1 - f) * off_a[w] + f * off_b[w]
                        gap[w] = np.maximum(gap[w], 1.125 * (self._lift(face[w], at, chord)[1] - own))
                gap = np.maximum(gap, 0.0)
                length = _norm(pb - pa)
                far = q.split(gap, length, SLACK)
                # an edge from a point of the outline that is itself further off the surface than the tolerance:
                # brought as close to the surface as that point is, and no closer (it would be cut for ever)
                loose = np.maximum(off_a, off_b)
                astray = loose > q.tol
                far[astray] = gap[astray] > loose[astray]
                kn[h[~far]] = kn[g[~far]] = True
                # from here on: only the edges that are too far off
                # (not where a corner of one of the edge's triangles already sits at its middle: a second point there helps nothing)
                vc, vd = tri[t1, (k1 + 2) % 3], tri[t2, (k2 + 2) % 3]
                cut = (_norm(self.xyz[vc] - mid) > NEARBY * length) & (_norm(self.xyz[vd] - mid) > NEARBY * length)
                # (nor next to a triangle without area: a split there only doubles a point)
                cut &= (_area2(self.nxy, va, vb, vc) > 1e-15) & (_area2(self.nxy, vb, va, vd) > 1e-15)
                for store, x in zip(kept, (h, mid_xy, mid, gap, cut)):
                    store.append(x[far])
            h, mid_xy, mid, gap, cut = (np.concatenate(store) for store in kept)
            del kept, todo
            g = tw[h]
            t1, k1, t2, k2 = h // 3, h % 3, g // 3, g % 3
            centre = np.zeros(0, np.int64)
            centre_xy, centre_xyz = np.zeros((0, 2)), np.zeros((0, 3))
            if first:  # a triangle with no edge inside its face can only take a point (cuts and swaps make no such triangle)
                first = False
                lone = np.flatnonzero((tw.reshape(-1, 3) < 0).all(1) & active[self.tface])
                if len(lone):
                    corners = self.xyz[tri[lone]].mean(1)
                    c_xy = self.xy[tri[lone]].mean(1)
                    c_xyz = self._lift(self.tface[lone], c_xy, corners)[0]
                    off = _norm(c_xyz - corners) > 1.5 * q.tol
                    centre, centre_xy, centre_xyz = lone[off], c_xy[off], c_xyz[off]
            ci = np.flatnonzero(cut)
            cut = np.zeros(len(t1), bool)
            if len(ci):  # one edge of each triangle at most, the worst first: the swaps after it thin out the rest
                taken = np.zeros(len(tri), bool)
                for _ in range(6):
                    ci = ci[~taken[t1[ci]] & ~taken[t2[ci]]]
                    if not len(ci):
                        break
                    pick = ci[_apart(gap[ci], t1[ci], t2[ci], len(tri))]
                    cut[pick] = True
                    taken[t1[pick]] = taken[t2[pick]] = True
            n_cut, n_centre = int(cut.sum()), len(centre)
            if not n_cut and not n_centre:
                return
            if len(tri) + 3 * (n_cut + n_centre) > self.max_triangles:
                raise MeshportError(f"This {self.kind} file needs too many triangles (over {self.max_triangles:,}); "
                                    "it may be damaged, or try a coarser detail")
            t1, k1, t2, k2, mid_xy, mid = (x[cut] for x in (t1, k1, t2, k2, mid_xy, mid))
            va, vb, vc, vd = tri[t1, k1], tri[t1, (k1 + 1) % 3], tri[t1, (k1 + 2) % 3], tri[t2, (k2 + 2) % 3]
            piled[self.tface[t1[_norm(self.nxy[va] - self.nxy[vb]) < NO_LENGTH]]] = True
            nv, nt = len(self.xyz), len(tri)
            m, cc = nv + np.arange(n_cut), nv + n_cut + np.arange(n_centre)
            corners = tri[centre]
            where = self.tface[centre]
            self.xy = np.concatenate([self.xy, mid_xy, centre_xy])
            self.xyz = np.concatenate([self.xyz, mid, centre_xyz])
            self.nxy = np.concatenate([self.nxy, (self.nxy[va] + self.nxy[vb]) / 2, self.nxy[corners].mean(1)])
            self.vface = np.concatenate([self.vface, self.tface[t1], where])
            self.off = np.concatenate([self.off, np.zeros(n_cut + n_centre)])
            self.gid = np.concatenate([self.gid, self.new_points(n_cut + n_centre).astype(self.gid.dtype)])
            # (a, b, c) and (b, a, d) on a cut edge a to b become (a, m, c), (m, b, c), (b, m, d) and (m, a, d); a
            # triangle taking a point at its centre becomes three around it. The first of each keeps its number.
            n1, n2 = nt + np.arange(n_cut), nt + n_cut + np.arange(n_cut)
            c1, c2 = nt + 2 * n_cut + np.arange(n_centre), nt + 2 * n_cut + n_centre + np.arange(n_centre)
            more = 2 * (n_cut + n_centre)
            self.tri = tri = np.concatenate([tri, np.empty((more, 3), tri.dtype)])
            self.tface = np.concatenate([self.tface, self.tface[t1], self.tface[t2], where, where])
            self.twin = tw = np.concatenate([tw, np.full(3 * more, -1, tw.dtype)])
            self.known = kn = np.concatenate([kn, np.zeros(3 * more, bool)])
            old = np.concatenate([t1 * 3 + (k1 + 1) % 3, t1 * 3 + (k1 + 2) % 3, t2 * 3 + (k2 + 1) % 3, t2 * 3 + (k2 + 2) % 3,
                                  centre * 3 + 1, centre * 3 + 2]).astype(tw.dtype)
            new = np.concatenate([n1 * 3 + 1, t1 * 3 + 2, n2 * 3 + 1, t2 * 3 + 2, c1 * 3, c2 * 3]).astype(tw.dtype)
            self._rewire(old, new)
            self._mates(t1 * 3, n2 * 3)
            self._mates(t1 * 3 + 1, n1 * 3 + 2)
            self._mates(n1 * 3, t2 * 3)
            self._mates(t2 * 3 + 1, n2 * 3 + 2)
            self._mates(centre * 3 + 1, c1 * 3 + 2)
            self._mates(centre * 3 + 2, c2 * 3 + 1)
            self._mates(c1 * 3 + 1, c2 * 3 + 2)
            tri[t1], tri[n1] = np.stack([va, m, vc], axis=1), np.stack([m, vb, vc], axis=1)
            tri[t2], tri[n2] = np.stack([vb, m, vd], axis=1), np.stack([m, va, vd], axis=1)
            tri[centre] = np.stack([corners[:, 0], corners[:, 1], cc], axis=1)
            tri[c1] = np.stack([corners[:, 1], corners[:, 2], cc], axis=1)
            tri[c2] = np.stack([corners[:, 2], corners[:, 0], cc], axis=1)
            active = np.zeros(len(self.surfaces), bool)
            active[self.tface[t1]] = True
            active[where] = True
            self._flip(np.concatenate([t1, n1, t2, n2, centre, c1, c2]))
            if round_ + 1 >= MAX_ROUNDS and (piled & active).any():
                active &= piled
                break
        kinds = sorted({self.surfaces[f].kind for f in np.flatnonzero(active)})
        raise MeshportError(f"A face of this {self.kind} file (a {kinds[0]}) couldn't be brought within the tolerance")
