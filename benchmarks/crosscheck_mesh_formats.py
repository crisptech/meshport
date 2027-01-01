"""Cross-check meshport and trimesh on the plain mesh formats, both ways.

    python benchmarks/crosscheck_mesh_formats.py CORPUS OUT.json [--only SUBSTRING]

For every file of CORPUS (made by make_mesh_corpus.py): (1) meshport and trimesh each read it;
(2) meshport writes it again in the same format and trimesh reads what meshport wrote. Each time
the two readings are compared in the file's own numbers (meshport's meters and Y up turned back
into the file's unit and axes, since trimesh keeps a file's numbers as they are): parts, triangles,
and every triangle with its corners in their winding order (lined up to 6 digits of the model's
size, the place a triangle starts at taken to be its smallest corner, then the largest difference
between the two as a share of that size), and points for clouds. Written back, meshport's two
readings are compared too, in meters with Y up. One child process per file. Paths in OUT.json are relative to CORPUS.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
FORMATS = (".stl", ".ply", ".off", ".3mf", ".dae")
_3MF_UNITS = {"micron": 1e-6, "millimeter": 1e-3, "centimeter": 1e-2, "inch": 0.0254, "foot": 0.3048, "meter": 1.0}
_DAE_AXES = {"Y_UP": np.eye(3), "Z_UP": np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]),
             "X_UP": np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])}


def frame(path: Path) -> tuple[np.ndarray, float]:
    """(file axes -> scene axes, meters per file unit) as meshport reads path."""
    fmt = path.suffix.lower()
    z_up = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])
    if fmt == ".stl":
        return z_up, 1e-3
    if fmt == ".3mf":
        import zipfile
        with zipfile.ZipFile(path) as z:
            head = z.read(next(n for n in z.namelist() if n.lower() == "3d/3dmodel.model"))[:4096]
        m = re.search(rb'unit\s*=\s*"(\w+)"', head)
        return z_up, _3MF_UNITS[m.group(1).decode()] if m else 1e-3
    if fmt == ".dae":
        text = path.read_bytes()[:1 << 16]
        m = re.search(rb'meter\s*=\s*"([^"]+)"', text)
        up = re.search(rb"<up_axis>\s*(\w+)\s*</up_axis>", text)
        return _DAE_AXES[up.group(1).decode() if up else "Y_UP"], float(m.group(1)) if m else 1.0
    return np.eye(3), 1.0


def meshport_reading(path: Path, file_numbers: bool = True) -> dict:
    sys.path.insert(0, str(SRC))
    import meshport
    scene = meshport.load(path)
    axes, scale = frame(path) if file_numbers else (np.eye(3), 1.0)
    tris, points, parts = [], [], 0
    for node, w in scene.walk():
        m = node.mesh
        if m is None:
            continue
        parts += 1
        p = (m.positions @ w[:3, :3].T + w[:3, 3]) @ axes / scale  # back to the file's numbers
        if len(m.face_sizes):
            tris.append(p[m.corners[m.triangles()]])
        else:
            points.append(p)
    return {"parts": parts, "tris": np.concatenate(tris) if tris else np.zeros((0, 3, 3)),
            "points": np.concatenate(points) if points else np.zeros((0, 3))}


def trimesh_reading(path: Path) -> dict:
    import trimesh
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scene = trimesh.load_scene(str(path))
    tris, points, parts = [], [], 0
    for node in scene.graph.nodes_geometry:
        matrix, name = scene.graph[node]
        g = scene.geometry[name]
        parts += 1
        p = g.vertices @ matrix[:3, :3].T + matrix[:3, 3]
        if len(getattr(g, "faces", ())):
            tris.append(p[g.faces])
        else:
            points.append(p)
    return {"parts": parts, "tris": np.concatenate(tris) if tris else np.zeros((0, 3, 3)),
            "points": np.concatenate(points) if points else np.zeros((0, 3))}


def canonical(tris: np.ndarray, size: float) -> tuple[np.ndarray, np.ndarray]:
    """(triangles as rows to 6 digits of size, the same rows as they are), each starting at its smallest
    corner with its winding kept, sorted: two readings line up row for row where they have the same
    triangles, and the second says how far apart they are."""
    if not len(tris):
        return np.zeros((0, 9)), np.zeros((0, 9))
    q = np.round(tris / size, 6) + 0.0

    def less(a, b):
        return (a[:, 0] < b[:, 0]) | (a[:, 0] == b[:, 0]) & ((a[:, 1] < b[:, 1]) | (a[:, 1] == b[:, 1]) & (a[:, 2] < b[:, 2]))

    start = np.where(less(q[:, 1], q[:, 0]), 1, 0)
    start = np.where(less(q[:, 2], q[np.arange(len(q)), start]), 2, start)
    order = (start[:, None] + np.arange(3)) % 3
    rolled = q[np.arange(len(q))[:, None], order].reshape(len(q), 9)
    raw = (tris / size)[np.arange(len(q))[:, None], order].reshape(len(q), 9)
    rank = np.lexsort(rolled.T[::-1])
    return rolled[rank], raw[rank]


def compare(a: dict, b: dict) -> dict:
    every = np.concatenate([a["tris"].reshape(-1, 3), a["points"], b["tris"].reshape(-1, 3), b["points"]])
    size = float(np.ptp(every, axis=0).max()) if len(every) else 1.0
    out = {"parts": [a["parts"], b["parts"]], "triangles": [len(a["tris"]), len(b["tris"])],
           "points": [len(a["points"]), len(b["points"])]}
    (ca, ra), (cb, rb) = canonical(a["tris"], size or 1.0), canonical(b["tris"], size or 1.0)
    out["same_triangles"] = ca.shape == cb.shape and bool((np.abs(ca - cb) <= 2e-6).all())
    if out["same_triangles"] and len(ra):
        out["largest_difference"] = float(np.abs(ra - rb).max())  # as a share of the model's size
    if not out["same_triangles"] and ca.shape == cb.shape and len(ra):
        # numbers a reader rounds (to 32 bits, say) can land on the other side of the 6th digit: match
        # each triangle with the nearest of the other reading's instead, one to one
        from scipy.spatial import cKDTree
        far, nearest = cKDTree(rb).query(ra)
        if len(np.unique(nearest)) == len(nearest) and far.max() <= 1e-5:
            out["same_triangles"], out["matched_by_nearest"] = True, True
            out["largest_difference"] = float(np.abs(ra - rb[nearest]).max())
        else:  # corners nearly tied may start a triangle at another corner: match corner sets, then compare windings
            def corner_sets(t):
                t = t / (size or 1.0)
                order = np.lexsort((t[:, :, 2], t[:, :, 1], t[:, :, 0]), axis=1)
                return np.take_along_axis(t, order[:, :, None], 1).reshape(len(t), 9)
            sa, sb = corner_sets(a["tris"]), corner_sets(b["tris"])
            far, nearest = cKDTree(sb).query(sa)
            na = np.cross(a["tris"][:, 1] - a["tris"][:, 0], a["tris"][:, 2] - a["tris"][:, 0])
            nb = np.cross(b["tris"][:, 1] - b["tris"][:, 0], b["tris"][:, 2] - b["tris"][:, 0])[nearest]
            if len(np.unique(nearest)) == len(nearest) and far.max() <= 1e-5 and (np.einsum("ij,ij->i", na, nb) > 0).all():
                out["same_triangles"], out["matched_by_nearest"] = True, True
                out["largest_difference"] = float(np.abs(sa - sb[nearest]).max())
    if not out["same_triangles"] and ca.shape == cb.shape:
        flipped, _ = canonical(a["tris"][:, ::-1], size or 1.0)
        out["same_but_turned"] = bool((np.abs(flipped - cb) <= 2e-6).all())
    pa, pb = (np.unique(np.round(x / (size or 1.0), 6), axis=0) for x in (a["points"], b["points"]))
    out["same_points"] = pa.shape == pb.shape and bool((np.abs(pa - pb) <= 2e-6).all())
    out["agree"] = out["same_triangles"] and out["same_points"] and a["parts"] == b["parts"]
    return out


def child(src: str, scratch: str) -> int:
    path, out = Path(src), {}
    try:
        mine = meshport_reading(path)
    except Exception as e:  # noqa: BLE001 (a refusal is a row of its own)
        out["meshport_error"] = f"{type(e).__name__}: {e}"[:300]
        mine = None
    try:
        theirs = trimesh_reading(path)
    except Exception as e:  # noqa: BLE001
        out["trimesh_error"] = f"{type(e).__name__}: {e}"[:300]
        theirs = None
    if mine is not None and theirs is not None:
        out["read"] = compare(mine, theirs)
    if mine is not None:
        import meshport
        written = Path(scratch) / f"written{path.suffix}"
        try:
            meshport.save(meshport.load(path), written)
            out["written_back"] = compare(meshport_reading(written), trimesh_reading(written))
            again = compare(meshport_reading(path, False), meshport_reading(written, False))  # in meters, Y up
            out["written_back"]["meshport_again"] = {k: again[k] for k in ("parts", "triangles", "same_triangles")
                                                     if k in again} | {"largest_difference": again.get("largest_difference")}
        except Exception as e:  # noqa: BLE001
            out["written_error"] = f"{type(e).__name__}: {e}"[:300]
    print("\n@@" + json.dumps(out))
    return 0


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        return child(sys.argv[2], sys.argv[3])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("corpus", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    truth = json.loads((args.corpus / "truth.json").read_text(encoding="utf-8"))
    rows = {}
    scratch = tempfile.mkdtemp(prefix="mesh-crosscheck-")
    for name in truth:
        if Path(name).suffix not in FORMATS or not any(s in name for s in args.only.split(",")):
            continue
        done = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "--child", str(args.corpus / name), scratch],
                              capture_output=True, text=True, errors="replace", check=False, timeout=1200)
        row = {"exit_code": done.returncode}
        for line in done.stdout.splitlines():
            if line.startswith("@@"):
                row.update(json.loads(line[2:]))
        if done.returncode and "meshport_error" not in row:
            row["crash"] = (done.stderr.strip().splitlines() or ["?"])[-1][:300]
        rows[name] = row
        print(name, json.dumps({k: v for k, v in row.items() if k != "exit_code"})[:300], flush=True)
        args.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
