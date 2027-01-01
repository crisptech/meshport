"""meshport against trimesh on the plain mesh formats (STL, PLY, OFF, 3MF, COLLADA), taking turns.

    python benchmarks/compare_mesh_formats.py CORPUS OUT.json [--engines trimesh,meshport] [--rounds 3]
                                             [--only SUBSTRING] [--facts-only] [--memory-limit MB]

CORPUS is what make_mesh_corpus.py made. For every file, each engine reads it and writes it back in
the same format, in a Python of its own, the engines taking turns file by file (the order swapped
every round), one process at a time: read and write times and the process's peak memory. trimesh
reads and writes the way Latheport 1.5 uses it (load_scene; STL merged into one mesh in world
space, mirrored parts turned outward; OFF and COLLADA from the scene merged into one mesh). Then,
once per engine and file, what each keeps: parts, names, colours, triangles, points, texture
coordinates, and whether the positions it reads back from what it wrote are the ones it read, bit
for bit. A child past 2 GB of memory is stopped (by its own process id) and its row says so.
Results, with paths relative to CORPUS, go to OUT.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
FORMATS = (".stl", ".ply", ".off", ".3mf", ".dae")
MEMORY_LIMIT = 2 << 30  # a child past this much memory is stopped, and its row says so


# ---- the reading side, in a child process

def _trimesh_load(path: str):
    import trimesh
    return trimesh.load_scene(path)


def _trimesh_save(scene, path: str) -> None:
    import trimesh
    fmt = Path(path).suffix.lstrip(".").lower()
    if fmt == "stl":  # as Latheport: every part in world space, mirrored ones turned outward
        verts, faces, offset = [], [], 0
        for node in scene.graph.nodes_geometry:
            matrix, name = scene.graph[node]
            g = scene.geometry[name]
            if not hasattr(g, "faces") or not len(g.faces):
                continue
            f = g.faces if np.linalg.det(matrix[:3, :3]) >= 0 else g.faces[:, ::-1]
            verts.append(trimesh.transform_points(g.vertices, matrix))
            faces.append(f + offset)
            offset += len(g.vertices)
        target = trimesh.Trimesh(np.concatenate(verts), np.concatenate(faces), process=False)
    elif fmt in ("3mf", "ply"):
        target = scene
        if fmt == "ply" and len(scene.geometry) == 1 and not hasattr(next(iter(scene.geometry.values())), "faces"):
            target = next(iter(scene.geometry.values()))  # a point cloud
    else:
        target = scene.to_mesh()
    data = target.export(file_type=fmt)
    Path(path).write_bytes(data.encode("utf-8") if isinstance(data, str) else data)


def _meshport_load(path: str):
    import meshport
    return meshport.load(path)


def _meshport_save(scene, path: str) -> None:
    import meshport
    meshport.save(scene, path)


def _peak_mb() -> float:
    import psutil
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / 2 ** 20


def child(engine: str, mode: str, src: str, dst: str) -> int:
    out: dict = {"engine": engine}
    if engine == "meshport":
        sys.path.insert(0, str(SRC))
        import meshport  # noqa: F401
        load, save = _meshport_load, _meshport_save
    else:
        import trimesh  # noqa: F401
        load, save = _trimesh_load, _trimesh_save
    out["import_mb"] = _peak_mb()
    try:
        start = time.perf_counter()
        scene = load(src)
        out["read_s"] = time.perf_counter() - start
        out["read_peak_mb"] = _peak_mb()
        if mode == "facts":
            out["facts"] = facts(engine, scene)
        start = time.perf_counter()
        save(scene, dst)
        out["write_s"] = time.perf_counter() - start
        out["peak_mb"] = _peak_mb()
        if mode == "facts":
            back = facts(engine, load(dst))
            out["back"] = {k: back[k] for k in ("parts", "triangles", "points", "positions")}
            out["round_trip_bit_for_bit"] = back["positions"] == out["facts"]["positions"]
        code = 0
    except Exception as e:  # noqa: BLE001 (every refusal and crash is counted)
        out["reason"] = f"{type(e).__name__}: {e}"[:400]
        code = 3
    print("\n@@" + json.dumps(out))
    return code


def _digest(points: list[np.ndarray]) -> str:
    """The positions as a set, to the last bit (order and duplicates don't count)."""
    if not points:
        return ""
    p = np.ascontiguousarray(np.concatenate(points).astype(np.float64)) + 0.0
    rows = np.unique(p.view(np.dtype((np.void, 24))).ravel())
    return hashlib.sha256(rows.tobytes()).hexdigest()[:16]


def _srgb8(rgb) -> tuple:
    c = np.clip(np.asarray(rgb, float)[:3], 0, 1)
    return tuple(round(float(v) * 255) for v in np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055))


def facts(engine: str, scene) -> dict:
    """What a reader kept, counted the same way for both engines (positions in each engine's own world)."""
    parts, names, colours, points, world = 0, [], set(), 0, []
    triangles = 0
    corner_colours = uvs = normals = False
    if engine == "meshport":
        for node, matrix in scene.walk():
            m = node.mesh
            if m is None:
                continue
            parts += 1
            names.append(node.name)
            triangles += int(np.maximum(m.face_sizes - 2, 0).sum())
            points += len(m.positions)
            world.append(m.positions @ matrix[:3, :3].T + matrix[:3, 3])
            for mat in node.materials:
                colours.add(_srgb8(mat.base_color))
            corner_colours |= m.colors is not None or getattr(m, "point_colors", None) is not None
            uvs |= bool(m.uvs)
            normals |= m.normals is not None
    else:
        for node in scene.graph.nodes_geometry:
            matrix, name = scene.graph[node]
            g = scene.geometry[name]
            parts += 1
            names.append(node)
            triangles += len(getattr(g, "faces", ()))
            points += len(g.vertices)
            world.append(g.vertices @ matrix[:3, :3].T + matrix[:3, 3])
            visual = getattr(g, "visual", None)
            kind = getattr(visual, "kind", None)
            if kind in ("face", "vertex"):
                corner_colours = True
            if hasattr(g, "colors") and len(g.colors):
                corner_colours = True
            material = getattr(visual, "material", None)
            if material is not None:
                c = getattr(material, "baseColorFactor", None)
                if c is None:
                    c = getattr(material, "main_color", None)
                if c is not None:
                    colours.add(tuple(int(v) for v in np.asarray(c)[:3]))
            if kind == "texture" and getattr(visual, "uv", None) is not None:
                uvs = True
    return {"parts": parts, "names": names[:50], "triangles": triangles, "points": points,
            "material_colours": sorted(colours)[:50], "corner_colours": corner_colours, "uvs": uvs,
            "normals": normals, "positions": _digest(world)}


# ---- the measuring side

def run(engine: str, mode: str, src: Path, dst: Path, timeout: float) -> dict:
    if dst.exists():
        dst.unlink()
    import psutil
    start = time.perf_counter()
    with tempfile.TemporaryFile("w+", errors="replace") as so, tempfile.TemporaryFile("w+", errors="replace") as se:
        proc = subprocess.Popen([sys.executable, "-I", str(Path(__file__).resolve()), "--child", engine, mode, str(src),
                                 str(dst)], stdout=so, stderr=se, text=True)
        # the child and what it starts (a virtual environment's python.exe starts the real interpreter as a
        # process of its own): their memory together, and they alone are stopped past the limits
        watch, stopped = psutil.Process(proc.pid), None
        while proc.poll() is None:
            try:
                tree = [watch, *watch.children(recursive=True)]
                rss = sum(p.memory_info().rss for p in tree)
            except psutil.Error:
                tree, rss = [], 0
            if rss > MEMORY_LIMIT:
                stopped = f"stopped at {MEMORY_LIMIT / 2 ** 20:,.0f} MB of memory"
            elif time.perf_counter() - start > timeout:
                stopped = f"still running after {timeout:.0f} s"
            if stopped:
                for p in reversed(tree):
                    try:
                        p.kill()
                    except psutil.Error:
                        pass
                proc.wait()
                return {"exit_code": None, "reason": stopped}
            time.sleep(0.02)
        so.seek(0)
        se.seek(0)
        stdout, stderr = so.read(), se.read()
    out = {"exit_code": proc.returncode, "process_s": time.perf_counter() - start}
    for line in stdout.splitlines():
        if line.startswith("@@"):
            out.update(json.loads(line[2:]))
    if proc.returncode not in (0, 3) and "reason" not in out:
        out["reason"] = "crashed: " + (stderr.strip().splitlines() or ["no message"])[-1][:300]
    return out


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        return child(*sys.argv[2:6])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("corpus", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--engines", default="trimesh,meshport")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--only", default="")
    ap.add_argument("--facts-only", action="store_true")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--memory-limit", type=float, default=2048, help="MB a child may take (2,048)")
    args = ap.parse_args()
    global MEMORY_LIMIT
    MEMORY_LIMIT = int(args.memory_limit * 2 ** 20)
    engines = args.engines.split(",")
    truth = json.loads((args.corpus / "truth.json").read_text(encoding="utf-8"))
    files = [args.corpus / name for name in truth if any(s in name for s in args.only.split(","))
             and Path(name).suffix in FORMATS]
    results = {"engines": engines, "rounds": args.rounds, "files": {}}
    scratch = Path(tempfile.mkdtemp(prefix="mesh-compare-"))
    for path in files:
        rel = path.relative_to(args.corpus).as_posix()
        row = results["files"][rel] = {"bytes": path.stat().st_size, "truth": truth[rel], "runs": {e: [] for e in engines}}
        if not args.facts_only:
            for r in range(args.rounds):
                for engine in engines if r % 2 == 0 else engines[::-1]:
                    got = run(engine, "time", path, scratch / f"{engine}{path.suffix}", args.timeout)
                    row["runs"][engine].append({k: got.get(k) for k in ("exit_code", "read_s", "write_s", "read_peak_mb",
                                                                        "peak_mb", "import_mb", "reason")})
        for engine in engines:
            got = run(engine, "facts", path, scratch / f"{engine}-facts{path.suffix}", args.timeout)
            row[engine] = {k: got.get(k) for k in ("exit_code", "reason", "facts", "back", "round_trip_bit_for_bit")}
            ok = [x for x in row["runs"][engine] if x["exit_code"] == 0]
            for key in ("read_s", "write_s", "peak_mb", "read_peak_mb"):
                row[engine]["median_" + key] = statistics.median(x[key] for x in ok) if ok else None
        print(rel, " | ".join(f"{e}: {row[e].get('median_read_s') or 0:.3f}s/{row[e].get('median_write_s') or 0:.3f}s "
                              f"{row[e].get('median_peak_mb') or 0:.0f}MB {row[e].get('reason') or ''}" for e in engines), flush=True)
        args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
