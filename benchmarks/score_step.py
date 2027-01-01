"""Score meshport's STEP reader against gmsh (OpenCASCADE) on a folder of STEP parts.

    python benchmarks/score_step.py CORPUS [--detail normal] [--runs 3] [--only NAME] [--quick]

CORPUS holds generated/*.step with truth.json (see make_step_corpus.py) and nist/files/*.stp (the
NIST MBE PMI test cases). Needs gmsh, scipy and psutil. For every part, both engines convert it to
binary STL at the same detail level, each in a fresh Python, taking turns; a very fine gmsh mesh is
the reference. The parts are untrusted data: the converting Pythons run isolated (-I). Results go
to benchmarks/results/m5-step.json with paths relative to CORPUS; the STL files stay in CORPUS.

Before any part is scored, three controls must fail their check: a mesh scaled by 1% (volume), a
mesh with one triangle taken out (watertight) and a mesh moved by 1% of its diagonal (distance).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
DETAIL = {"coarse": (20, 12), "normal": (50, 24), "fine": (150, 48)}  # as the gmsh route has them
# the fine gmsh mesh everything is measured against: (largest triangle as a share of the part's size,
# steps per circle, smallest triangle as a share); the next one down when gmsh can't make the finest
REFERENCE = ((200, 100, 20000), (120, 72, 10000), (80, 48, 5000))
VOLUME_MARK = 0.1        # percent off the reference volume a part may be
DISTANCE_MARK = 0.1      # percent of the diagonal the surfaces may be apart at worst
SAMPLES = 10_000
NEW_CODE = ("step.py", "step21.py", "stepgeom.py", "stepmesh.py", "stl.py")


# ---- the converting side: one part, one engine, one fresh Python

def child(engine: str, src: str, dst: str, detail: str) -> int:
    start = time.perf_counter()
    out = {"engine": engine}
    code = 0
    try:
        if engine == "ours":
            sys.path.insert(0, str(SRC))
            import meshport
            from meshport import step
            try:
                scene = step.read(Path(src).read_bytes(), detail=detail)
                Path(dst).write_bytes(meshport.write(scene, "stl"))
            except meshport.MeshportError as e:
                out["reason"], code = str(e), 3
        else:
            import gmsh
            level = int(detail) if engine == "ref" else None
            share, steps, least = REFERENCE[level] if engine == "ref" else (*DETAIL[detail], 5000)
            out["reference_level"] = level
            gmsh.initialize(interruptible=False)
            try:  # the same calls and options as Latheport's route (latheport/converters/cad.py)
                gmsh.option.setNumber("General.Terminal", 0)
                # the reference is read as the file has it: sewing loses the solids of parts with
                # spheres, cone tips or rounded corners, and nothing can be meshed after that
                gmsh.option.setNumber("Geometry.OCCSewFaces", 0 if engine == "ref" else 1)
                gmsh.option.setNumber("Geometry.OCCMakeSolids", 0 if engine == "ref" else 1)
                gmsh.model.add("part")
                gmsh.model.occ.importShapes(src)
                gmsh.model.occ.synchronize()
                if not gmsh.model.getEntities(3) and engine != "ref":
                    gmsh.model.occ.removeAllDuplicates()
                    gmsh.model.occ.synchronize()
                if not gmsh.model.getEntities(2):
                    raise ValueError("No surfaces found in this CAD file")
                x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(-1, -1)
                diag = ((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2) ** 0.5 or 1.0
                if engine == "ref":
                    out["kernel_volume"] = sum(gmsh.model.occ.getMass(3, t) for _, t in gmsh.model.getEntities(3))
                    out["kernel_area"] = sum(gmsh.model.occ.getMass(2, t) for _, t in gmsh.model.getEntities(2))
                    out["solids"], out["faces"] = len(gmsh.model.getEntities(3)), len(gmsh.model.getEntities(2))
                gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", steps)
                gmsh.option.setNumber("Mesh.MeshSizeMax", diag / share)
                gmsh.option.setNumber("Mesh.MeshSizeMin", diag / least)
                gmsh.option.setNumber("Mesh.Binary", 1)
                gmsh.option.setNumber("Mesh.StlOneSolidPerSurface", 0)
                gmsh.model.mesh.generate(2)
                gmsh.write(dst)
            except Exception as e:  # noqa: BLE001 (gmsh raises plain Exception for every refusal)
                out["reason"], code = str(e), 3
            finally:
                gmsh.finalize()
    except Exception as e:  # noqa: BLE001 (anything else is a crash, and is counted as one)
        out["reason"], code = f"{type(e).__name__}: {e}", 4
    out["seconds_inside"] = time.perf_counter() - start
    try:
        import psutil
        info = psutil.Process().memory_info()
        out["peak_mb"] = getattr(info, "peak_wset", info.rss) / 2 ** 20
    except ImportError:
        out["peak_mb"] = None
    print("\n@@" + json.dumps(out))
    return code


def convert(engine: str, src: Path, dst: Path, detail: str, timeout: float = 900) -> dict:
    """Run one conversion in its own isolated Python; the wall time is the whole process."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    start = time.perf_counter()
    try:
        done = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "--child", engine, str(src), str(dst), detail],
                              capture_output=True, text=True, timeout=timeout, errors="replace", check=False)
    except subprocess.TimeoutExpired:
        return {"exit_code": None, "reason": f"still running after {timeout:.0f} s", "seconds": timeout}
    wall = time.perf_counter() - start
    out = {"exit_code": done.returncode, "seconds": wall}
    for line in done.stdout.splitlines():
        if line.startswith("@@"):
            out.update(json.loads(line[2:]))
    if done.returncode not in (0, 3) and "reason" not in out:
        out["reason"] = "crashed: " + (done.stderr.strip().splitlines() or ["no message"])[-1][:300]
    if done.returncode == 0 and not dst.exists():
        out["exit_code"], out["reason"] = 5, "no file written"
    return out


# ---- the measuring side

def load_stl(path: Path):
    """(T, 3, 3) float64 corners of a binary STL."""
    import numpy as np
    raw = path.read_bytes()
    count = int.from_bytes(raw[80:84], "little")
    if len(raw) != 84 + 50 * count:
        raise ValueError(f"{path.name} is not a binary STL")
    rec = np.frombuffer(raw, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84, count=count)
    return rec["v"].astype(np.float64)


def open_edges(tri) -> int:
    """How many edges are not shared by exactly two triangles, corners welded where they are equal."""
    import numpy as np
    if not len(tri):
        return 0
    _, index = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    f = index.reshape(-1, 3)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return int(np.count_nonzero(counts != 2))


def volume_area(tri) -> tuple[float, float]:
    import numpy as np
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    centre = tri.reshape(-1, 3).mean(0)  # about the middle, so a part far from the origin loses no digits
    a, b, c = a - centre, b - centre, c - centre
    volume = abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6)
    area = float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)
    return volume, area


def diagonal(tri) -> float:
    import numpy as np
    p = tri.reshape(-1, 3)
    return float(np.linalg.norm(p.max(0) - p.min(0)))


def split_long(tri, limit: float):
    """The same surface in triangles whose edges are all at most limit (longest edge halved)."""
    import numpy as np
    done, work = [], tri
    for _ in range(60):
        if not len(work):
            break
        edges = np.linalg.norm(work - np.roll(work, -1, axis=1), axis=2)
        big = edges.max(1) > limit
        done.append(work[~big])
        work, k = work[big], edges[big].argmax(1)
        rows = np.arange(len(work))
        a, b, c = work[rows, k], work[rows, (k + 1) % 3], work[rows, (k + 2) % 3]
        m = (a + b) / 2
        work = np.concatenate([np.stack([a, m, c], 1), np.stack([m, b, c], 1)])
    return np.concatenate(done)


def point_triangle(p, a, b, c):
    """Distance from each point to its triangle (Ericson, Real-Time Collision Detection 5.1.5)."""
    import numpy as np
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        v, w = vb / denom, vc / denom
        closest = a + ab * v[:, None] + ac * w[:, None]                       # inside the face
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        closest = np.where(((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0))[:, None], b + (c - b) * t[:, None], closest)
        t = d2 / (d2 - d6)
        closest = np.where(((vb <= 0) & (d2 >= 0) & (d6 <= 0))[:, None], a + ac * t[:, None], closest)
        t = d1 / (d1 - d3)
        closest = np.where(((vc <= 0) & (d1 >= 0) & (d3 <= 0))[:, None], a + ab * t[:, None], closest)
    closest = np.where(((d6 >= 0) & (d5 <= d6))[:, None], c, closest)
    closest = np.where(((d3 >= 0) & (d4 <= d3))[:, None], b, closest)
    closest = np.where(((d1 <= 0) & (d2 <= 0))[:, None], a, closest)
    closest = np.where(np.isfinite(closest), closest, a)  # a triangle with no area
    return np.linalg.norm(p - closest, axis=1)


class Surface:
    """A mesh that points can be measured against, exactly: the nearest triangle is among those
    whose centres lie within the nearest centre's distance plus two thirds of the longest edge."""

    def __init__(self, tri, diag: float):
        from scipy.spatial import cKDTree
        self.limit = diag / 150
        self.tri = split_long(tri, self.limit)
        self.tree = cKDTree(self.tri.mean(1))

    def distance(self, points):
        import numpy as np
        near, _ = self.tree.query(points)
        out = np.empty(len(points))
        for lo in range(0, len(points), 2000):
            p = points[lo:lo + 2000]
            hits = self.tree.query_ball_point(p, near[lo:lo + 2000] + 0.667 * self.limit)
            sizes = np.array([len(h) for h in hits])
            which = np.repeat(np.arange(len(p)), sizes)
            t = self.tri[np.concatenate([np.asarray(h, np.int64) for h in hits])]
            d = point_triangle(p[which], t[:, 0], t[:, 1], t[:, 2])
            out[lo:lo + 2000] = np.minimum.reduceat(d, np.concatenate(([0], np.cumsum(sizes)[:-1])))
        return out


def sample(tri, count: int, seed: int = 5):
    """Points spread evenly over the surface (the same ones every run)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    pick = rng.choice(len(tri), count, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(count)), rng.random(count)
    t = tri[pick]
    return t[:, 0] * (1 - r1)[:, None] + t[:, 1] * (r1 * (1 - r2))[:, None] + t[:, 2] * (r1 * r2)[:, None]


def spread(d, diag: float) -> dict:
    import numpy as np
    return {"median": float(np.median(d) / diag * 100), "p95": float(np.percentile(d, 95) / diag * 100),
            "worst": float(d.max() / diag * 100)}


def measure(tri, ref_tri, ref_surface, ref_volume: float, ref_area: float, diag: float, exact: dict | None) -> dict:
    """Everything about one mesh, with each check marked pass, fail or not tested."""
    out = {"triangles": len(tri), "open_edges": open_edges(tri)}
    out["watertight"] = "pass" if out["open_edges"] == 0 and len(tri) else "fail"
    volume, area = volume_area(tri)
    out.update(volume=volume, area=area, volume_off_reference=abs(volume - ref_volume) / ref_volume * 100,
               area_off_reference=abs(area - ref_area) / ref_area * 100)
    out["volume_check"] = "pass" if out["volume_off_reference"] <= VOLUME_MARK else "fail"
    if exact and exact["truth"] == "formula":
        out["volume_off_exact"] = abs(volume - exact["volume_mm3"]) / exact["volume_mm3"] * 100
        out["area_off_exact"] = abs(area - exact["area_mm2"]) / exact["area_mm2"] * 100
        out["exact_check"] = "pass" if out["volume_off_exact"] <= VOLUME_MARK else "fail"
    else:
        out["exact_check"] = "not tested"
    to_ref = spread(ref_surface.distance(sample(tri, SAMPLES)), diag)
    back = spread(Surface(tri, diag).distance(sample(ref_tri, SAMPLES)), diag)
    out["distance_to_reference"], out["distance_from_reference"] = to_ref, back
    out["distance_worst"] = max(to_ref["worst"], back["worst"])
    out["distance_p95"] = max(to_ref["p95"], back["p95"])
    out["distance_check"] = "pass" if out["distance_worst"] <= DISTANCE_MARK else "fail"
    return out


def controls(tri) -> list[dict]:
    """Each check on a good mesh (must pass) and on the same mesh spoiled (must fail)."""
    import numpy as np
    diag = diagonal(tri)
    surface = Surface(tri, diag)
    volume, area = volume_area(tri)
    shift = np.full(3, 0.01 * diag / np.sqrt(3))
    rows = []
    for name, check, good, spoiled in (
            ("part scaled by 1%", "volume_check", tri, tri * 1.01),
            ("one triangle removed", "watertight", tri, tri[1:]),
            ("part moved by 1% of its diagonal", "distance_check", tri, tri + shift)):
        ok = measure(good, tri, surface, volume, area, diag, None)
        bad = measure(spoiled, tri, surface, volume, area, diag, None)
        rows.append({"control": name, "check": check, "untouched": ok[check], "spoiled": bad[check],
                     "spoiled_value": {"volume_check": bad["volume_off_reference"], "watertight": bad["open_edges"],
                                       "distance_check": bad["distance_worst"]}[check],
                     "caught": ok[check] == "pass" and bad[check] == "fail"})
    return rows


MEASURES = (("volume_off_reference", 0.005), ("area_off_reference", 0.005), ("distance_p95", 0.002), ("distance_worst", 0.005),
            ("triangles", 0), ("seconds", 0.05), ("peak_mb", 5))  # smaller wins; the second number is a tie band


def verdict(ours, theirs, band) -> str:
    if ours is None or theirs is None:
        return "not tested"
    if abs(ours - theirs) <= max(band, 0.05 * max(abs(ours), abs(theirs))):
        return "tie"
    return "win" if ours < theirs else "loss"


def folder_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        return child(*sys.argv[2:6])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("corpus", type=Path)
    ap.add_argument("--detail", default="normal", choices=list(DETAIL))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--only", default="", help="only parts whose name contains this")
    ap.add_argument("--quick", action="store_true", help="one run of ours, gmsh's files from the last full run")
    ap.add_argument("--timeout", type=float, default=300, help="seconds one conversion may take")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "m5-step.json")
    args = ap.parse_args()
    corpus = args.corpus.resolve()
    truth = json.loads((corpus / "generated" / "truth.json").read_text(encoding="utf-8"))
    parts = [(p.stem, p, truth.get(p.stem)) for p in sorted((corpus / "generated").glob("*.step"))]
    # the "AP203 with PMI" files are the geometry-only ones again with drawings added: left out
    parts += [(p.stem, p, None) for p in sorted((corpus / "nist" / "files").glob("*.stp")) if not p.stem.endswith("_ap203")]
    parts = [p for p in parts if args.only in p[0]]
    cache = corpus / "out" / "gmsh-cache.json"
    cached = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    # a part's row is kept between runs for as long as the code and the settings that made it stay the same
    code = [SRC / "meshport" / f for f in NEW_CODE] + [Path(__file__).resolve()]
    signature = hashlib.sha256(b"".join(f.read_bytes() for f in code) + f"{args.detail} {args.runs} {args.timeout}".encode()).hexdigest()
    kept = corpus / "out" / "rows" / args.detail
    kept.mkdir(parents=True, exist_ok=True)

    rows, control_rows = [], None
    for name, src, exact in parts:
        row = {"part": name, "file": src.relative_to(corpus).as_posix(), "bytes": src.stat().st_size,
               "exact": exact and {k: exact[k] for k in ("truth", "volume_mm3", "area_mm2", "unit")}}
        ref_stl, ref_json = corpus / "ref" / f"{name}.stl", corpus / "ref" / f"{name}.json"
        row_file = kept / f"{name}.json"
        saved = json.loads(row_file.read_text(encoding="utf-8")) if row_file.exists() and not args.quick else {}
        if saved.get("signature") == signature:
            rows.append(saved["row"])
            if control_rows is None and exact and "failed" not in saved["row"]["reference"]:
                control_rows = controls(load_stl(ref_stl))
            print(f"{name[:30]:30s} kept from the last run", flush=True)
            continue
        known = json.loads(ref_json.read_text(encoding="utf-8")) if ref_json.exists() else {}
        if not (ref_stl.exists() and known.get("exit_code") == 0) and not known.get("gave_up"):
            for level in range(len(REFERENCE)):
                info = convert("ref", src, ref_stl, str(level), timeout=900)
                if info.get("exit_code") == 0:
                    break
            else:
                info["gave_up"] = True  # not tried again on the next run
            ref_json.write_text(json.dumps(info), encoding="utf-8")
        ref = json.loads(ref_json.read_text(encoding="utf-8"))
        runs = {"ours": [], "gmsh": []}
        engines = ("ours",) if args.quick else ("ours", "gmsh")
        for turn in range(1 if args.quick else args.runs):
            for engine in (engines if turn % 2 == 0 else engines[::-1]):  # taking turns
                if any(r["exit_code"] is None for r in runs[engine]):
                    continue  # it ran out of time on this part once: not again
                runs[engine].append(convert(engine, src, corpus / "out" / engine / f"{name}.stl", args.detail, args.timeout))
        if args.quick:
            runs["gmsh"] = cached.get(name, [])
        else:
            cached[name] = runs["gmsh"]
        ref_tri = None
        if ref.get("exit_code") == 0:
            ref_tri = load_stl(ref_stl)
            diag = diagonal(ref_tri)
            ref_volume, ref_area = volume_area(ref_tri)
            ref_surface = Surface(ref_tri, diag)
            row["reference"] = {"triangles": len(ref_tri), "volume": ref_volume, "area": ref_area, "diagonal": diag,
                                "open_edges": open_edges(ref_tri), "kernel_volume": ref.get("kernel_volume"),
                                "kernel_area": ref.get("kernel_area"), "solids": ref.get("solids"), "faces": ref.get("faces"),
                                "level": dict(zip(("largest_triangle_share", "steps_per_circle", "smallest_triangle_share"),
                                                  REFERENCE[ref.get("reference_level") or 0]))}
            if control_rows is None and exact:
                control_rows = controls(ref_tri)
        else:
            row["reference"] = {"failed": ref.get("reason", "no reference")}
        for engine in ("ours", "gmsh"):
            got = runs[engine]
            e = {"opened": bool(got) and all(r["exit_code"] == 0 for r in got), "exit_codes": [r["exit_code"] for r in got]}
            if not got:
                e["reason"] = "not run"
            elif not e["opened"]:
                e["reason"] = next(r.get("reason", "") for r in got if r["exit_code"] != 0)
                e["refused"] = all(r["exit_code"] == 3 for r in got)
            e["seconds"] = statistics.median(r["seconds"] for r in got) if got and not args.quick else None
            if args.quick and engine == "ours" and got:
                e["seconds"] = got[0]["seconds"]
            peaks = [r["peak_mb"] for r in got if r.get("peak_mb")]
            e["peak_mb"] = statistics.median(peaks) if peaks else None
            stl = corpus / "out" / engine / f"{name}.stl"
            if e["opened"] and ref_tri is not None and stl.exists():
                e.update(measure(load_stl(stl), ref_tri, ref_surface, ref_volume, ref_area, diag, exact))
            else:
                e.update(watertight="not tested", volume_check="not tested", exact_check="not tested", distance_check="not tested")
            row[engine] = e
        row["versus"] = {m: verdict(row["ours"].get(m), row["gmsh"].get(m), band) for m, band in MEASURES}
        rows.append(row)
        if not args.quick:
            row_file.write_text(json.dumps({"signature": signature, "row": row}), encoding="utf-8")
        o, g = row["ours"], row["gmsh"]
        print(f"{name[:30]:30s} ours {'ok ' if o['opened'] else 'NO '} wt {o['watertight'][:4]:4s} vol {o.get('volume_off_reference', -1):7.4f}% "
              f"dist {o.get('distance_worst', -1):7.4f}% tri {o.get('triangles', 0):7d} {o['seconds'] or 0:6.2f}s | gmsh "
              f"{'ok ' if g['opened'] else 'NO '} wt {g['watertight'][:4]:4s} vol {g.get('volume_off_reference', -1):7.4f}% "
              f"dist {g.get('distance_worst', -1):7.4f}% tri {g.get('triangles', 0):7d} {g['seconds'] or 0:6.2f}s"
              + ("" if o["opened"] else f"\n      ours: {o.get('reason', '')[:200]}"), flush=True)
    if not args.quick:
        cache.write_text(json.dumps(cached), encoding="utf-8")

    totals = {}
    for engine in ("ours", "gmsh"):
        t = {"parts": len(rows), "opened": sum(r[engine]["opened"] for r in rows)}
        for check in ("watertight", "volume_check", "exact_check", "distance_check"):
            for state in ("pass", "fail", "not tested"):
                t[f"{check}: {state}"] = sum(r[engine][check] == state for r in rows)
        totals[engine] = t
    totals["versus"] = {m: {v: sum(r["versus"][m] == v for r in rows) for v in ("win", "tie", "loss", "not tested")}
                        for m, _ in MEASURES}
    sizes = {"new_code_bytes": sum((SRC / "meshport" / f).stat().st_size for f in NEW_CODE if (SRC / "meshport" / f).exists())}
    try:
        import importlib.metadata as md

        import gmsh
        files = [Path(str(f.locate())) for f in md.files("gmsh") or []]
        sizes["gmsh_bytes"] = sum(f.stat().st_size for f in files if f.is_file())
        sizes["gmsh_version"] = gmsh.__version__
    except (ImportError, OSError) as e:
        sizes["gmsh_bytes"], sizes["gmsh_note"] = None, str(e)
    result = {"detail": args.detail, "runs": 1 if args.quick else args.runs, "quick": args.quick,
              "marks": {"volume_percent": VOLUME_MARK, "distance_percent_of_diagonal": DISTANCE_MARK, "samples": SAMPLES,
                        "seconds_allowed": args.timeout,
                        "reference_levels": [list(level) for level in REFERENCE]},
              "controls": control_rows, "totals": totals, "sizes": sizes, "parts": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not args.only:
        args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({"controls": control_rows, "totals": totals, "sizes": sizes}, indent=1))
    caught = control_rows is not None and all(c["caught"] for c in control_rows)
    if not caught:
        print("CONTROLS NOT CAUGHT: the checks above prove nothing", file=sys.stderr)
    return 0 if caught else 2


if __name__ == "__main__":
    sys.exit(main())
