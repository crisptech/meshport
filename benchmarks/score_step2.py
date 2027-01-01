"""Round 2 of scoring meshport's STEP reader against gmsh: every detail level, and gmsh two ways.
The same for its BREP reader, with --format brep, and its IGES reader, with --format iges.

    python benchmarks/score_step2.py CORPUS [--details coarse,normal,fine] [--runs 3] [--runs-other 1]
                                     [--engines ours,gmsh] [--only NAME] [--out FILE]
    python benchmarks/score_step2.py CORPUS --format brep [--sets generated,nist] [--out FILE]
    python benchmarks/score_step2.py CORPUS --format iges [--sets generated,generated-nurbs,nist,nist-nurbs] [--out FILE]

CORPUS is laid out as for score_step.py (generated/*.step with truth.json, nist/files/*.stp); a
held-out set is scored by pointing CORPUS at its own folder. With --format brep the parts are the
.brep files make_brep_corpus.py wrote (CORPUS/brep/SET/*.brep, the volumes of a set's models in
CORPUS/SET/truth.json), every engine reads the same .brep, and what is made and kept goes under
CORPUS/brep. With --format iges the parts are the .igs files make_iges_corpus.py wrote
(CORPUS/iges/SET/*.igs, and CORPUS/iges/SET-nurbs/*.igs for the same parts written as splines);
every engine reads the same .igs, and each part is held to the STEP part it was written from: that
part's volume and area as the kernel has them and its fine reference mesh (kept where STEP scoring
keeps them, or made in CORPUS/iges/ref/SET). An IGES file that is shown to be another shape than
its model (CORPUS/iges/SET/unsound.json: part -> the evidence) is held to nothing but being closed,
for every engine, and is listed in the results. Three engines convert each part to binary STL, each
in a fresh isolated Python, taking turns:

    ours    meshport
    gmsh    gmsh as Latheport 1.5.1 runs it: faces sewn, solids rebuilt
    gmsh2   the same, and when that fails once more without sewing and rebuilding (as 1.5.2 will)

The reference of a part is the kernel's own volume and area (gmsh read without sewing) and a fine
gmsh mesh for the distance between surfaces. What each engine made of a part is kept between runs
(ours: for as long as its code stays the same), so a change is re-scored in minutes. Needs gmsh,
scipy and psutil. Results go to benchmarks/results/m5-step-round2.json, paths relative to CORPUS.

A reference is kept with the name and the fingerprint of the file it was made from, and each BREP
set's references go in a folder of their own (CORPUS/brep/ref/SET). A kept reference that was made
from another file than the part it is asked for stops the run: two sets' references in one folder
(their parts have the same names) would hold every part against another part's figures.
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
# the fine gmsh meshes a reference may be: (largest triangle as a share of the part's size, steps per
# circle, smallest triangle as a share); the next one when gmsh can't make the first
REFERENCE = ((120, 72, 10000), (80, 48, 5000))
VOLUME_MARK = 0.1        # percent off the kernel's volume a part may be
DISTANCE_MARK = 0.1      # percent of the diagonal the surfaces may be apart at worst
NEW_CODE = ("step.py", "step21.py", "stepgeom.py", "stepmesh.py", "stl.py")
BREP_CODE = ("brep.py", "step.py", "stepgeom.py", "stepmesh.py", "stl.py")  # (step.py: the detail levels)
IGES_CODE = ("iges.py", "step.py", "stepgeom.py", "stepmesh.py", "stl.py")
CHECKS = ("watertight", "volume_check", "exact_check", "distance_check")
MODEL_MARK = 0.5  # percent: further than this from the model's volume, the kernel has read another shape back
MEASURES = (("volume_off", 0.005), ("distance_worst", 0.005), ("triangles", 0), ("seconds", 0.05), ("peak_mb", 5))


# ---- the converting side: one part, one engine, one fresh Python

def gmsh_mesh(src: str, dst: str, share: float, steps: float, least: float, sew: bool, out: dict, kernel: bool) -> None:
    import gmsh
    gmsh.initialize(interruptible=False)
    try:  # the same calls and options as Latheport's route (latheport/converters/cad.py)
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Geometry.OCCSewFaces", 1 if sew else 0)
        gmsh.option.setNumber("Geometry.OCCMakeSolids", 1 if sew else 0)
        gmsh.model.add("part")
        gmsh.model.occ.importShapes(src)
        gmsh.model.occ.synchronize()
        if not gmsh.model.getEntities(3) and not kernel:
            gmsh.model.occ.removeAllDuplicates()
            gmsh.model.occ.synchronize()
        if not gmsh.model.getEntities(2):
            raise ValueError("No surfaces found in this CAD file")
        x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(-1, -1)
        diag = ((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2) ** 0.5 or 1.0
        if kernel:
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
    finally:
        gmsh.finalize()


def child(engine: str, src: str, dst: str, detail: str) -> int:
    start = time.perf_counter()
    out = {"engine": engine}
    code = 0
    try:
        if engine == "ours":
            sys.path.insert(0, str(SRC))
            import meshport
            try:
                if Path(src).suffix.lower() in (".brep", ".brp"):
                    from meshport import brep
                    scene = brep.read(Path(src).read_bytes(), detail=detail)
                elif Path(src).suffix.lower() in (".igs", ".iges"):
                    from meshport import iges
                    scene = iges.read(Path(src).read_bytes(), detail=detail)
                else:
                    from meshport import step
                    scene = step.read(Path(src).read_bytes(), detail=detail)
                meshport.save(scene, dst)
            except meshport.MeshportError as e:
                out["reason"], code = str(e), 3
        elif engine == "ref":
            try:
                gmsh_mesh(src, dst, *REFERENCE[int(detail)], False, out, True)
            except Exception as e:  # noqa: BLE001 (gmsh raises plain Exception for every refusal)
                out["reason"], code = str(e), 3
        else:
            try:
                gmsh_mesh(src, dst, *DETAIL[detail], 5000, True, out, False)
            except Exception as e:  # noqa: BLE001
                out["first_reason"] = str(e)
                if engine != "gmsh2":
                    out["reason"], code = str(e), 3
                else:
                    try:
                        gmsh_mesh(src, dst, *DETAIL[detail], 5000, False, out, False)
                        out["retried"] = True
                    except Exception as again:  # noqa: BLE001
                        out["reason"], code = str(again), 3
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


def convert(engine: str, src: Path, dst: Path, detail: str, timeout: float) -> dict:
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
    out = {"exit_code": done.returncode, "seconds": time.perf_counter() - start}
    for line in done.stdout.splitlines():
        if line.startswith("@@"):
            out.update(json.loads(line[2:]))
    if done.returncode not in (0, 3) and "reason" not in out:
        out["reason"] = "crashed: " + (done.stderr.strip().splitlines() or ["no message"])[-1][:300]
    if done.returncode == 0 and not dst.exists():
        out["exit_code"], out["reason"] = 5, "no file written"
    return out


# ---- the measuring side

def measure(tri, ref: dict | None, exact: dict | None) -> dict:
    """Everything about one mesh, with each check marked pass, fail or not tested."""
    from score_step import Surface, open_edges, sample, spread, volume_area
    out = {"triangles": len(tri), "open_edges": open_edges(tri)}
    out["watertight"] = "pass" if out["open_edges"] == 0 and len(tri) else "fail"
    volume, area = volume_area(tri)
    out.update(volume=volume, area=area, volume_check="not tested", distance_check="not tested", exact_check="not tested")
    if ref and ref.get("volume"):
        out["volume_off"] = abs(volume - ref["volume"]) / ref["volume"] * 100
        if ref.get("area"):
            out["area_off"] = abs(area - ref["area"]) / ref["area"] * 100
        out["volume_check"] = "pass" if out["volume_off"] <= VOLUME_MARK else "fail"
    if exact and exact["truth"] == "formula":
        out["volume_off_exact"] = abs(volume - exact["volume_mm3"]) / exact["volume_mm3"] * 100
        out["exact_check"] = "pass" if out["volume_off_exact"] <= VOLUME_MARK else "fail"
    if ref and ref.get("surface") is not None:
        diag = ref["diagonal"]
        to_ref = spread(ref["surface"].distance(sample(tri, 10_000)), diag)
        back = spread(Surface(tri, diag).distance(ref["points"]), diag)
        out["distance_to_reference"], out["distance_from_reference"] = to_ref, back
        out["distance_worst"] = max(to_ref["worst"], back["worst"])
        out["distance_check"] = "pass" if out["distance_worst"] <= DISTANCE_MARK else "fail"
    return out


def reference(corpus: Path, name: str, src: Path, folder: Path | None = None) -> dict:
    """The kernel's volume and area of a part and a fine mesh of it, made once and kept (in folder)."""
    from score_step import Surface, diagonal, load_stl, sample, volume_area
    folder = folder or corpus / "ref2"
    stl, note = folder / f"{name}.stl", folder / f"{name}.json"
    made_from = {"source": src.relative_to(corpus).as_posix(), "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest()}
    if not note.exists():
        for level in range(len(REFERENCE)):
            info = convert("ref", src, stl, str(level), 900)
            info["level"] = list(REFERENCE[level])
            if info.get("exit_code") == 0:
                break
        info.update(made_from)
        note.parent.mkdir(parents=True, exist_ok=True)
        note.write_text(json.dumps(info), encoding="utf-8")
    info = json.loads(note.read_text(encoding="utf-8"))
    if info.get("source_sha256") and info["source_sha256"] != made_from["source_sha256"]:
        raise SystemExit(f"{note.relative_to(corpus).as_posix()} was made from another file than {made_from['source']} as it is now "
                         f"(from {info.get('source')}, fingerprint {info['source_sha256'][:12]}, not {made_from['source_sha256'][:12]}): "
                         "the references of two sets have come into one folder, or the part was made again. Remove the "
                         "references that are not this set's (they are made anew); nothing was scored")
    # (a reference from before they were named can't be checked: it is used, and listed in the results as unnamed)
    out = {"kernel_volume": info.get("kernel_volume") or None, "kernel_area": info.get("kernel_area") or None,
           "solids": info.get("solids"), "faces": info.get("faces"), "level": info.get("level"), "surface": None,
           "source": info.get("source") if info.get("source_sha256") else None}
    old = corpus / "ref" / f"{name}.stl"  # round 1's finer mesh, where round 2's could not be made
    if info.get("exit_code") != 0 and folder == corpus / "ref2" and old.exists() and (corpus / "ref" / f"{name}.json").exists() \
            and json.loads((corpus / "ref" / f"{name}.json").read_text(encoding="utf-8")).get("exit_code") == 0:
        stl, out["level"] = old, "round 1"
    elif info.get("exit_code") != 0:
        out["failed"] = info.get("reason", "no reference")
    if "failed" not in out:
        tri = load_stl(stl)
        out["diagonal"] = diagonal(tri)
        out["mesh_volume"], out["mesh_area"] = volume_area(tri)
        out["surface"], out["points"], out["triangles"] = Surface(tri, out["diagonal"]), sample(tri, 10_000), len(tri)
    # the kernel's own figures when it found a solid, the fine mesh's otherwise
    out["volume"] = out["kernel_volume"] or out.get("mesh_volume")
    out["area"] = (out["kernel_area"] if out["kernel_volume"] else None) or out.get("mesh_area")
    return out


def verdict(ours, theirs, band) -> str:
    if ours is None or theirs is None:
        return "not tested"
    if abs(ours - theirs) <= max(band, 0.05 * max(abs(ours), abs(theirs))):
        return "tie"
    return "win" if ours < theirs else "loss"


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        return child(*sys.argv[2:6])
    sys.path.insert(0, str(HERE))
    from score_step import controls, load_stl
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("corpus", type=Path)
    ap.add_argument("--details", default="coarse,normal,fine")
    ap.add_argument("--engines", default="ours,gmsh,gmsh2", help="which to run now; the others are taken from the last run")
    ap.add_argument("--runs", type=int, default=3, help="conversions per engine at normal detail")
    ap.add_argument("--runs-other", type=int, default=1, help="conversions per engine at coarse and fine")
    ap.add_argument("--only", default="", help="only parts whose name contains this")
    ap.add_argument("--timeout", type=float, default=300, help="seconds one conversion may take")
    ap.add_argument("--label", default=None, help="the folder under CORPUS/out that this run's files go to")
    ap.add_argument("--format", default="step", choices=("step", "brep", "iges"), help="which reader is scored")
    ap.add_argument("--sets", default="generated,nist", help="with --format brep or iges: the folders of CORPUS/brep or CORPUS/iges to score")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--note", default="", help="words kept in the results file: when and how this run was made")
    args = ap.parse_args()
    corpus = args.corpus.resolve()
    details, running = args.details.split(","), args.engines.split(",")
    if args.format == "brep":
        # every engine reads the .brep; the reference is gmsh's kernel reading that same .brep
        new_code, made_in, ref_in = BREP_CODE, corpus / "brep" / "out", corpus / "brep" / "ref"
        args.label, args.out = args.label or "brep", args.out or HERE / "results" / "m5-brep.json"
        sets = args.sets.split(",")
        files = [(s, p) for s in sets for p in sorted((corpus / "brep" / s).glob("*.brep"))]
        clash = len({p.stem for _, p in files}) < len(files)  # two sets with parts of the same name: told apart by their set
        parts = []
        for s, p in files:
            known = corpus / s / "truth.json"
            truth = json.loads(known.read_text(encoding="utf-8")) if known.exists() else {}
            if args.only in p.stem:  # (each set's references in a folder of its own, whether or not it is scored alone)
                parts.append((f"{s}/{p.stem}" if clash else p.stem, p, truth.get(p.stem), ref_in / s, None, None))
    elif args.format == "iges":
        # every engine reads the .igs; the reference is the STEP part it was written from
        new_code, made_in = IGES_CODE, corpus / "iges" / "out"
        args.label, args.out = args.label or "iges", args.out or HERE / "results" / "m5-iges.json"
        files = [(s, p) for s in args.sets.split(",") for p in sorted((corpus / "iges" / s).glob("*.igs"))]
        clash = len({p.stem for _, p in files}) < len(files)
        parts = []
        for s, p in files:
            base = s.removesuffix("-nurbs")
            known = corpus / base / "truth.json"
            truth = json.loads(known.read_text(encoding="utf-8")) if known.exists() else {}
            written = json.loads((corpus / "iges" / s / "written.json").read_text(encoding="utf-8")).get(p.stem, {})
            doubts = corpus / "iges" / s / "unsound.json"
            doubt = json.loads(doubts.read_text(encoding="utf-8")).get(p.stem) if doubts.exists() else None
            model = corpus / written["from"]
            kept = corpus / "ref2" if base in ("generated", "nist") else corpus / base / "ref2"  # where STEP scoring keeps them
            if not (kept / f"{p.stem}.json").exists():
                kept = corpus / "iges" / "ref" / base
            if args.only in p.stem:
                shown = {k: written.get(k) for k in ("way", "model", "back", "back_sewn", "entities")}
                parts.append((f"{s}/{p.stem}" if clash else p.stem, p, truth.get(p.stem), kept, model, {"written": shown, "doubt": doubt}))
    else:
        new_code, made_in, ref_in = NEW_CODE, corpus / "out", corpus / "ref2"
        args.label, args.out = args.label or "round2", args.out or HERE / "results" / "m5-step-round2.json"
        truth_file = corpus / "generated" / "truth.json" if (corpus / "generated").exists() else corpus / "truth.json"
        truth = json.loads(truth_file.read_text(encoding="utf-8")) if truth_file.exists() else {}
        files = sorted((corpus / "generated").glob("*.step")) + sorted((corpus / "nist" / "files").glob("*.stp")) + sorted(corpus.glob("*.step"))
        # the "AP203 with PMI" files are the geometry-only ones again with drawings added: left out
        parts = [(p.stem, p, truth.get(p.stem), ref_in, None, None) for p in files if not p.stem.endswith("_ap203") and args.only in p.stem]
    code = hashlib.sha256(b"".join((SRC / "meshport" / f).read_bytes() for f in new_code)).hexdigest()
    rows, control_rows = [], None
    for name, src, exact, kept_in, model, more in parts:
        ref = reference(corpus, src.stem, model or src, kept_in)
        # Is the reference sound? Two controls on it, each counted apart when it fails, and what was found by hand:
        # - A part made from a recipe comes with the volume of the model its file was written from. Where
        #   the kernel reads another volume back from the file (it does not always read its own files as it
        #   wrote them), its figures and its fine mesh are no reference: the model's volume is the one to
        #   meet, and the surface goes unmeasured. (The model's volume is the kernel's own, "kernel", or,
        #   where the kernel has its own model wrong, one counted without it, "grid": truth.json says how.)
        # - Where the kernel's own fine mesh misses the volume mark against the kernel's own volume (free-form
        #   parts, whose volume the kernel only estimates), no mesh can be judged by that volume: not tested.
        # - A part whose truth.json entry says its reference is unsound, with the evidence: the kernel reads
        #   the volume back but has a face of its own file wrong (more surface than the file gives it), so
        #   its fine mesh is no surface to hold a mesh against. Held to the model's volume, surface unmeasured.
        # - An IGES file shown to be another shape than the model it was written from: nothing reads the
        #   model's shape out of it, so it is held to no volume and no surface, only to being closed.
        if more and more.get("doubt"):
            ref = {**ref, "volume": None, "area": None, "surface": None,
                   "unsound": "the IGES file is another shape than its model: " + str(more["doubt"])}
        elif exact and exact.get("reference") == "unsound" and exact.get("volume_mm3"):
            ref = {**ref, "volume": exact["volume_mm3"], "area": exact.get("area_mm2"), "surface": None,
                   "unsound": "the part's truth says so: " + str(exact.get("evidence", "no evidence given"))}
        elif exact and exact.get("truth") in ("kernel", "grid") and ref.get("kernel_volume")                 and abs(ref["kernel_volume"] - exact["volume_mm3"]) / exact["volume_mm3"] * 100 > MODEL_MARK:
            ref = {**ref, "volume": exact["volume_mm3"], "area": exact.get("area_mm2"), "surface": None,
                   "unsound": "the kernel reads %.1f%% another volume back than the model's" % (
                       abs(ref["kernel_volume"] - exact["volume_mm3"]) / exact["volume_mm3"] * 100)}
        elif ref.get("kernel_volume") and ref.get("mesh_volume")                 and abs(ref["mesh_volume"] - ref["kernel_volume"]) / ref["kernel_volume"] * 100 > VOLUME_MARK:
            ref = {**ref, "volume": None, "unsound": "the kernel's fine mesh is %.3f%% off the kernel's volume" % (
                abs(ref["mesh_volume"] - ref["kernel_volume"]) / ref["kernel_volume"] * 100)}
        if ref.get("unsound"):
            print(f"     {name}: reference unsound ({ref['unsound']})", flush=True)
        row = {"part": name, "file": src.relative_to(corpus).as_posix(), "bytes": src.stat().st_size,
               "exact": exact and {k: exact.get(k) for k in ("truth", "volume_mm3", "area_mm2", "unit", "source", "reference", "evidence")
                                   if k in exact},
               "reference": {k: v for k, v in ref.items() if k not in ("surface", "points")}, "details": {}}
        if more:
            row["written"] = more["written"]  # (how gmsh wrote the file, and what its kernel reads back from it)
        if control_rows is None and exact and ref["surface"] is not None:
            control_rows = controls(load_stl(kept_in / f"{src.stem}.stl"))
        for detail in details:
            runs = args.runs if detail == "normal" else args.runs_other
            kept, got = {}, {}
            for engine in ("ours", "gmsh", "gmsh2"):
                kept[engine] = made_in / args.label / detail / engine / f"{name}.json"
                signature = f"{code if engine == 'ours' else 'gmsh'} {runs} {args.timeout}"
                saved = json.loads(kept[engine].read_text(encoding="utf-8")) if kept[engine].exists() else {}
                if saved.get("signature") == signature or (engine not in running and saved):
                    got[engine] = saved["row"]
            carried = sorted(got)  # (rows kept from an earlier run: not converted or timed in this one)
            todo = [e for e in ("ours", "gmsh") if e in running and e not in got]
            made = {e: [] for e in todo}
            for turn in range(runs):
                for engine in (todo if turn % 2 == 0 else todo[::-1]):  # taking turns
                    if not any(r["exit_code"] is None for r in made[engine]):  # out of time once: not again
                        made[engine].append(convert(engine, src, made_in / args.label / detail / engine / f"{name}.stl", detail, args.timeout))
            if "gmsh2" in running and "gmsh2" not in got and ("gmsh" in got or "gmsh" in made):
                first = got.get("gmsh") or {"opened": all(r["exit_code"] == 0 for r in made["gmsh"])}
                if not first["opened"]:  # only where the first way fails is there a second way to time
                    todo.append("gmsh2")
                    made["gmsh2"] = []
                    for _ in range(runs):
                        if not any(r["exit_code"] is None for r in made["gmsh2"]):
                            made["gmsh2"].append(convert("gmsh2", src, made_in / args.label / detail / "gmsh2" / f"{name}.stl", detail, args.timeout))
            for engine in todo:
                runs_made = made[engine]
                e = {"opened": bool(runs_made) and all(r["exit_code"] == 0 for r in runs_made), "exit_codes": [r["exit_code"] for r in runs_made],
                     "retried": any(r.get("retried") for r in runs_made)}
                if not e["opened"]:
                    e["reason"] = next((r.get("reason", "") for r in runs_made if r["exit_code"] != 0), "not run")
                e["seconds"] = statistics.median(r["seconds"] for r in runs_made) if runs_made else None
                peaks = [r["peak_mb"] for r in runs_made if r.get("peak_mb")]
                e["peak_mb"] = statistics.median(peaks) if peaks else None
                stl = made_in / args.label / detail / engine / f"{name}.stl"
                if e["opened"] and stl.exists():
                    e.update(measure(load_stl(stl), ref, exact))
                else:
                    e.update(dict.fromkeys(CHECKS, "not tested"))
                got[engine] = e
                kept[engine].parent.mkdir(parents=True, exist_ok=True)
                signature = f"{code if engine == 'ours' else 'gmsh'} {runs} {args.timeout}"
                kept[engine].write_text(json.dumps({"signature": signature, "row": e}), encoding="utf-8")
            if "gmsh" in got and "gmsh2" not in got and got["gmsh"]["opened"]:
                got["gmsh2"] = got["gmsh"]  # the first way worked: the second is the same run
                if "gmsh" in carried:
                    carried.append("gmsh2")
            blank = {"opened": False, "reason": "not run", "seconds": None, "peak_mb": None, **dict.fromkeys(CHECKS, "not tested")}
            cell = {engine: got.get(engine, blank) for engine in ("ours", "gmsh", "gmsh2")}
            cell["carried_over"] = carried
            for other in ("gmsh", "gmsh2"):
                cell[f"versus_{other}"] = {m: verdict(cell["ours"].get(m), cell[other].get(m), band) for m, band in MEASURES}
            row["details"][detail] = cell
            o, g, h = cell["ours"], cell["gmsh"], cell["gmsh2"]
            print(f"{detail[:4]} {name[:28]:28s} ours {'ok' if o['opened'] else 'NO'} wt {o['watertight'][:4]:4s} vol {o.get('volume_off', -1):7.4f}% "
                  f"dist {o.get('distance_worst', -1):7.4f}% tri {o.get('triangles', 0):7d} {o['seconds'] or 0:6.2f}s | gmsh {'ok' if g['opened'] else 'NO'} "
                  f"{g['seconds'] or 0:6.2f}s | gmsh2 {'ok' if h['opened'] else 'NO'} wt {h['watertight'][:4]:4s} vol {h.get('volume_off', -1):7.4f}% "
                  f"dist {h.get('distance_worst', -1):7.4f}% tri {h.get('triangles', 0):7d} {h['seconds'] or 0:6.2f}s"
                  + ("" if o["opened"] else f"\n      ours: {o.get('reason', '')[:200]}"), flush=True)
        rows.append(row)

    totals = {}
    for detail in details:
        t = {}
        for engine in ("ours", "gmsh", "gmsh2"):
            cells = [r["details"][detail][engine] for r in rows]
            e = {"parts": len(rows), "opened": sum(c["opened"] for c in cells)}
            for check in CHECKS:
                for state in ("pass", "fail", "not tested"):
                    e[f"{check}: {state}"] = sum(c[check] == state for c in cells)
            times = [c["seconds"] for c in cells if c["opened"] and c["seconds"]]
            e["seconds_median"] = statistics.median(times) if times else None
            t[engine] = e
        for other in ("gmsh", "gmsh2"):
            t[f"versus_{other}"] = {m: {v: sum(r["details"][detail][f"versus_{other}"][m] == v for r in rows)
                                        for v in ("win", "tie", "loss", "not tested")} for m, _ in MEASURES}
            pairs = [(r["part"], r["details"][detail]["ours"], r["details"][detail][other]) for r in rows]
            pairs = [(n, o, g) for n, o, g in pairs if o["opened"] and g["opened"] and o["seconds"] and g["seconds"]]
            t[f"speed_{other}"] = {
                "both_opened": len(pairs),
                "ours_median": statistics.median(o["seconds"] for _, o, _ in pairs) if pairs else None,
                "theirs_median": statistics.median(g["seconds"] for _, _, g in pairs) if pairs else None,
                "slower_than_twice": sorted(n for n, o, g in pairs if o["seconds"] > 2 * g["seconds"]),
                "more_memory": sorted(n for n, o, g in pairs if o["peak_mb"] and g["peak_mb"] and o["peak_mb"] > g["peak_mb"]),
                "no_worse_on_distance_fails": sorted(n for n, o, g in pairs if o["distance_check"] == "fail"
                                                     and o.get("distance_worst", 9) <= g.get("distance_worst", 0)),
                # where ours misses the volume mark: is it at least no worse than the other engine on that part?
                "volume_fails_no_worse": sorted(n for n, o, g in pairs if o["volume_check"] == "fail"
                                                and o.get("volume_off", 9) <= g.get("volume_off", 0)),
                "volume_fails_worse": sorted(n for n, o, g in pairs if o["volume_check"] == "fail"
                                             and o.get("volume_off", 9) > g.get("volume_off", 0)),
            }
        totals[detail] = t
    sizes = {"new_code_bytes": sum((SRC / "meshport" / f).stat().st_size for f in new_code if (SRC / "meshport" / f).exists())}
    try:
        import importlib.metadata as md

        import gmsh
        sizes["gmsh_bytes"] = sum(Path(str(f.locate())).stat().st_size for f in md.files("gmsh") or [] if Path(str(f.locate())).is_file())
        sizes["gmsh_version"] = gmsh.__version__
    except (ImportError, OSError) as e:
        sizes["gmsh_bytes"], sizes["gmsh_note"] = None, str(e)
    unsound = {r["part"]: r["reference"]["unsound"] for r in rows if r["reference"].get("unsound")}
    unnamed = sorted(r["part"] for r in rows if not r["reference"].get("source"))
    if unnamed:
        print(f"{len(unnamed)} references were made before references named their file: used unchecked", flush=True)
    carried_over = {d: {e: sum(e in r["details"][d]["carried_over"] for r in rows) for e in ("ours", "gmsh", "gmsh2")} for d in details}
    result = {"format": args.format, "details": details, "runs": {d: args.runs if d == "normal" else args.runs_other for d in details},
              "note": args.note,
              # how many parts' rows of each engine were kept from an earlier run (each part's own list is in its cells)
              "carried_over": carried_over, "unsound_references": unsound,
              # references kept from before they named the file they were made from: used, but not checked against it
              "unnamed_references": unnamed,
              "marks": {"volume_percent": VOLUME_MARK, "distance_percent_of_diagonal": DISTANCE_MARK, "seconds_allowed": args.timeout,
                        "reference_levels": [list(level) for level in REFERENCE]},
              "controls": control_rows, "totals": totals, "sizes": sizes, "parts": rows}
    if not args.only:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(result, indent=1)
        for where in (json.dumps(str(corpus))[1:-1], corpus.as_posix()):  # (a refusal may quote the file: no path of this machine)
            text = text.replace(where, "CORPUS")
        args.out.write_text(text, encoding="utf-8")
    for detail in details:
        for engine in ("ours", "gmsh", "gmsh2"):
            e = totals[detail][engine]
            print(f"{detail:6s} {engine:5s} opened {e['opened']:2d} of {e['parts']} | closed {e['watertight: pass']}/{e['watertight: fail']} "
                  f"| volume {e['volume_check: pass']}/{e['volume_check: fail']} | distance {e['distance_check: pass']}/{e['distance_check: fail']} "
                  f"| exact {e['exact_check: pass']}/{e['exact_check: fail']} | median {e['seconds_median'] or 0:.2f}s")
        for other in ("gmsh", "gmsh2"):
            s = totals[detail][f"speed_{other}"]
            print(f"       vs {other}: both opened {s['both_opened']}, median {s['ours_median'] or 0:.2f}s against {s['theirs_median'] or 0:.2f}s; "
                  f"slower than twice {s['slower_than_twice']}; more memory {s['more_memory']}; over the volume mark and worse "
                  f"than {other} {s['volume_fails_worse']}, over it but no worse {len(s['volume_fails_no_worse'])}")
    caught = control_rows is not None and all(c["caught"] for c in control_rows)
    print("controls:", [(c["control"], c["untouched"], c["spoiled"]) for c in control_rows or []])
    if not caught:
        print("CONTROLS NOT CAUGHT: the checks above prove nothing", file=sys.stderr)
    return 0 if caught else 2


if __name__ == "__main__":
    sys.exit(main())
