"""IGES test parts for score_step2.py --format iges: gmsh (OpenCASCADE) reads each STEP part of a
corpus and writes it back as an .igs file, in each way it can be made to.

    python benchmarks/make_iges_corpus.py CORPUS [--sets generated,nist] [--ways plain,nurbs] [--timeout 300]

CORPUS is laid out as for score_step2.py. A set is a folder of it: "generated" (generated/*.step),
"nist" (nist/files/*.stp, without the "AP203 with PMI" copies) or any other folder of .step files.
gmsh writes an IGES file one way only, as loose trimmed surfaces (entity 144) with no record of
which faces share an edge; none of its options changes that, and no solid with topology (entity
186) can be had from it. What can be varied is the geometry it is given to write:

    plain   the part as the kernel reads it: planes, surfaces of revolution, tabulated cylinders,
            arcs, lines and whatever splines the part has       -> CORPUS/iges/SET/NAME.igs
    nurbs   every curve and surface turned into a rational B-spline first (entities 126 and 128
            only)                                               -> CORPUS/iges/SET-nurbs/NAME.igs

Each part is converted in its own Python. Beside each set goes written.json: what could and could
not be written, the kernel's count of solids and faces and its volume and area of the STEP part,
the same of the IGES file read back (as loose faces, and with the faces sewn and solids rebuilt),
and how many entities of each type and form the file holds. Paths are relative to CORPUS. Needs gmsh.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path


def census(path: Path) -> dict:
    """How many directory entries of each "type/form" a fixed-form IGES file has."""
    found: Counter = Counter()
    first = None
    with open(path, encoding="latin-1") as f:
        for line in f:
            if line[72:73] != "D":
                continue
            if first is None:
                first = line
            else:
                found[f"{int(first[:8])}/{int(line[32:40] or 0)}"] += 1
                first = None
    return dict(sorted(found.items(), key=lambda kv: [int(x) for x in kv[0].split("/")]))


def child(src: str, dst: str, way: str) -> int:
    code = 0

    def say(out: dict) -> None:
        print("\n@@" + json.dumps(out), flush=True)

    def figures(sew: bool) -> dict:
        solids, faces = gmsh.model.getEntities(3), gmsh.model.getEntities(2)
        return {"solids": len(solids), "faces": len(faces), "sewn": sew,
                "kernel_volume": sum(gmsh.model.occ.getMass(3, t) for _, t in solids),
                "kernel_area": sum(gmsh.model.occ.getMass(2, t) for _, t in faces)}

    try:
        import gmsh
        gmsh.initialize(interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.option.setNumber("Geometry.OCCSewFaces", 0)
            gmsh.option.setNumber("Geometry.OCCMakeSolids", 0)
            gmsh.model.add("part")
            gmsh.model.occ.importShapes(src)
            gmsh.model.occ.synchronize()
            if not gmsh.model.getEntities(2):
                raise ValueError("No surfaces found in this CAD file")
            if way == "nurbs":
                gmsh.model.occ.convertToNURBS(gmsh.model.getEntities(3) or gmsh.model.getEntities(2))
                gmsh.model.occ.synchronize()
            say({"model": figures(False)})
            gmsh.write(dst)
            say({"wrote": True})
            for sew in (False, True):  # the file read back, as it is and as Latheport has it read
                gmsh.clear()
                gmsh.option.setNumber("Geometry.OCCSewFaces", 1 if sew else 0)
                gmsh.option.setNumber("Geometry.OCCMakeSolids", 1 if sew else 0)
                gmsh.model.add("back")
                gmsh.model.occ.importShapes(dst)
                gmsh.model.occ.synchronize()
                say({"back_sewn" if sew else "back": figures(sew)})
        finally:
            gmsh.finalize()
    except Exception as e:  # noqa: BLE001 (gmsh raises plain Exception for every refusal)
        say({"reason": f"{type(e).__name__}: {e}"})
        code = 3
    return code


def parts(corpus: Path, name: str) -> list[Path]:
    if name == "generated":
        return sorted((corpus / "generated").glob("*.step"))
    if name == "nist":
        return [p for p in sorted((corpus / "nist" / "files").glob("*.stp")) if not p.stem.endswith("_ap203")]
    return sorted((corpus / name).glob("*.step")) + sorted((corpus / name).glob("*.stp"))


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        return child(*sys.argv[2:5])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("corpus", type=Path)
    ap.add_argument("--sets", default="generated,nist")
    ap.add_argument("--ways", default="plain,nurbs")
    ap.add_argument("--timeout", type=float, default=300, help="seconds one conversion may take")
    args = ap.parse_args()
    corpus = args.corpus.resolve()
    failed = 0
    for name in args.sets.split(","):
        for way in args.ways.split(","):
            label = name if way == "plain" else f"{name}-{way}"
            folder = corpus / "iges" / label
            folder.mkdir(parents=True, exist_ok=True)
            rows = {}
            for src in parts(corpus, name):
                dst = folder / (src.stem + ".igs")
                if dst.exists():
                    dst.unlink()
                start = time.perf_counter()
                row = {"from": src.relative_to(corpus).as_posix(), "way": way}
                try:
                    done = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "--child", str(src), str(dst), way],
                                          capture_output=True, text=True, timeout=args.timeout, errors="replace", check=False)
                    row["exit_code"] = done.returncode
                    for line in done.stdout.splitlines():
                        if line.startswith("@@"):
                            row.update(json.loads(line[2:]))
                    if done.returncode != 0 and "reason" not in row:  # (it never got as far as saying why)
                        row["reason"] = "crashed: " + (done.stderr.strip().splitlines() or ["no message"])[-1][:300]
                except subprocess.TimeoutExpired:
                    row["exit_code"], row["reason"] = None, f"still running after {args.timeout:.0f} s"
                row["written"] = bool(row.pop("wrote", False)) and dst.exists() and dst.stat().st_size > 0
                if row["written"]:
                    row["file"], row["bytes"], row["entities"] = dst.relative_to(corpus).as_posix(), dst.stat().st_size, census(dst)
                elif "reason" not in row:
                    row["reason"] = "no file written"
                row["seconds"] = round(time.perf_counter() - start, 2)
                rows[src.stem] = row
                failed += not row["written"]
                back, sewn = row.get("back", {}), row.get("back_sewn", {})
                print(f"{label:16s} {src.stem[:34]:34s} {'written' if row['written'] else 'NOT WRITTEN'} {row.get('bytes', 0):9d} bytes "
                      f"faces {row.get('model', {}).get('faces', 0)} -> {back.get('faces', '?')}, sewn: {sewn.get('solids', '?')} solids "
                      f"{row['seconds']:6.2f}s {row.get('reason', '')[:120]}", flush=True)
            (folder / "written.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
            print(f"{label}: {sum(r['written'] for r in rows.values())} of {len(rows)} written")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
