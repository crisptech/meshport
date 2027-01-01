"""BREP test parts for score_step2.py --format brep: gmsh (OpenCASCADE) reads each STEP part of a
corpus and writes it back as a .brep file.

    python benchmarks/make_brep_corpus.py CORPUS [--sets generated,nist] [--timeout 300]

CORPUS is laid out as for score_step2.py. A set is a folder of it: "generated" (generated/*.step),
"nist" (nist/files/*.stp, without the "AP203 with PMI" copies) or any other folder of .step files
(a kept-aside set). Each part is converted in its own Python, as the kernel reads it (no sewing, no
rebuilding of solids), into CORPUS/brep/SET/NAME.brep. What could and could not be written, and
the kernel's own count of solids and faces and its volume, goes to CORPUS/brep/SET/written.json,
with paths relative to CORPUS. Needs gmsh.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def child(src: str, dst: str) -> int:
    out, code = {}, 0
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
            out["solids"], out["faces"] = len(gmsh.model.getEntities(3)), len(gmsh.model.getEntities(2))
            out["kernel_volume"] = sum(gmsh.model.occ.getMass(3, t) for _, t in gmsh.model.getEntities(3))
            out["kernel_area"] = sum(gmsh.model.occ.getMass(2, t) for _, t in gmsh.model.getEntities(2))
            gmsh.write(dst)
        finally:
            gmsh.finalize()
    except Exception as e:  # noqa: BLE001 (gmsh raises plain Exception for every refusal)
        out["reason"], code = f"{type(e).__name__}: {e}", 3
    print("\n@@" + json.dumps(out))
    return code


def parts(corpus: Path, name: str) -> list[Path]:
    if name == "generated":
        return sorted((corpus / "generated").glob("*.step"))
    if name == "nist":
        return [p for p in sorted((corpus / "nist" / "files").glob("*.stp")) if not p.stem.endswith("_ap203")]
    return sorted((corpus / name).glob("*.step")) + sorted((corpus / name).glob("*.stp"))


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        return child(*sys.argv[2:4])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("corpus", type=Path)
    ap.add_argument("--sets", default="generated,nist")
    ap.add_argument("--timeout", type=float, default=300, help="seconds one conversion may take")
    args = ap.parse_args()
    corpus = args.corpus.resolve()
    failed = 0
    for name in args.sets.split(","):
        folder = corpus / "brep" / name
        folder.mkdir(parents=True, exist_ok=True)
        rows = {}
        for src in parts(corpus, name):
            dst = folder / (src.stem + ".brep")
            if dst.exists():
                dst.unlink()
            start = time.perf_counter()
            row = {"from": src.relative_to(corpus).as_posix()}
            try:
                done = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "--child", str(src), str(dst)],
                                      capture_output=True, text=True, timeout=args.timeout, errors="replace", check=False)
                row["exit_code"] = done.returncode
                for line in done.stdout.splitlines():
                    if line.startswith("@@"):
                        row.update(json.loads(line[2:]))
                if done.returncode != 0 and "reason" not in row:  # (it never got as far as saying why)
                    row["reason"] = "crashed: " + (done.stderr.strip().splitlines() or ["no message"])[-1][:300]
            except subprocess.TimeoutExpired:
                row["exit_code"], row["reason"] = None, f"still running after {args.timeout:.0f} s"
            row["written"] = row["exit_code"] == 0 and dst.exists() and dst.stat().st_size > 0
            if row["written"]:
                row["file"], row["bytes"] = dst.relative_to(corpus).as_posix(), dst.stat().st_size
            elif "reason" not in row:
                row["reason"] = "no file written"
            row["seconds"] = round(time.perf_counter() - start, 2)
            rows[src.stem] = row
            failed += not row["written"]
            print(f"{name:10s} {src.stem[:34]:34s} {'written' if row['written'] else 'NOT WRITTEN'} "
                  f"{row.get('bytes', 0):9d} bytes {row['seconds']:6.2f}s {row.get('reason', '')[:120]}", flush=True)
        (folder / "written.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(f"{name}: {sum(r['written'] for r in rows.values())} of {len(rows)} written")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
