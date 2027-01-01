"""Has anything gone backwards between two results files of score_step2.py?

    python benchmarks/compare_scores.py OLD.json NEW.json [--engine ours]

For every part and detail level of OLD, the engine's row in NEW is held against it: a part that
opened must still open, a check that passed must still pass, no more open edges, and the volume
and the surface no further off than before (beyond the band score_step2.py itself calls a tie:
0.005 points of a percent, or a twentieth of the larger figure). Parts that only NEW has, or
that only NEW opens, are counted as gained. A control is run first and must be caught: NEW against
itself with one row spoiled. Exit code 0 when nothing went backwards, 1 when something did, 2
when the control was not caught.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

CHECKS = ("watertight", "volume_check", "exact_check", "distance_check")
MEASURES = (("volume_off", 0.005), ("distance_worst", 0.005), ("open_edges", 0))


def compare(old: dict, new: dict, engine: str) -> dict:
    """What moved between two results: lists of (part, detail, what)."""
    out = {"same": 0, "better": [], "backwards": [], "gained": [], "missing": []}
    now = {r["part"]: r for r in new["parts"]}
    was = {r["part"] for r in old["parts"]}
    for row in old["parts"]:
        for detail, cell in row["details"].items():
            a = cell[engine]
            b = now.get(row["part"], {}).get("details", {}).get(detail, {}).get(engine)
            if b is None:
                out["missing"].append((row["part"], detail, "not in the new file"))
                continue
            moved = []
            if a["opened"] and not b["opened"]:
                moved.append((-1, f"opened before, now: {b.get('reason', 'not opened')[:80]}"))
            if b["opened"] and not a["opened"]:
                out["gained"].append((row["part"], detail, "opens now"))
            for check in CHECKS:
                if a[check] == "pass" and b[check] != "pass":
                    moved.append((-1, f"{check} was pass, is {b[check]}"))
                elif a[check] == "fail" and b[check] == "pass":
                    moved.append((1, f"{check} was fail, is pass"))
            for measure, band in MEASURES:
                x, y = a.get(measure), b.get(measure)
                if x is None or y is None or abs(y - x) <= max(band, 0.05 * max(abs(x), abs(y))):
                    continue
                moved.append((1 if y < x else -1, f"{measure} {x:.4g} -> {y:.4g}"))
            if not moved:
                out["same"] += 1
            for way, what in moved:
                out["better" if way > 0 else "backwards"].append((row["part"], detail, what))
    for part in sorted(set(now) - was):
        out["gained"].append((part, "all", "a part the old file does not have"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--engine", default="ours")
    args = ap.parse_args()
    old, new = (json.loads(p.read_text(encoding="utf-8")) for p in (args.old, args.new))
    # the control: the new file against itself is all the same, and with one row spoiled it is not
    spoiled = copy.deepcopy(new)
    cell = next(r["details"][d][args.engine] for r in spoiled["parts"] for d in r["details"]
                if r["details"][d][args.engine]["opened"] and r["details"][d][args.engine].get("volume_off") is not None)
    cell["volume_off"] = cell["volume_off"] * 2 + 0.02
    cell["watertight"], cell["open_edges"] = "fail", 3
    clean, caught = compare(new, new, args.engine), compare(new, spoiled, args.engine)
    control = not clean["backwards"] and not clean["better"] and len(caught["backwards"]) == 3
    print(f"control: the new file against itself {clean['same']} rows the same, {len(clean['backwards'])} backwards; "
          f"with one row spoiled {len(caught['backwards'])} backwards: {'caught' if control else 'NOT CAUGHT'}")
    found = compare(old, new, args.engine)
    print(f"{args.old.name} -> {args.new.name} ({args.engine}): {found['same']} rows the same, {len(found['better'])} better, "
          f"{len(found['backwards'])} backwards, {len(found['gained'])} gained, {len(found['missing'])} missing")
    for kind in ("backwards", "missing", "gained", "better"):
        for part, detail, what in found[kind]:
            print(f"  {kind:9s} {detail:6s} {part}: {what}")
    if not control:
        print("CONTROL NOT CAUGHT: the comparison above proves nothing", file=sys.stderr)
        return 2
    return 1 if found["backwards"] or found["missing"] else 0


if __name__ == "__main__":
    sys.exit(main())
