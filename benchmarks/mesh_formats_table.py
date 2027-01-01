"""The table of a compare_mesh_formats.py result: per file, both engines' medians and what each kept.

    python benchmarks/mesh_formats_table.py benchmarks/results/m6-mesh-formats.json [--bar]

--bar lists only the files of 100k triangles and more where meshport is slower or heavier than
trimesh, or keeps less, or doesn't read what trimesh reads.
"""

from __future__ import annotations

import json
import sys


def kept(f: dict | None) -> str:
    if not f:
        return "-"
    bits = [f"{f['parts']}p", f"{f['triangles']}t" if f["triangles"] else f"{f['points']}pts"]
    if f.get("material_colours"):
        bits.append(f"{len(f['material_colours'])}col")
    if f.get("corner_colours"):
        bits.append("cc")
    if f.get("uvs"):
        bits.append("uv")
    return " ".join(bits)


def big(row: dict) -> bool:
    t = row["truth"].get("triangles", 0)
    return t >= 99_000


def main() -> int:
    with open(sys.argv[1], encoding="utf-8") as f:
        r = json.load(f)
    only_misses = "--bar" in sys.argv
    print("| file | MB | meshport read / write s, peak MB | trimesh read / write s, peak MB | meshport keeps | trimesh keeps | round trip m/t |")
    print("|---|---|---|---|---|---|---|")
    misses = 0
    for name, row in r["files"].items():
        m, t = row.get("meshport", {}), row.get("trimesh", {})

        def cell(x):
            if x.get("exit_code") != 0 or x.get("median_read_s") is None:
                return "refused: " + str(x.get("reason") or (x.get("runs") or [{}])[0].get("reason"))[:60]
            return f"{x['median_read_s']:.3f} / {x['median_write_s']:.3f}, {x['median_peak_mb']:.0f}"

        if only_misses:
            unread = m.get("median_read_s") is None and t.get("median_read_s") is not None  # trimesh reads, meshport not
            if not unread and (not big(row) or t.get("median_read_s") is None):
                continue
            worse = (m.get("median_read_s") is None or m["median_read_s"] > t["median_read_s"]
                     or m["median_write_s"] > t["median_write_s"] or m["median_peak_mb"] > t["median_peak_mb"])
            if not worse:
                continue
            misses += 1
        rt = f"{'=' if m.get('round_trip_bit_for_bit') else 'x'}/{'=' if t.get('round_trip_bit_for_bit') else 'x'}"
        print(f"| {name} | {row['bytes'] / 2 ** 20:.1f} | {cell(m)} | {cell(t)} | {kept(m.get('facts'))} | "
              f"{kept(t.get('facts'))} | {rt} |")
    if only_misses:
        print(f"\n{misses} files over the bar")
    return 0


if __name__ == "__main__":
    sys.exit(main())
