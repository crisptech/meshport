"""Score meshport's STEP reader on a set of assemblies with known truth (make_step_assembly.py), beside
gmsh as a black box.

    python benchmarks/score_step_assembly.py SET_DIR [--details coarse,normal,fine] [--runs 1] [--out FILE] [--note TEXT]

For every assembly and detail level, meshport reads the file and writes it as STL in a fresh Python
(timed), then every use of a part that the truth lists is looked for in the scene and counted:

    found           a mesh under the names the truth gives on the way down to it
    placed right    every point of it where the truth's matrix puts the same point of the part read alone
                    (to a millionth of the part's size), and its centre within 0.1% of the part's size
    names right     the node names from the top down, and the mesh's name
    colours right   every triangle the colour the truth gives its use (the part's, or the override for
                    that use; see-through as given), but for the faces with a colour of their own,
                    which must show that colour; none where the file gives none
    closed          no edge of the mesh with one triangle only
    volume          within 0.1% of the part's own volume (the recipe's)

gmsh reads the same file once (labels on) and is counted on the same scale from its kernel's own
figures for each volume: found (a volume whose centre is the nearest to the truth's), centre within
0.1% of the part's size, kernel volume within 0.1%, the product names of the truth in its label in
order, the volume's colour (it has no see-through), the count of faces in the face colour. It then
makes the whole assembly into one STL at each level as Latheport's route does, timed in turns with
meshport, and both STL files are measured whole: closed, and the volume against the sum of the parts'.
A control is run first and must be caught: the truth of the first assembly with one use moved,
renamed and recoloured must lose that use on all three counts.
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
MARK = 0.1  # percent


def peak_mb():
    try:
        import psutil
        info = psutil.Process().memory_info()
        return getattr(info, "peak_wset", info.rss) / 2 ** 20
    except ImportError:
        return None


def ours(path: str, detail: str, truth_file: str, name: str, stl: str, spoil: str) -> dict:
    """One assembly read by meshport and held against its truth."""
    import numpy as np
    sys.path.insert(0, str(SRC))
    import meshport
    from meshport import step
    out = {}
    start = time.perf_counter()
    try:
        scene = step.read(Path(path).read_bytes(), detail=detail)
        meshport.save(scene, stl)
    except meshport.MeshportError as e:
        return {"reason": str(e), "seconds_inside": time.perf_counter() - start}
    out["seconds_inside"], out["peak_mb"] = time.perf_counter() - start, peak_mb()
    truth = json.loads(Path(truth_file).read_text(encoding="utf-8"))["assemblies"][name]
    if spoil:  # the control: one use moved, renamed and recoloured in the truth
        use = truth["uses"][0]
        use["matrix"][0][3] += 0.01 * use["volume_mm3"] ** (1 / 3)
        use["path"][-1] += " x"
        use["colour"] = [0.123, 0.456, 0.789, 1.0]

    def file_frame(points, world):
        p = (points @ world[:3, :3].T + world[:3, 3]) * 1000.0
        return np.stack([p[:, 0], -p[:, 2], p[:, 1]], axis=1)

    def centre(tri):
        v = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))
        return (tri.sum(1) / 4 * v[:, None]).sum(0) / v.sum(), float(v.sum() / 6)

    leaves = []
    todo = [(root, None, ()) for root in reversed(scene.roots)]
    while todo:
        node, above, names = todo.pop()
        world = node.matrix if above is None else above @ node.matrix
        names = (*names, node.name)
        if node.mesh is not None:
            leaves.append({"path": list(names[1:]), "node": node, "points": file_frame(node.mesh.positions, world), "taken": False})
        todo.extend((child, world, names) for child in reversed(node.children))
    alone: dict = {}
    rows = []
    for use in truth["uses"]:
        if use["part"] not in alone:
            try:
                part = step.read((Path(path).parent / "parts" / f"{use['part']}.step").read_bytes(), detail=detail)
                (node, world), = [(n, w) for n, w in part.walk() if n.mesh is not None]
                alone[use["part"]] = (file_frame(node.mesh.positions, world), node.mesh.corners.reshape(-1, 3))
            except (meshport.MeshportError, ValueError) as e:
                alone[use["part"]] = str(e)
        row = {"path": use["path"], "part": use["part"], "found": False, "placed": "not tested", "names": False, "colours": False,
               "closed": False, "volume_off": None, "centre_off": None, "how": use["how"], "mirrored": use["mirrored"],
               "recoloured": use["recoloured"], "see_through": bool(use["colour"] and use["colour"][3] < 1), "face_colour": bool(use["face"])}
        m = np.array(use["matrix"])
        size = use["volume_mm3"] ** (1 / 3)
        expected = None
        if not isinstance(alone[use["part"]], str):
            points, corners = alone[use["part"]]
            expected = points @ m[:3, :3].T + m[:3, 3]
            row["expected_centre"] = centre(expected[corners])[0].tolist()
            row["size"] = float(np.linalg.norm(np.ptp(points, axis=0)))
        best, off = None, None
        for named in (True, False):  # the mesh under the truth's names that lies nearest to where the truth puts it;
            for leaf in leaves:      # when there is none under those names, the nearest of the others
                if leaf["taken"] or (leaf["path"] == use["path"]) != named:
                    continue
                if expected is not None and len(leaf["points"]) == len(expected):
                    d = float(np.abs(leaf["points"] - expected).max())
                elif expected is not None:
                    d = float(np.linalg.norm(leaf["points"].mean(0) - expected.mean(0))) + size
                else:
                    d = 0.0 if named else float("inf")
                if off is None or d < off:
                    best, off = leaf, d
            if best is not None:
                break
        if best is None or off == float("inf"):
            rows.append(row)
            continue
        best["taken"] = True
        node, mesh = best["node"], best["node"].mesh
        tri = best["points"][mesh.corners.reshape(-1, 3)]
        mid, volume = centre(tri)
        row["found"] = True
        if expected is not None:
            row["centre_off"] = float(np.linalg.norm(mid - np.array(row["expected_centre"]))) / row["size"] * 100
            row["placed"] = bool(off <= 1e-6 * row["size"] and row["centre_off"] <= MARK)
            row["points_off"] = off / row["size"]
        row["names"] = best["path"] == use["path"] and mesh.name == use["mesh"]
        row["volume_off"] = abs(abs(volume) - use["volume_mm3"]) / use["volume_mm3"] * 100
        row["triangles"] = len(tri)
        f = mesh.corners.reshape(-1, 3)
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        row["open_edges"] = int(np.count_nonzero(np.unique(e, axis=0, return_counts=True)[1] != 2))
        row["closed"] = row["open_edges"] == 0
        slots = mesh.face_materials if mesh.face_materials is not None else np.zeros(len(tri), np.int64)
        shown = [tuple(round(c, 6) for c in node.materials[s].base_color) if node.materials else None for s in np.unique(slots)]
        counts = {c: int((slots == s).sum()) for c, s in zip(shown, np.unique(slots))}
        want = tuple(round(c, 6) for c in use["colour"]) if use["colour"] else None
        face = tuple(round(c, 6) for c in use["face"]["colour"]) if use["face"] else None
        blend = all((m.alpha_mode == "BLEND") == (m.base_color[3] < 1) for m in node.materials)
        if face is None:
            row["colours"] = set(counts) == {want} and blend
        else:
            row["colours"] = set(counts) == {want, face} and 0 < counts[face] < len(tri) and blend
        row["shown"] = [list(c) if c else None for c in counts]
        rows.append(row)
    out["rows"], out["extra_meshes"] = rows, sum(not leaf["taken"] for leaf in leaves)
    return out


def gmsh_labels(path: str) -> dict:
    """What gmsh's kernel gives for the file: every volume's name, colour, volume, centre and box."""
    import gmsh
    out = {}
    start = time.perf_counter()
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Geometry.OCCImportLabels", 1)
        gmsh.model.add("part")
        gmsh.model.occ.importShapes(path)
        gmsh.model.occ.synchronize()
        rows = []
        for _, tag in gmsh.model.getEntities(3):
            faces = [abs(t) for _, t in gmsh.model.getBoundary([(3, tag)], oriented=False)]
            shades: dict = {}
            for t in faces:
                key = ",".join(str(c) for c in gmsh.model.getColor(2, t))
                shades[key] = shades.get(key, 0) + 1
            rows.append({"name": gmsh.model.getEntityName(3, tag), "colour": list(gmsh.model.getColor(3, tag)),
                         "volume": gmsh.model.occ.getMass(3, tag), "centre": list(gmsh.model.occ.getCenterOfMass(3, tag)),
                         "box": list(gmsh.model.occ.getBoundingBox(3, tag)), "face_colours": shades})
        out["volumes"] = rows
    except Exception as e:  # noqa: BLE001 (gmsh raises plain Exception for every refusal)
        out["reason"] = str(e)[:300]
    finally:
        gmsh.finalize()
    out["seconds_inside"] = time.perf_counter() - start
    return out


def child(argv: list) -> int:
    engine = argv[0]
    try:
        if engine == "ours":
            out = ours(*argv[1:7])
        elif engine == "labels":
            out = gmsh_labels(argv[1])
        else:  # gmsh making the whole file into one STL, as Latheport's route does (and once more unsewn when that fails)
            sys.path.insert(0, str(HERE))
            from score_step2 import DETAIL, gmsh_mesh
            start = time.perf_counter()
            out = {}
            try:
                gmsh_mesh(argv[1], argv[3], *DETAIL[argv[2]], 5000, True, out, False)
            except Exception as e:  # noqa: BLE001
                out["first_reason"] = str(e)[:200]
                try:
                    gmsh_mesh(argv[1], argv[3], *DETAIL[argv[2]], 5000, False, out, False)
                    out["retried"] = True
                except Exception as again:  # noqa: BLE001
                    out["reason"] = str(again)[:200]
            out["seconds_inside"], out["peak_mb"] = time.perf_counter() - start, peak_mb()
    except Exception as e:  # noqa: BLE001 (anything else is a crash, and is counted as one)
        out = {"reason": f"crashed: {type(e).__name__}: {e}"[:300]}
    print("\n@@" + json.dumps(out))
    return 0


def run(args: list, timeout: float) -> dict:
    start = time.perf_counter()
    try:
        done = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "--child", *args], capture_output=True, text=True,
                              timeout=timeout, errors="replace", check=False)
    except subprocess.TimeoutExpired:
        return {"reason": f"still running after {timeout:.0f} s", "seconds": timeout}
    out = {"seconds": time.perf_counter() - start}
    for line in done.stdout.splitlines():
        if line.startswith("@@"):
            out.update(json.loads(line[2:]))
    if "rows" not in out and "volumes" not in out and "seconds_inside" not in out and "reason" not in out:
        out["reason"] = "crashed: " + (done.stderr.strip().splitlines() or [f"exit {done.returncode}"])[-1][:300]
    return out


def whole(stl: Path, total: float) -> dict:
    """An STL of the whole assembly: closed, and its volume against the sum of the parts'."""
    sys.path.insert(0, str(HERE))
    from score_step import load_stl, open_edges, volume_area
    if not stl.exists():
        return {"closed": "not tested", "volume_off": None}
    tri = load_stl(stl)
    return {"triangles": len(tri), "open_edges": open_edges(tri), "closed": "pass" if len(tri) and open_edges(tri) == 0 else "fail",
            "volume_off": abs(volume_area(tri)[0] - total) / total * 100}


def against_gmsh(uses: list, labels: dict) -> tuple:
    """Each use of the truth against gmsh's volume whose centre is nearest to where the truth puts it."""
    volumes = [dict(v, taken=False) for v in labels.get("volumes", [])]
    rows = []
    for use, mine in uses:
        row = {"found": False, "placed": False, "volume": False, "names": False, "colours": False, "faces": "not tested"}
        centre, size = mine.get("expected_centre"), mine.get("size")
        if centre is None or not mine.get("found"):
            rows.append(dict(row, placed="not tested"))
            continue
        best = min((v for v in volumes if not v["taken"]), default=None,
                   key=lambda v: sum((a - b) ** 2 for a, b in zip(v["centre"], centre)))
        if best is None:
            rows.append(row)
            continue
        off = sum((a - b) ** 2 for a, b in zip(best["centre"], centre)) ** 0.5 / size * 100
        if off > 50:  # nothing of gmsh's anywhere near: not found
            rows.append(row)
            continue
        best["taken"] = True
        row["found"], row["centre_off"], row["placed"] = True, off, off <= MARK
        row["volume_off"] = abs(best["volume"] - use["volume_mm3"]) / use["volume_mm3"] * 100
        row["volume"] = row["volume_off"] <= MARK
        steps, at = best["name"].split("/"), 0
        for name in use["path"]:
            while at < len(steps) and steps[at] != name:
                at += 1
            at += 1
        row["names"] = at <= len(steps)
        want = [round(c * 255) for c in use["colour"][:3]] if use["colour"] else None
        row["colours"] = (best["colour"][:3] == want and best["colour"][3] == 255) if want else best["colour"][3] == 0
        if use["face"]:
            key = ",".join(str(round(c * 255)) for c in use["face"]["colour"][:3]) + ",255"
            row["faces"] = best["face_colours"].get(key, 0) == use["face"]["faces"]
        row["label"] = best["name"]
        rows.append(row)
    return rows, sum(not v["taken"] for v in volumes)


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        return child(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("set", type=Path)
    ap.add_argument("--details", default="coarse,normal,fine")
    ap.add_argument("--runs", type=int, default=1, help="timed conversions per engine and level")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--only", default="")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    folder = args.set.resolve()
    truth_file = folder / "truth.json"
    truth = json.loads(truth_file.read_text(encoding="utf-8"))
    details = args.details.split(",")
    made = folder / "out"
    made.mkdir(exist_ok=True)
    names = [n for n in sorted(truth["assemblies"]) if args.only in n]
    # the control: the first assembly against its truth spoiled in one use
    first = names[0]
    path = folder / f"{first}.step"
    clean = run(["ours", str(path), "normal", str(truth_file), first, str(made / "control.stl"), ""], args.timeout)
    spoiled = run(["ours", str(path), "normal", str(truth_file), first, str(made / "control.stl"), "spoil"], args.timeout)
    lost = [k for k in ("placed", "names", "colours") if clean.get("rows") and spoiled.get("rows")
            and clean["rows"][0][k] is True and spoiled["rows"][0][k] is not True]
    caught = len(lost) == 3 or (bool(clean.get("rows")) and clean["rows"][0]["found"] and not spoiled["rows"][0]["found"])
    print(f"control: one use moved, renamed and recoloured in the truth of {first}: "
          f"{'caught' if caught else 'NOT CAUGHT'} ({'not found under its name any more' if caught and len(lost) < 3 else lost})", flush=True)
    rows = []
    for name in names:
        entry = truth["assemblies"][name]
        path = folder / f"{name}.step"
        total = sum(u["volume_mm3"] for u in entry["uses"])
        labels = run(["labels", str(path)], args.timeout)
        row = {"assembly": name, "file": path.name, "bytes": path.stat().st_size, "uses": len(entry["uses"]), "parts": len(entry["parts"]),
               "products_above": len(entry["holders"]), "mirrored_uses": entry["mirrored_uses"], "hidden_uses": entry["hidden_uses"],
               "gmsh_volumes": len(labels.get("volumes", [])) if "volumes" in labels else None, "gmsh_reason": labels.get("reason"),
               "details": {}}
        for detail in details:
            got = {"ours": [], "gmsh": []}
            for turn in range(args.runs):
                for engine in (("ours", "gmsh") if turn % 2 == 0 else ("gmsh", "ours")):  # taking turns
                    stl = made / f"{name}-{detail}-{engine}.stl"
                    if stl.exists():
                        stl.unlink()
                    if engine == "ours":
                        got[engine].append(run(["ours", str(path), detail, str(truth_file), name, str(stl), ""], args.timeout))
                    else:
                        got[engine].append(run(["mesh", str(path), detail, str(stl)], args.timeout))
            mine, theirs = got["ours"][0], got["gmsh"][0]
            cell = {"ours": {"opened": "rows" in mine, "reason": mine.get("reason"), "seconds": statistics.median(r["seconds"] for r in got["ours"]),
                             "peak_mb": mine.get("peak_mb"), "extra_meshes": mine.get("extra_meshes"), "uses": mine.get("rows", []),
                             "whole": whole(made / f"{name}-{detail}-ours.stl", total)},
                    "gmsh": {"opened": "reason" not in theirs, "reason": theirs.get("reason"), "retried": bool(theirs.get("retried")),
                             "seconds": statistics.median(r["seconds"] for r in got["gmsh"]), "peak_mb": theirs.get("peak_mb"),
                             "whole": whole(made / f"{name}-{detail}-gmsh.stl", total)}}
            if "rows" in mine:
                cell["gmsh"]["uses"], cell["gmsh"]["extra_volumes"] = against_gmsh(list(zip(entry["uses"], mine["rows"])), labels)
            row["details"][detail] = cell
            u = cell["ours"]["uses"]
            g = cell["gmsh"].get("uses", [])
            print(f"{detail[:4]} {name} uses {len(entry['uses']):2d} | ours found {sum(r['found'] for r in u):2d} placed {sum(r['placed'] is True for r in u):2d} "
                  f"names {sum(r['names'] for r in u):2d} colours {sum(r['colours'] for r in u):2d} closed {sum(r['closed'] for r in u):2d} "
                  f"volume {sum(r['volume_off'] is not None and r['volume_off'] <= MARK for r in u):2d} extra {cell['ours']['extra_meshes']} "
                  f"{cell['ours']['seconds']:6.2f}s | gmsh found {sum(r['found'] for r in g):2d} placed {sum(r['placed'] is True for r in g):2d} "
                  f"names {sum(r['names'] for r in g):2d} colours {sum(r['colours'] for r in g):2d} volume {sum(r['volume'] for r in g):2d} "
                  f"extra {cell['gmsh'].get('extra_volumes')} {cell['gmsh']['seconds']:6.2f}s"
                  + ("" if cell["ours"]["opened"] else f"\n     ours: {cell['ours']['reason']}")
                  + ("" if cell["gmsh"]["opened"] else f"\n     gmsh: {cell['gmsh']['reason']}"), flush=True)
        rows.append(row)
    totals = {}
    for detail in details:
        cells = [r["details"][detail] for r in rows]
        mine = [u for c in cells for u in c["ours"]["uses"]]
        theirs = [u for c in cells for u in c["gmsh"].get("uses", [])]
        expected = sum(r["uses"] for r in rows)

        def count(uses, key, of=None, mine=mine):
            pool = uses if of is None else [u for u, m in zip(uses, mine) if m.get(of)]
            return {"right": sum(u.get(key) is True for u in pool), "not tested": sum(u.get(key) == "not tested" for u in pool), "of": len(pool)}

        def subset(key, mine=mine):  # ours' colours on the uses that are recoloured, see-through or have a face colour
            pool = [u for u in mine if u.get(key)]
            return {"right": sum(u["colours"] for u in pool), "of": len(pool)}

        pairs = [(c["ours"], c["gmsh"]) for c in cells if c["ours"]["opened"] and c["gmsh"]["opened"]]
        totals[detail] = {
            "assemblies": len(rows), "uses_expected": expected,
            "ours": {"opened": sum(c["ours"]["opened"] for c in cells), "found": sum(u["found"] for u in mine),
                     "placed": count(mine, "placed"), "names": count(mine, "names"), "colours": count(mine, "colours"),
                     "closed": count(mine, "closed"), "volume_within_mark": sum(u["volume_off"] is not None and u["volume_off"] <= MARK for u in mine),
                     "volume_worst": max((u["volume_off"] for u in mine if u["volume_off"] is not None), default=None),
                     "extra_meshes": sum(c["ours"]["extra_meshes"] or 0 for c in cells),
                     "colours_recoloured_uses": subset("recoloured"), "colours_see_through": subset("see_through"),
                     "colours_face": subset("face_colour"), "placed_mirrored": {"right": sum(u["placed"] is True for u in mine if u["mirrored"]),
                                                                                "of": sum(u["mirrored"] for u in mine)},
                     "whole_closed": sum(c["ours"]["whole"]["closed"] == "pass" for c in cells),
                     "whole_volume_within_mark": sum((c["ours"]["whole"]["volume_off"] or 9) <= MARK for c in cells)},
            "gmsh": {"opened": sum(c["gmsh"]["opened"] for c in cells), "found": sum(u["found"] for u in theirs),
                     "placed": count(theirs, "placed"), "names": count(theirs, "names"), "colours": count(theirs, "colours"),
                     "kernel_volume_within_mark": sum(u["volume"] for u in theirs),
                     "extra_volumes": sum(c["gmsh"].get("extra_volumes") or 0 for c in cells),
                     "colours_recoloured_uses": {"right": sum(g["colours"] for g, m in zip(theirs, mine) if m["recoloured"]), "of": sum(m["recoloured"] for m in mine)},
                     "colours_see_through": {"right": sum(g["colours"] for g, m in zip(theirs, mine) if m["see_through"]), "of": sum(m["see_through"] for m in mine)},
                     "faces": {"right": sum(g["faces"] is True for g in theirs), "of": sum(g["faces"] != "not tested" for g in theirs)},
                     "placed_mirrored": {"right": sum(g["placed"] is True for g, m in zip(theirs, mine) if m["mirrored"]), "of": sum(m["mirrored"] for m in mine)},
                     "whole_closed": sum(c["gmsh"]["whole"]["closed"] == "pass" for c in cells),
                     "whole_volume_within_mark": sum((c["gmsh"]["whole"]["volume_off"] or 9) <= MARK for c in cells)},
            "speed": {"both_opened": len(pairs), "ours_median": statistics.median(o["seconds"] for o, _ in pairs) if pairs else None,
                      "gmsh_median": statistics.median(g["seconds"] for _, g in pairs) if pairs else None,
                      "slower_than_twice": sorted(r["assembly"] for r in rows if r["details"][detail]["ours"]["opened"] and r["details"][detail]["gmsh"]["opened"]
                                                  and r["details"][detail]["ours"]["seconds"] > 2 * r["details"][detail]["gmsh"]["seconds"]),
                      "more_memory": sorted(r["assembly"] for r in rows if (r["details"][detail]["ours"]["peak_mb"] or 0) > (r["details"][detail]["gmsh"]["peak_mb"] or 1e9))}}
        t = totals[detail]
        print(f"{detail:6s} uses {expected} | ours opened {t['ours']['opened']}/{len(rows)} found {t['ours']['found']} placed {t['ours']['placed']['right']} "
              f"names {t['ours']['names']['right']} colours {t['ours']['colours']['right']} closed {t['ours']['closed']['right']} volume {t['ours']['volume_within_mark']} "
              f"| gmsh opened {t['gmsh']['opened']}/{len(rows)} found {t['gmsh']['found']} placed {t['gmsh']['placed']['right']} names {t['gmsh']['names']['right']} "
              f"colours {t['gmsh']['colours']['right']} kernel volume {t['gmsh']['kernel_volume_within_mark']} | median {t['speed']['ours_median'] or 0:.2f}s against "
              f"{t['speed']['gmsh_median'] or 0:.2f}s, slower than twice {t['speed']['slower_than_twice']}, more memory {t['speed']['more_memory']}")
    result = {"set": folder.name, "seed": truth.get("seed"), "details": details, "runs": args.runs, "note": args.note, "mark_percent": MARK,
              "control": {"caught": caught, "lost": lost}, "totals": totals, "assemblies": copy.deepcopy(rows)}
    if args.out and not args.only:
        text = json.dumps(result, indent=1)
        for where in (json.dumps(str(folder))[1:-1], folder.as_posix(), json.dumps(str(folder.parent))[1:-1], folder.parent.as_posix()):
            text = text.replace(where, "SET")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    if not caught:
        print("CONTROL NOT CAUGHT: the counts above prove nothing", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
