"""meshport IN OUT: convert one 3D file to another (format from the extensions)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import FORMATS, MeshportError, __version__, load, save


def _same_file(src: Path, dst: Path) -> bool:
    try:
        return src.samefile(dst)  # includes hard links and symlinks
    except FileNotFoundError:
        return src.resolve() == dst.resolve()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="meshport", description="Convert 3D scene files. "
                                 f"Formats: {', '.join(FORMATS)}.")
    ap.add_argument("src", help="file to read")
    ap.add_argument("dst", nargs="?", help="file to write (omit to print what's inside)")
    ap.add_argument("--ascii", action="store_true", help="write FBX as text (ASCII) instead of binary")
    ap.add_argument("--detail", choices=("coarse", "normal", "fine"),
                    help="how closely the triangles made from a STEP, BREP or IGES file follow its surfaces (default: normal)")
    ap.add_argument("--version", action="version", version=f"meshport {__version__}")
    args = ap.parse_args(argv)
    try:
        if args.dst is not None and _same_file(Path(args.src), Path(args.dst)):
            raise MeshportError("input and output are the same file; choose a different output path")
        start = time.perf_counter()
        scene = load(args.src, detail=args.detail)
        if args.dst is None:
            lights = skins = 0
            for node, _ in scene.walk():
                lights += node.light is not None
                skins += node.skin is not None
                if node.mesh is not None:
                    m = node.mesh
                    print(f"{node.name}: {len(m.positions)} vertices, {len(m.face_sizes)} faces, "
                          f"{len(m.uvs)} UV sets, {len(node.materials)} materials")
            for animation in scene.animations:
                duration = animation.end - animation.start
                print(f"animation {animation.name}: {duration:.3g} s, channels: {len(animation.channels)}")
            if lights or skins:
                print(f"lights: {lights}, skinned nodes: {skins}")
            b = scene.bounds()
            if b is not None:
                print("size (m):", " x ".join(f"{v:.3g}" for v in b[1] - b[0]))
            return 0
        save(scene, args.dst, ascii=args.ascii)
        print(f"{args.src} -> {args.dst} in {time.perf_counter() - start:.2f}s")
        return 0
    except (MeshportError, OSError) as e:
        print(f"meshport: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
