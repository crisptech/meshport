# meshport

Read and write FBX, glTF, 3DS, USD, Alembic, OBJ, STL, 3MF, PLY, OFF and COLLADA, and read Blender's .blend files and STEP, BREP and IGES CAD files, in pure Python. No FBX SDK, no 3D app, no CAD kernel, no compiled code: just NumPy.

It is for Python programs that convert or read 3D files without a 3D app, and was written for [Latheport](https://github.com/crisptech/Latheport). What's new: the [changelog](CHANGELOG.md).

```
pip install git+https://github.com/crisptech/meshport
meshport character.fbx character.glb
```

```python
import meshport

scene = meshport.load("character.fbx")
meshport.save(scene, "character.glb")
```

## Why meshport?

To get FBX into or out of Python today, the usual options are:

- driving a 3D app (Blender);
- bindings to a native reader (ufbx, Assimp);
- Autodesk's FBX SDK, which is closed source and not on PyPI.

Here is how they compare on the same **2,079 real-world FBX files** from game asset packs: versions 6.0 to 7.7, binary and ASCII, exported by Autodesk's plugins and by Blender. All runs used one Windows PC with Python 3.13.

| | **meshport** | Blender 5.1 | ufbx 0.0.5 | assimp-py 1.2.0 |
|---|---|---|---|---|
| Install size | 1.2 MB ⁴ | 1.01 GB | **911 KB** | 5.1 MB |
| Reads FBX | ✓ 6.x and 7.x, binary and ASCII | binary 7.x only | ✓ | ✓ |
| Writes FBX | ✓ | ✓ | – | – |
| Converts to glTF | ✓ | ✓ | – | – |
| Files read, of the 2,036 with geometry | **2,036** | – ¹ | 2,034 | 2,033 |
| Times it crashed the Python process | **0** | – | 2 ² | 0 |
| Same world-space geometry as ufbx ³ | **2,034 of 2,034** | – | reference | 1,015 of 2,033 |
| Median read time per file | 1.15 ms | – | 0.30 ms | 0.58 ms |
| FBX → GLB, fresh process, at 90 KB / 1.5 MB / 8 MB | **0.24 / 0.29 / 1.06 s** | 1.86 / 1.87 / 3.53 s | – | – |

¹ Blender was measured on a 125-file sample; see below.<br>
² 3 in another run, on the same kind of files. A crash takes down whatever program loaded the file.<br>
³ World-space bounds in meters, Y up, within 0.1%.<br>
⁴ meshport's Python source, every format; NumPy is installed beside it.

**Against Blender.** meshport is over 800 times smaller and converts 3 to 8 times faster. Of 125 sampled files:

- 117 came out identical to Blender's import, vertex for vertex.
- 6 Blender couldn't open: ASCII and FBX 6 files.
- 2 Blender placed wrong. They use geometric rotation, and Unity, which imports through Autodesk's SDK, agrees with meshport.

**Against ufbx.** ufbx is an excellent C reader. meshport's geometry matches it on every one of the 2,034 files both can read, which is independent confirmation that meshport's transform and unit math is right. But ufbx only reads: it doesn't write FBX or convert to glTF. Its Python bindings also crashed the interpreter on 2 files, where meshport would raise a normal exception.

**Against Assimp.** With default settings, 1,018 of the files (half) came back in the file's own units, not meters: 100× too big for files in centimeters and 39× for files in inches. assimp-py only reads. The other Assimp bindings on PyPI (pyassimp, impasse) wouldn't even import on Windows without a separately installed Assimp library.

**Against the Autodesk FBX SDK.** It's the reference implementation, but it's a separate closed-source download. Files written by meshport import through it (via Unity) the same as the originals on all 18 models tested: same counts and bounds to 4 decimals, and embedded textures extract identically.

**Pure Python.** There's nothing compiled, so the same package installs anywhere NumPy does (Python 3.10+), and no native code can crash your program.

**Where the others are ahead.** ufbx is smaller (911 KB against 1.2 MB). Blender, ufbx and Assimp read more of what a rig can do (constraints, dual quaternion skinning). ufbx parses about 4 times faster, though at about a millisecond per file for either, that's small next to the 0.15 s it takes just to start Python and import meshport.

## What it reads and writes

| Format | Read | Write |
|---|---|---|
| FBX binary, 6.x and 7.x (2006 onward, either byte order) | ✓ | ✓ (7.4, the version every importer accepts) |
| FBX ASCII, 6.x and 7.x | ✓ | ✓ (7.4: `meshport --ascii`, or `save(..., ascii=True)`) |
| glTF 2.0 (`.gltf`, `.glb`) | ✓ | ✓ (everything embedded in one file) |
| Autodesk 3DS (`.3ds`) | ✓ | ✓ (with texture files; big meshes split to fit the format) |
| USD (`.usda`, `.usdc`, `.usd`, `.usdz`) | ✓ (with composition: references, payloads, sublayers, variants) | ✓ (textures inside `.usdz`, or in a `textures` folder next to the others) |
| Alembic (`.abc`, the Ogawa kind written since 2013) | ✓ | ✓ |
| Blender (`.blend`, 2.8 onward) | ✓ | – |
| Wavefront OBJ | ✓ (with its .mtl files and textures) | ✓ (with .mtl and texture files) |
| STEP (`.step`, `.stp`: AP203, AP214, AP242) | ✓ (solids and surface models, as triangle meshes) | – |
| OpenCASCADE BREP (`.brep`, `.brp`: the text kind) | ✓ (solids and surface models, as triangle meshes) | – |
| IGES (`.igs`, `.iges`: files of trimmed surfaces) | ✓ (loose faces closed into solids where they close, as triangle meshes) | – |
| STL (binary and text) | ✓ (millimetres, Z up; each solid of a text file a part; colours kept in the attribute bytes) | ✓ (binary, millimetres, Z up) |
| PLY (`.ply`: text and binary, either byte order) | ✓ (polygons, normals, colours, texture coordinates; clouds of points) | ✓ (binary; one mesh, every part in its place) |
| OFF (`.off`: OFF, COFF, NOFF, STOFF) | ✓ (polygons, colours of points and faces, normals, texture coordinates; clouds of points) | ✓ (one mesh, colours) |
| COLLADA (`.dae`, 1.4 and 1.5) | ✓ (the node tree, instanced geometry, polygons, normals, UVs, colours, materials with textures, units, up axis) | ✓ (1.4.1, meters, Y up; with texture files) |
| 3MF (`.3mf`) | ✓ (objects, components, build items with their transforms, units, base materials, colour groups, textures, model parts of their own) | ✓ (millimetres, Z up; components, materials and corner colours) |

## What it does not do

- Cameras are not read or written. glTF files compressed with Draco or meshopt are refused.
- STEP, BREP, IGES and `.blend` are read only. STEP, BREP and IGES parts come out as triangle meshes.
- Not read from STEP and BREP: offset curves, polylines and CSG solids in STEP, and the binary kind of BREP; each is
  refused by name.
- IGES has been measured only on files written by gmsh, one program; see [docs/iges.md](docs/iges.md).
- Rig constraints and dual quaternion skinning are not read, nor `.blend` drivers and the NLA.

## CAD files

On 49 STEP parts (NIST test cases and parts of known volume) at "normal" detail meshport opened all 49, closed on all,
with the volume within 0.1 % on 47 of 47 measured, in a median 0.46 s; gmsh 4.15.2 opened 28, or 47 with a second try (median 2.65 s with it). Full tables, and where gmsh is ahead, are in [docs/step.md](docs/step.md),
[docs/brep.md](docs/brep.md) and [docs/iges.md](docs/iges.md).

## More

- [docs/api.md](docs/api.md): command line, Python, optional packages, the scene model
- [docs/formats.md](docs/formats.md): what each format keeps, animation, skins, limits on untrusted files
- [docs/measured.md](docs/measured.md): how it is tested, and against trimesh, Blender and Pixar's library
- [docs/step.md](docs/step.md), [docs/brep.md](docs/brep.md), [docs/iges.md](docs/iges.md): CAD files
- [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md)

## Requirements

Python 3.10 or later and NumPy. The tests run on Windows and Ubuntu with Python 3.10 and 3.13.

## License

MIT, see [LICENSE](LICENSE).
