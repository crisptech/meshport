# How meshport is tested and measured

## Against other programs and real files

- **Real-world files.** 2,079 FBX files from game asset packs, exported by Autodesk's FBX plugins and by Blender: versions 6.0 to 7.7, binary in both byte orders, and ASCII. All 2,036 that contain geometry are read; the other 43 are animation-only clips and get a clear error saying so. Each file is also written back as FBX and GLB and re-read, with identical bounds.
- **Against the Autodesk FBX SDK.** In Unity, which imports through the FBX SDK, files rewritten by meshport import the same as the originals: same vertex, triangle, material and node counts, same UV sets, vertex colors and embedded textures, and bounds equal to 4 decimals.
- **FBX animation against the Autodesk FBX SDK.** `tests/test_autodesk_fbx.py` (set `MESHPORT_UNITY`) has Unity
  sample, at every frame, the SDK's evaluation of probe files: cubic keys with their own slopes and with weighted
  handles, both kinds of constant key, and models with rotation and scaling offsets and pivots, pre and post
  rotation and ZXY order, with RotationActive on and off. meshport poses all of them as the SDK does (within 0.1
  mm), and the SDK poses meshport's own animated files as meshport does.

  Unity's own pivot conversion (which runs after the SDK) moves a model with a post rotation and a rotation pivot,
  scaling offset or scaling pivot; Blender reads those as meshport does, so they're checked apart.
- **Against Blender's importer.** 117 of 125 sampled files matched Blender vertex for vertex. Of the other 8:
  - **6 Blender can't open:** ASCII, FBX 6.0 and FBX 6.1 files.
  - **2 Blender gets wrong:** both are copies of one model that uses geometric rotation, and Unity agrees with meshport.

  Where a file has back-to-back duplicate faces (two-sided walls), Blender deletes them and meshport keeps them.
- **3DS against Autodesk's own reader.** Unity imports `.3ds` through Autodesk's FBX SDK, whose 3DS reader is built
  on Autodesk's 3DS File Toolkit. `tests/test_autodesk_3ds.py` runs it (set `MESHPORT_UNITY` to Unity.exe): - Files
  written by meshport (rotated, mirrored, textured, and a mesh split in two) import with every point, normal and UV
  where meshport put it. - Keyframer cases (rotation keys, pivots, a non-uniformly scaled parent) are placed the
  same way by both. - Assimp's 15 sample `.3ds` files, mostly from 3ds Max, and meshport's re-saved copies of them:
  same points, normals and UVs, with one exception.

  Autodesk's reader ignores a camera's aim when placing an object hung from it. 3ds Max doesn't: the one such file
  stores the object exactly where meshport puts it.
- **3DS against Blender.** Blender's 3DS add-on reads meshport's files with the same counts and positions, and meshport reads Blender's. On the sample files, positions, UVs and materials agree. Normals differ on some, because Blender weights faces by angle and adds sharp edges of its own; meshport follows Autodesk's rule.
- **Real-world 3DS files, on their own.** Every file saved on its first frame comes out exactly as its stored geometry, hierarchy included; one saved part way through comes out, posed on that frame, as the geometry 3ds Max stored; and normals match a literal implementation of the smoothing-group rule. To rerun on your own files: `MESHPORT_3DS_CORPUS=path/to/folder pytest tests/test_corpus_3ds.py` (add `MESHPORT_UNITY` to compare with Autodesk's reader too).
- **STEP against gmsh (OpenCASCADE).** See [step.md](step.md) and `benchmarks/score_step2.py`: NIST's MBE PMI test cases and parts with a known volume, every check with a control that must fail. `tests/test_step.py` writes its own small STEP files (`tests/stepfile.py`) with volumes and areas known from their formulas, and a loop of cut-short and bit-flipped files that may only be refused.
- **BREP against gmsh (OpenCASCADE).** See [brep.md](brep.md) and `benchmarks/score_step2.py --format brep`: the same parts, written as BREP by gmsh (`benchmarks/make_brep_corpus.py`). `tests/test_brep.py` writes its own small BREP files (`tests/brepfile.py`) with volumes known from their formulas, each check with a control that must fail, and a loop of cut-short and bit-flipped files that may only be refused. gmsh's kernel reads the hand-written boxes, cylinders, cone, sphere and torus back with the formula's volume.
- **IGES against gmsh (OpenCASCADE).** See [iges.md](iges.md) and `benchmarks/score_step2.py --format iges`: the same parts, written as IGES by gmsh two ways (`benchmarks/make_iges_corpus.py`), each held to the STEP part it was written from. `tests/test_iges.py` writes its own small IGES files (`tests/igesfile.py`) with volumes known from their formulas: 135 tests, each with a control that must fail, among them a loop of 3,000 cut-short and bit-flipped files (24,000 in a longer run: 0 crashes, the slowest 0.47 s).
- **STL, 3MF, PLY, OFF and COLLADA against trimesh (and pycollada).** `benchmarks/make_mesh_corpus.py` makes a
  corpus of generated meshes of 1k to 5M triangles written by trimesh and by meshport, and hand-written files of
  every kind above; `benchmarks/compare_mesh_formats.py` has both read and write each file, taking turns, and counts
  what each keeps; `benchmarks/crosscheck_mesh_formats.py` has trimesh read what meshport writes and compares both
  readings triangle by triangle (see the table below).

  `tests/test_stl.py`, `tests/test_3mf.py`, `tests/test_ply_off.py` and `tests/test_dae.py` write their own files
  from the formats' descriptions, each check with a control that fails, damaged and hostile files (cut short, wrong
  counts, zip bombs, entity bombs, components nested to make billions of nodes) among them.
- **Against ufbx and Assimp.** See [the README](../README.md#why-meshport) and `benchmarks/compare_readers.py`.
- **USD against Pixar's library.** `tests/test_usd_interop.py` (set `MESHPORT_PXR_PYTHON` to a Python with `usd-core`) has Pixar's library read meshport's files and run its validators, and builds the 17-file corpus above for meshport to read. With the copy of Pixar's library inside Blender, set `PXR_WORK_THREAD_LIMIT=1` too: its validators trip over their own threads otherwise. See [formats.md](formats.md#usd-alembic-and-blend).
- **USD, Alembic and .blend against Blender.** Run whenever Blender is installed: Blender reads meshport's USD and
  Alembic, meshport reads Blender's USD, Alembic and .blend, and both sides agree point for point.
  `tests/data/scene.blend` (rebuilt by `tests/data/make_blend_fixture.py`) covers every rotation mode, parenting
  with an inverse matrix, negative scale, a collection instance, a packed texture and two UV maps.

  `tests/data/modifiers.blend` (23 objects: every supported modifier and setting, a stack, a modifier that's off and
  one meshport skips) and `tests/data/curves.blend` (25 objects: every kind of curve, fill, text in a packed font
  and in Blender's own, and metaball families) are compared with Blender's GLB exports of them object by object.
  `tests/data/scene_283.blend` and `scene_35.blend` are the same scene saved by Blender 2.83 and 3.5, which store
  meshes the old way.

  `tests/test_blend_corpus.py` (with `MESHPORT_BLEND_CORPUS`) checks a folder of .blend files against Blender's
  exports of them, object by object; the three fixture scripts take `-- OUT_DIR NAME` to write their files with any
  Blender from 2.83 on.
- **Real rigs.** `tests/test_real_rigs.py` (set `MESHPORT_REAL_RIGS` to a folder of Khronos' sample models: CesiumMan, BrainStem, Fox, RiggedFigure, RiggedSimple, SimpleSkin, AnimatedMorphCube, MorphStressTest, MorphPrimitivesTest) poses each as Blender's own import does, round-trips each through GLB, FBX, USDC and USDZ, has Blender pose meshport's FBX and USD of each, and, with `MESHPORT_PXR_PYTHON`, `MESHPORT_UNITY` and `MESHPORT_GLTF_VALIDATOR` (Khronos' gltf_validator) set, has Pixar's UsdSkel, Autodesk's FBX SDK and the validator check them too: every one agrees to 1e-4 of the model's size (most to 1e-6), and the validator finds no errors and no warnings the originals don't have.
- **The test suite** (`pytest`) builds its own files.

  It checks:

  round trips, hand-written ASCII 6 and 7 files, every transform feature, glTF corner cases (interleaved
  buffers, sparse accessors, strips, external buffers);

  animation in every format (sampling, every kind of FBX key,
  pivots under animation, USD layer offsets, Alembic time samplings, 3DS keyframer tracks, Blender's actions in both
  layouts, round trips, damaged channels, curves and samples);

  skins and blend shapes in glTF, FBX, USD and .blend, a
  skinned, shape-keyed tube from `tests/data/make_skin_fixture.py` posed as Blender poses it at every frame from
  Blender's glTF, FBX, USD and .blend (5.1 and 2.83) and Blender posing meshport's, Pixar's UsdSkel baking
  meshport's USD skins, damaged skins, clusters, bindings and targets;

  Blender in both directions for glTF, FBX, USD
  and Alembic, meshport posing Blender's exports as Blender does at every frame and Blender posing meshport's; and
  Pixar's own library, the copy inside Blender, posing meshport's USD and its layer offsets as meshport does, with its compliance checker finding nothing;

  3DS smoothing groups and mesh splitting, damaged and hostile files in
  every format (each must give `MeshportError` and nothing else, not even a numpy warning: any warning fails the
  suite) and, when Blender is installed, both directions of Blender interop.

## FBX figures on your own files

To check the FBX figures on your own files (the asset packs are not included, because of their licenses):

```
pip install git+https://github.com/crisptech/meshport ufbx assimp-py
python benchmarks/compare_readers.py path/to/your/fbx/files
```

## USD, Alembic and .blend

**Against Pixar's library.** `benchmarks/make_usd_corpus.py` uses Pixar's library to write files that use the parts
of USD readers most often get wrong: references to other files and within the file, payloads, sublayers, variant
selections made on the referencing stage, instancing, every transform op (pivots and their inverses, `orient`,
`resetXformStack`), left-handed meshes, holes, indexed primvars in every interpolation, time samples, Z up in
centimeters, packages, and binary files in crate versions 0.7, 0.8, 0.9 and 0.10. `benchmarks/compare_usd.py`
composes each with Pixar's library and with meshport: all 17 come out with the same world-space points, to within
float precision (under a micrometer).

In the other direction, Pixar's library reads meshport's `.usda`, `.usdc` and `.usdz` to the same geometry, and all
of its validators (including the USDZ package rules) find nothing to report.

**Against Blender.** `benchmarks/compare_blender.py` converts files to GLB with Blender, in the background, and with
meshport, then compares the two. On Blender's own exports of three scenes (a few objects, 41 objects with 5
materials, and 660,000 triangles) as USD, USDZ, Alembic and .blend, plus the four .blend files with meshes that ship
with Blender (saved by Blender 4.3 to 5.1), all 19 agree. meshport is 6 to 7 times faster, because Blender takes
about 2 seconds just to start. Blender also reads meshport's USD and Alembic files to the same geometry.

Rerun with modifiers applied on both sides (`--apply-modifiers`, meshport's default for .blend files), 15 of 16
files from that set agree. The exception is Blender's Sculpting template: its level-6 Subdivision Surface is past
Blender's default Quality, where Blender approximates the surface (raising Quality to 6 makes the two agree). The
modifier and curve test files are compared object by object in `tests/test_blend.py`.

Older Blenders agree too: the same three benchmark scenes saved as .blend by Blender 2.83, 2.93, 3.3 and 3.5 (12
files) convert to the same geometry as each version's own conversion, and so do the test scene and the modifier and
curve test files written by each of them (`tests/test_blend_corpus.py`).

**File size.** Written from the same scenes, meshport's files are as small as Blender's or smaller: USDZ 672 KB vs 759 KB, Alembic 909 KB vs 1.03 MB. Like USD and Alembic themselves, meshport stores repeated arrays once.

## STL, 3MF, PLY, OFF and COLLADA against trimesh

**Against trimesh.** On a corpus of generated meshes of 1k to 5M triangles (a sphere, a torus knot and a part of
thousands of separate boxes) written by trimesh in every one of these formats and as STL by meshport, scenes of
named, coloured and mirrored parts, and hand-written files of every kind above (`benchmarks/make_mesh_corpus.py`; 97
files in these formats), each engine read every file and wrote it back in its format, in a Python of its own, the
two taking turns file by file, three rounds (`benchmarks/compare_mesh_formats.py`, results in
`benchmarks/results/m6-mesh-formats.json`).

Medians of read and write time and the process's peak memory (imports included: 35 MB for meshport, 95 MB for
trimesh):

| File | meshport read / write, peak | trimesh read / write, peak |
|---|---|---|
| STL binary, 100k triangles | 0.033 / 0.017 s, 63 MB | 0.077 / 0.023 s, 148 MB |
| STL text, 100k | 0.37 / 0.018 s, 190 MB | 0.65 / 0.022 s, 281 MB |
| PLY binary, 100k | 0.006 / 0.013 s, 51 MB | 0.023 / 0.019 s, 117 MB |
| PLY text, 100k | 0.088 / 0.014 s, 86 MB | 0.28 / 0.019 s, 157 MB |
| OFF, 100k | 0.099 / 0.064 s, 87 MB | 0.14 / 0.12 s, 158 MB |
| 3MF, 100k | 0.19 / 0.18 s, 81 MB | 0.30 / 0.23 s, 243 MB |
| COLLADA, 100k | 0.14 / 0.19 s, 118 MB | 0.23 / 0.28 s, 208 MB |
| STL binary, 1M | 0.46 / 0.17 s, 310 MB | 0.95 / 0.23 s, 633 MB |
| STL text, 1M (277 MB) | 4.5 / 0.25 s, 750 MB | 30.3 / 0.42 s, 1,955 MB |
| PLY binary, 1M | 0.047 / 0.075 s, 188 MB | 0.24 / 0.17 s, 318 MB |
| PLY text, 1M | 0.91 / 0.077 s, 401 MB | 4.05 / 0.29 s, 711 MB |
| OFF, 1M | 0.93 / 0.62 s, 413 MB | 1.98 / 2.55 s, 738 MB |
| 3MF, 1M | 1.76 / 2.31 s, 401 MB | 6.59 / 4.70 s, 1,567 MB |
| COLLADA, 1M | 1.26 / 2.44 s, 755 MB | 6.98 / 5.55 s, 1,151 MB |
| STL binary, 5M | 3.04 / 1.32 s, 1,416 MB | 9.43 / 1.98 s, 2,782 MB |
| PLY binary, 5M | 0.21 / 0.36 s, 798 MB | 1.47 / 0.96 s, 1,210 MB |
| 3MF, 5M (written by meshport) | 14.8 / 16.0 s, 1,837 MB | 93.6 / 24.8 s, 8,385 MB |

On every file of 100k triangles and more (43 files), meshport read and wrote faster and took less memory: reading
1.4 (OFF) to 6.9 times (binary PLY) as fast.

On files of about a thousand triangles both take milliseconds; meshport's first read of a 3MF, OFF or text STL file
takes 10 to 25 ms where trimesh takes 2 to 6 (the modules it loads on first use). meshport read all 97 files;
trimesh refused 3 hand-written ones (a binary STL padded after its triangles, and PLY files with texture coordinates
in a list on each face, in either byte order), which the formats' descriptions allow.

Both kept every triangle, part and position of what both read; on top of that meshport kept the colours of STL
attribute bytes, OFF faces and points, 3MF base materials and colour groups (trimesh keeps no 3MF colour), units of
3MF and COLLADA files and COLLADA's up axis (trimesh takes the numbers as they are: a COLLADA file in centimetres
with Z up comes out 100 times too big and lying on its side), and COLLADA's numbers to 64 bits (pycollada, which
trimesh reads COLLADA with, keeps 32: up to 4.2e-8 of the model's size off).

Read and written back, every file's positions came back to the last bit with meshport, but for text STL (written
back as binary, so 32-bit).

`benchmarks/crosscheck_mesh_formats.py` (results in `m6-mesh-formats-crosscheck.json`) has trimesh read every file
meshport wrote and compares both readings of every file, triangle by triangle with its winding: of the 93 files up
to 1M triangles (trimesh passes 2 GB on the 5M ones) they agree on every one trimesh reads, to 2.2e-16 of the
model's size (to the last bit on PLY and OFF), and on COLLADA to 4.2e-8 (pycollada's 32 bits); the one other
difference is that trimesh splits a COLLADA geometry with two kinds of primitive into two parts.
