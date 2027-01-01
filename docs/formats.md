# Formats

## USD, Alembic and .blend

The other formats 3D tools trade in. Without meshport, reading them from Python meant installing Blender (1.01 GB) or, for USD only, Pixar's own library (49 MB). meshport handles all three.

| | **meshport** | Blender 5.1 | Pixar's USD (usd-core 26.11) |
|---|---|---|---|
| Install size | **1.2 MB** (the whole package) | 1.01 GB | 49 MB |
| USD: `.usda`, `.usdc`, `.usdz` | ✓ read and write | ✓ | ✓ |
| Alembic `.abc` | ✓ read and write | ✓ | – |
| `.blend` | ✓ read | ✓ | – |
| Same geometry as Pixar on 17 USD files built to trip readers up | **17 of 17** | – | reference |
| Same geometry as Blender's own conversion of Blender's files | **19 of 19** | reference | – |
| Problems Pixar's validators find in its USD files | **0** | 0 | reference |
| To GLB in a fresh process (median over Blender's files) | **0.28 to 0.34 s** | 1.90 to 2.10 s | – |

**What `.blend` reading covers.** Mesh, curve, text and metaball objects in the open scene, with their hierarchy,
every rotation mode and collection instances; meshes stored any of the three ways Blender has used since 2.8
(checked with files saved by 2.83, 2.93, 3.3 and 3.5); UV maps, color attributes, per-face materials and Blender's
shading: flat and smooth faces, sharp edges (and, in files from before 4.1, Auto Smooth and its angle), edges three
faces share and neighbours wound opposite ways, with each corner's normal weighted by its angle as Blender weights
it (six test objects match Blender 5.1's own corner normals to 1e-5; `tests/data/make_normals_fixture.py`).

Custom split normals and the Smooth by Angle modifier are left out, and sharp edges are kept only on meshes no
modifier rebuilds; Principled BSDF materials with an image texture (packed in the file or next to it). Compressed
.blend files (the default since Blender 3.0) need Python 3.14 or the `backports.zstd` package, and text objects need
`fonttools`; both come with `pip install "meshport[blend] @ git+https://github.com/crisptech/meshport"`.

**Modifiers** that are on in Blender's viewport are applied in order, as Blender shows them (`blend.read(..., modifiers=False)` leaves them off, as Blender's glTF export does by default). Six are covered, and others are skipped while the rest of the stack still applies:

- **Triangulate**, **Weld** (All and Connected), **Mirror** (any axes, merging, bisecting, a mirror object, UV flips and offsets) and **Array** (fixed count or fit length; relative, constant and object offsets; merging, also of the last copy with the first; UV offsets; start and end caps, merged with the ends too) give the same points as Blender, to float precision.
- **Solidify** (simple mode, even thickness, rims, flipped normals, rim only, material offsets) gives the same points too. Complex mode is approximated by simple mode with even thickness.
- **Subdivision Surface** (Catmull-Clark or simple, at the viewport level) puts points on the exact limit surface,
  which is where Blender puts them up to its Quality setting (3 by default). Past that, Blender approximates near
  points where three or five faces meet, so at level 6 the two differ by up to 0.3% of the model's size. Boundaries
  follow the Boundary Smooth setting. UVs are smoothed as Blender smooths them (Keep Boundaries, the default, as
  well as None, Keep Corners and All; the Junctions variants are taken as Keep Corners).

  Edge and vertex creases (in files from Blender 4.0 on, when the modifier uses them) are semi-sharp creases, as in
  OpenSubdiv: creases of 1.0, 0.5 and 0.3 match Blender's points exactly; a 0.7 crease beside a creased corner,
  three levels down, comes out up to 6% of the object's size sharper. Creases are kept only when the Subdivision
  Surface comes before any modifier that rebuilds the mesh.
- Not applied: Array's fit-to-curve, vertex groups, and every other modifier (Bevel, Boolean, Geometry Nodes, ...).

**Curves, text and metaballs** become meshes the way Blender's viewport shows them:

- **Curves:** Bezier, poly and NURBS splines (uniform, endpoint and Bezier knots) at their resolution, with a round
  bevel, an extrusion or both, fill modes, fill caps, per-point radius and tilt, and minimum-twist or Z-up frames.
  2D curves are filled, with curves inside others cut out as holes. Every curve in the test file gives Blender's
  points to float precision, except an open NURBS curve with an extrusion, whose frames start about 3° apart from
  Blender's.

  Closed 3D curves with minimum twist come out turned a constant angle about the curve from Blender's (0.2° to 57°
  on six probe curves), since Blender starts their frames differently. Not applied: bevel and taper objects, custom
  bevel profiles, the Tangent twist (treated as Minimum), bevel start and end, path offset and text on a curve.
  NURBS surfaces are skipped.
- **Text:** laid out as Blender does (character, word and line spacing, alignment, offsets, shear), in the font packed in the file, next to it or installed on the system, which gives Blender's points to float precision. Blender's built-in font isn't in the file, so meshport uses a similar installed font (Inter, Arial, Liberation Sans, Helvetica, DejaVu Sans or Segoe UI), scaled so capitals come out as tall as Blender's; widths differ by a few percent. Text boxes, small caps, underlines and kerning are left out.
- **Metaballs:** balls, capsules, planes, ellipsoids and cubes, negative ones included, joined by family (`Mball`, `Mball.001`, ...) as in Blender, at the viewport resolution. meshport finds the same surface, with its own points: measured against a fine reference, its mesh is as close to the true surface as Blender's (8.6 cm for both at Blender's default 0.4 m resolution).

**What USD and Alembic reading leave out.** Curves and points (animated transforms, USD skeletons, blend shapes and animated points come along, see [Animation](#animation)). USD composition covers sublayers, inherits, variants, references, payloads and specializes in USD's strength order, and point instancers become one node per instance sharing the prototype's meshes. Alembic files from before 2013 (HDF5) are refused with a clear error.

## STL, 3MF, PLY, OFF and COLLADA

The files 3D printers, slicers, CAD programs and scanners exchange. STL and 3MF are millimetres with Z up (unless a 3MF file names another unit); they come out in the scene's meters with Y up, and go back the same way. PLY and OFF have no unit or up direction: as for OBJ, a unit is a meter and Y is up. COLLADA names its unit and up axis, and both are applied.

**STL.** A binary file is told from a text one by its size (an 80-byte header, a count, 50 bytes a triangle), not by
whether its header starts with "solid", which some binary files' headers do. Binary files padded after their
triangles are read by their count. Each solid of a text file becomes a part named after it, and the numbers keep the
precision they are written with (text files often hold more than the 32 bits a binary one does).

Corners at the same place, to the last bit, become one point, so a mesh comes out joined where its triangles meet;
the file's normals are left out, its triangles' winding says which way they face. Colours in the two attribute bytes
are read as the two conventions in use write them: VisCAM and SolidView's (bit 15 set on a triangle with a colour,
blue in the low bits) and Materialise Magics' (`COLOR=` in the header for the part, bit 15 clear on a triangle with
its own colour, red in the low bits).

Writing gives binary STL, every part in its place, mirrored ones turned to face out, skinned and blend-shaped meshes
bent as they stand. A file cut short, a count larger than the file, a facet of two corners or a number that isn't
one is refused by name.

**3MF.** The package's relationships name the model; its objects become meshes (one used several times is read once
and shared), components become child nodes and build items root nodes, each with its transform (a mirrored one stays
mirrored; writers turn its faces out). An item is named by its part number, else by its object's name; meshes by
their objects.

Base materials become materials, with their names and display colours (sRGB in the file, so see-through ones keep
their opacity); colour groups give each corner its colour; composite materials their base colours mixed; texture
coordinate groups each corner's texture coordinates, with the picture from the package as the material's texture.
Objects in other model parts of the package, which the production extension allows and some slicers use, are read
from there. The unit is the model's own (micron to meter).

Writing makes an object of every mesh (a shared one once), components of the node tree and a build item of every
root, base materials of the materials and a colour group of corner colours (times their material's colour); numbers
are written so that a file read and written again gives the same positions to the last bit, and numbers of up to 15
significant digits (what most programs write) come back as the same text.

Reading is guarded: only the parts named are unpacked, at most 2 GB each and never more than 200 times their packed
size (a zip bomb is refused before it is unpacked), XML with a document type declaration is refused as the
specification allows (so no entity can be declared, let alone expanded, and nothing outside the package is ever
read), components that hold themselves or would make more than a million nodes are refused before any is made.

**PLY.** Text, binary little-endian and binary big-endian files, with any properties: the vertex element's x, y and
z, its normals (nx, ny, nz), colours (red, green, blue, alpha: 8 or 16-bit whole numbers or floats, sRGB) and
texture coordinates (s and t, u and v, or texture_u and texture_v); the face element's corner lists of any length
(vertex_indices or vertex_index), kept as polygons, with a colour for each face or texture coordinates for each
corner (`texcoord`, as MeshLab writes them). Other elements and properties are read past.

A file without faces is a cloud of points, each with its colour (`mesh.point_colors`): it is written back to PLY and
OFF as points, and formats without points say there is no mesh. Binary rows of one length are read as one block, and
faces of mixed lengths a run at a time.

Writing gives one binary mesh of every part in its place (mirrored ones turned to face out), points as 32-bit floats
where that holds every one exactly and 64-bit where it doesn't, so positions come back to the last bit; faces of
mixed lengths are made into triangles, since trimesh and other readers take only lists of one length. Counts larger
than the file, lists running past their line or their element, corners that aren't points of the file and numbers
that aren't numbers are refused by name.

**OFF.** OFF, COFF, NOFF and STOFF files (points with colours, normals and texture coordinates), comments anywhere, the counts on the keyword's line or their own, faces of any number of corners with or without a colour (0 to 1, or out of 255 as MeshLab writes them). The binary form and the four and n-dimensional kinds are refused by name. Writing gives one mesh with every digit its numbers need, so positions come back to the last bit, and a colour for each face (or each point, COFF, where a face's corners differ).

**COLLADA.** Versions 1.4 and 1.5: the visual scene's node tree, each node's transforms in order (matrix, translate,
rotate, scale, lookat, skew), instances of geometry, of nodes in the node library (a node used twice is two nodes, a
geometry used twice one shared mesh, each use with the materials its bindings choose) and of controllers (a skin or
a morph is read as the geometry it bends, a skin's bind shape applied); triangles, polylists, polygons (holes left
out), triangle fans and strips, with normals, the first texture coordinate set and colours; materials from the
common profile (diffuse colour or texture, emission, transparency); the unit (meters per unit) and the up axis (Y, Z
or X).

Animations, cameras, lights and lines are left out. Texture files are looked for as for the other formats, never
outside the model's folder and the one above. The XML is guarded as 3MF's is: a document type declaration is
refused, so no entity can be declared or expanded and no other file is ever read through the XML.

Writing gives COLLADA 1.4.1 in meters with Y up, so numbers are written as the scene holds them and come back to the
last bit: the node tree with each node's matrix, a geometry for each mesh (shared ones once), polygons as polylists,
normals, UVs and colours, and a material for each material, with its texture saved next to the file by `save()`.

## What comes across

What comes across in both directions:

- **Hierarchy and transforms.** FBX transforms are applied in full: pivots, offsets, pre/post rotation (when the model's RotationActive is on, as Autodesk's FBX SDK has it), all six rotation orders, and geometric transforms. Axis systems (Y-up, Z-up, mirrored) and units (cm, m, inches) are converted.
- **Geometry.** Polygons are kept as polygons until a format needs triangles. Concave faces are triangulated correctly, and mirrored geometry keeps its faces pointing outward.
- **Normals, every UV set, vertex colors.**
- **Instancing.** One mesh used by several nodes stays shared.
- **Materials.** Per-face materials, base color, opacity, emissive, roughness (from FBX shininess), and base color, normal and emissive textures. FBX textures can be embedded or external. External ones are found even when the file still points at the original artist's drive: meshport looks next to the model, in `Textures/` folders there and one level up, and anywhere under the folder above the model.

## Animation

**Animation** of nodes (translation, rotation and scale) is read from every format that has it and written to glTF, FBX, USD and Alembic. glTF and FBX hold several animations a file; USD and Alembic have one time line, so the first is written.

- glTF keeps all three of its interpolations: step, linear (rotations slerped) and cubic splines.
- FBX curves come in every kind FBX has: constant (both kinds), linear and cubic (with weighted handles too). FBX rotations are euler angles inside the model's pivots and pre/post rotation, so each model is posed at every key and every frame between (where its curves turn), then split into translation, rotation and scale. Only 7.x animation stacks are read, and where several layers animate one property, the first layer's curves are used.
- Writing FBX, rotations become euler curves that turn continuously, keyed at every frame of the animation's frame rate (the rate its keys sit on, or 30 frames per second); steps are held frame by frame too, since Blender blends FBX's constant keys. Translation and scale that are already linear keep their own keys.
- USD: every xform op's time samples, interpolated as USD does (linearly, quaternions slerped), and retimed through layer offsets on sublayers, references and payloads and each layer's timeCodesPerSecond. Writing gives each animated node translate, orient and scale ops with time samples; USD's blending is glTF's linear, so linear keys stay as they are and steps and cubic splines get a sample every frame. A mesh whose points have time samples plays them too, as a blend shape per sample (Pixar's library poses a test mesh as meshport does at every time code checked).
- Alembic: an Xform's samples at their time sampling's times (uniform, cyclic or acyclic). Writing puts a transform sample every frame on one uniform time sampling.
- 3DS (read): the keyframer's position, rotation and scale tracks, at 30 frames a second (3ds Max's default). Each rotation key turns on from the one before, and keys blend in a straight line: that's how 3ds Max's own poses, stored in files saved part way through an animation, come out (checked to float precision on two such files). The spline terms on keys are read past.
- .blend (read): each object's action, the F-curves of Blender up to 4.3 and the layered actions of 4.4 on, at the
  scene's frame rate: Bezier keys (handles shortened as Blender shortens them), linear, constant and every easing
  mode, with constant or linear extrapolation (followed to the end of the scene's frame range), driving location,
  every rotation mode, scale and the delta transforms. Easing uses Robert Penner's published equations with
  Blender's own changes to exponential and elastic easing, so every mode lands where Blender puts it (within 4e-6 on
  the test file).

  F-curve modifiers apply too: Cycles (repeat, with offset or mirrored, for a number of cycles or for ever),
  Stepped, Limits and Generator, each with its frame range, blend in and out, and influence; nine test objects match
  Blender's poses within 7e-6. Noise and Envelope modifiers, drivers and the NLA are left out.

## Skins and blend shapes

**Skins and blend shapes** (glTF's skins and morph targets) are read from glTF, FBX, USD and .blend and written to glTF, FBX and USD, with blend shape weights animated like any other channel. A skinned vertex follows up to any number of joints by weight; the mesh's own node then plays no part, as in glTF.

- glTF: skins (every JOINTS_n and WEIGHTS_n set, inverse bind matrices), morph targets (positions and normals, the targets' names Blender and three.js write, default weights on the mesh or the node) and weights channels in all three interpolations. A skin is written only if its joints are in the scene.
- FBX: Skin deformers with a cluster per bone (a cluster's Transform is the inverse bind matrix; Total1 clusters
  leave the rest of each vertex with the mesh's node, as Autodesk's FBX SDK does, and other weights are normalized),
  BlendShape deformers (in-between shapes included: each becomes a target of its own, weighted so the blend is
  FBX's, linear between neighbouring shapes; Autodesk's SDK blends them the same) and their DeformPercent curves.

  Writing adds skeleton (LimbNode) models, a bind pose (the armature included) with TransformAssociateModel, and
  shapes holding only the vertices they move; a skinned mesh is written where its joints bound it, so importers that
  rebuild the bind from the bones (Blender's) agree.
- USD (UsdSkel): Skeletons with their SkelAnimation, meshes bound to them (jointIndices and jointWeights,
  skel:joints, geomBindTransform) and BlendShapes (in-between shapes included, as for FBX) weighted by the
  animation's blendShapeWeights, matched by name.

  Writing makes the root prim a SkelRoot with a Skeleton per skin (sampled every frame while its joints move) and,
  for a mesh with blend shapes but no skin, a Skeleton without joints to carry its weights; bindTransforms are the
  joints at rest and geomBindTransform where the mesh was bound, and a skinned mesh under moved prims is written
  under the SkelRoot, where Blender's reading of geomBindTransform agrees with UsdSkel's. Pixar's own skinning
  (UsdSkel.BakeSkinning) poses meshport's files exactly as meshport does, and its compliance checker finds nothing.
- .blend (read): armatures (bones become nodes, posed by the action's pose bone curves in every rotation mode), the
  armature modifier's vertex groups (normalized as Blender normalizes them; a vertex in no bone's group stays with
  the mesh), and relative shape keys (offsets from the key each is relative to, scaled by its vertex group, animated
  by the shape keys' own action).

  Bones follow Blender's inheritance options (inherit rotation off; inherit scale Full, Average, None and None
  (Legacy)) exactly, as Blender poses them; inherit rotation off with Full scale, Fix Shear and Aligned are exact
  while the parent scales evenly, and under uneven scaling (a pose with shear, which animation channels can't hold)
  come out close. Envelopes, preserve volume and constraints aren't followed.
- Alembic: a mesh its skin or blend shapes bend over time gets its points every frame (a point cache), which Blender plays as meshport poses it; reading, a point cache (points changing, faces not) becomes a blend shape per stored sample, weighted so they play back as Alembic does. That takes the samples' offsets plus a row of weights per sample, up to 30 million values in all (`alembic.CACHE_BUDGET`); a bigger cache stands as its first sample.
- Formats without skins (3DS, OBJ, and Alembic for what doesn't move) get each mesh bent where it stands, its shape keys at their weights.

## Lights, 3DS and OBJ

**Lights** (point, spot and sun) are read from .blend files and glTF (KHR_lights_punctual) and written to glTF, in glTF's units: Blender's watts become candela, and a sun's W/m² lux, at 683 lm/W, as Blender's own glTF export has it, so meshport's lights from a .blend file are Blender's exactly, and Blender reads them back as it wrote them. Area lights have no glTF kind and are left out (Blender's export leaves them out too), and so are lights in other formats.

Not handled: cameras. glTF files compressed with Draco or meshopt are refused with a clear error. meshport's GLBs pass Khronos' glTF Validator: a skinned mesh is written as a root without a transform (as glTF recommends), inverse bind matrices end in an exact (0, 0, 0, 1), and keys closer than 32-bit times can tell apart are one key.

3DS is an old format with hard limits, so a few things change on the way out:

- Meshes are triangles, with at most 65,535 vertices and 65,535 faces per object. Bigger meshes are split into several objects.
- There is one UV set, and normals are stored as smoothing groups. Vertices are split wherever a UV or normal changes, so hard edges stay hard.
- There is no hierarchy: every mesh is written as its own object, in place.
- Object names are cut to 10 characters and material names to 16, kept unique. Texture files get 8.3 names, which every 3DS reader accepts.

OBJ has no hierarchy or units, so each object (`o`, or `g` in a file without objects) becomes a node of its own, in
meters with Y up, as OBJ files are written. Reading takes polygons, normals, one UV set and vertex colors (sRGB in
the file), negative indices, lines joined by `\`, and materials from every `.mtl` file named: base color, opacity
(`d` or `Tr`), emissive, the PBR extension's `Pr` and `Pm`, and base color, emissive and normal textures (texture
options such as `-s 2 2` are read past).

Roughness and metallic without `Pr` and `Pm` are taken as Blender's importer takes them: roughness from `Ns` (0 to
1000), metallic from `Ka` where `illum` turns reflection on. Where a file gives no normals, its smoothing groups
shade it as Blender does: faces in a group share normals across the edges between them, weighted by their angle at
each vertex. Blender reads 12 objects written by its own exporter (with normals, and with smoothing groups instead)
to the same points, normals, UVs, colors and materials as meshport, within 0.0002
(`tests/data/make_obj_fixture.py`).

A 64 MB OBJ with a million triangles reads in 1.9 s, against 9.5 s for trimesh. Writing gives roughness both ways
(`Ns` and `Pr`), so Blender and other readers get the same value back. Lines, points, curves and surfaces are
skipped.

When reading 3DS, the keyframer section supplies the hierarchy, pivots, dummy groups and instances. Animated files open at their first frame, as in Blender and Assimp, with the objects' animation as channels (above). Lights, cameras and cameras' animation are skipped; a camera that other objects hang from is kept as an empty group.

Textures that glTF can't hold (TGA, PSD, TIFF, ...) are re-encoded to PNG when [Pillow](https://pypi.org/project/Pillow/) is installed (`pip install "meshport[images] @ git+https://github.com/crisptech/meshport"`), and left out otherwise. Binary USD files are read and written with real LZ4 when the [lz4](https://pypi.org/project/lz4/) package is installed (`pip install "meshport[usd] @ git+https://github.com/crisptech/meshport"`); without it they are read with a slower decoder in Python and written without compression.

## Untrusted files

Linked files are followed carefully, since a model from the internet can name any file. Texture paths (FBX, 3DS,
OBJ, USD, .blend), font paths (.blend), OBJ's `.mtl` files and USD sublayers, references and payloads are only read
from the model's own folder and the folder above it, and below them: a relative path that stays in there is tried as
written, and for textures and fonts the file name is looked for in those folders (for fonts also in the system's
font folders, so a font from the machine the file was made on is still found).

Absolute paths, network paths (`\\server\share\...`), URLs (`file:` included) and paths reaching further out are
never opened, and a chain of USD references can't walk outward from one file to the next. Only files that really are
images are taken as textures. glTF files may only point to paths relative to themselves: their buffers must sit in
the model's own folder, and their images, like every other format's textures, in it or the folder above.

Writing never overwrites a different file next to the output: a texture whose name is taken by another file there
(or by another texture in the same model) gets a name of its own (`wood_1.png`).

Hostile files can't stall meshport or fill the memory either: what one file can make it build is limited far above what real models need (a million nodes, `scene.MAX_NODES`, instances and glTF nodes listed under several parents included; 100,000 frames on an animation's frame grid, `scene.MAX_FRAMES`; and limits on decoding, decompressing and composing for each format). Reaching one raises `MeshportError` with a plain message. `tests/test_hostile.py` builds a file for every case, and `tests/test_fuzz.py` reads thousands of damaged and cut-short USD, Alembic, OBJ and .blend files.
