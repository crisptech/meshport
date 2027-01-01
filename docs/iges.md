# IGES

IGES (`.igs`, `.iges`) is the oldest of the neutral CAD formats still in use: lines of 80 columns, a directory with
two lines for every entity, and each entity's numbers after it. meshport reads it from the published specification
(IGES 5.3) alone.

Most programs write every face as a trimmed surface (entity 144), which is a surface and the curves that bound it,
with no word on which faces share an edge; others write solids with topology (entity 186), whose faces say which
edges they share, or bounded surfaces (143). meshport reads all three, with subfigures (a part defined once and
placed many times) and names. The faces go to the same mesher STEP and BREP files go to, at the same three detail
levels, each mesh as fine as its own size asks.

What it does not read is listed at the end and refused by name.

```
meshport part.igs part.stl
meshport part.igs part.stl --detail fine     # coarse, normal (the default) or fine
```

```python
import meshport
from meshport import iges

scene = meshport.load("part.igs", detail="fine")   # or iges.read(data, detail="fine") on the file's bytes
print(iges.report(data))                                               # how the loose faces closed: per mesh, the edges shared and the edges left free
```

Lengths are in the unit the file's global section names (by its flag, or by name when the flag says so; inches when it says nothing), divided by the model scale it gives, and come out in metres with the file's Z turned up into the scene's Y. Face colours (the eight numbered ones and colour definitions) become materials. Entities a file marks as not shown, as parts of other entities, or as notes and definitions are not drawn; curves and points standing by themselves are left out, as a STEP file's wires are.

**Closing loose faces.** A closed mesh needs the two faces at an edge to be cut at the same points, and a file of
trimmed surfaces does not say which faces meet. meshport finds out. The ends of all boundary curves that lie within
the file's tolerance of each other are one corner, and so are the end of one piece of a boundary and the start of
the next, which the file itself says are one place.

Two boundary curves between the same two corners that run along the same path within that tolerance are one edge,
cut into points once and used by both faces. The tolerance is the finest length the file's global section names, or
a millionth of the model's size where that is more, and never more than a ten-thousandth of the size.

Faces joined by shared edges are one mesh, made as fine as its own size asks and turned so that all of it faces one
way: out of the solid when it is closed (a trimmed surface does not say which of its sides is the outside). Nothing
is closed by moving anything further than the tolerance.

Faces that only lie near each other stay apart; two solids that touch along a whole face, where four boundary curves
run along each edge, stay two meshes; a model that is an open sheet stays open; and `iges.report()` gives for each
mesh its faces, the edges two faces share and the edges left free.

The tests have each of these with a control: a box, a cylinder and a block with a free-form top written as loose
faces and closed to their formula's volume (with the matching switched off, six faces and 24 free edges), a box
without its lid (4 free edges, reported open), two boxes with a face in common (two closed meshes of 6,000 mm³
each), boxes a hundredth of a millimetre apart (not joined), and a lid moved sideways by less and by more than the
tolerance (closed up to it, 8 free edges beyond it).

## Faces and solids

**Holes drawn wrongly for one face.** gmsh writes the ellipse a cylinder or a cone leaves in a slanted plane turned
within that plane, for the plane alone, so the two faces at the hole's edge do not meet. Where a free edge that is
all of a hole's boundary has a free twin on another face, the same curve (its length, its area and its middle within
1%), and the twin lies on both surfaces while it does not, the twin stands for both.

Nothing is guessed: with two twins, or none that lies on both surfaces, the part stays open.

**Edges in pieces.** Two faces may cut a shared edge differently: one has it in one piece, the other in two or three. An edge left without a partner is cut at the corners of the other free edges that lie on it, within the same tolerance and never more, and the pieces look for partners again.  One effect of this: edges that run along each other for only part of their length are joined over that part (a lid moved 0.05 mm along two of its edges is one mesh with 8 free edges, not two meshes).

A boundary may come twice, as curves in space and as curves in its surface's own parameters. meshport uses the one
the file prefers (the curves in space when it states no preference), checks the two against each other, and where
they are not in one place leaves the one at fault: a boundary whose pieces do not meet end to end, or a curve in
space that is nowhere near its surface.

On a sphere, where a closed curve has the sphere on both its sides, the face is the side the boundary encloses in
the sphere's parameters: the place of the sphere found furthest from the boundary, in both the forms the file gives
and clearly further from both than they are apart, is in the face or not as the boundary in the parameters encloses
it, and the way the boundary runs round that place gives the side.

An angle the file counts from another start than meshport (the specification counts a circular arc's from 0 to a
whole turn at its start, meshport from the arc's start, between minus and plus half a turn) is moved back by whole
turns. Faces on spline surfaces that close on themselves or run into a point are tested this way on cones, balls,
tori and slanted cones, each within 0.2% of its formula's volume at normal detail.

A spline surface that is straight along its second parameter (a cylinder or a cone written as a spline: each line of
control points that way straight, the points at the same shares along every line, the weights in proportion, and the
straight lines all parallel or all through one point) is cut as a cylinder is, with triangles running along its
straight lines, which lie in the surface: a test cylinder written so takes 210, 258 and 514 triangles on its side at
coarse, normal and fine; a side that bulges is not taken as straight, nor one whose straight lines twist past each
other (a saddle, which is not flat between two of them).

Tori and spheres written as splines are cut finer than tori and spheres (14% to 36% more triangles on one part's
torus faces at fine).

**Solids with topology, bounded surfaces, subfigures and names.** A solid with topology (186, with its shells 514,
faces 510, loops 508, edge lists 504 and vertex lists 502) says which faces share each edge, so nothing is looked
for: each solid is one mesh, turned out of the solid when it is closed and its voids the other way; a shell that is
left open faces the way the file's flags say. Bounded surfaces (143, with their boundaries 141) are loose faces,
closed as trimmed ones are.

A subfigure (308) is made into triangles once and shown by a node at each place an instance of it (408) puts it,
with the definition's matrix, the instance's scale, its matrix and its shift. A mesh is named by a name property
(406 form 15) or by the entity's label; loose faces sewn into one mesh take the name all of them share.

The surfaces read now also include ruled surfaces (118), offset surfaces (140), parametric spline surfaces (114) and
the analytic surfaces 190 to 198 (plane, cylinder, cone, sphere, torus), and the curves offset curves (130) and
conic arcs anywhere in their plane. Each of these has hand-written test files with a control.

No file from another program was at hand for these, so each hand-written file was also opened by gmsh as a black
box, both ways described above. gmsh agrees with meshport on these files where it reads them; it does not read a
solid on a sphere, a subfigure placed at another scale, or names on a solid with topology. Levels are not kept (the
scene has no place for them), and a group (402) is not kept as structure: its entities are read each by itself.

## Measured against gmsh (OpenCASCADE)

Every IGES file measured here was written by gmsh (OpenCASCADE) from the parts of the
STEP corpus and of the STEP development sets: no IGES file from another program was at hand, and none was fetched.
gmsh writes IGES one way only, loose trimmed surfaces, whichever of its options are set (21 were tried one by one;
solids with topology, entity 186, cannot be had from it).

What can be varied is the geometry it is given, so each part was written twice: as read (planes, surfaces of
revolution, tabulated cylinders, lines, arcs, conics and whatever splines the part has) and with every curve and
surface turned into a rational B-spline first. Of the corpus's 49 parts gmsh wrote 47 (26 of NIST's and the 21 with
a known volume; it cannot read nist_stc_07 nor the file that holds triangles only) and all 264 parts of the eight
development sets, 618 files with the spline copies.

They hold thirteen kinds of entity and nothing else: lines (110), circular arcs (100), conic arcs (104: ellipses,
hyperbolas and parabolas), rational B-spline curves (126), composite curves (102), planes (108), surfaces of
revolution (120), tabulated cylinders (122), rational B-spline surfaces (128), transformation matrices (124,
mirroring ones in 153 files), curves on surfaces (142), trimmed surfaces (144) and one group (402) per file.

Each IGES part is held to the STEP part it was written from: that part's volume, and its fine reference mesh for the
surface. gmsh reads the same `.igs` two ways (faces sewn and solids rebuilt; and, where that fails, once more
without), each engine converts each part in a fresh Python, taking turns, with 60 seconds allowed per conversion.

At "normal" detail, on the 47 parts of the corpus written as read (three conversions each, the median taken):

| | **meshport** | gmsh 4.15.2, sewing faces | gmsh, with the second try |
|---|---|---|---|
| Size | **147 KB** of Python on top of the STEP reader's | 141 MB | |
| Parts opened, of 47 | **47** | 21 | 35 |
| Closed meshes (every edge shared by exactly two triangles) | **47 of 47** | 21 of 21 | 32 of 35 |
| Volume within 0.1% of the model's | **47 of 47** | 13 of 21 | 24 of 35 |
| Surface within 0.1% of the part's size of the reference, everywhere | **46 of 46** | 21 of 21 | 33 of 35 |
| Volume within 0.1% of the exact value (parts with a formula) | **18 of 18** | 8 of 12 | 11 of 17 |
| Triangles per part, median ¹ | **4,476** | | 14,972 |
| Time per part, fresh process, median ¹ | **0.38 s** | | 1.30 s |
| Peak memory, median ¹ | **43 MB** | | 64 MB |

¹ On the 35 parts both opened.

Of the 12 parts gmsh did not open at "normal" even with its second try, 6 were still running after 60 seconds (the
torus among them: on that file gmsh gives no answer in 300 seconds either) and 6 ended with gmsh's own refusal of
its one-dimensional mesh. At "fine" meshport opened and closed all 47 with the volume within 0.1% on 47 and the
surface on 46 of 46; gmsh with its second try opened 30 (closed 29, volume 29).

At "coarse" meshport opened and closed all 47, the surface within the mark on 46 of 46 and the volume on 34: the
other 13 are 0.11% to 0.21% off, and gmsh is further off on every one of the 10 it opened (0.23% to 55%). No part
took meshport twice gmsh's time at any level (the closest 1.24 times; medians 0.45 s against 0.89 s at coarse and
0.50 s against 2.05 s at fine, on the 39 and 30 parts both opened), and none took more memory (43 against 61 MB, 45
against 91 MB).

The 21 parts with a known volume written as splines (every curve a 126, every surface a 128): meshport opened and
closed all 21 at every level, with the volume within 0.1% on 18, 21 and 21 at coarse, normal and fine, the 18 exact
volumes met on 16, 18 and 18, and the surface within the mark on 21 of 21 at every level.

The three over the volume mark at coarse are 0.12% to 0.16% off (branch_pipe, cross_pipes, torus), where gmsh is
1.2% and 1.5% off or does not open the file.  gmsh with its second try opened 18 of the 21. The medians are 0.48,
0.59 and 1.23 s against gmsh's 0.45, 0.55 and 1.71 s; five parts took more memory at fine (cross_pipes, revolved,
sphere, sphere_flat, spline_vase: 68 to 105 MB against 57 to 104), each with more triangles than gmsh.

No part was over twice gmsh's time in the scored run, but one is when timed in turns: sphere_flat at fine, 1.30 s
against 0.54 s (2.4 times).

## Parts written as splines

NIST's 26 parts and the 21 with a known volume (47), and the 264 development parts, with every curve and surface a
spline; one conversion per engine and level, gmsh's rows carried over from an earlier run:

| | coarse | normal | fine |
|---|---|---|---|
| 47 parts: meshport opened and closed | 47 | 47 | 47 |
| gmsh with a second try: opened | 33 | 29 | 26 |
| meshport: volume within 0.1 % | 41 of 47 | 47 of 47 | 47 of 47 |
| meshport: surface within 0.1 % | 46 of 46 | 46 of 46 | 46 of 46 |
| median time, meshport against gmsh | 0.57 / 1.00 s | 0.76 / 1.21 s | 1.18 / 2.17 s |
| median peak memory | 46 / 68 MB | 46 / 68 MB | 46 / 80 MB |
| 264 parts: meshport opened and closed | 264 | 264 | 264 |
| gmsh with a second try: opened | 225 | 223 | 223 |
| meshport: volume within 0.1 % | 235 of 262 | 261 of 262 | 262 of 262 |
| meshport: surface within 0.1 % | 259 of 259 | 259 of 259 | 259 of 259 |
| median time, meshport against gmsh | 0.38 / 0.65 s | 0.43 / 0.80 s | 0.55 / 2.08 s |
| median peak memory | 40 / 55 MB | 40 / 57 MB | 41 / 69 MB |

Where gmsh is ahead: one ball written as splines takes meshport over twice gmsh's time at "fine" (97,352 triangles
against 8,276, 0.0097 % off the volume against 0.114 %).

## The development parts, as read

The 264 parts of the eight STEP development sets (parts with a known volume, from the recipes the STEP reader was built on), written as read; one conversion per engine and level, taking turns:

| | coarse | normal | fine |
|---|---|---|---|
| **meshport**: opened, of 264 | **264** | **264** | **264** |
| closed | **258** | **258** | **258** |
| volume within 0.1% of the model's, of 256 measured | **196** | **253** | **256** |
| surface within 0.1% of the part's size, of 253 measured | **253** | **253** | **253** |
| gmsh sewing faces: opened | 216 | 216 | 216 |
| gmsh with the second try: opened | 223 | 223 | 223 |
| closed | 213 | 215 | 215 |
| volume within 0.1%, of 216 measured | 54 | 170 | 211 |
| time per part, median, where both opened | **0.32 s** against 0.47 s | **0.33 s** against 0.59 s | **0.39 s** against 1.86 s |
| peak memory, median, where both opened | **39 MB** against 57 MB | **40 MB** against 58 MB | **41 MB** against 75 MB |

The 6 parts meshport does not close are the six files in which gmsh wrote a hole's curve in the wrong place (see
below); 2 more parts go unmeasured in volume and 5 more in surface because the kernel's own reading of the STEP part
is no reference (as in the STEP scores). Of the 60 parts over the volume mark at coarse, gmsh is nearer on none. The
3 over it at normal are 0.10% to 0.12% off, where the STEP reader is 0.10% to 0.11% off on the same three parts, and
gmsh opened none of the three.

One part took more memory than gmsh at normal (66 against 59 MB) and five at fine (82 to 140 MB against 74 to 81),
each where meshport makes more triangles than gmsh (113,000 to 280,000 against 61,000 to 83,000 at fine) and is
still the quicker.

## Sets kept aside

Two sets of new parts were written as IGES both ways and each scored once with the reader frozen. The sixth set (30
parts): meshport opened and closed all 30 both ways at every level (gmsh 27 as read, 26 as splines); one part as read
was closed but 47.6 % short of its volume (a face on the wrong side of a sphere), a fault since fixed.

The seventh set (50 parts), scored after that fix:

| | coarse | normal | fine |
|---|---|---|---|
| As read: **meshport** opened, closed | **50, 48** | **50, 48** | **50, 48** |
| volume within 0.1% of the model's | **42 of 50** | **49 of 50** | **49 of 50** |
| surface within 0.1% of the part's size | **48 of 49** | **48 of 49** | **48 of 49** |
| gmsh (and with a second try): opened, closed | 40, 39 (40, 39) | 40, 39 (40, 39) | 40, 39 (40, 39) |
| gmsh: volume, surface within the marks | 13, 3 of 40 | 36, 38 of 40 | 39, 38 of 40 |
| time per part, median, where both opened | **0.26 s** against 0.39 s | **0.27 s** against 0.48 s | **0.32 s** against 1.48 s |
| peak memory, median | **39 MB** against 56 MB | **39 MB** against 57 MB | **41 MB** against 74 MB |
| As splines: **meshport** opened, closed | **49, 48** | **49, 48** | **49, 48** |
| volume within 0.1% of the model's | **45 of 49** | **48 of 49** | **48 of 49** |
| surface within 0.1% of the part's size | **49 of 49** | **49 of 49** | **49 of 49** |
| gmsh (and with a second try): opened, closed | 39, 37 (39, 37) | 39, 37 (39, 37) | 39, 37 (39, 37) |
| gmsh: volume, surface within the marks | 15, 3 of 39 | 30, 35 of 39 | 38, 38 of 39 |
| time per part, median, where both opened | **0.33 s** against 0.46 s | **0.35 s** against 0.64 s | **0.45 s** against 1.74 s |
| peak memory, median | **40 MB** against 55 MB | **40 MB** against 56 MB | **41 MB** against 72 MB |

meshport opened every part gmsh opened, and no part took it twice gmsh's time or more memory. One heap stays open
both ways (its STEP original is not a solid in gmsh's kernel either), one cut cone as read stays open where gmsh wrote a
hole's curve 0.43 mm out of place, and one part as splines is refused by name. The results are in
`benchmarks/results/` (the `m5-iges` files).

## gmsh and its own IGES files

gmsh is the baseline here, and it is not at home in the files it writes. Its own
kernel, sewing the faces of a file it has just written, makes a solid of 74 of the 311 files written as read and of
139 of the 311 written as splines; where it makes none, the second try meshes the loose faces, which is why most of
its meshes above still close. It reads the face of its own torus file back with no area and then does not finish
meshing it.

In 6 of the 264 development parts (a cylinder cut by a slanted plane, where the cut is an ellipse written as a
spline) gmsh wrote the curve in space of that edge a quarter turn round from where the same file's curve in the
cylinder's parameters puts it, up to 1,199 mm away: meshport reads the cylinder from its parameters, but the plane
next to it has only the misplaced curve for its hole, so the file's faces do not close.

gmsh makes no solid of these
files either; its mesh of the loose faces still closes for the two where the curve is only 0.5 and 0.6 mm out
(within 0.05% of the model's volume), where meshport, which joins nothing further apart than its tolerance, leaves
two edges free.

The six are marked in the results as files that are another shape than their model, with the figures, and held to
nothing. A file's model scale, which the specification says divides its lengths, is applied by meshport and ignored
by gmsh (a hand-written box at scale 2 is 750 mm³ here and 6,000 there), and a parabola written the specification's
first way (A x² + E y = 0) is read by gmsh as another curve; gmsh writes its own parabolas the other way, which both
read.

## What it doesn't read

Each of these is refused by name when a file shows it, never skipped: a surface that stands by itself and not as the
surface of a face, an offset curve whose distance another curve gives (130 form 3), an offset surface placed by a
matrix of its own, a transformation matrix of another form than 0 or 1, a surface swept from (or ruled between)
curves of more than 128 pieces, and the compressed and binary forms of the format (nothing here writes them).

Levels are not kept, and groups (402) are not kept as structure: the entities of a group are read each by itself.

## Limits of the evidence

Every IGES file measured was written by one program, which writes trimmed surfaces only. Solids with topology, bounded surfaces, subfigures, names, ruled, offset, parametric spline and analytic surfaces, offset curves and edges split differently on the two faces they join are read from the specification and checked on hand-written files only; files from other CAD systems would bring them, with looser tolerances than a millionth of the model's size. 

## Running it on your own files

`python benchmarks/make_iges_corpus.py CORPUS --sets generated,nist` writes the IGES files with gmsh, and
`python benchmarks/score_step2.py CORPUS --format iges --sets generated,generated-nurbs,nist` scores them.
