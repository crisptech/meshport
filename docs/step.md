# STEP

CAD files hold exact solids: faces cut out of planes, cylinders, cones, spheres, tori and free-form surfaces by loops of edges. meshport reads them without a CAD kernel and makes triangles that follow the true surfaces as closely as asked for, with every edge cut into points once and shared by the faces on both sides of it, so a closed solid comes out closed.

```
meshport part.step part.stl
meshport part.step part.stl --detail fine     # coarse, normal (the default) or fine
```

```python
import meshport
from meshport import step
scene = meshport.load("part.step", detail="fine")   # or step.read(data, detail="fine") on the file's bytes
meshport.save(scene, "part.stl")                    # written a part at a time: the file is never held in memory
```

The detail sets how far a triangle may stand off the true surface: a 4,000th of the part's size at coarse, a 10,000th at normal, a 45,000th at fine.

## Measured against gmsh (OpenCASCADE)

It is measured against gmsh (OpenCASCADE) on 49 parts: 28 of NIST's MBE PMI test cases (CTC, FTC and STC, as AP203
and AP242 files exported by several CAD systems) and 21 parts built to have a known volume, 18 of them from a
formula. gmsh is run two ways: sewing the faces and then rebuilding the solids, and with a second try without those
two steps where the first fails. Each engine converts each part in a fresh Python, taking turns: three times at
"normal" detail, once at "coarse" and at "fine".

The reference for volume is the CAD kernel's own figure for the part, the reference for the surface a much finer
gmsh mesh of it.

At "normal" detail:

| | **meshport** | gmsh 4.15.2, sewing faces | gmsh, with the second try |
|---|---|---|---|
| Size | **170 KB** of Python | 141 MB | |
| Parts opened, of 49 | **49** | 28 | 47 |
| Closed meshes (every edge shared by exactly two triangles) | **49 of 49** | 28 of 28 | 47 of 47 |
| Volume within 0.1% of the reference | **47 of 47** | 18 of 28 | 35 of 47 |
| Surface within 0.1% of the part's size of the reference, everywhere | **46 of 46** | 26 of 27 | 45 of 46 |
| Volume within 0.1% of the exact value (18 parts with a formula) | **18 of 18** | 8 of 14 | 10 of 18 |
| Triangles per part, median ¹ | **7,024** | | 77,784 |
| Time per part, fresh process, median ¹ | **0.46 s** | | 2.65 s |
| Peak memory, median ¹ | **44 MB** | | 77 MB |

¹ On the 47 parts both opened.

At all three levels (closed, volume and surface as in the table above; the time is the median on the parts both opened):

| Detail | meshport: closed | volume | surface | time | gmsh sewing: opened | with the second try: opened | closed | volume | surface | time |
|---|---|---|---|---|---|---|---|---|---|---|
| coarse | 49 of 49 | 32 of 47 | 46 of 46 | 0.42 s | 28 | 47 | 47 of 47 | 16 of 47 | 10 of 46 | 1.39 s |
| normal | 49 of 49 | 47 of 47 | 46 of 46 | 0.46 s | 28 | 47 | 47 of 47 | 35 of 47 | 45 of 46 | 2.65 s |
| fine | 49 of 49 | 47 of 47 | 46 of 46 | 0.75 s | 26 | 44 | 44 of 44 | 44 of 44 | 44 of 44 | 7.77 s |

Coarse is for speed and small files, and nobody holds the 0.1% volume mark there: meshport is over it on 15 parts (0.21% off at worst), gmsh on 31 (3.36% off at worst). On every one of those 15 parts meshport's volume is at least as close as gmsh's on the same part.

At no level does any part take meshport twice as long as gmsh, and on no part does it use more memory. The closest it comes on time: spline_vase at coarse (0.35 s against 0.35 s) and at normal (0.50 s against 0.51 s), torus at fine (0.84 s against 1.17 s). At fine gmsh does not finish 3 of the parts it can open within the 300 s a conversion is given. gmsh's rows for the NIST parts are carried over from an earlier run (the results file says which rows).

Three controls are run first and must fail: a part scaled by 1% (volume), a mesh with one triangle taken out (closed), a part moved by 1% of its size (surface). Two parts have no volume to check against (the file that holds triangles only, and nist_stc_07, which gmsh cannot read) and three no reference surface (those two and nist_ftc_07_asme1_rd, which gmsh could not mesh finely enough): they count as not measured.

## Sets kept aside

The reader was worked on against the 49 parts above. Sets of 30 more parts were then made from a seeded random recipe
and each scored once with the reader frozen. These are the figures as first scored, at "normal" detail, gmsh in
brackets (sewing faces, one try):

| set | opened | volume within 0.1 % | median time |
|---|---|---|---|
| 1 | 27 of 30 (3 refused by name: hyperbolas) | | |
| 2 | 30 of 30 (24; 30 with a second try) | 29 of 30 (20) | 0.27 s (0.54) |
| 3 (20 parts repeat set 2) | 30 of 30 (25; 30) | 29 of 30 (21) | 0.27 s (0.52) |
| 4 | 30 of 30 (29; 30) | 30 of 30 (25) | 0.26 s (0.61) |
| 5 | 30 of 30 (25; 30) | 30 of 30 (23) | 0.27 s (0.57) |

On set 4 meshport refused one part at "fine" detail (a turned spline profile); it is read now. At "coarse" detail 5 to
7 parts a set were over the volume mark, each closer than gmsh's. On sets 2 to 5 no part took twice as long as gmsh or
more memory.

## Assemblies, names and colours

A STEP assembly comes out as the file has it: a node for each product at the top,
under it a node for every use of a part, as deep as the file nests them, each with the placement the file gives it.
The placements stay on the nodes, in the file's millimetres, under one root node that turns the file's Z up into the
scene's Y up and millimetres into meters.

Both ways of writing a use are read: a usage occurrence whose two representations are tied by a transformation
(whichever of the two is written first) and a mapped item, with each representation in its own units; a use placed
by a Cartesian transformation operator may be mirrored or evenly scaled (uneven scaling is refused by name).

A part is made into triangles once however often it is used, and every use shows the one mesh: a file that uses one
part 1,000 times was read in 0.56 s where a file with one use of it was read in 0.41 s. A product or a use that
holds a single solid is that solid's node.

Nodes are named by the product (its name, else its id, else the name of the use or of a representation), meshes by
the solid, else by the product; no name comes out empty, and names written in the format's codes for characters
outside its basic set come out as text. Surface colours become materials: a solid's colour, a face's own colour over
it, and another colour for one use of a part (an override in the context of that use, or a style on its mapped
item). See-through colours keep their opacity (`alpha_mode` is BLEND).

Colour values are taken as written, as OBJ's are. A colour written in a way meshport cannot follow leaves the part
uncoloured; it is never a reason to refuse a file. Solids, surface models and uses that the file marks invisible
(themselves, their style or their layer) are left out, and a file with everything hidden is refused in plain words;
single faces of a solid are never left out, hidden or not.

Written out again, the tree, the names, the placements and the colours come through GLB and glTF (a part shown in two colours becomes two meshes there, because a glTF mesh holds its materials itself); OBJ, which has no tree, keeps a named object for every use, in its place, with its colours; STL, which has neither names nor colours, has every part in its place and facing out, mirrored ones too. 

How fine a solid is made goes by its own size, not the whole file's (BREP likewise), so a part comes out of an assembly as it would come out of a file of its own.

It is measured on assemblies with known truth: the seeded parts of the kept-aside recipe, wrapped in a product
structure written by hand (`benchmarks/make_step_assembly.py`: a top product, up to two sub-assemblies, each part
used one to three times at drawn placements, the uses written one way or the other, units mixed, names, colours on
solids, on faces and on single uses, now and then a mirrored or a hidden use), where the truth gives every use its
names, its matrix, its volume and its colours.

`benchmarks/score_step_assembly.py` counts, use by use: found under its names; placed right (every point where the
truth's matrix puts the same point of the part read alone); named right; coloured right on every triangle; closed;
volume within 0.1% of the part's own. gmsh is counted on the same scale from its kernel's own figures for each
volume, with its labels on. A set of 20 assemblies kept aside (seed 73519264: 138 uses, two of them mirrored, one
use hidden) was made and scored once with everything frozen, every engine three times at every level:

| 138 uses in 20 assemblies | meshport | gmsh |
|---|---|---|
| assemblies opened | 20 | 20 |
| uses found | 138 | 133 |
| placed right | 138 | 132 |
| names right | 138 | 89 |
| colours right | 138 | 107 |
| closed (each use's mesh) | 138 | not measured use by use |
| volume within 0.1% (coarse, normal, fine) | 91, 138, 138 | 133 (the kernel's own figure, not a mesh's) |
| the whole assembly as one STL: closed | 20, 20, 20 | 15, 15, 15 |
| the whole STL's volume within 0.1% | 14, 20, 20 | 3, 4, 9 |
| median time (coarse, normal, fine) | 0.32, 0.36, 0.53 s | 0.72, 0.84, 1.32 s |

meshport made no mesh too many, placed both mirrored uses, and coloured all 26 recoloured uses, all 15 see-through
ones and the faces of all 38 uses with a face colour. At coarse 47 uses are over the volume mark (0.15% at worst),
as single parts are at coarse. No assembly took twice as long as gmsh (the closest, one at fine, 2.74 s against 1.77
s) or more memory (39 MB against 60).

Where gmsh and the file disagree the file's own text decides, and each case is of one of these kinds: gmsh lost 5
uses in one of the two assemblies that mix both ways of writing a use (parts placed by relationships inside a
sub-assembly that is brought in by a mapped item); it placed one mirrored use unmirrored; it shows the hidden use;
its labels carry no product name for the 43 uses written as mapped items; it shows no use in its own colour (0 of
26), no face colour inside an assembly (0 of 36) and no opacity at all.

On a development set of 12 assemblies (92 uses), where parts stand further apart, 6 of the 12 took more than twice
as long as gmsh at fine (median 2.10 s against 1.03 s): meshport makes each part as fine as it would alone (141,000
triangles at the median, all 12 closed and within 0.1% as a whole), gmsh sizes its triangles by the whole assembly
(16,000; 6 of 12 closed, 10 within 0.1%).

The NIST files are single parts with one solid each (none is an assembly), 28 of the 33 with a colour on the solid
and 7 with colours on faces. On the 31 that both engines read, the area in each colour agrees on 28. On the other 3
the file decides: two files give their solid a colour that gmsh does not report, and in one gmsh colours 1,349
square millimetres of the solid like a hidden construction surface although the file styles no face of the solid.

Two limits of this evidence: no assembly written by a CAD program is among the files measured, so the two ways of
writing a use and the forms of a per-use colour are proved on hand-written files and on the generated sets only; and
gmsh's kernel shows none of the per-use colours meshport reads, so those rest on the standard's own definitions.

## What it reads and what it doesn't

AP203, AP214 and AP242 files: solids (with voids) and surface models; faceted solids; shapes a
file holds as triangles (AP242's tessellated solids and shells); planes, cylinders, cones, spheres, tori, B-spline
surfaces (rational too), surfaces of revolution and of extrusion (of parabolas and hyperbolas too: paraboloids and
hyperboloids), offset surfaces; lines, circles, ellipses, hyperbolas, parabolas, B-spline curves and composite
curves; millimetres, inches, meters or any other unit the file names; assemblies, with their names and colours
(below).

Surface models beside a solid, in the same part or as products of their own at the top of the file, are left out as
construction geometry; a part of an assembly that has only surface models is read as open meshes, as is a file that
has nothing else; curves and points without surfaces are left out, and a file of only those says so. A sphere's face
that a file lists on the wrong side of its loop is taken where the seam edges of its own loop lie (see [brep.md](brep.md)).

A torus with a hole on its seam is read whichever way round its file walks the seams: the standard has the face to
the left of its bounds either way, the torus less the hole.

Not read yet: the names of faces, and layers (a scene has no place for either); a hyperbola or parabola
turned about an axis that is not in its own plane, offset curves, polylines and solids given as recipes (CSG), each
refused by name, never skipped; a face that is cut open along its surface's seam and runs on past it in a way that
can't be folded back (none has turned up) is refused as well, and so is a face that can't be brought within the
tolerance asked for because its surface is torn or is not where its edges are (none has turned up in a file from a
CAD system).

## Running it on your own files

`python benchmarks/make_step_corpus.py CORPUS/generated` (needs gmsh), put STEP files
in `CORPUS/nist/files`, then `python benchmarks/score_step2.py CORPUS` (needs gmsh, scipy and psutil). A kept-aside
set is `python benchmarks/make_step_holdout.py HELDOUT --seed N` (a seed of 1,000 or more, into a folder of its own:
the recipe does not write into a folder that already holds a set), then `python benchmarks/score_step2.py HELDOUT
--out heldout.json`. The scorer keeps each reference with the fingerprint of the file it was made from and stops
when a kept reference was made from another file.

To make and score a set of assemblies: `python benchmarks/make_step_assembly.py SET --seed N`, then `python
benchmarks/score_step_assembly.py SET --out assemblies.json`. The results are in `benchmarks/results/` (the
`m5-step` files), and `python benchmarks/compare_scores.py OLD.json NEW.json` lists what went backwards between two
of them.
