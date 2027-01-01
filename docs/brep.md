# BREP

OpenCASCADE's own file format (`.brep`, `.brp`: what FreeCAD, gmsh and other programs built on OpenCASCADE save a
shape as) holds the same kind of exact solid as STEP, written as tables: placements, curves, surfaces, and then the
shapes, each listing what it is made of. meshport reads the text kind from the format's published description alone
and hands its faces to the same mesher STEP files go to, so a closed solid comes out closed here too.

Every solid of a file is a mesh of its own, made once and shown by a node at each place the file puts it (the format
has no names or colours); how fine it is made goes by the solid's own size, as in STEP.

```
meshport part.brep part.stl
meshport part.brep part.stl --detail fine     # coarse, normal (the default) or fine
```

```python
scene = meshport.load("part.brep", detail="fine")   # or brep.read(data, detail="fine") on the file's bytes
```

A BREP file names no unit: its lengths are taken as millimetres, as gmsh takes them.

## Measured against gmsh (OpenCASCADE)

It is measured against gmsh (OpenCASCADE) reading the same `.brep` files: the parts of the [STEP](step.md) corpus as gmsh
wrote them back, 47 of the 49 (26 of NIST's and the 21 with a known volume; gmsh could not write the file that holds
triangles only, nor nist_stc_07, which it cannot read). gmsh is run the same two ways as for [STEP](step.md), and
each engine converts each part in a fresh Python, taking turns: three times at "normal" detail, once at "coarse" and
at "fine".

The reference is gmsh's kernel reading that same `.brep`: its own volume for the part, and a much finer mesh of it
for the surface.

At "normal" detail:

| | **meshport** | gmsh 4.15.2, sewing faces | gmsh, with the second try |
|---|---|---|---|
| Size | **47 KB** of Python on top of the STEP reader's | 141 MB | |
| Parts opened, of 47 | **47** | 27 | 46 |
| Closed meshes (every edge shared by exactly two triangles) | **47 of 47** | 27 of 27 | 46 of 46 |
| Volume within 0.1% of the reference | **47 of 47** | 17 of 27 | 34 of 46 |
| Surface within 0.1% of the part's size of the reference, everywhere | **46 of 46** | 25 of 26 | 44 of 45 |
| Volume within 0.1% of the exact value (parts with a formula) | **18 of 18** | 8 of 14 | 10 of 18 |
| Triangles per part, median ¹ | **7,010** | | 76,862 |
| Time per part, fresh process, median ¹ | **0.46 s** | | 3.45 s |
| Peak memory, median ¹ | **42 MB** | | 71 MB |

¹ On the 46 parts both opened.

At all three levels (the time is the median on the parts both opened):

| Detail | meshport: opened | closed | volume | surface | time | gmsh sewing: opened | with the second try: opened | closed | volume | surface | time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| coarse | 47 | 47 of 47 | 33 of 47 | 46 of 46 | 0.40 s | 28 | 47 | 47 of 47 | 14 of 47 | 10 of 46 | 1.68 s |
| normal | 47 | 47 of 47 | 47 of 47 | 46 of 46 | 0.46 s | 27 | 46 | 46 of 46 | 34 of 46 | 44 of 45 | 3.45 s |
| fine | 47 | 47 of 47 | 47 of 47 | 46 of 46 | 0.69 s | 26 | 44 | 44 of 44 | 44 of 44 | 44 of 44 | 9.79 s |

At coarse nobody holds the 0.1% volume mark: meshport is over it on 14 parts (0.21% off at worst), gmsh on 33 (3.36%
off at worst), and on every one of those 14 meshport's volume is at least as close as gmsh's on the same part. At no
level does any part take meshport twice as long as gmsh, and on no part does it use more memory.

The closest it comes on time: spline_vase at normal (0.53 s against 0.53 s) and at coarse (0.35 s against 0.36 s),
torus at fine (0.91 s against 1.21 s). gmsh does not finish 1 part at normal and 3 at fine within the 300 s a
conversion is given. The same three controls are run first and must fail; one part has no reference surface
(nist_ftc_07_asme1_rd, which gmsh could not mesh finely enough) and counts as not measured there. As for STEP,
gmsh's rows of the NIST parts are carried over from an earlier run.

## Sets kept aside

The kept-aside STEP sets (see [step.md](step.md)) were also written as BREP and scored once each with the reader frozen.

- Sets 1 and 2 (60 parts): 48 opened, 12 refused by name, each for a periodic B-spline curve (gmsh opened 50, and all
  60 with a second try). Periodic B-splines are read now.
- Set 3: all 30 opened and closed; volume within 0.1 % on 29 of 30 at "normal" (gmsh 21).
- Set 4: 30, 30 and 29 opened at the three levels; volume within 0.1 % on 29 of 30 at "normal" (gmsh 25). The one part
  over had been misread by gmsh when it wrote the file.
- Set 5: all 30 opened and closed; volume within 0.1 % on 30 of 30 at "normal" (gmsh 23).

Where a sphere face's flags and its seam edges disagree, as in some files gmsh writes, the edges are believed.

## What it reads and what it doesn't

Versions 1, 2 and 3 of the text format are read: solids, and where a file has none its shells and loose faces.

Surfaces and curves: planes, cylinders, cones, spheres, tori, Bezier and B-spline surfaces (rational and periodic too), surfaces
of revolution and of extrusion, surfaces cut to a rectangle of their parameters and offset surfaces; lines, circles,
ellipses, parabolas, hyperbolas, Bezier and B-spline curves (periodic ones, closed spline outlines, too), curves cut
to length and offset curves; edges that have no curve in space, only a curve in the parameters of a surface (lines,
circles, ellipses, parabolas, hyperbolas, Bezier and B-spline curves there); edges that are one point (the tip of a
cone, the ends of a sphere); copies of a shape placed by locations, shifted, turned, scaled or mirrored, a location
made of others included.

The tables of triangles and of points along edges that a file may carry from an earlier meshing are read past: the
triangles are made anew. In version 3 the description and OpenCASCADE itself disagree on one detail (whether the end
points of a curve on a surface are written out after it): meshport reads such a file either way.

The description does not say how a periodic B-spline's poles and knots are laid out either: that was worked out by
having gmsh open hand-written files and comparing the points it gave (22 curves and surfaces, each fitting to 3e-16
of its size), and is written down with its evidence in `brep.py`.

Not read yet. Each of these is refused by name, never skipped: the binary kind of BREP; a face without a surface (triangles only); an edge with neither kind of curve; shapes marked internal or external; a left-handed set of axes; an offset curve in a surface's parameters or swept into a surface; a mirrored placement inside a solid (one that places a whole solid is read).

## Running it on your own files

To run it on your own files: `python benchmarks/make_brep_corpus.py CORPUS` (needs gmsh) writes `CORPUS/brep`, then `python benchmarks/score_step2.py CORPUS --format brep`; a kept-aside set is `--sets NAME` on both. The results are in `benchmarks/results/` (the `m5-brep` files).
