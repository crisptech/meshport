# Command line and Python

## Command line

```
meshport character.fbx character.glb
meshport part.step part.stl --detail fine     # CAD files: coarse, normal (the default) or fine
meshport scene.glb scene.fbx --ascii          # FBX as text
meshport character.fbx                        # print what's inside
```

## Loading and saving

```python
import meshport
from meshport import iges

scene = meshport.load("part.step", detail="fine")   # detail: STEP, BREP and IGES only
meshport.save(scene, "part.stl")
meshport.save(scene, "part.fbx", ascii=True)
with open("part.igs", "rb") as f:
    print(iges.report(f.read()))                    # IGES: the edges shared and left free, per mesh
```

A file that cannot be read raises `MeshportError`.

## Optional packages

- `meshport[images]` (Pillow): re-encodes textures glTF can't hold to PNG.
- `meshport[usd]` (lz4): real LZ4 in binary USD files.
- `meshport[blend]` (backports.zstd before Python 3.14, fonttools): compressed `.blend` files and text objects.

## The scene model

Every reader produces the same `Scene` and every writer takes one, so adding a format means writing one reader and one writer.

```python
scene.roots                  # [Node]
node.name, node.matrix       # local 4x4 transform, column vectors
node.mesh, node.materials    # Mesh or None; material slots for the mesh's faces
node.light                   # Light or None: kind, color, intensity, range, cone angles
node.children
mesh.positions               # (V, 3)
mesh.face_sizes, mesh.corners  # polygons: corners per face, vertex index per corner
mesh.normals, mesh.uvs, mesh.colors  # per corner
mesh.point_colors            # (V, 4) for a cloud of points (a mesh without faces)
mesh.face_materials          # slot per face
scene.animations             # [Animation]
animation.name, animation.channels   # Channel(node, path, times, values, interpolation)
channel.sample(t)            # a "translation", "rotation" (x, y, z, w) or "scale" value at t seconds
animation.local_matrix(node, t), animation.bake(rate)
scene.walk_at(t)             # (node, world matrix) posed at t, like scene.walk()
node.skin                    # Skin(joints, inverse_binds, indices, weights) or None: bends the mesh with joints
mesh.targets                 # [Morph(name, positions, normals)]: blend shapes, as offsets
mesh.target_weights          # their weights when nothing animates them; "weights" channels animate them
scene.posed_points(t)        # (node, world-space points) with blend shapes and skins applied at t
scene.deformed()             # the scene with skins and blend shapes applied where they stand
```

Conventions are glTF's: right-handed, +Y up, 1 unit = 1 meter. UVs have v = 0 at the bottom of the image.
