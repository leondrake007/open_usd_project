from pathlib import Path
import numpy as np
import trimesh

from pxr import Usd, UsdGeom, Gf, Vt

# --------------------------------------------------
# 1. Set up file paths
# --------------------------------------------------

folder = Path(__file__).resolve().parent

usd_path = folder / "interop_source.usda"
glb_path = folder / "interop_test.glb"

# --------------------------------------------------
# 2. Create a controlled USD scene
# --------------------------------------------------

stage = Usd.Stage.CreateNew(str(usd_path))

UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)

world = UsdGeom.Xform.Define(stage, "/World")

# Use polygon meshes for this interoperability test.
objects = {
    "Cube": (
        trimesh.creation.box(),
        (0, 0, 0),
    ),
    "Sphere": (
        trimesh.creation.icosphere(subdivisions=2),
        (3, 0, 0),
    ),
    "Cylinder": (
        trimesh.creation.cylinder(radius=1, height=2),
        (-3, 0, 0),
    ),
}

for name, (geometry, position) in objects.items():
    prim_path = f"/World/{name}"
    mesh = UsdGeom.Mesh.Define(stage, prim_path)

    mesh.CreatePointsAttr(
        Vt.Vec3fArray([
            Gf.Vec3f(float(v[0]), float(v[1]), float(v[2]))
            for v in geometry.vertices
        ])
    )

    mesh.CreateFaceVertexCountsAttr(
        Vt.IntArray([3] * len(geometry.faces))
    )

    mesh.CreateFaceVertexIndicesAttr(
        Vt.IntArray(geometry.faces.flatten().tolist())
    )

    mesh.AddTranslateOp().Set(position)

stage.GetRootLayer().Save()

# --------------------------------------------------
# 3. Read the USD geometry into a trimesh scene
# --------------------------------------------------

source_stage = Usd.Stage.Open(str(usd_path))
scene = trimesh.Scene()

for name, (_, position) in objects.items():
    prim = source_stage.GetPrimAtPath(f"/World/{name}")
    mesh = UsdGeom.Mesh(prim)

    vertices = np.array(mesh.GetPointsAttr().Get())
    counts = list(mesh.GetFaceVertexCountsAttr().Get())
    indices = list(mesh.GetFaceVertexIndicesAttr().Get())

    faces = []
    offset = 0

    for count in counts:
        faces.append(indices[offset:offset + count])
        offset += count

    faces = np.asarray(faces, dtype=np.int64)

    geometry = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        process=False,
    )

    transform = np.eye(4)
    transform[:3, 3] = position

    scene.add_geometry(
        geometry,
        node_name=name,
        geom_name=name,
        transform=transform,
    )

# --------------------------------------------------
# 4. Export to GLB and reload it
# --------------------------------------------------

scene.export(str(glb_path), file_type="glb")

reloaded = trimesh.load(
    str(glb_path),
    force="scene",
)

# --------------------------------------------------
# 5. Measure the results
# --------------------------------------------------

original_names = set(objects.keys())
reloaded_names = set(reloaded.graph.nodes_geometry)

print("\n--- OPENUSD TO GLB INTEROPERABILITY TEST ---")

print("Original object count:", len(original_names))
print("Imported geometry node count:", len(reloaded_names))

print("\nOriginal object names:", sorted(original_names))
print("Imported geometry node names:", sorted(reloaded_names))

print("\n--- POSITION CHECK ---")

for name in sorted(original_names):
    if name not in reloaded_names:
        print(name, ": NOT FOUND")
        continue

    matrix, geometry_name = reloaded.graph.get(name)
    imported_position = matrix[:3, 3]

    expected_position = np.array(objects[name][1], dtype=float)

    position_preserved = np.allclose(
        imported_position,
        expected_position,
        atol=1e-5,
    )

    print(
        f"{name}: expected={expected_position}, "
        f"imported={imported_position}, "
        f"preserved={position_preserved}"
    )

print("\nUSD source file:", usd_path.name)
print("GLB output file:", glb_path.name)
print("Test completed.")