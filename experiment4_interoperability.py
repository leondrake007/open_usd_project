from pathlib import Path

import numpy as np
import trimesh

from pxr import Usd, UsdGeom, Gf, Vt

# ==================================================
# 1. FILE PATHS
# ==================================================

folder = Path(__file__).resolve().parent

source_path = folder / "interop_enhanced_source.usda"
glb_path = folder / "interop_enhanced.glb"
output_path = folder / "interop_roundtrip.usda"


# ==================================================
# 2. CREATE THE ORIGINAL USD SCENE
# ==================================================

stage = Usd.Stage.CreateNew(str(source_path))

UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)

UsdGeom.Xform.Define(stage, "/World")

objects = {
    "Cube": {
        "geometry": trimesh.creation.box(),
        "position": (0, 0, 0),
        "rotation": (0, 0, 30),
        "scale": (1, 1, 1),
        "color": (1.0, 0.0, 0.0),
    },
    "Sphere": {
        "geometry": trimesh.creation.icosphere(subdivisions=2),
        "position": (3, 0, 0),
        "rotation": (0, 45, 0),
        "scale": (1.2, 1.2, 1.2),
        "color": (0.0, 1.0, 0.0),
    },
    "Cylinder": {
        "geometry": trimesh.creation.cylinder(radius=1, height=2),
        "position": (-3, 0, 0),
        "rotation": (0, 0, 0),
        "scale": (1, 0.8, 1),
        "color": (0.0, 0.0, 1.0),
    },
}

for name, data in objects.items():

    geometry = data["geometry"]
    prim_path = f"/World/{name}"

    mesh = UsdGeom.Mesh.Define(stage, prim_path)

    mesh.CreatePointsAttr(
        Vt.Vec3fArray([
            Gf.Vec3f(float(v[0]), float(v[1]), float(v[2]))
            for v in geometry.vertices
        ])
    )

    mesh.CreateFaceVertexCountsAttr(
        Vt.IntArray([len(face) for face in geometry.faces])
    )

    mesh.CreateFaceVertexIndicesAttr(
        Vt.IntArray(geometry.faces.flatten().tolist())
    )

    # Record the intended transformations.
    xform = UsdGeom.Xformable(mesh)

    xform.AddTranslateOp().Set(data["position"])
    xform.AddRotateXYZOp().Set(data["rotation"])
    xform.AddScaleOp().Set(data["scale"])

    # Store a display colour on the mesh vertices.
    color = data["color"]

    color_primvar = mesh.CreateDisplayColorPrimvar(
        UsdGeom.Tokens.vertex
    )

    color_primvar.Set(
        Vt.Vec3fArray([
            Gf.Vec3f(*color)
            for _ in geometry.vertices
        ])
    )

    # Add custom USD metadata.
    mesh.GetPrim().SetCustomDataByKey(
        "experimentTag",
        f"original_{name}"
    )

stage.GetRootLayer().Save()

print("Original USD scene created.")


# ==================================================
# 3. CONVERT USD GEOMETRY INTO A TRIMESH SCENE
# ==================================================

source_stage = Usd.Stage.Open(str(source_path))
scene = trimesh.Scene()

for name in objects:

    prim = source_stage.GetPrimAtPath(f"/World/{name}")
    usd_mesh = UsdGeom.Mesh(prim)

    vertices = np.array(
        usd_mesh.GetPointsAttr().Get(),
        dtype=float
    )

    counts = list(
        usd_mesh.GetFaceVertexCountsAttr().Get()
    )

    indices = list(
        usd_mesh.GetFaceVertexIndicesAttr().Get()
    )

    faces = []
    offset = 0

    for count in counts:
        faces.append(indices[offset:offset + count])
        offset += count

    geometry = trimesh.Trimesh(
        vertices=vertices,
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )

    # Transfer display colours into vertex colours.
    colors = usd_mesh.GetDisplayColorPrimvar().Get()

    if colors:
        rgb = np.array(colors[0]) * 255

        geometry.visual.vertex_colors = np.tile(
            np.append(rgb, 255).astype(np.uint8),
            (len(vertices), 1)
        )

    # Get the object's world transformation.
    world_matrix = np.array(
        UsdGeom.Xformable(prim)
        .ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    )

    # USD and trimesh use different matrix conventions.
    transform = world_matrix.T

    scene.add_geometry(
        geometry,
        node_name=name,
        geom_name=name,
        transform=transform,
    )


# ==================================================
# 4. EXPORT TO GLB AND RELOAD
# ==================================================

scene.export(str(glb_path), file_type="glb")

imported_scene = trimesh.load(
    str(glb_path),
    force="scene"
)

print("GLB export and import completed.")


# ==================================================
# 5. INSPECT IMPORTED PROPERTIES
# ==================================================

print("\n========== INTEROPERABILITY RESULTS ==========")

original_names = set(objects)
imported_names = set(imported_scene.graph.nodes_geometry)

print("\nOriginal object count:", len(original_names))
print("Imported geometry node count:", len(imported_names))

print("\nOriginal names:", sorted(original_names))
print("Imported names:", sorted(imported_names))

print("\n--- TRANSFORMATION CHECK ---")

for name in sorted(original_names):

    if name not in imported_names:
        print(f"{name}: MISSING")
        continue

    matrix, geometry_name = imported_scene.graph.get(name)

    position = matrix[:3, 3]

    scale, shear, angles, translation, perspective = (
        trimesh.transformations.decompose_matrix(matrix)
    )

    expected = objects[name]

    position_ok = np.allclose(
        position,
        expected["position"],
        atol=1e-4
    )

    rotation_ok = np.allclose(
        np.degrees(angles),
        expected["rotation"],
        atol=0.1
    )

    scale_ok = np.allclose(
        np.abs(scale),
        expected["scale"],
        atol=1e-4
    )

    print(f"\n{name}")
    print("  Position:", np.round(position, 4))
    print("  Position preserved:", position_ok)
    print("  Rotation (degrees):", np.round(np.degrees(angles), 2))
    print("  Rotation preserved:", rotation_ok)
    print("  Scale:", np.round(np.abs(scale), 4))
    print("  Scale preserved:", scale_ok)

    imported_geometry = imported_scene.geometry[geometry_name]

    print("  Imported vertex count:", len(imported_geometry.vertices))
    print("  Imported face count:", len(imported_geometry.faces))

    if hasattr(imported_geometry.visual, "vertex_colors"):
        vertex_colors = np.asarray(
            imported_geometry.visual.vertex_colors
        )

        if len(vertex_colors) > 0:
            print(
                "  Sample imported vertex colour:",
                vertex_colors[0].tolist()
            )


# ==================================================
# 6. RECONSTRUCT A USD SCENE FROM THE IMPORTED GLB
# ==================================================

output_stage = Usd.Stage.CreateNew(str(output_path))

UsdGeom.SetStageUpAxis(output_stage, UsdGeom.Tokens.y)
UsdGeom.SetStageMetersPerUnit(output_stage, 1.0)

UsdGeom.Xform.Define(output_stage, "/World")

for name in sorted(imported_names):

    matrix, geometry_name = imported_scene.graph.get(name)
    geometry = imported_scene.geometry[geometry_name]

    mesh = UsdGeom.Mesh.Define(
        output_stage,
        f"/World/{name}"
    )

    mesh.CreatePointsAttr(
        Vt.Vec3fArray([
            Gf.Vec3f(float(v[0]), float(v[1]), float(v[2]))
            for v in geometry.vertices
        ])
    )

    mesh.CreateFaceVertexCountsAttr(
        Vt.IntArray([len(face) for face in geometry.faces])
    )

    mesh.CreateFaceVertexIndicesAttr(
        Vt.IntArray(geometry.faces.flatten().tolist())
    )

    # Decompose the imported transformation.
    scale, shear, angles, translation, perspective = (
        trimesh.transformations.decompose_matrix(matrix)
    )

    xform = UsdGeom.Xformable(mesh)

    xform.AddTranslateOp().Set(
        tuple(float(v) for v in translation)
    )

    xform.AddRotateXYZOp().Set(
        tuple(float(v) for v in np.degrees(angles))
    )

    xform.AddScaleOp().Set(
        tuple(float(v) for v in scale)
    )

output_stage.GetRootLayer().Save()

print("\nReconstructed USD scene:", output_path.name)
print("Experiment completed.")