
from pathlib import Path
import csv
import numpy as np
import trimesh

from pxr import Usd, UsdGeom, Sdf, Gf, Vt


# ============================================================
# EXPERIMENT 6
# Property-type interoperability: USD -> GLB -> USD
# ============================================================

OUTPUT = (
    Path(__file__).resolve().parent
    / "experiment6_fixed_results"
)
OUTPUT.mkdir(parents=True, exist_ok=True)

TOL = 1e-4

OBJECTS = {
    "Cube": {
        "mesh": lambda: trimesh.creation.box(),
        "position": (0.0, 0.0, 0.0),
        "rotation": (0.0, 0.0, 30.0),
        "scale": (1.0, 1.0, 1.0),
        "color": (1.0, 0.0, 0.0),
        "metadata": "original_Cube",
    },
    "Cylinder": {
        "mesh": lambda: trimesh.creation.cylinder(
            radius=1.0, height=2.0
        ),
        "position": (-3.0, 0.0, 0.0),
        "rotation": (0.0, 0.0, 0.0),
        "scale": (1.0, 0.8, 1.0),
        "color": (0.0, 0.0, 1.0),
        "metadata": "original_Cylinder",
    },
    "Sphere": {
        "mesh": lambda: trimesh.creation.icosphere(
            subdivisions=2
        ),
        "position": (3.0, 0.0, 0.0),
        "rotation": (0.0, 45.0, 0.0),
        "scale": (1.2, 1.2, 1.2),
        "color": (0.0, 1.0, 0.0),
        "metadata": "original_Sphere",
    },
}

CONDITIONS = {
    "geometry_only": [],
    "transform": ["transform"],
    "color": ["color"],
    "metadata": ["metadata"],
    "combined": ["transform", "color", "metadata"],
}


# ============================================================
# 1. MATRIX HELPERS
# ============================================================

def usd_world_matrix(prim):
    """Return a USD world transform as a NumPy column-vector matrix."""
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()
    )
    return np.asarray(matrix, dtype=float).T


def expected_transform(data):
    """Construct the expected transformation using USD itself."""
    stage = Usd.Stage.CreateInMemory()
    prim = UsdGeom.Xform.Define(stage, "/Expected")
    xf = UsdGeom.Xformable(prim)

    xf.AddTranslateOp().Set(data["position"])
    xf.AddRotateXYZOp().Set(data["rotation"])
    xf.AddScaleOp().Set(data["scale"])

    return usd_world_matrix(prim.GetPrim())


def numpy_to_usd_matrix(matrix):
    """
    Convert a NumPy column-vector transform to a USD Gf.Matrix4d.

    USD's matrix convention differs from trimesh's convention.
    Transpose before passing the 16 numeric elements to USD.
    """
    usd_rows = np.asarray(matrix, dtype=float).T

    return Gf.Matrix4d(
        *usd_rows.flatten().tolist()
    )


# ============================================================
# 2. CREATE THE BASE GEOMETRY LAYER
# ============================================================

def create_base_layer(path):
    stage = Usd.Stage.CreateNew(str(path))

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    UsdGeom.Xform.Define(stage, "/World")

    for name, data in OBJECTS.items():
        source = data["mesh"]()

        mesh = UsdGeom.Mesh.Define(
            stage, f"/World/{name}"
        )

        mesh.CreatePointsAttr(
            Vt.Vec3fArray([
                Gf.Vec3f(
                    float(vertex[0]),
                    float(vertex[1]),
                    float(vertex[2]),
                )
                for vertex in source.vertices
            ])
        )

        mesh.CreateFaceVertexCountsAttr(
            Vt.IntArray([
                len(face) for face in source.faces
            ])
        )

        mesh.CreateFaceVertexIndicesAttr(
            Vt.IntArray(
                source.faces.flatten().tolist()
            )
        )

    stage.GetRootLayer().Save()


# ============================================================
# 3. CREATE INDIVIDUAL PROPERTY LAYERS
# ============================================================

def create_property_layer(path, kind):
    stage = Usd.Stage.CreateNew(str(path))

    for name, data in OBJECTS.items():
        prim = stage.OverridePrim(f"/World/{name}")

        if kind == "transform":
            xf = UsdGeom.Xformable(prim)

            xf.AddTranslateOp().Set(data["position"])
            xf.AddRotateXYZOp().Set(data["rotation"])
            xf.AddScaleOp().Set(data["scale"])

        elif kind == "color":
            mesh = UsdGeom.Mesh(prim)
            source = data["mesh"]()

            primvar = mesh.CreateDisplayColorPrimvar(
                UsdGeom.Tokens.vertex
            )

            rgb = Gf.Vec3f(*data["color"])

            primvar.Set(
                Vt.Vec3fArray([
                    rgb for _ in range(len(source.vertices))
                ])
            )

        elif kind == "metadata":
            prim.SetCustomDataByKey(
                "experimentTag",
                data["metadata"],
            )

        else:
            raise ValueError(
                f"Unknown property layer: {kind}"
            )

    stage.GetRootLayer().Save()


# ============================================================
# 4. COMPOSE THE USD SCENE
# ============================================================

def build_scene(condition, property_layers):
    folder = OUTPUT / condition
    folder.mkdir(parents=True, exist_ok=True)

    base_path = folder / "base.usda"
    create_base_layer(base_path)

    property_paths = []

    for kind in property_layers:
        layer_path = folder / f"{kind}.usda"
        create_property_layer(layer_path, kind)
        property_paths.append(layer_path.name)

    root_path = folder / "root.usda"

    root_layer = Sdf.Layer.CreateNew(str(root_path))

    # Strongest opinions first; geometry base is weakest.
    root_layer.subLayerPaths = (
        list(reversed(property_paths))
        + ["base.usda"]
    )

    root_layer.Save()

    stage = Usd.Stage.Open(str(root_path))

    if stage is None:
        raise RuntimeError(
            f"Could not compose condition: {condition}"
        )

    composed_path = folder / "composed.usda"

    flattened = stage.Flatten()
    flattened.Export(str(composed_path))

    return folder, composed_path


# ============================================================
# 5. VALIDATE THE SOURCE SCENE
# ============================================================

def validate_source(path, property_layers):
    stage = Usd.Stage.Open(str(path))

    if stage is None:
        raise RuntimeError(
            f"Could not open source: {path}"
        )

    results = {}

    for name, data in OBJECTS.items():
        prim = stage.GetPrimAtPath(f"/World/{name}")

        if not prim or not prim.IsValid():
            raise RuntimeError(
                f"Missing source object: {name}"
            )

        mesh = UsdGeom.Mesh(prim)
        source_mesh = data["mesh"]()

        points = np.asarray(
            mesh.GetPointsAttr().Get(),
            dtype=float,
        )

        expected_points = np.asarray(
            source_mesh.vertices,
            dtype=float,
        )

        counts = list(
            mesh.GetFaceVertexCountsAttr().Get()
        )

        indices = list(
            mesh.GetFaceVertexIndicesAttr().Get()
        )

        geometry_ok = (
            points.shape == expected_points.shape
            and np.allclose(
                points, expected_points, atol=TOL
            )
            and counts == [
                len(face) for face in source_mesh.faces
            ]
            and indices == (
                source_mesh.faces.flatten().tolist()
            )
        )

        if not geometry_ok:
            raise RuntimeError(
                f"Source geometry validation failed: {name}"
            )

        # Transformation validation
        transform_authored = "transform" in property_layers
        transform_ok = None

        if transform_authored:
            actual_matrix = usd_world_matrix(prim)
            expected_matrix = expected_transform(data)

            transform_ok = np.allclose(
                actual_matrix,
                expected_matrix,
                atol=TOL,
            )

            if not transform_ok:
                raise RuntimeError(
                    f"Source transform validation failed: {name}"
                )

        # Colour validation
        color_authored = "color" in property_layers
        color_ok = None
        colors = mesh.GetDisplayColorPrimvar().Get()

        if color_authored:
            expected_colors = np.tile(
                np.asarray(data["color"], dtype=float),
                (len(source_mesh.vertices), 1),
            )

            color_ok = (
                colors is not None
                and len(colors) == len(source_mesh.vertices)
                and np.allclose(
                    np.asarray(colors, dtype=float),
                    expected_colors,
                    atol=TOL,
                )
            )

            if not color_ok:
                raise RuntimeError(
                    f"Source colour validation failed: {name}"
                )

        # Metadata validation
        metadata_authored = "metadata" in property_layers
        metadata = prim.GetCustomDataByKey("experimentTag")
        metadata_ok = None

        if metadata_authored:
            metadata_ok = (
                metadata == data["metadata"]
            )

            if not metadata_ok:
                raise RuntimeError(
                    f"Source metadata validation failed: {name}"
                )

        results[name] = {
            "geometry": geometry_ok,
            "transform": transform_ok,
            "color": color_ok,
            "metadata": metadata_ok,
        }

        print(
            f"Source {name}: "
            f"geometry={geometry_ok}, "
            f"transform={transform_ok}, "
            f"color={color_ok}, "
            f"metadata={metadata_ok}"
        )

    return results


# ============================================================
# 6. EXPORT THE COMPOSED SCENE TO GLB
# ============================================================

def export_glb(source_path, glb_path):
    stage = Usd.Stage.Open(str(source_path))
    scene = trimesh.Scene()

    for name in OBJECTS:
        prim = stage.GetPrimAtPath(f"/World/{name}")
        mesh = UsdGeom.Mesh(prim)

        vertices = np.asarray(
            mesh.GetPointsAttr().Get(),
            dtype=float,
        )

        counts = list(
            mesh.GetFaceVertexCountsAttr().Get()
        )

        indices = list(
            mesh.GetFaceVertexIndicesAttr().Get()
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

        colors = mesh.GetDisplayColorPrimvar().Get()

        if colors is not None and len(colors):
            rgb = np.asarray(colors, dtype=float)

            rgba = np.column_stack([
                np.clip(
                    np.rint(rgb * 255.0),
                    0,
                    255,
                ).astype(np.uint8),
                np.full(
                    len(rgb), 255, dtype=np.uint8
                ),
            ])

            geometry.visual.vertex_colors = rgba

        matrix = usd_world_matrix(prim)

        scene.add_geometry(
            geometry,
            node_name=name,
            geom_name=name,
            transform=matrix,
        )

    scene.export(str(glb_path), file_type="glb")


# ============================================================
# 7. RECONSTRUCT USD FROM GLB
# ============================================================

def reconstruct_usd(glb_path, output_path):
    imported = trimesh.load(
        str(glb_path),
        force="scene",
    )

    stage = Usd.Stage.CreateNew(str(output_path))

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    UsdGeom.Xform.Define(stage, "/World")

    for name in OBJECTS:
        if name not in imported.graph.nodes_geometry:
            raise RuntimeError(
                f"GLB is missing object: {name}"
            )

        matrix, geometry_name = imported.graph.get(name)
        geometry = imported.geometry[geometry_name]

        mesh = UsdGeom.Mesh.Define(
            stage, f"/World/{name}"
        )

        mesh.CreatePointsAttr(
            Vt.Vec3fArray([
                Gf.Vec3f(
                    float(vertex[0]),
                    float(vertex[1]),
                    float(vertex[2]),
                )
                for vertex in geometry.vertices
            ])
        )

        mesh.CreateFaceVertexCountsAttr(
            Vt.IntArray([
                len(face) for face in geometry.faces
            ])
        )

        mesh.CreateFaceVertexIndicesAttr(
            Vt.IntArray(
                geometry.faces.flatten().tolist()
            )
        )

        # Correct matrix conversion: 16 numeric elements.
        usd_matrix = numpy_to_usd_matrix(matrix)

        xf = UsdGeom.Xformable(mesh)
        xf.AddTransformOp().Set(usd_matrix)

        vertex_colors = getattr(
            geometry.visual,
            "vertex_colors",
            None,
        )

        if (
            vertex_colors is not None
            and len(vertex_colors) == len(geometry.vertices)
        ):
            rgb = (
                np.asarray(
                    vertex_colors[:, :3],
                    dtype=float,
                ) / 255.0
            )

            primvar = mesh.CreateDisplayColorPrimvar(
                UsdGeom.Tokens.vertex
            )

            primvar.Set(
                Vt.Vec3fArray([
                    Gf.Vec3f(
                        float(color[0]),
                        float(color[1]),
                        float(color[2]),
                    )
                    for color in rgb
                ])
            )

    stage.GetRootLayer().Save()


# ============================================================
# 8. COMPARE SOURCE AND ROUND-TRIP RESULTS
# ============================================================

def compare_properties(
    source_path,
    reconstructed_path,
    property_layers,
):
    source = Usd.Stage.Open(str(source_path))
    target = Usd.Stage.Open(str(reconstructed_path))

    rows = []

    for name, data in OBJECTS.items():
        a = source.GetPrimAtPath(f"/World/{name}")
        b = target.GetPrimAtPath(f"/World/{name}")

        ma = UsdGeom.Mesh(a)
        mb = UsdGeom.Mesh(b)

        # Geometry comparison
        points_a = np.asarray(
            ma.GetPointsAttr().Get(), dtype=float
        )

        points_b = np.asarray(
            mb.GetPointsAttr().Get(), dtype=float
        )

        counts_a = list(
            ma.GetFaceVertexCountsAttr().Get()
        )

        counts_b = list(
            mb.GetFaceVertexCountsAttr().Get()
        )

        indices_a = list(
            ma.GetFaceVertexIndicesAttr().Get()
        )

        indices_b = list(
            mb.GetFaceVertexIndicesAttr().Get()
        )

        geometry_ok = (
            points_a.shape == points_b.shape
            and np.allclose(
                points_a, points_b, atol=TOL
            )
            and counts_a == counts_b
            and indices_a == indices_b
        )

        # Transformation comparison
        transform_ok = None

        if "transform" in property_layers:
            matrix_a = usd_world_matrix(a)
            matrix_b = usd_world_matrix(b)

            transform_ok = np.allclose(
                matrix_a,
                matrix_b,
                atol=1e-3,
            )

        # Colour comparison
        color_ok = None

        if "color" in property_layers:
            colors_a = ma.GetDisplayColorPrimvar().Get()
            colors_b = mb.GetDisplayColorPrimvar().Get()

            color_ok = (
                colors_a is not None
                and colors_b is not None
                and len(colors_a) == len(colors_b)
                and np.allclose(
                    np.asarray(colors_a, dtype=float),
                    np.asarray(colors_b, dtype=float),
                    atol=1e-2,
                )
            )

        # Metadata comparison
        source_metadata = a.GetCustomDataByKey(
            "experimentTag"
        )

        roundtrip_metadata = b.GetCustomDataByKey(
            "experimentTag"
        )

        metadata_ok = None

        if "metadata" in property_layers:
            metadata_ok = (
                source_metadata == data["metadata"]
                and roundtrip_metadata == data["metadata"]
            )

        rows.append({
            "condition": "",
            "object": name,
            "geometry_preserved": geometry_ok,
            "transform_preserved": transform_ok,
            "color_preserved": color_ok,
            "source_metadata": source_metadata,
            "roundtrip_metadata": roundtrip_metadata,
            "metadata_preserved": metadata_ok,
        })

    return rows


# ============================================================
# 9. RUN ALL CONDITIONS
# ============================================================

all_rows = []

for condition, property_layers in CONDITIONS.items():
    print(f"\n========== {condition.upper()} ==========")

    folder, composed_path = build_scene(
        condition,
        property_layers,
    )

    # Never export until the expected source properties
    # have been confirmed.
    validate_source(composed_path, property_layers)

    glb_path = folder / "scene.glb"
    reconstructed_path = folder / "reconstructed.usda"

    export_glb(composed_path, glb_path)

    reconstruct_usd(
        glb_path,
        reconstructed_path,
    )

    rows = compare_properties(
        composed_path,
        reconstructed_path,
        property_layers,
    )

    for row in rows:
        row["condition"] = condition
        all_rows.append(row)
        print(row)

# Save the complete results table.
csv_path = OUTPUT / "property_type_results.csv"

fieldnames = [
    "condition",
    "object",
    "geometry_preserved",
    "transform_preserved",
    "color_preserved",
    "source_metadata",
    "roundtrip_metadata",
    "metadata_preserved",
]

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8",
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames,
    )
    writer.writeheader()
    writer.writerows(all_rows)

print("\n========== EXPERIMENT COMPLETE ==========")
print("Results saved to:", csv_path)