

from pathlib import Path
import csv
import time

import numpy as np
import trimesh

from pxr import Usd, UsdGeom, Sdf, Gf, Vt


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent / "experiment5_results"
ROOT.mkdir(parents=True, exist_ok=True)

EXPECTED = {
    "Cube": {
        "position": (0.0, 0.0, 0.0),
        "rotation": (0.0, 0.0, 30.0),
        "scale": (1.0, 1.0, 1.0),
        "color": (1.0, 0.0, 0.0),
        "vertices": trimesh.creation.box().vertices,
        "faces": trimesh.creation.box().faces,
    },
    "Sphere": {
        "position": (3.0, 0.0, 0.0),
        "rotation": (0.0, 45.0, 0.0),
        "scale": (1.2, 1.2, 1.2),
        "color": (0.0, 1.0, 0.0),
        "vertices": trimesh.creation.icosphere(
            subdivisions=2
        ).vertices,
        "faces": trimesh.creation.icosphere(
            subdivisions=2
        ).faces,
    },
    "Cylinder": {
        "position": (-3.0, 0.0, 0.0),
        "rotation": (0.0, 0.0, 0.0),
        "scale": (1.0, 0.8, 1.0),
        "color": (0.0, 0.0, 1.0),
        "vertices": trimesh.creation.cylinder(
            radius=1, height=2
        ).vertices,
        "faces": trimesh.creation.cylinder(
            radius=1, height=2
        ).faces,
    },
}

# The baseline has one data layer.
# The other conditions distribute the same final opinions
# across three or five data layers.
CONDITIONS = {
    1: ["base"],
    3: ["base", "transform", "color"],
    5: [
        "base",
        "transform",
        "color",
        "metadata",
        "metadata_repeat",
    ],
}


# =========================================================
# 2. SCENE CREATION HELPERS
# =========================================================

def create_geometry(stage, name):
    """Create mesh geometry without authoring transforms."""
    data = EXPECTED[name]
    mesh = UsdGeom.Mesh.Define(stage, f"/World/{name}")

    mesh.CreatePointsAttr(
        Vt.Vec3fArray([
            Gf.Vec3f(float(v[0]), float(v[1]), float(v[2]))
            for v in data["vertices"]
        ])
    )

    mesh.CreateFaceVertexCountsAttr(
        Vt.IntArray([len(face) for face in data["faces"]])
    )

    mesh.CreateFaceVertexIndicesAttr(
        Vt.IntArray(data["faces"].flatten().tolist())
    )

    return mesh


def author_overrides(stage, names, layer_kind):
    """Author the specified opinions in the current layer."""
    for name in names:
        data = EXPECTED[name]
        prim_path = f"/World/{name}"

        # Ensure an override prim exists in this layer.
        prim = stage.OverridePrim(prim_path)

        if layer_kind == "transform":
            xf = UsdGeom.Xformable(prim)

            xf.AddTranslateOp().Set(data["position"])
            xf.AddRotateXYZOp().Set(data["rotation"])
            xf.AddScaleOp().Set(data["scale"])

        elif layer_kind == "color":
            mesh = UsdGeom.Mesh(prim)
            color = data["color"]

            # Vertex interpolation means one colour per vertex.
            prim_in_stage = stage.GetPrimAtPath(prim_path)
            points = UsdGeom.Mesh(prim_in_stage).GetPointsAttr().Get()

            # If this layer is a new override, get point count
            # from the expected geometry instead.
            vertex_count = len(data["vertices"])

            pv = mesh.CreateDisplayColorPrimvar(
                UsdGeom.Tokens.vertex
            )
            pv.Set(Vt.Vec3fArray([
                Gf.Vec3f(*color)
                for _ in range(vertex_count)
            ]))

        elif layer_kind in ("metadata", "metadata_repeat"):
            prim.SetCustomDataByKey(
                "experimentTag",
                f"original_{name}"
            )


def create_condition(layer_count, layer_names, outdir):
    """Create a USD root with actual sublayers."""
    outdir.mkdir(parents=True, exist_ok=True)

    root_path = outdir / "composition_root.usda"

    # USD sublayers are strongest first.
    # Put override layers before the base layer.
    root_layer = Sdf.Layer.CreateNew(str(root_path))
    root_layer.subLayerPaths = [
        f"{layer}.usda"
        for layer in reversed(layer_names)
    ]
    root_layer.Save()

    # Create every data layer.
    for layer_name in layer_names:
        layer_path = outdir / f"{layer_name}.usda"
        stage = Usd.Stage.CreateNew(str(layer_path))

        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)

        if layer_name == "base":
            UsdGeom.Xform.Define(stage, "/World")

            for name in EXPECTED:
                create_geometry(stage, name)

            # Baseline must contain every final property.
            if layer_count == 1:
                author_overrides(
                    stage, list(EXPECTED), "transform"
                )
                author_overrides(
                    stage, list(EXPECTED), "color"
                )
                author_overrides(
                    stage, list(EXPECTED), "metadata"
                )

        else:
            # OverridePrim avoids defining competing geometry.
            for name in EXPECTED:
                stage.OverridePrim(f"/World/{name}")

            author_overrides(
                stage, list(EXPECTED), layer_name
            )

        stage.GetRootLayer().Save()

    stage = Usd.Stage.Open(str(root_path))
    if stage is None:
        raise RuntimeError(f"Could not open {root_path}")

    # Flatten the composition for the downstream exporter.
    flattened_path = outdir / "composed_flattened.usda"
    flattened_layer = stage.Flatten()
    flattened_layer.Export(str(flattened_path))

    return root_path, flattened_path


# =========================================================
# 3. VALIDATE COMPOSED SCENES BEFORE CONVERSION
# =========================================================

def inspect_composed_scene(path):
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError(f"Cannot open {path}")

    result = {}

    for name, data in EXPECTED.items():
        prim = stage.GetPrimAtPath(f"/World/{name}")

        if not prim or not prim.IsValid():
            raise RuntimeError(f"Missing object: {name}")

        mesh = UsdGeom.Mesh(prim)

        points = np.asarray(
            mesh.GetPointsAttr().Get(), dtype=float
        )

        counts = list(mesh.GetFaceVertexCountsAttr().Get())
        indices = list(mesh.GetFaceVertexIndicesAttr().Get())

        matrix = np.asarray(
            UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
        ).T

        colors = mesh.GetDisplayColorPrimvar().Get()

        expected_geometry = np.asarray(
            data["vertices"], dtype=float
        )

        geometry_ok = (
            points.shape == expected_geometry.shape
            and np.allclose(points, expected_geometry, atol=1e-5)
            and counts == [len(face) for face in data["faces"]]
            and indices == data["faces"].flatten().tolist()
        )

        position_ok = np.allclose(
            matrix[:3, 3], data["position"], atol=1e-4
        )

        color_ok = (
            colors is not None
            and len(colors) > 0
            and np.allclose(
                np.asarray(colors[0]),
                data["color"],
                atol=1e-4,
            )
        )

        metadata = prim.GetCustomDataByKey("experimentTag")

        result[name] = {
            "geometry_ok": geometry_ok,
            "position_ok": position_ok,
            "color_ok": color_ok,
            "metadata": metadata,
            "matrix": matrix,
            "points": points,
            "counts": counts,
            "indices": indices,
        }

        print(
            f"  {name}: geometry={geometry_ok}, "
            f"position={position_ok}, colour={color_ok}, "
            f"metadata={metadata}"
        )

        if not (geometry_ok and position_ok and color_ok):
            raise RuntimeError(
                f"Composed scene validation failed for {name}"
            )

    return result


# =========================================================
# 4. EXPORT COMPOSED USD TO GLB
# =========================================================

def export_glb(flattened_path, outdir):
    stage = Usd.Stage.Open(str(flattened_path))
    scene = trimesh.Scene()

    for name, data in EXPECTED.items():
        prim = stage.GetPrimAtPath(f"/World/{name}")
        mesh = UsdGeom.Mesh(prim)

        vertices = np.asarray(
            mesh.GetPointsAttr().Get(), dtype=float
        )

        counts = list(mesh.GetFaceVertexCountsAttr().Get())
        indices = list(mesh.GetFaceVertexIndicesAttr().Get())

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

        if colors:
            rgb = np.asarray(colors[0], dtype=float) * 255
            rgba = np.append(rgb, 255).astype(np.uint8)

            geometry.visual.vertex_colors = np.tile(
                rgba, (len(vertices), 1)
            )

        transform = np.asarray(
            UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
        ).T

        scene.add_geometry(
            geometry,
            node_name=name,
            geom_name=name,
            transform=transform,
        )

    glb_path = outdir / "scene.glb"
    scene.export(str(glb_path), file_type="glb")

    return glb_path


# =========================================================
# 5. RECONSTRUCT USD FROM GLB
# =========================================================

def reconstruct_usd(glb_path, output_path):
    imported = trimesh.load(str(glb_path), force="scene")

    stage = Usd.Stage.CreateNew(str(output_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")

    for name in EXPECTED:
        if name not in imported.graph.nodes_geometry:
            raise RuntimeError(
                f"GLB import is missing {name}"
            )

        matrix, geometry_name = imported.graph.get(name)
        geometry = imported.geometry[geometry_name]

        mesh = UsdGeom.Mesh.Define(
            stage, f"/World/{name}"
        )

        mesh.CreatePointsAttr(Vt.Vec3fArray([
            Gf.Vec3f(float(v[0]), float(v[1]), float(v[2]))
            for v in geometry.vertices
        ]))

        mesh.CreateFaceVertexCountsAttr(
            Vt.IntArray([len(face) for face in geometry.faces])
        )

        mesh.CreateFaceVertexIndicesAttr(
            Vt.IntArray(geometry.faces.flatten().tolist())
        )

        scale, shear, angles, translation, perspective = (
            trimesh.transformations.decompose_matrix(matrix)
        )

        xf = UsdGeom.Xformable(mesh)
        xf.AddTranslateOp().Set(
            tuple(float(v) for v in translation)
        )
        xf.AddRotateXYZOp().Set(
            tuple(float(v) for v in np.degrees(angles))
        )
        xf.AddScaleOp().Set(
            tuple(float(v) for v in scale)
        )

        vertex_colors = getattr(
            geometry.visual, "vertex_colors", None
        )

        if vertex_colors is not None and len(vertex_colors):
            rgb = (
                np.asarray(vertex_colors[0][:3], dtype=float)
                / 255.0
            )

            pv = mesh.CreateDisplayColorPrimvar(
                UsdGeom.Tokens.vertex
            )
            pv.Set(Vt.Vec3fArray([
                Gf.Vec3f(*rgb)
                for _ in geometry.vertices
            ]))

    stage.GetRootLayer().Save()


# =========================================================
# 6. COMPARE SOURCE AND RECONSTRUCTED USD
# =========================================================

def compare_roundtrip(source_path, reconstructed_path):
    source = Usd.Stage.Open(str(source_path))
    target = Usd.Stage.Open(str(reconstructed_path))

    rows = []

    for name in EXPECTED:
        a = source.GetPrimAtPath(f"/World/{name}")
        b = target.GetPrimAtPath(f"/World/{name}")

        ma = UsdGeom.Mesh(a)
        mb = UsdGeom.Mesh(b)

        points_a = np.asarray(
            ma.GetPointsAttr().Get(), dtype=float
        )
        points_b = np.asarray(
            mb.GetPointsAttr().Get(), dtype=float
        )

        counts_a = list(ma.GetFaceVertexCountsAttr().Get())
        counts_b = list(mb.GetFaceVertexCountsAttr().Get())

        indices_a = list(ma.GetFaceVertexIndicesAttr().Get())
        indices_b = list(mb.GetFaceVertexIndicesAttr().Get())

        geometry_ok = (
            points_a.shape == points_b.shape
            and np.allclose(points_a, points_b, atol=1e-4)
            and counts_a == counts_b
            and indices_a == indices_b
        )

        transform_a = np.asarray(
            UsdGeom.Xformable(a).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
        ).T

        transform_b = np.asarray(
            UsdGeom.Xformable(b).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
        ).T

        transform_ok = np.allclose(
            transform_a, transform_b, atol=1e-4
        )

        colors_a = ma.GetDisplayColorPrimvar().Get()
        colors_b = mb.GetDisplayColorPrimvar().Get()

        color_ok = (
            colors_a is not None
            and colors_b is not None
            and len(colors_a) > 0
            and len(colors_b) > 0
            and np.allclose(
                np.asarray(colors_a[0]),
                np.asarray(colors_b[0]),
                atol=1e-3,
            )
        )

        metadata_a = a.GetCustomDataByKey("experimentTag")
        metadata_b = b.GetCustomDataByKey("experimentTag")

        metadata_ok = metadata_a == metadata_b

        rows.append({
            "object": name,
            "geometry_preserved": geometry_ok,
            "transform_preserved": transform_ok,
            "color_preserved": color_ok,
            "metadata_preserved": metadata_ok,
        })

    return rows


# =========================================================
# 7. RUN ALL CONDITIONS
# =========================================================

summary = []

for layer_count, layer_names in CONDITIONS.items():
    print(f"\n========== {layer_count} DATA LAYER(S) ==========")

    outdir = ROOT / f"{layer_count}_layers"

    root_path, flattened_path = create_condition(
        layer_count, layer_names, outdir
    )

    print("\nValidating composed scene before conversion:")
    inspect_composed_scene(flattened_path)

    start = time.perf_counter()

    glb_path = export_glb(flattened_path, outdir)

    reconstructed_path = outdir / "reconstructed.usda"
    reconstruct_usd(glb_path, reconstructed_path)

    elapsed = time.perf_counter() - start

    rows = compare_roundtrip(
        flattened_path, reconstructed_path
    )

    for row in rows:
        row["layer_count"] = layer_count
        row["conversion_seconds"] = round(elapsed, 6)
        summary.append(row)

        print(row)

csv_path = ROOT / "layer_count_results.csv"

fieldnames = [
    "layer_count",
    "object",
    "geometry_preserved",
    "transform_preserved",
    "color_preserved",
    "metadata_preserved",
    "conversion_seconds",
]

with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(summary)

print("\n========== EXPERIMENT COMPLETE ==========")
print("Results saved to:", csv_path)