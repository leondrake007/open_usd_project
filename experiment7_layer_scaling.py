
from pathlib import Path
import csv
import time
import statistics
import traceback

import numpy as np
import trimesh

from pxr import Usd, UsdGeom, Sdf, Gf, Vt


# ============================================================
# EXPERIMENT 7
# OpenUSD layer-count scaling and property retention
#
# Workflow: USD layers -> composed USD -> GLB -> reconstructed USD
#
# Existing Experiment 6 files are not modified.
# ============================================================

OUTPUT = (
    Path(__file__).resolve().parent
    / "experiment7_layer_scaling_results"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

LAYER_COUNTS = [1, 10, 25, 50, 75, 100, 150, 200]
TIMING_REPEATS = 5
TOL = 1e-4


# ============================================================
# 1. FIXED TEST SCENE
# ============================================================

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

# Nine distinct object-property groups:
# 3 objects x (transform, color, metadata).
PROPERTY_GROUPS = [
    (name, kind)
    for name in OBJECTS
    for kind in ("transform", "color", "metadata")
]


# ============================================================
# 2. MATRIX HELPERS
# ============================================================

def usd_world_matrix(prim):
    """
    Convert USD's Gf.Matrix4d to the column-vector matrix
    convention used by the rest of this script.
    """
    matrix = UsdGeom.Xformable(
        prim
    ).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()
    )

    return np.asarray(matrix, dtype=float).T


def expected_matrix(data):
    """Build the expected transformation using USD itself."""
    stage = Usd.Stage.CreateInMemory()

    prim = UsdGeom.Xform.Define(
        stage, "/Expected"
    ).GetPrim()

    xf = UsdGeom.Xformable(prim)

    xf.AddTranslateOp().Set(data["position"])
    xf.AddRotateXYZOp().Set(data["rotation"])
    xf.AddScaleOp().Set(data["scale"])

    return usd_world_matrix(prim)


def numpy_to_usd_matrix(matrix):
    """
    Convert a trimesh/NumPy 4x4 matrix into Gf.Matrix4d.
    USD's matrix convention requires the transpose here.
    """
    rows = np.asarray(matrix, dtype=float).T

    return Gf.Matrix4d(
        *rows.flatten().tolist()
    )


# ============================================================
# 3. AUTHOR GEOMETRY
# ============================================================

def author_geometry(stage):
    UsdGeom.SetStageUpAxis(
        stage, UsdGeom.Tokens.y
    )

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
                    float(v[0]),
                    float(v[1]),
                    float(v[2]),
                )
                for v in source.vertices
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


# ============================================================
# 4. AUTHOR ONE PROPERTY GROUP
# ============================================================

def author_property(stage, name, kind):
    data = OBJECTS[name]

    prim = stage.OverridePrim(
        f"/World/{name}"
    )

    if kind == "transform":
        xf = UsdGeom.Xformable(prim)

        xf.AddTranslateOp().Set(
            data["position"]
        )

        xf.AddRotateXYZOp().Set(
            data["rotation"]
        )

        xf.AddScaleOp().Set(
            data["scale"]
        )

    elif kind == "color":
        source = data["mesh"]()
        mesh = UsdGeom.Mesh(prim)

        primvar = mesh.CreateDisplayColorPrimvar(
            UsdGeom.Tokens.vertex
        )

        color = Gf.Vec3f(*data["color"])

        primvar.Set(
            Vt.Vec3fArray([
                color for _ in range(len(source.vertices))
            ])
        )

    elif kind == "metadata":
        prim.SetCustomDataByKey(
            "experimentTag",
            data["metadata"],
        )

    else:
        raise ValueError(
            f"Unknown property kind: {kind}"
        )


# ============================================================
# 5. CREATE A LAYERED SCENE
# ============================================================

def build_scene(layer_count):
    """
    The requested count is the total number of contributing
    USD layers, including the geometry/root layer.

    1 layer:
        Root layer contains geometry and all properties.

    2-200 layers:
        Root layer contains geometry.
        Remaining layers author distributed property opinions.

    The final composed values remain constant.
    """
    folder = OUTPUT / f"layers_{layer_count:03d}"
    folder.mkdir(parents=True, exist_ok=True)

    root_path = folder / "root.usda"

    root_stage = Usd.Stage.CreateNew(
        str(root_path)
    )

    author_geometry(root_stage)

    if layer_count == 1:
        for name, kind in PROPERTY_GROUPS:
            author_property(root_stage, name, kind)

        root_stage.GetRootLayer().Save()

    else:
        root_stage.GetRootLayer().Save()

        property_layer_names = []

        number_of_property_layers = layer_count - 1

        # Assign each distinct property group to a layer.
        # When there are more layers than groups, extra
        # layers repeat a valid, consistent property opinion.
        assignments = [
            [] for _ in range(number_of_property_layers)
        ]

        for index, group in enumerate(PROPERTY_GROUPS):
            target = index % number_of_property_layers
            assignments[target].append(group)

        for index in range(number_of_property_layers):
            # Ensure every extra layer authors at least one
            # explicit, meaningful property opinion.
            if not assignments[index]:
                assignments[index].append(
                    PROPERTY_GROUPS[
                        index % len(PROPERTY_GROUPS)
                    ]
                )

            filename = f"property_{index + 1:03d}.usda"
            layer_path = folder / filename

            layer_stage = Usd.Stage.CreateNew(
                str(layer_path)
            )

            for name, kind in assignments[index]:
                author_property(
                    layer_stage, name, kind
                )

            layer_stage.GetRootLayer().Save()
            property_layer_names.append(filename)

        # Sublayers are listed strongest first.
        root_layer = Sdf.Layer.FindOrOpen(
            str(root_path)
        )

        root_layer.subLayerPaths = list(
            reversed(property_layer_names)
        )

        root_layer.Save()

    # Open the composed stage and flatten it to a single
    # USD file for source validation and conversion.
    stage = Usd.Stage.Open(str(root_path))

    if stage is None:
        raise RuntimeError(
            f"Could not compose {layer_count} layers"
        )

    flattened_path = folder / "composed.usda"

    stage.Flatten().Export(
        str(flattened_path)
    )

    return folder, root_path, flattened_path


# ============================================================
# 6. VALIDATE THE COMPOSED SOURCE
# ============================================================

def validate_source(source_path):
    stage = Usd.Stage.Open(str(source_path))

    if stage is None:
        raise RuntimeError(
            f"Cannot open source: {source_path}"
        )

    results = {}

    for name, data in OBJECTS.items():
        prim = stage.GetPrimAtPath(
            f"/World/{name}"
        )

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

        matrix = usd_world_matrix(prim)
        expected = expected_matrix(data)

        transform_ok = np.allclose(
            matrix, expected, atol=TOL
        )

        colors = (
            mesh.GetDisplayColorPrimvar().Get()
        )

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

        metadata = prim.GetCustomDataByKey(
            "experimentTag"
        )

        metadata_ok = (
            metadata == data["metadata"]
        )

        result = {
            "geometry": bool(geometry_ok),
            "transform": bool(transform_ok),
            "color": bool(color_ok),
            "metadata": bool(metadata_ok),
        }

        results[name] = result

        print(
            f"Source {name}: "
            f"geometry={geometry_ok}, "
            f"transform={transform_ok}, "
            f"color={color_ok}, "
            f"metadata={metadata_ok}"
        )

        if not all(result.values()):
            raise RuntimeError(
                f"Source validation failed for {name}: "
                f"{result}"
            )

    return results


# ============================================================
# 7. TIME STAGE COMPOSITION
# ============================================================

def time_composition(root_path, repeats):
    """
    Measure opening the layered stage and reading all tested
    properties to force composition/access.

    These are repeated warm trials; they are not cold-start
    measurements of a fresh operating-system process.
    """
    times_ms = []

    for trial in range(1, repeats + 1):
        start = time.perf_counter()

        stage = Usd.Stage.Open(str(root_path))

        if stage is None:
            raise RuntimeError(
                f"Failed opening stage: {root_path}"
            )

        # Force access to geometry and all property values.
        for name in OBJECTS:
            prim = stage.GetPrimAtPath(
                f"/World/{name}"
            )

            mesh = UsdGeom.Mesh(prim)

            mesh.GetPointsAttr().Get()
            mesh.GetFaceVertexCountsAttr().Get()
            mesh.GetFaceVertexIndicesAttr().Get()

            UsdGeom.Xformable(
                prim
            ).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )

            mesh.GetDisplayColorPrimvar().Get()

            prim.GetCustomDataByKey(
                "experimentTag"
            )

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000.0

        times_ms.append(elapsed_ms)

        # Release this stage reference before the next trial.
        del stage

    return {
        "trials_ms": times_ms,
        "median_ms": statistics.median(times_ms),
        "mean_ms": statistics.mean(times_ms),
        "min_ms": min(times_ms),
        "max_ms": max(times_ms),
        "stdev_ms": (
            statistics.stdev(times_ms)
            if len(times_ms) > 1
            else 0.0
        ),
    }


# ============================================================
# 8. EXPORT COMPOSED USD TO GLB
# ============================================================

def export_glb(source_path, glb_path):
    stage = Usd.Stage.Open(str(source_path))
    scene = trimesh.Scene()

    for name in OBJECTS:
        prim = stage.GetPrimAtPath(
            f"/World/{name}"
        )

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
            faces.append(
                indices[offset:offset + count]
            )
            offset += count

        geometry = trimesh.Trimesh(
            vertices=vertices,
            faces=np.asarray(
                faces, dtype=np.int64
            ),
            process=False,
        )

        colors = mesh.GetDisplayColorPrimvar().Get()

        if colors is not None and len(colors):
            rgb = np.asarray(
                colors, dtype=float
            )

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

    scene.export(
        str(glb_path),
        file_type="glb",
    )


# ============================================================
# 9. RECONSTRUCT USD FROM GLB
# ============================================================

def reconstruct_usd(glb_path, reconstructed_path):
    imported = trimesh.load(
        str(glb_path),
        force="scene",
    )

    stage = Usd.Stage.CreateNew(
        str(reconstructed_path)
    )

    UsdGeom.SetStageUpAxis(
        stage, UsdGeom.Tokens.y
    )

    UsdGeom.SetStageMetersPerUnit(
        stage, 1.0
    )

    UsdGeom.Xform.Define(stage, "/World")

    for name in OBJECTS:
        if name not in imported.graph.nodes_geometry:
            raise RuntimeError(
                f"GLB missing object: {name}"
            )

        matrix, geometry_name = (
            imported.graph.get(name)
        )

        geometry = imported.geometry[
            geometry_name
        ]

        mesh = UsdGeom.Mesh.Define(
            stage, f"/World/{name}"
        )

        mesh.CreatePointsAttr(
            Vt.Vec3fArray([
                Gf.Vec3f(
                    float(v[0]),
                    float(v[1]),
                    float(v[2]),
                )
                for v in geometry.vertices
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

        usd_matrix = numpy_to_usd_matrix(
            matrix
        )

        UsdGeom.Xformable(
            mesh
        ).AddTransformOp().Set(
            usd_matrix
        )

        vertex_colors = getattr(
            geometry.visual,
            "vertex_colors",
            None,
        )

        if (
            vertex_colors is not None
            and len(vertex_colors)
            == len(geometry.vertices)
        ):
            rgb = (
                np.asarray(
                    vertex_colors[:, :3],
                    dtype=float,
                ) / 255.0
            )

            primvar = (
                mesh.CreateDisplayColorPrimvar(
                    UsdGeom.Tokens.vertex
                )
            )

            primvar.Set(
                Vt.Vec3fArray([
                    Gf.Vec3f(
                        float(c[0]),
                        float(c[1]),
                        float(c[2]),
                    )
                    for c in rgb
                ])
            )

        # Custom USD metadata is deliberately not copied
        # into GLB or restored here. Its retention is measured.

    stage.GetRootLayer().Save()


# ============================================================
# 10. MEASURE ROUND-TRIP PROPERTY RETENTION
# ============================================================

def compare_roundtrip(source_path, reconstructed_path):
    source = Usd.Stage.Open(str(source_path))
    target = Usd.Stage.Open(
        str(reconstructed_path)
    )

    rows = []

    for name, data in OBJECTS.items():
        a = source.GetPrimAtPath(
            f"/World/{name}"
        )

        b = target.GetPrimAtPath(
            f"/World/{name}"
        )

        ma = UsdGeom.Mesh(a)
        mb = UsdGeom.Mesh(b)

        points_a = np.asarray(
            ma.GetPointsAttr().Get(),
            dtype=float,
        )

        points_b = np.asarray(
            mb.GetPointsAttr().Get(),
            dtype=float,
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

        matrix_a = usd_world_matrix(a)
        matrix_b = usd_world_matrix(b)

        transform_ok = np.allclose(
            matrix_a, matrix_b, atol=1e-3
        )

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

        source_metadata = (
            a.GetCustomDataByKey("experimentTag")
        )

        roundtrip_metadata = (
            b.GetCustomDataByKey("experimentTag")
        )

        metadata_ok = (
            source_metadata == data["metadata"]
            and roundtrip_metadata == data["metadata"]
        )

        rows.append({
            "object": name,
            "geometry_preserved": bool(geometry_ok),
            "transform_preserved": bool(transform_ok),
            "color_preserved": bool(color_ok),
            "source_metadata": source_metadata,
            "roundtrip_metadata": roundtrip_metadata,
            "metadata_preserved": bool(metadata_ok),
        })

    return rows


# ============================================================
# 11. FILE-SIZE HELPERS
# ============================================================

def total_layer_stack_bytes(folder):
    """
    Sum all authored USDA layers in this condition folder.
    Excludes GLB and reconstructed/flattened output files.
    """
    return sum(
        path.stat().st_size
        for path in folder.glob("*.usda")
        if path.name not in (
            "composed.usda",
            "reconstructed.usda",
        )
    )


def size_bytes(path):
    return path.stat().st_size if path.exists() else 0


# ============================================================
# 12. RUN THE COMPLETE EXPERIMENT
# ============================================================

summary_rows = []
object_rows = []
timing_rows = []
failed_conditions = []

for layer_count in LAYER_COUNTS:
    print("\n" + "=" * 65)
    print(f"EXPERIMENT: {layer_count} TOTAL USD LAYERS")
    print("=" * 65)

    try:
        folder, root_path, composed_path = (
            build_scene(layer_count)
        )

        print("\nValidating composed source...")
        validate_source(composed_path)

        print(
            f"\nTiming composition: "
            f"{TIMING_REPEATS} trials..."
        )

        timing = time_composition(
            root_path,
            TIMING_REPEATS,
        )

        for index, value in enumerate(
            timing["trials_ms"], start=1
        ):
            print(
                f"  Trial {index}: "
                f"{value:.4f} ms"
            )

            timing_rows.append({
                "layer_count": layer_count,
                "trial": index,
                "composition_ms": value,
            })

        print(
            f"Median composition time: "
            f"{timing['median_ms']:.4f} ms"
        )

        glb_path = folder / "scene.glb"

        reconstructed_path = (
            folder / "reconstructed.usda"
        )

        print("\nExporting USD -> GLB...")
        export_glb(
            composed_path,
            glb_path,
        )

        print("Reconstructing GLB -> USD...")
        reconstruct_usd(
            glb_path,
            reconstructed_path,
        )

        print("Comparing properties...")
        rows = compare_roundtrip(
            composed_path,
            reconstructed_path,
        )

        for row in rows:
            row["layer_count"] = layer_count
            object_rows.append(row)

            print(
                f"{row['object']}: "
                f"geometry={row['geometry_preserved']}, "
                f"transform={row['transform_preserved']}, "
                f"color={row['color_preserved']}, "
                f"metadata={row['metadata_preserved']}"
            )

        # Count object-level property comparisons.
        total_objects = len(rows)

        geometry_rate = (
            sum(r["geometry_preserved"] for r in rows)
            / total_objects * 100
        )

        transform_rate = (
            sum(r["transform_preserved"] for r in rows)
            / total_objects * 100
        )

        color_rate = (
            sum(r["color_preserved"] for r in rows)
            / total_objects * 100
        )

        metadata_rate = (
            sum(r["metadata_preserved"] for r in rows)
            / total_objects * 100
        )

        layer_stack_bytes = total_layer_stack_bytes(
            folder
        )

        composed_bytes = size_bytes(
            composed_path
        )

        glb_bytes = size_bytes(glb_path)

        summary_rows.append({
            "layer_count": layer_count,
            "timing_trials": TIMING_REPEATS,
            "composition_median_ms": timing["median_ms"],
            "composition_mean_ms": timing["mean_ms"],
            "composition_min_ms": timing["min_ms"],
            "composition_max_ms": timing["max_ms"],
            "composition_stdev_ms": timing["stdev_ms"],
            "geometry_retention_percent": geometry_rate,
            "transform_retention_percent": transform_rate,
            "color_retention_percent": color_rate,
            "metadata_retention_percent": metadata_rate,
            "usd_layer_stack_bytes": layer_stack_bytes,
            "flattened_usd_bytes": composed_bytes,
            "glb_bytes": glb_bytes,
        })

        print("\nCondition summary:")
        print(
            f"  Geometry retention: {geometry_rate:.1f}%"
        )
        print(
            f"  Transform retention: {transform_rate:.1f}%"
        )
        print(
            f"  Colour retention: {color_rate:.1f}%"
        )
        print(
            f"  Metadata retention: {metadata_rate:.1f}%"
        )
        print(
            f"  USD layer stack: {layer_stack_bytes:,} bytes"
        )
        print(
            f"  Flattened USD: {composed_bytes:,} bytes"
        )
        print(
            f"  GLB: {glb_bytes:,} bytes"
        )

    except Exception as exc:
        failed_conditions.append({
            "layer_count": layer_count,
            "error": str(exc),
        })

        print(
            f"\nERROR at {layer_count} layers: {exc}"
        )

        traceback.print_exc()

        # Continue to the next condition so one failure
        # does not discard results from completed conditions.
        continue


# ============================================================
# 13. WRITE CSV OUTPUTS
# ============================================================

def write_csv(path, rows):
    if not rows:
        print(f"No rows available for {path.name}")
        return

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


write_csv(
    OUTPUT / "layer_count_summary.csv",
    summary_rows,
)

write_csv(
    OUTPUT / "layer_count_object_results.csv",
    object_rows,
)

write_csv(
    OUTPUT / "composition_timing_trials.csv",
    timing_rows,
)

write_csv(
    OUTPUT / "failed_conditions.csv",
    failed_conditions,
)

print("\n" + "=" * 65)
print("EXPERIMENT 7 FINISHED")
print("=" * 65)
print("Output folder:", OUTPUT)
print("Successful conditions:", len(summary_rows))
print("Failed conditions:", len(failed_conditions))

print("\nCSV files:")
print("  layer_count_summary.csv")
print("  layer_count_object_results.csv")
print("  composition_timing_trials.csv")
print("  failed_conditions.csv")

if failed_conditions:
    print(
        "\nWARNING: Some conditions failed. "
        "Inspect failed_conditions.csv before interpreting results."
    )
else:
    print(
        "\nAll conditions completed. Review the CSV files "
        "before drawing conclusions."
    )