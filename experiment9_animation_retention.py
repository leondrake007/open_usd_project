
from pathlib import Path
import csv
import json
import struct
import time

import numpy as np
import trimesh

from pxr import Usd, UsdGeom, Gf, Vt


# ============================================================
# EXPERIMENT 9
# Animation retention: USD -> GLB -> USD
#
# Tests the existing static trimesh conversion workflow.
# The script deliberately checks whether animation channels
# are actually present instead of assuming they were exported.
#
# Existing Experiment 5, 6 and 7 files remain untouched.
# ============================================================

OUTPUT = (
    Path(__file__).resolve().parent
    / "experiment9_animation_results"
)
OUTPUT.mkdir(parents=True, exist_ok=True)

TOL = 1e-4
OBJECT_NAME = "AnimatedCube"
OBJECT_PATH = f"/World/{OBJECT_NAME}"

# Time is measured in seconds because timeCodesPerSecond = 1.
TIMES = [0, 1, 2, 3, 4]

# Known reference trajectory.
EXPECTED_POSITIONS = {
    0: (0.0, 0.0, 0.0),
    1: (2.0, 0.0, 0.0),
    2: (4.0, 0.0, 0.0),
    3: (6.0, 0.0, 0.0),
    4: (8.0, 0.0, 0.0),
}


# ============================================================
# 1. MATRIX CONVERSION HELPERS
# ============================================================

def usd_world_matrix(prim, time_code):
    """Return a USD world transform in trimesh convention."""
    matrix = UsdGeom.Xformable(
        prim
    ).ComputeLocalToWorldTransform(
        Usd.TimeCode(time_code)
    )

    # Convert USD matrix convention to NumPy column-vector form.
    return np.asarray(matrix, dtype=float).T


def numpy_to_usd_matrix(matrix):
    """Convert a NumPy column-vector matrix into Gf.Matrix4d."""
    usd_rows = np.asarray(matrix, dtype=float).T
    return Gf.Matrix4d(*usd_rows.flatten().tolist())


def position_from_usd(prim, time_code):
    matrix = UsdGeom.Xformable(
        prim
    ).ComputeLocalToWorldTransform(
        Usd.TimeCode(time_code)
    )

    return np.asarray(
        matrix.ExtractTranslation(),
        dtype=float,
    )


def position_error(actual, expected):
    return float(
        np.linalg.norm(
            np.asarray(actual, dtype=float)
            - np.asarray(expected, dtype=float)
        )
    )


# ============================================================
# 2. CREATE ANIMATED USD SOURCE
# ============================================================

def create_animated_source(path):
    stage = Usd.Stage.CreateNew(str(path))

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    stage.SetTimeCodesPerSecond(1.0)
    stage.SetFramesPerSecond(1.0)
    stage.SetStartTimeCode(float(TIMES[0]))
    stage.SetEndTimeCode(float(TIMES[-1]))

    UsdGeom.Xform.Define(stage, "/World")

    # Create a cube mesh using trimesh.
    cube = trimesh.creation.box(
        extents=(2.0, 2.0, 2.0)
    )

    mesh = UsdGeom.Mesh.Define(stage, OBJECT_PATH)

    mesh.CreatePointsAttr(
        Vt.Vec3fArray([
            Gf.Vec3f(
                float(v[0]),
                float(v[1]),
                float(v[2]),
            )
            for v in cube.vertices
        ])
    )

    mesh.CreateFaceVertexCountsAttr(
        Vt.IntArray([
            len(face) for face in cube.faces
        ])
    )

    mesh.CreateFaceVertexIndicesAttr(
        Vt.IntArray(
            cube.faces.flatten().tolist()
        )
    )

    # Author an animated translation.
    xformable = UsdGeom.Xformable(mesh)
    translate_op = xformable.AddTranslateOp()

    for t in TIMES:
        translate_op.Set(
            Gf.Vec3d(*EXPECTED_POSITIONS[t]),
            Usd.TimeCode(t),
        )

    # Validate the authored samples before saving.
    for t in TIMES:
        actual = position_from_usd(mesh.GetPrim(), t)
        expected = np.asarray(
            EXPECTED_POSITIONS[t], dtype=float
        )

        error = position_error(actual, expected)

        print(
            f"Source validation t={t}: "
            f"position={actual.tolist()}, "
            f"error={error:.8f}"
        )

        if error > TOL:
            raise RuntimeError(
                f"Source animation validation failed at t={t}"
            )

    stage.GetRootLayer().Save()
    return path


# ============================================================
# 3. READ ANIMATION CHANNELS FROM GLB
# ============================================================

def inspect_glb_animations(glb_path):
    """
    Read the GLB JSON chunk and count glTF animation channels.

    This uses the standard GLB container structure and does
    not require an additional glTF parsing package.
    """
    with open(glb_path, "rb") as file:
        header = file.read(12)

        if len(header) != 12:
            raise RuntimeError("Invalid GLB header")

        magic, version, total_length = struct.unpack(
            "<4sII", header
        )

        if magic != b"glTF":
            raise RuntimeError("File is not a GLB")

        if version != 2:
            raise RuntimeError(
                f"Expected GLB version 2, got {version}"
            )

        if total_length != Path(glb_path).stat().st_size:
            raise RuntimeError("GLB length does not match file size")

        json_document = None

        while file.tell() < total_length:
            chunk_header = file.read(8)

            if len(chunk_header) != 8:
                break

            chunk_length, chunk_type = struct.unpack(
                "<II", chunk_header
            )

            chunk_data = file.read(chunk_length)

            if len(chunk_data) != chunk_length:
                raise RuntimeError("Truncated GLB chunk")

            # JSON chunk type: ASCII "JSON".
            if chunk_type == 0x4E4F534A:
                json_document = json.loads(
                    chunk_data.decode("utf-8").rstrip(
                        "\x00 \t\r\n"
                    )
                )
                break

        if json_document is None:
            raise RuntimeError("GLB JSON chunk not found")

    animations = json_document.get("animations", [])

    channel_count = sum(
        len(animation.get("channels", []))
        for animation in animations
    )

    sampler_count = sum(
        len(animation.get("samplers", []))
        for animation in animations
    )

    return {
        "animation_count": len(animations),
        "channel_count": channel_count,
        "sampler_count": sampler_count,
        "json": json_document,
    }


# ============================================================
# 4. EXPORT STATIC GLB USING THE EXISTING WORKFLOW
# ============================================================

def export_glb_at_start(source_path, glb_path):
    """
    Reproduce the existing Experiment 6 approach:
    export mesh geometry and its transform at t=0.

    This function does not author glTF animation channels.
    The test will measure whether animation survives this step.
    """
    stage = Usd.Stage.Open(str(source_path))

    if stage is None:
        raise RuntimeError("Could not open animated USD source")

    prim = stage.GetPrimAtPath(OBJECT_PATH)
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

    # Export the transform at the first animation sample.
    matrix = usd_world_matrix(prim, TIMES[0])

    scene = trimesh.Scene()

    scene.add_geometry(
        geometry,
        node_name=OBJECT_NAME,
        geom_name=OBJECT_NAME,
        transform=matrix,
    )

    start = time.perf_counter()

    scene.export(
        str(glb_path),
        file_type="glb",
    )

    elapsed = time.perf_counter() - start

    return elapsed


# ============================================================
# 5. RECONSTRUCT USD FROM GLB
# ============================================================

def reconstruct_usd(glb_path, output_path):
    """
    Reconstruct mesh geometry and static node transforms.

    If the GLB contains animation, this reconstruction function
    does not currently interpret those animation channels.
    """
    imported = trimesh.load(
        str(glb_path),
        force="scene",
    )

    if OBJECT_NAME not in imported.graph.nodes_geometry:
        raise RuntimeError(
            f"GLB is missing geometry node: {OBJECT_NAME}"
        )

    matrix, geometry_name = imported.graph.get(OBJECT_NAME)
    geometry = imported.geometry[geometry_name]

    stage = Usd.Stage.CreateNew(str(output_path))

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    stage.SetTimeCodesPerSecond(1.0)
    stage.SetFramesPerSecond(1.0)
    stage.SetStartTimeCode(float(TIMES[0]))
    stage.SetEndTimeCode(float(TIMES[-1]))

    UsdGeom.Xform.Define(stage, "/World")

    mesh = UsdGeom.Mesh.Define(stage, OBJECT_PATH)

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

    usd_matrix = numpy_to_usd_matrix(matrix)

    UsdGeom.Xformable(mesh).AddTransformOp().Set(
        usd_matrix
    )

    stage.GetRootLayer().Save()
    return output_path


# ============================================================
# 6. COMPARE SOURCE AND RECONSTRUCTED ANIMATION
# ============================================================

def compare_animation(
    source_path,
    reconstructed_path,
    glb_animation_info,
):
    source = Usd.Stage.Open(str(source_path))
    target = Usd.Stage.Open(str(reconstructed_path))

    source_prim = source.GetPrimAtPath(OBJECT_PATH)
    target_prim = target.GetPrimAtPath(OBJECT_PATH)

    source_mesh = UsdGeom.Mesh(source_prim)
    target_mesh = UsdGeom.Mesh(target_prim)

    source_points = np.asarray(
        source_mesh.GetPointsAttr().Get(),
        dtype=float,
    )

    target_points = np.asarray(
        target_mesh.GetPointsAttr().Get(),
        dtype=float,
    )

    source_counts = list(
        source_mesh.GetFaceVertexCountsAttr().Get()
    )

    target_counts = list(
        target_mesh.GetFaceVertexCountsAttr().Get()
    )

    source_indices = list(
        source_mesh.GetFaceVertexIndicesAttr().Get()
    )

    target_indices = list(
        target_mesh.GetFaceVertexIndicesAttr().Get()
    )

    geometry_ok = (
        source_points.shape == target_points.shape
        and np.allclose(
            source_points,
            target_points,
            atol=TOL,
        )
        and source_counts == target_counts
        and source_indices == target_indices
    )

    rows = []

    print("\n========== ANIMATION RETENTION RESULTS ==========")
    print(
        "GLB animation objects:",
        glb_animation_info["animation_count"],
    )
    print(
        "GLB animation channels:",
        glb_animation_info["channel_count"],
    )
    print(
        "GLB animation samplers:",
        glb_animation_info["sampler_count"],
    )
    print("Geometry preserved:", geometry_ok)

    for t in TIMES:
        source_position = position_from_usd(
            source_prim, t
        )

        reconstructed_position = position_from_usd(
            target_prim, t
        )

        expected_position = np.asarray(
            EXPECTED_POSITIONS[t],
            dtype=float,
        )

        source_error = position_error(
            source_position, expected_position
        )

        roundtrip_error = position_error(
            reconstructed_position, source_position
        )

        position_preserved = roundtrip_error <= TOL

        row = {
            "time_seconds": t,
            "source_x": float(source_position[0]),
            "source_y": float(source_position[1]),
            "source_z": float(source_position[2]),
            "reconstructed_x": float(
                reconstructed_position[0]
            ),
            "reconstructed_y": float(
                reconstructed_position[1]
            ),
            "reconstructed_z": float(
                reconstructed_position[2]
            ),
            "source_validation_error": source_error,
            "roundtrip_position_error": roundtrip_error,
            "position_preserved": position_preserved,
            "geometry_preserved": geometry_ok,
            "glb_animation_count": (
                glb_animation_info["animation_count"]
            ),
            "glb_animation_channel_count": (
                glb_animation_info["channel_count"]
            ),
        }

        rows.append(row)

        print(
            f"\nt={t}s"
            f"\n  Source position: {source_position.tolist()}"
            f"\n  Reconstructed position: "
            f"{reconstructed_position.tolist()}"
            f"\n  Position error: {roundtrip_error:.6f}"
            f"\n  Position preserved: {position_preserved}"
        )

    return rows, geometry_ok


# ============================================================
# 7. MAIN EXPERIMENT
# ============================================================

def main():
    source_path = OUTPUT / "animated_source.usda"
    glb_path = OUTPUT / "animated_scene.glb"
    reconstructed_path = OUTPUT / "reconstructed_scene.usda"

    print("========== EXPERIMENT 9 ==========")
    print("USD animation retention test")
    print("Conversion: USD -> GLB -> USD")
    print("Output folder:", OUTPUT)

    create_animated_source(source_path)

    print("\nSource animation validated.")

    export_seconds = export_glb_at_start(
        source_path, glb_path
    )

    print(f"\nGLB export time: {export_seconds:.6f} seconds")

    animation_info = inspect_glb_animations(glb_path)

    print("\nGLB animation inspection:")
    print("Animation count:", animation_info["animation_count"])
    print("Channel count:", animation_info["channel_count"])
    print("Sampler count:", animation_info["sampler_count"])

    reconstruct_usd(
        glb_path,
        reconstructed_path,
    )

    rows, geometry_ok = compare_animation(
        source_path,
        reconstructed_path,
        animation_info,
    )

    csv_path = OUTPUT / "animation_retention_results.csv"

    with open(
        csv_path,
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

    animation_preserved = (
        animation_info["animation_count"] > 0
        and animation_info["channel_count"] > 0
        and all(row["position_preserved"] for row in rows)
    )

    print("\n========== FINAL SUMMARY ==========")
    print("Source USD animation samples:", len(TIMES))
    print("GLB animations:", animation_info["animation_count"])
    print("GLB animation channels:", animation_info["channel_count"])
    print("Static geometry preserved:", geometry_ok)
    print("Animation retained end-to-end:", animation_preserved)
    print("CSV results:", csv_path)
    print("GLB file:", glb_path)
    print("Reconstructed USD:", reconstructed_path)

    if not animation_preserved:
        print(
            "\nFinding: the tested conversion pipeline did not "
            "preserve the complete animated trajectory."
        )
        print(
            "This finding applies to this implementation; "
            "it does not establish that GLB or OpenUSD "
            "universally lacks animation support."
        )


if __name__ == "__main__":
    main()