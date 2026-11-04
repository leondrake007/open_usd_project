
from pathlib import Path
import csv
import json
import struct

import numpy as np
from pxr import Usd, UsdGeom, Gf, Vt


# ============================================================
# EXPERIMENT 11
# Animation interpolation fidelity: USD -> GLB -> USD
#
# Uses the animation-aware GLB produced by Experiment 10.
# Does not modify any previous experiment files.
# ============================================================

PROJECT = Path(__file__).resolve().parent

INPUT_GLB = (
    PROJECT
    / "experiment10_animation_aware_results"
    / "animated_scene.glb"
)

OUTPUT = PROJECT / "experiment11_interpolation_results"
OUTPUT.mkdir(parents=True, exist_ok=True)

OUTPUT_USD = OUTPUT / "reconstructed_interpolation.usda"
OUTPUT_CSV = OUTPUT / "interpolation_results.csv"

TOL = 1e-4
OBJECT_PATH = "/World/AnimatedCube"

# Keyframes: x = 0, 2, 4, 6, 8 at t = 0, 1, 2, 3, 4.
TEST_TIMES = np.arange(0.0, 4.0 + 0.5, 0.5)


# ============================================================
# 1. READ GLB JSON AND BINARY CHUNKS
# ============================================================

def read_glb(path):
    data = path.read_bytes()

    if len(data) < 20:
        raise RuntimeError("GLB file is too small.")

    magic, version, total_length = struct.unpack_from(
        "<4sII", data, 0
    )

    if magic != b"glTF" or version != 2:
        raise RuntimeError("Expected a glTF 2.0 binary file.")

    if total_length != len(data):
        raise RuntimeError("GLB header length does not match file size.")

    offset = 12
    document = None
    binary = None

    while offset < len(data):
        if offset + 8 > len(data):
            raise RuntimeError("Invalid GLB chunk header.")

        chunk_length, chunk_type = struct.unpack_from(
            "<II", data, offset
        )
        offset += 8

        chunk = data[offset:offset + chunk_length]

        if len(chunk) != chunk_length:
            raise RuntimeError("Truncated GLB chunk.")

        if chunk_type == 0x4E4F534A:
            document = json.loads(chunk.decode("utf-8").rstrip())

        elif chunk_type == 0x004E4942:
            binary = chunk

        offset += chunk_length

    if document is None or binary is None:
        raise RuntimeError("Missing GLB JSON or binary chunk.")

    return document, binary


# ============================================================
# 2. DECODE ACCESSORS
# ============================================================

COMPONENT_TYPES = {
    5121: (np.dtype("u1"), 1),
    5123: (np.dtype("<u2"), 2),
    5125: (np.dtype("<u4"), 4),
    5126: (np.dtype("<f4"), 4),
}

TYPE_WIDTHS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
}


def read_accessor(document, binary, accessor_index):
    accessor = document["accessors"][accessor_index]
    view = document["bufferViews"][accessor["bufferView"]]

    if accessor.get("sparse"):
        raise NotImplementedError(
            "Sparse accessors are not supported by this experiment."
        )

    dtype, component_size = COMPONENT_TYPES[
        accessor["componentType"]
    ]
    width = TYPE_WIDTHS[accessor["type"]]
    count = accessor["count"]

    start = (
        view.get("byteOffset", 0)
        + accessor.get("byteOffset", 0)
    )

    element_size = component_size * width
    stride = view.get("byteStride", element_size)

    if stride == element_size:
        end = start + count * element_size
        if end > len(binary):
            raise RuntimeError("Accessor extends beyond GLB binary data.")

        result = np.frombuffer(
            binary, dtype=dtype, count=count * width, offset=start
        ).copy()

    else:
        result = np.empty(count * width, dtype=dtype)

        for i in range(count):
            element_start = start + i * stride
            element_end = element_start + element_size

            if element_end > len(binary):
                raise RuntimeError("Strided accessor exceeds binary data.")

            result[i * width:(i + 1) * width] = np.frombuffer(
                binary,
                dtype=dtype,
                count=width,
                offset=element_start,
            )

    if width == 1:
        return result

    return result.reshape(count, width)


# ============================================================
# 3. VALIDATE AND EXTRACT ANIMATION
# ============================================================

def extract_translation_animation(document, binary):
    animations = document.get("animations", [])

    if len(animations) != 1:
        raise RuntimeError(
            f"Expected exactly 1 animation, found {len(animations)}."
        )

    animation = animations[0]

    if len(animation.get("channels", [])) != 1:
        raise RuntimeError(
            "Expected exactly 1 animation channel."
        )

    channel = animation["channels"][0]

    if channel["target"]["path"] != "translation":
        raise RuntimeError(
            "The animation channel does not target translation."
        )

    sampler = animation["samplers"][channel["sampler"]]
    interpolation = sampler.get("interpolation", "LINEAR")

    if interpolation != "LINEAR":
        raise RuntimeError(
            f"This experiment expects LINEAR interpolation, got {interpolation}."
        )

    times = read_accessor(
        document, binary, sampler["input"]
    ).astype(float).reshape(-1)

    positions = read_accessor(
        document, binary, sampler["output"]
    ).astype(float)

    if positions.shape != (len(times), 3):
        raise RuntimeError("Unexpected translation accessor shape.")

    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise RuntimeError("Animation keyframe times must increase.")

    if not np.all(np.isfinite(times)) or not np.all(
        np.isfinite(positions)
    ):
        raise RuntimeError("Animation contains non-finite values.")

    return times, positions


# ============================================================
# 4. LINEAR INTERPOLATION
# ============================================================

def interpolate_translation(key_times, key_positions, time):
    """
    Evaluate a glTF LINEAR translation channel.

    Outside the keyframe range, glTF holds the endpoint value.
    Inside the range, translation is interpolated linearly.
    """
    if time <= key_times[0]:
        return key_positions[0].copy()

    if time >= key_times[-1]:
        return key_positions[-1].copy()

    right = int(np.searchsorted(key_times, time, side="right"))
    left = right - 1

    t0 = key_times[left]
    t1 = key_times[right]

    p0 = key_positions[left]
    p1 = key_positions[right]

    alpha = (time - t0) / (t1 - t0)

    return (1.0 - alpha) * p0 + alpha * p1


# ============================================================
# 5. RECONSTRUCT USD WITH TIME-SAMPLED TRANSLATION
# ============================================================

def reconstruct_usd(key_times, key_positions, path):
    stage = Usd.Stage.CreateNew(str(path))

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(1.0)
    stage.SetStartTimeCode(float(key_times[0]))
    stage.SetEndTimeCode(float(key_times[-1]))

    UsdGeom.Xform.Define(stage, "/World")

    # Create the same cube geometry used by Experiment 10.
    vertices = [
        (-1, -1, -1),
        ( 1, -1, -1),
        (-1,  1, -1),
        ( 1,  1, -1),
        (-1, -1,  1),
        ( 1, -1,  1),
        (-1,  1,  1),
        ( 1,  1,  1),
    ]

    faces = [
        (0, 2, 3, 1),
        (4, 5, 7, 6),
        (0, 1, 5, 4),
        (2, 6, 7, 3),
        (0, 4, 6, 2),
        (1, 3, 7, 5),
    ]

    mesh = UsdGeom.Mesh.Define(stage, OBJECT_PATH)

    mesh.CreatePointsAttr(Vt.Vec3fArray([
        Gf.Vec3f(*map(float, vertex))
        for vertex in vertices
    ]))

    mesh.CreateFaceVertexCountsAttr(
        Vt.IntArray([4] * len(faces))
    )

    mesh.CreateFaceVertexIndicesAttr(
        Vt.IntArray([i for face in faces for i in face])
    )

    translate = UsdGeom.Xformable(mesh).AddTranslateOp()

    for time, position in zip(key_times, key_positions):
        translate.Set(
            Gf.Vec3d(*map(float, position)),
            Usd.TimeCode(float(time)),
        )

    stage.GetRootLayer().Save()


# ============================================================
# 6. EVALUATE RECONSTRUCTED USD AT ARBITRARY TIMES
# ============================================================

def get_usd_position(stage, time):
    prim = stage.GetPrimAtPath(OBJECT_PATH)

    if not prim or not prim.IsValid():
        raise RuntimeError("Reconstructed USD object is missing.")

    matrix = UsdGeom.Xformable(
        prim
    ).ComputeLocalToWorldTransform(
        Usd.TimeCode(float(time))
    )

    translation = matrix.ExtractTranslation()

    return np.array([
        translation[0],
        translation[1],
        translation[2],
    ], dtype=float)


# ============================================================
# 7. RUN EXPERIMENT
# ============================================================

def main():
    if not INPUT_GLB.exists():
        raise FileNotFoundError(
            "Experiment 10 GLB was not found:\n"
            f"{INPUT_GLB}\n"
            "Run experiment10_animation_aware.py first."
        )

    print("========== EXPERIMENT 11 ==========")
    print("Test: interpolation fidelity")
    print("Input GLB:", INPUT_GLB)

    document, binary = read_glb(INPUT_GLB)

    key_times, key_positions = extract_translation_animation(
        document, binary
    )

    print("Keyframe count:", len(key_times))
    print("Interpolation: LINEAR")
    print("Test timestamps:", TEST_TIMES.tolist())

    reconstruct_usd(
        key_times, key_positions, OUTPUT_USD
    )

    stage = Usd.Stage.Open(str(OUTPUT_USD))

    if stage is None:
        raise RuntimeError("Could not reopen reconstructed USD.")

    rows = []

    print("\n========== INTERPOLATION RESULTS ==========")

    for time in TEST_TIMES:
        expected = interpolate_translation(
            key_times, key_positions, float(time)
        )

        actual = get_usd_position(stage, float(time))

        error = float(np.linalg.norm(expected - actual))
        preserved = error <= TOL

        row = {
            "time_seconds": float(time),
            "expected_x": float(expected[0]),
            "expected_y": float(expected[1]),
            "expected_z": float(expected[2]),
            "actual_x": float(actual[0]),
            "actual_y": float(actual[1]),
            "actual_z": float(actual[2]),
            "position_error": error,
            "position_preserved": preserved,
        }

        rows.append(row)

        print(
            f"t={time:>3.1f}s | "
            f"expected={expected.tolist()} | "
            f"actual={actual.tolist()} | "
            f"error={error:.8f} | "
            f"preserved={preserved}"
        )

    with open(
        OUTPUT_CSV, "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    errors = [row["position_error"] for row in rows]
    all_preserved = all(
        row["position_preserved"] for row in rows
    )

    print("\n========== FINAL SUMMARY ==========")
    print("Keyframes:", len(key_times))
    print("Evaluation timestamps:", len(rows))
    print(f"Maximum position error: {max(errors):.8f}")
    print(f"Mean position error: {np.mean(errors):.8f}")
    print("All positions preserved:", all_preserved)
    print("CSV results:", OUTPUT_CSV)
    print("Reconstructed USD:", OUTPUT_USD)


if __name__ == "__main__":
    main()