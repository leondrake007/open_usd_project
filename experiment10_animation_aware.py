
from pathlib import Path
import csv
import json
import struct
import time

import numpy as np
import trimesh

from pxr import Usd, UsdGeom, Gf, Vt


# ============================================================
# EXPERIMENT 10
# Animation-aware USD <-> GLB interoperability
#
# No Blender required.
# Existing Experiment 6 and 9 files are not modified.
# ============================================================

OUT = (
    Path(__file__).resolve().parent
    / "experiment10_animation_aware_results"
)
OUT.mkdir(parents=True, exist_ok=True)

TOL = 1e-4
TIMES = np.array([0, 1, 2, 3, 4], dtype=np.float32)
POSITIONS = np.array([
    [0, 0, 0],
    [2, 0, 0],
    [4, 0, 0],
    [6, 0, 0],
    [8, 0, 0],
], dtype=np.float32)

OBJECT = "/World/AnimatedCube"


# ============================================================
# 1. CREATE USD ANIMATION SOURCE
# ============================================================

def create_source(path):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(1.0)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(4)

    UsdGeom.Xform.Define(stage, "/World")

    cube = trimesh.creation.box(extents=(2, 2, 2))
    mesh = UsdGeom.Mesh.Define(stage, OBJECT)

    mesh.CreatePointsAttr(Vt.Vec3fArray([
        Gf.Vec3f(float(v[0]), float(v[1]), float(v[2]))
        for v in cube.vertices
    ]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([
        len(f) for f in cube.faces
    ]))
    mesh.CreateFaceVertexIndicesAttr(
        Vt.IntArray(cube.faces.flatten().tolist())
    )

    translate = UsdGeom.Xformable(mesh).AddTranslateOp()
    for t, p in zip(TIMES, POSITIONS):
        translate.Set(
            Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])),
            Usd.TimeCode(float(t)),
        )

    stage.GetRootLayer().Save()
    return cube


# ============================================================
# 2. GLB BINARY BUILDER
# ============================================================

class GLBBuilder:
    def __init__(self):
        self.binary = bytearray()
        self.views = []
        self.accessors = []

    def add_accessor(
        self, array, component_type, accessor_type,
        target=None, include_bounds=False
    ):
        array = np.ascontiguousarray(array)
        alignment = (-len(self.binary)) % 4
        self.binary.extend(b"\x00" * alignment)

        offset = len(self.binary)
        raw = array.tobytes()
        self.binary.extend(raw)

        view = {
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(raw),
        }
        if target is not None:
            view["target"] = target

        view_index = len(self.views)
        self.views.append(view)

        accessor = {
            "bufferView": view_index,
            "componentType": component_type,
            "count": len(array),
            "type": accessor_type,
        }

        if include_bounds:
            accessor["min"] = array.min(axis=0).tolist()
            accessor["max"] = array.max(axis=0).tolist()

        accessor_index = len(self.accessors)
        self.accessors.append(accessor)
        return accessor_index

    def finish(self, document, path):
        # GLB binary chunk must be four-byte aligned.
        while len(self.binary) % 4:
            self.binary.append(0)

        document["bufferViews"] = self.views
        document["accessors"] = self.accessors
        document["buffers"] = [{
            "byteLength": len(self.binary)
        }]

        json_chunk = json.dumps(
            document, separators=(",", ":")
        ).encode("utf-8")

        json_chunk += b" " * ((-len(json_chunk)) % 4)

        total_length = (
            12 + 8 + len(json_chunk)
            + 8 + len(self.binary)
        )

        with open(path, "wb") as f:
            f.write(struct.pack("<4sII", b"glTF", 2, total_length))
            f.write(struct.pack(
                "<II", len(json_chunk), 0x4E4F534A
            ))
            f.write(json_chunk)
            f.write(struct.pack(
                "<II", len(self.binary), 0x004E4942
            ))
            f.write(self.binary)


# ============================================================
# 3. CREATE ANIMATION-AWARE GLB
# ============================================================

def export_animated_glb(mesh, path):
    builder = GLBBuilder()

    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    indices = np.asarray(mesh.faces, dtype=np.uint32).reshape(-1)

    pos_accessor = builder.add_accessor(
        vertices, 5126, "VEC3",
        target=34962, include_bounds=True
    )

    index_accessor = builder.add_accessor(
        indices, 5125, "SCALAR", target=34963
    )

    time_accessor = builder.add_accessor(
        TIMES.reshape(-1, 1), 5126, "SCALAR",
        include_bounds=True
    )

    translation_accessor = builder.add_accessor(
        POSITIONS, 5126, "VEC3",
        include_bounds=True
    )

    document = {
        "asset": {
            "version": "2.0",
            "generator": "OpenUSD Experiment 10",
        },
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{
            "name": "AnimatedCube",
            "mesh": 0,
        }],
        "meshes": [{
            "name": "AnimatedCubeMesh",
            "primitives": [{
                "attributes": {"POSITION": pos_accessor},
                "indices": index_accessor,
                "mode": 4,
            }],
        }],
        "animations": [{
            "name": "CubeTranslation",
            "samplers": [{
                "input": time_accessor,
                "output": translation_accessor,
                "interpolation": "LINEAR",
            }],
            "channels": [{
                "sampler": 0,
                "target": {
                    "node": 0,
                    "path": "translation",
                },
            }],
        }],
    }

    builder.finish(document, path)


# ============================================================
# 4. INSPECT GLB ANIMATION
# ============================================================

def read_glb_json(path):
    with open(path, "rb") as f:
        magic, version, length = struct.unpack(
            "<4sII", f.read(12)
        )
        if magic != b"glTF" or version != 2:
            raise RuntimeError("Invalid GLB 2.0 file")

        while f.tell() < length:
            chunk_length, chunk_type = struct.unpack(
                "<II", f.read(8)
            )
            chunk = f.read(chunk_length)
            if chunk_type == 0x4E4F534A:
                return json.loads(chunk.decode("utf-8").rstrip())

    raise RuntimeError("GLB JSON chunk not found")


# ============================================================
# 5. READ ANIMATION ACCESSORS
# ============================================================

def read_accessor(path, document, accessor_index):
    accessor = document["accessors"][accessor_index]
    view = document["bufferViews"][accessor["bufferView"]]

    component_map = {
        5121: np.dtype("u1"),
        5123: np.dtype("<u2"),
        5125: np.dtype("<u4"),
        5126: np.dtype("<f4"),
    }
    width_map = {
        "SCALAR": 1,
        "VEC2": 2,
        "VEC3": 3,
        "VEC4": 4,
    }

    dtype = component_map[accessor["componentType"]]
    width = width_map[accessor["type"]]
    offset = view.get("byteOffset", 0) + accessor.get(
        "byteOffset", 0
    )

    with open(path, "rb") as f:
        f.seek(12)
        binary_offset = None

        while f.tell() < Path(path).stat().st_size:
            size, chunk_type = struct.unpack("<II", f.read(8))
            if chunk_type == 0x004E4942:
                binary_offset = f.tell()
                break
            f.seek(size, 1)

        if binary_offset is None:
            raise RuntimeError("GLB binary chunk not found")

        f.seek(binary_offset + offset)
        count = accessor["count"]
        array = np.frombuffer(
            f.read(count * width * dtype.itemsize),
            dtype=dtype,
        ).copy()

    if width == 1:
        return array
    return array.reshape(count, width)


# ============================================================
# 6. RECONSTRUCT USD ANIMATION FROM GLB
# ============================================================

def reconstruct_animated_usd(glb_path, usd_path):
    document = read_glb_json(glb_path)
    animations = document.get("animations", [])

    if not animations:
        raise RuntimeError("No animation found in GLB")

    builder = GLBBuilder()

    # This experiment uses one translation channel.
    animation = animations[0]
    channel = animation["channels"][0]
    sampler = animation["samplers"][channel["sampler"]]

    if channel["target"]["path"] != "translation":
        raise RuntimeError("Expected translation animation")

    times = read_accessor(
        glb_path, document, sampler["input"]
    )
    translations = read_accessor(
        glb_path, document, sampler["output"]
    )

    if len(times) != len(translations):
        raise RuntimeError("Animation sample count mismatch")

    stage = Usd.Stage.CreateNew(str(usd_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(1.0)
    stage.SetStartTimeCode(float(times.min()))
    stage.SetEndTimeCode(float(times.max()))

    UsdGeom.Xform.Define(stage, "/World")

    cube = trimesh.creation.box(extents=(2, 2, 2))
    mesh = UsdGeom.Mesh.Define(stage, OBJECT)

    mesh.CreatePointsAttr(Vt.Vec3fArray([
        Gf.Vec3f(float(v[0]), float(v[1]), float(v[2]))
        for v in cube.vertices
    ]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([
        len(f) for f in cube.faces
    ]))
    mesh.CreateFaceVertexIndicesAttr(
        Vt.IntArray(cube.faces.flatten().tolist())
    )

    translate = UsdGeom.Xformable(mesh).AddTranslateOp()

    for t, p in zip(times, translations):
        translate.Set(
            Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])),
            Usd.TimeCode(float(t)),
        )

    stage.GetRootLayer().Save()
    return times, translations


# ============================================================
# 7. RUN COMPARISON
# ============================================================

def main():
    source_path = OUT / "animated_source.usda"
    glb_path = OUT / "animated_scene.glb"
    reconstructed_path = OUT / "reconstructed_scene.usda"
    csv_path = OUT / "animation_comparison.csv"

    print("Creating and validating animated USD source...")
    cube = create_source(source_path)

    start = time.perf_counter()
    export_animated_glb(cube, glb_path)
    export_seconds = time.perf_counter() - start

    document = read_glb_json(glb_path)
    animation_count = len(document.get("animations", []))
    channel_count = sum(
        len(a.get("channels", []))
        for a in document.get("animations", [])
    )

    print("\nGLB animation count:", animation_count)
    print("GLB animation channels:", channel_count)
    print(f"Export time: {export_seconds:.6f} seconds")

    reconstruct_animated_usd(glb_path, reconstructed_path)

    source = Usd.Stage.Open(str(source_path))
    result = Usd.Stage.Open(str(reconstructed_path))

    source_prim = source.GetPrimAtPath(OBJECT)
    result_prim = result.GetPrimAtPath(OBJECT)

    rows = []

    print("\n========== POSITION COMPARISON ==========")

    for t, expected in zip(TIMES, POSITIONS):
        source_position = np.asarray(
            UsdGeom.Xformable(
                source_prim
            ).ComputeLocalToWorldTransform(
                Usd.TimeCode(float(t))
            ).ExtractTranslation(),
            dtype=float,
        )

        reconstructed_position = np.asarray(
            UsdGeom.Xformable(
                result_prim
            ).ComputeLocalToWorldTransform(
                Usd.TimeCode(float(t))
            ).ExtractTranslation(),
            dtype=float,
        )

        error = float(np.linalg.norm(
            source_position - reconstructed_position
        ))

        ok = error <= TOL

        rows.append({
            "time_seconds": float(t),
            "expected_x": float(expected[0]),
            "source_x": float(source_position[0]),
            "reconstructed_x": float(reconstructed_position[0]),
            "position_error": error,
            "position_preserved": ok,
        })

        print(
            f"t={t:.0f}s | source={source_position.tolist()} | "
            f"reconstructed={reconstructed_position.tolist()} | "
            f"error={error:.8f} | preserved={ok}"
        )

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    all_preserved = all(r["position_preserved"] for r in rows)

    print("\n========== EXPERIMENT 10 SUMMARY ==========")
    print("GLB animations:", animation_count)
    print("GLB animation channels:", channel_count)
    print("Time samples tested:", len(rows))
    print("All positions preserved:", all_preserved)
    print("CSV:", csv_path)
    print("GLB:", glb_path)
    print("Reconstructed USD:", reconstructed_path)


if __name__ == "__main__":
    main()