from pathlib import Path
import numpy as np

from pxr import Usd, UsdGeom

folder = Path(__file__).resolve().parent

original_path = folder / "interop_enhanced_source.usda"
roundtrip_path = folder / "interop_roundtrip.usda"

original = Usd.Stage.Open(str(original_path))
roundtrip = Usd.Stage.Open(str(roundtrip_path))

if original is None or roundtrip is None:
    raise RuntimeError("Could not open one of the USD files.")

names = ["Cube", "Cylinder", "Sphere"]

print("\n======= USD ROUND-TRIP VERIFICATION =======")

for name in names:
    original_prim = original.GetPrimAtPath(f"/World/{name}")
    imported_prim = roundtrip.GetPrimAtPath(f"/World/{name}")

    if not original_prim or not imported_prim:
        print(f"{name}: MISSING FROM ONE OF THE FILES")
        continue

    original_mesh = UsdGeom.Mesh(original_prim)
    imported_mesh = UsdGeom.Mesh(imported_prim)

    original_points = np.array(
        original_mesh.GetPointsAttr().Get()
    )

    imported_points = np.array(
        imported_mesh.GetPointsAttr().Get()
    )

    original_counts = list(
        original_mesh.GetFaceVertexCountsAttr().Get()
    )

    imported_counts = list(
        imported_mesh.GetFaceVertexCountsAttr().Get()
    )

    original_indices = list(
        original_mesh.GetFaceVertexIndicesAttr().Get()
    )

    imported_indices = list(
        imported_mesh.GetFaceVertexIndicesAttr().Get()
    )

    print(f"\n{name}")

    print(
        "Vertex count preserved:",
        len(original_points) == len(imported_points)
    )

    print(
        "Vertex coordinates preserved:",
        original_points.shape == imported_points.shape
        and np.allclose(original_points, imported_points, atol=1e-4)
    )

    print(
        "Face counts preserved:",
        original_counts == imported_counts
    )

    print(
        "Face indices preserved:",
        original_indices == imported_indices
    )

    original_metadata = original_prim.GetCustomDataByKey(
        "experimentTag"
    )

    imported_metadata = imported_prim.GetCustomDataByKey(
        "experimentTag"
    )

    print("Original custom metadata:", original_metadata)
    print("Round-trip custom metadata:", imported_metadata)

print("\nVerification completed.")