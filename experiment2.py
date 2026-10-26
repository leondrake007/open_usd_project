from pathlib import Path
from pxr import Usd, UsdGeom, Sdf

# Find the folder containing this Python script
folder = Path(__file__).resolve().parent

base_path = folder / "base_scene.usda"
mod_path = folder / "modification_layer.usda"
composed_path = folder / "composed_scene.usda"

# 1. Check that the original scene exists
if not base_path.exists():
    raise FileNotFoundError("base_scene.usda was not found!")

# 2. Create a separate modification layer
mod_layer = Sdf.Layer.CreateNew(str(mod_path))

# 3. Create a composition root
root_layer = Sdf.Layer.CreateNew(str(composed_path))

# Strongest layer first, original scene second
root_layer.subLayerPaths = [
    mod_path.name,
    base_path.name
]

root_layer.Save()

# 4. Open the composed scene
stage = Usd.Stage.Open(str(composed_path))

if stage is None:
    raise RuntimeError("Could not open the composed scene!")

# 5. Direct edits into the modification layer
stage.SetEditTarget(mod_layer)

# 6. Find the cube and its translation operation
cube = stage.GetPrimAtPath("/World/Cube")
cube_xform = UsdGeom.Xformable(cube)

translate_op = cube_xform.GetOrderedXformOps()[0]

# 7. Change the cube's position in the separate layer
translate_op.Set((0, 5, 0))

# 8. Save the modification
mod_layer.Save()

# 9. Reopen the composed scene independently
check_stage = Usd.Stage.Open(str(composed_path))

check_cube = check_stage.GetPrimAtPath("/World/Cube")
check_xform = UsdGeom.Xformable(check_cube)

composed_position = (
    check_xform.GetOrderedXformOps()[0].Get()
)

# 10. Verify the original scene is unchanged
base_stage = Usd.Stage.Open(str(base_path))
base_cube = base_stage.GetPrimAtPath("/World/Cube")
base_xform = UsdGeom.Xformable(base_cube)

original_position = (
    base_xform.GetOrderedXformOps()[0].Get()
)

print("Experiment completed!")
print("Original cube position:", original_position)
print("Composed cube position:", composed_position)
print("Original scene preserved:", original_position == (0, 0, 0))