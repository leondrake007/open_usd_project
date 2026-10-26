from pxr import Usd, UsdGeom

# Create a new USD stage (scene)
stage = Usd.Stage.CreateNew("base_scene.usda")

# Set up the scene
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)

# Create three geometric objects
cube = UsdGeom.Cube.Define(stage, "/World/Cube")
sphere = UsdGeom.Sphere.Define(stage, "/World/Sphere")
cylinder = UsdGeom.Cylinder.Define(stage, "/World/Cylinder")

# Position the objects
cube.AddTranslateOp().Set((0, 0, 0))
sphere.AddTranslateOp().Set((3, 0, 0))
cylinder.AddTranslateOp().Set((-3, 0, 0))

# Save the scene
stage.GetRootLayer().Save()

print("Scene created successfully!")
print("Objects: Cube, Sphere, Cylinder")
print("Saved to base_scene.usda")