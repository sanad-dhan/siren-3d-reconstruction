import torch
import numpy as np
import open3d as o3d
from deep_siren_model import DeepSiren
from skimage import measure
import trimesh
import os

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)

# -------------------------------------------------------
# Load trained Deep-SIREN + latent dimension
# -------------------------------------------------------
model_path = "trained_model/deep_siren.pth"
latents_path = "latent_codes/latents.npy"

latents = np.load(latents_path)
num_meshes, latent_dim = latents.shape
print(f"Loaded {num_meshes} latent codes with dim={latent_dim}")

model = DeepSiren(latent_dim=latent_dim).to(DEVICE)
model.load_state_dict(torch.load(model_path, map_location=DEVICE))
model.eval()

# -------------------------------------------------------
# Load your point cloud (PLY)
# -------------------------------------------------------
ply_path = "pointclouds/bottle_scan.ply"   # <-- CHANGE THIS
pc_o3d = o3d.io.read_point_cloud(ply_path)

if len(pc_o3d.points) == 0:
    raise RuntimeError("PLY point cloud is empty or cannot be read!")

pc = np.asarray(pc_o3d.points, dtype=np.float32)
print("Loaded point cloud with shape:", pc.shape)

# -------------------------------------------------------
# Normalize point cloud to match training normalization
# -------------------------------------------------------
pc -= pc.mean(axis=0)
scale = np.max(np.abs(pc))
pc /= scale

points = torch.tensor(pc, dtype=torch.float32, device=DEVICE)
print("Point cloud normalized.")

# -------------------------------------------------------
# Create a NEW latent vector to optimize
# -------------------------------------------------------
# Create latent as LEAF tensor
z = torch.randn(latent_dim, device=DEVICE)
z.requires_grad_()        # makes it a leaf with grad
z.data *= 0.1             # safe way to scale


optimizer = torch.optim.Adam([z], lr=1e-3)
steps = 2000
reg_weight = 1e-4

print("\nOptimizing latent code for point cloud...\n")

for step in range(steps):
    optimizer.zero_grad()

    sdf_pred = model(z, points)         # (N,1)
    sdf_loss = torch.abs(sdf_pred).mean()
    reg_loss = reg_weight * (z**2).mean()
    loss = sdf_loss + reg_loss

    loss.backward()
    optimizer.step()

    if step % 200 == 0:
        print(f"step {step}: loss = {loss.item():.6f}")

print("\nLatent optimization complete.")

# Save optimized latent
os.makedirs("latent_codes_new", exist_ok=True)
np.save("latent_codes_new/z_from_ply.npy", z.detach().cpu().numpy())
print("Saved latent to latent_codes_new/z_from_ply.npy")

# -------------------------------------------------------
# 3D Reconstruction from optimized latent
# -------------------------------------------------------
print("\nReconstructing mesh...")

grid_res = 200
xs = np.linspace(-1, 1, grid_res)
ys = np.linspace(-1, 1, grid_res)
zs = np.linspace(-1, 1, grid_res)

xx, yy, zz = np.meshgrid(xs, ys, zs, indexing='ij')
coords = np.stack([xx, yy, zz], -1).reshape(-1, 3)

coords_t = torch.tensor(coords, dtype=torch.float32, device=DEVICE)

batch = 40000
sdf_vals = []

with torch.no_grad():
    for i in range(0, coords_t.shape[0], batch):
        sdf_vals.append(model(z, coords_t[i:i+batch]).cpu().numpy())

sdf_grid = np.concatenate(sdf_vals).reshape(grid_res, grid_res, grid_res)

# marching cubes
verts, faces, normals, values = measure.marching_cubes(sdf_grid, level=0.0)
mesh = trimesh.Trimesh(verts, faces)

os.makedirs("outputs", exist_ok=True)
mesh_out = "outputs/reconstructed_from_ply.ply"
mesh.export(mesh_out)

print("\nReconstructed mesh saved as:", mesh_out)
