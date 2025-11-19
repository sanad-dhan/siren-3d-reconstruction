import torch
import numpy as np
import open3d as o3d
from deep_siren_model import DeepSiren
from skimage import measure
import trimesh
import os

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using:", DEVICE)

# -------------------------------------------------------
# Load trained model + latent dim
# -------------------------------------------------------
model_path = "trained_model/deep_siren.pth"
latent_path = "latent_codes/latents.npy"

latents_base = np.load(latent_path)
num_meshes, latent_dim = latents_base.shape
print(f"Loaded latent codes: {num_meshes}, latent_dim = {latent_dim}")

model = DeepSiren(latent_dim=latent_dim).to(DEVICE)
model.load_state_dict(torch.load(model_path, map_location=DEVICE))
model.eval()

# -------------------------------------------------------
# Create output folders
# -------------------------------------------------------
os.makedirs("latent_codes_new", exist_ok=True)
os.makedirs("outputs_batch", exist_ok=True)

# -------------------------------------------------------
# Load point cloud list
# -------------------------------------------------------
pc_folder = "pointclouds"
pc_files = sorted([f for f in os.listdir(pc_folder) if f.endswith(".ply")])
print(f"Found {len(pc_files)} point clouds.")

# -------------------------------------------------------
# Inference hyperparameters
# -------------------------------------------------------
steps = 2000
reg_weight = 1e-4
lr = 1e-3
grid_res = 200
batch_grid = 40000

# -------------------------------------------------------
# Process point clouds in batch
# -------------------------------------------------------
for idx, fname in enumerate(pc_files):
    print("\n===========================================")
    print(f"[{idx+1}/{len(pc_files)}] Processing {fname}")
    print("===========================================\n")

    # -----------------------
    # Load PLY point cloud
    # -----------------------
    ply_path = os.path.join(pc_folder, fname)
    pc_o3d = o3d.io.read_point_cloud(ply_path)
    pc = np.asarray(pc_o3d.points, dtype=np.float32)

    if pc.shape[0] < 100:
        print("Point cloud empty or too small, skipping:", fname)
        continue

    # Normalize (same as training)
    pc -= pc.mean(axis=0)
    scale = np.max(np.abs(pc))
    pc /= scale

    points = torch.tensor(pc, dtype=torch.float32, device=DEVICE)

    # -----------------------
    # Initialize latent z
    # -----------------------
    z = torch.randn(latent_dim, device=DEVICE)
    z.requires_grad_()
    z.data *= 0.1   # scale init

    optimizer = torch.optim.Adam([z], lr=lr)

    # -----------------------
    # Optimize latent vector
    # -----------------------
    for step in range(steps):
        optimizer.zero_grad()

        sdf_pred = model(z, points)   # (N, 1)
        sdf_loss = torch.abs(sdf_pred).mean()
        reg_loss = reg_weight * (z ** 2).mean()
        loss = sdf_loss + reg_loss

        loss.backward()
        optimizer.step()

        if step % 200 == 0:
            print(f"   step {step}, loss = {loss.item():.6f}")

    print("Latent optimization done.")

    # Save latent
    latent_save_path = f"latent_codes_new/{fname.replace('.ply', '_latent.npy')}"
    np.save(latent_save_path, z.detach().cpu().numpy())
    print("Saved latent:", latent_save_path)

    # -----------------------
    # Reconstruct mesh
    # -----------------------
    print("Reconstructing mesh...")

    xs = np.linspace(-1, 1, grid_res)
    ys = np.linspace(-1, 1, grid_res)
    zs = np.linspace(-1, 1, grid_res)
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing='ij')
    coords = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)

    coords_t = torch.tensor(coords, dtype=torch.float32, device=DEVICE)

    sdf_vals = []
    with torch.no_grad():
        for i in range(0, coords_t.shape[0], batch_grid):
            pred = model(z, coords_t[i:i+batch_grid]).cpu().numpy()
            sdf_vals.append(pred)

    sdf_grid = np.concatenate(sdf_vals).reshape(grid_res, grid_res, grid_res)

    verts, faces, normals, values = measure.marching_cubes(sdf_grid, level=0.0)
    mesh = trimesh.Trimesh(verts, faces)

    mesh_save_path = f"outputs_batch/{fname.replace('.ply', '_reconstructed.ply')}"
    mesh.export(mesh_save_path)

    print("Saved reconstructed mesh:", mesh_save_path)

print("\nBatch processing complete!")
