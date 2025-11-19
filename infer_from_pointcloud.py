import torch
import numpy as np
import trimesh
from model_siren import SIREN
from skimage import measure


# ---------------------------
# Load and normalize point cloud
# ---------------------------
def load_and_normalize_pcd(path):
    if path.endswith(".ply"):
        pcd = trimesh.load(path, force='mesh')  # trimesh can load point clouds as Trimesh object
        points = np.array(pcd.vertices)
    elif path.endswith(".xyz") or path.endswith(".txt"):
        points = np.loadtxt(path)
    elif path.endswith(".npy"):
        points = np.load(path)
    else:
        raise ValueError("Unsupported point cloud format")

    # Center
    points = points - points.mean(axis=0)

    # Scale to unit cube
    scale = np.max(np.abs(points))
    points = points / scale

    return points


# ---------------------------
# SIREN inference from point cloud
# ---------------------------
def infer_from_pointcloud(model_path, pointcloud_path, res=128, output_path="outputs/recon_from_pcd.ply"):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load SIREN model
    model = SIREN(hidden=128).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Load input point cloud
    print("[INFO] Loading point cloud:", pointcloud_path)
    points = load_and_normalize_pcd(pointcloud_path)

    # Build bounding box from points
    minb = points.min(axis=0)
    maxb = points.max(axis=0)

    print("[INFO] Bounding box:", minb, maxb)

    # 3D grid
    x = np.linspace(minb[0], maxb[0], res)
    y = np.linspace(minb[1], maxb[1], res)
    z = np.linspace(minb[2], maxb[2], res)

    grid = np.stack(np.meshgrid(x, y, z), -1)
    pts = torch.from_numpy(grid.reshape(-1, 3)).float().to(device)

    # Evaluate SIREN
    print("[INFO] Running SIREN inference…")
    sdf = []
    BATCH = 50000

    for i in range(0, len(pts), BATCH):
        with torch.no_grad():
            sdf.append(model(pts[i:i+BATCH]).detach().cpu().numpy())

    sdf = np.concatenate(sdf, axis=0).reshape(res, res, res)

    # Marching Cubes
    print("[INFO] Running Marching Cubes…")
    verts, faces, _, _ = measure.marching_cubes(sdf, level=0)

    # Save mesh
    mesh = trimesh.Trimesh(vertices=verts, faces=faces)
    mesh.export(output_path)

    print("[✔] Saved reconstructed mesh →", output_path)


# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":
    infer_from_pointcloud(
        model_path="checkpoints/epoch_50.pt",
        pointcloud_path="meshes1/pointcloud.ply",
        res=128,
        output_path="outputs1/recon_from_pcd.ply"
    )
