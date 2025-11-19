import torch
import numpy as np
from model_siren import SIREN
from skimage import measure
from utils_mesh import load_and_normalize

def infer_mesh(model_path, input_mesh, res=128):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Load SIREN
    model = SIREN(hidden=128).to(device)
    model.load_state_dict(torch.load(model_path))
    model.eval()

    # 2. Load and normalize mesh
    mesh = load_and_normalize(input_mesh)

    # 3. Sample 3D grid
    minb, maxb = mesh.vertices.min(0), mesh.vertices.max(0)
    x = np.linspace(minb[0], maxb[0], res)
    y = np.linspace(minb[1], maxb[1], res)
    z = np.linspace(minb[2], maxb[2], res)

    grid = np.stack(np.meshgrid(x, y, z), -1)
    pts = torch.from_numpy(grid.reshape(-1, 3)).float().to(device)

    # 4. Evaluate SIREN
    sdf = []
    B = 50000
    for i in range(0, len(pts), B):
        with torch.no_grad():
            sdf.append(model(pts[i:i+B]).cpu().numpy())
    sdf = np.concatenate(sdf, axis=0).reshape(res, res, res)

    # 5. Marching cubes
    verts, faces, _, _ = measure.marching_cubes(sdf, level=0.0)

    print("Mesh reconstructed!")
    return verts, faces


if __name__ == "__main__":
    verts, faces = infer_mesh(
        model_path="checkpoints/epoch_50.pt",
        input_mesh="meshes/test.obj",
        res=128
    )
    np.savez("output_reconstruction.npz", verts=verts, faces=faces)
