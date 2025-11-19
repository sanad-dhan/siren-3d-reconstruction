import os
import numpy as np
import trimesh
import mesh_to_sdf
from tqdm import tqdm

INPUT_DIR = "meshes"
OUTPUT_DIR = "sdf_data"
N_POINTS = 200000   # per mesh

os.makedirs(OUTPUT_DIR, exist_ok=True)

files = sorted([f for f in os.listdir(INPUT_DIR) if f.endswith(".ply")])

all_points = []
all_sdfs = []

for idx, fname in enumerate(tqdm(files, desc="Processing meshes")):
    mesh_path = os.path.join(INPUT_DIR, fname)
    mesh = trimesh.load(mesh_path)
    mesh.fix_normals()

    # normalize
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    scale = 1.0 / np.max(mesh.extents)
    mesh.apply_scale(scale)

    # sample space
    points = np.random.uniform(-1, 1, (N_POINTS, 3))
    sdf = mesh_to_sdf.mesh_to_sdf(mesh, points, sign_method='normal')

    all_points.append(points)
    all_sdfs.append(sdf)

# save as single dataset
np.save(os.path.join(OUTPUT_DIR, "points.npy"), np.array(all_points))
np.save(os.path.join(OUTPUT_DIR, "sdf.npy"), np.array(all_sdfs))
