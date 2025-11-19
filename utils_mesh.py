import trimesh
import numpy as np

def load_and_normalize(path):
    mesh = trimesh.load(path, force='mesh')

    # center
    mesh.vertices -= mesh.vertices.mean(axis=0)

    # scale to unit cube
    scale = np.max(np.abs(mesh.vertices))
    mesh.vertices /= scale

    return mesh
