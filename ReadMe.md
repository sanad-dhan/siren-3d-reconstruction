DeepSIREN-Based 3D Bottle Reconstruction

This repository contains a clean and modular pipeline for training and running a Deep SIREN (Sinusoidal Representation Network) to reconstruct 3D bottle shapes from:

Signed Distance Field (SDF) data

Meshes (.ply → SDF)

Point clouds (.ply)

Batch processing of multiple scans

The model learns a latent space of bottle geometries and can reconstruct watertight 3D meshes from incomplete point clouds.

Project Overview

Core files:

deep_siren_model.py                # SIREN network definition
train_deep_siren.py                # Train SIREN on SDF dataset
make_sdf_dataset.py                # Convert meshes → SDF dataset
infer_mesh.py                      # Decode mesh from latent code
infer_from_ply_optimize_latent.py  # Optimize latent from PLY point cloud
infer_batch_from_ply.py            # Batch inference for multiple PLY files
utils_mesh.py                      # Utility functions


Large folders (which contain data and outputs) are intentionally .gitignored:

sdf_data/
meshes/
pointclouds/
trained_model/
latent_codes/
latent_codes_new/
outputs/
outputs_batch/

Installation
1. Create a conda environment
conda create -n siren_sdf python=3.10
conda activate siren_sdf

2. Install dependencies
pip install -r requirements.txt

3. Install PyTorch with CUDA (if you have an NVIDIA GPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

Build SDF Dataset (from meshes)

Place your mesh files inside the meshes/ folder.

Generate SDF samples:

python make_sdf_dataset.py


This will create:

sdf_data/points.npy
sdf_data/sdf.npy

Train Deep-SIREN

Once SDF data is ready:

python train_deep_siren.py


This produces:

trained_model/deep_siren.pth
latent_codes/latents.npy

Reconstruct From Saved Latent

Decode the mesh corresponding to a specific latent code:

python infer_mesh.py


Mesh will be saved in outputs/.

Reconstruct From a Point Cloud (.ply)

Place your .ply file in pointclouds/.

Run:

python infer_from_ply_optimize_latent.py


This optimizes a new latent vector to match the input point cloud and reconstructs the mesh.

Batch Inference (multiple point clouds)

Put all .ply files inside pointclouds/ and run:

python infer_batch_from_ply.py


Results will be saved in:

outputs_batch/
latent_codes_new/

.

Acknowledgements

This work uses concepts from SIREN (Implicit Neural Representations with Periodic Activation Functions) by Sitzmann et al.
