import os
import numpy as np
import torch
from torch import nn
from deep_siren_model import DeepSiren
from tqdm import tqdm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)

# ------------------------------------------------------------------
# Create output folders if they don't exist
# ------------------------------------------------------------------
os.makedirs("latent_codes", exist_ok=True)
os.makedirs("trained_model", exist_ok=True)

# ------------------------------------------------------------------
# Load SDF dataset
#   points.npy: (num_meshes, N, 3)
#   sdf.npy   : (num_meshes, N, 1)  or (num_meshes, N)
# ------------------------------------------------------------------
points = np.load("sdf_data/points.npy")   # (M, N, 3)
sdf = np.load("sdf_data/sdf.npy")         # (M, N) or (M, N, 1)

if sdf.ndim == 2:
    sdf = sdf[..., None]                 # -> (M, N, 1)

num_meshes = points.shape[0]
N = points.shape[1]

print(f"Loaded {num_meshes} meshes, {N} samples each")

# to torch
points = torch.tensor(points, dtype=torch.float32, device=DEVICE)
sdf = torch.tensor(sdf, dtype=torch.float32, device=DEVICE)

# ------------------------------------------------------------------
# Hyperparameters (tuned for MX250)
# ------------------------------------------------------------------
LATENT_DIM = 384      # more capacity per shape
EPOCHS = 10000         # more training steps for better detail
BATCH = 3072          # fits MX250, good batch size
LR = 1e-4
L2_reg = 5e-4         # stronger regularization on latent codes

# ------------------------------------------------------------------
# Model + latent codes
# ------------------------------------------------------------------
model = DeepSiren(
    latent_dim=LATENT_DIM,
    hidden_dim=256,
    hidden_layers=4
).to(DEVICE)

# Latent codes: one per mesh
latent_codes = nn.Parameter(torch.empty(num_meshes, LATENT_DIM, device=DEVICE))
nn.init.normal_(latent_codes, mean=0.0, std=0.1)

optimizer = torch.optim.Adam(
    list(model.parameters()) + [latent_codes],
    lr=LR
)

print("Starting training...")
pbar = tqdm(range(EPOCHS))
for step in pbar:
    # pick random mesh id
    mesh_id = torch.randint(0, num_meshes, (1,)).item()

    pts = points[mesh_id]     # (N, 3)
    sdf_gt = sdf[mesh_id]     # (N, 1)

    # random batch
    idx = torch.randint(0, N, (BATCH,), device=DEVICE)
    x = pts[idx]              # (B, 3)
    y = sdf_gt[idx]           # (B, 1)

    z = latent_codes[mesh_id]  # (LATENT_DIM,)

    # forward
    pred = model(z, x)        # (B, 1)

    # loss: SDF MSE + latent L2 regularization
    mse = ((pred - y) ** 2).mean()
    reg = L2_reg * torch.mean(z ** 2)
    loss = mse + reg

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 100 == 0:
        pbar.set_description(f"step {step} loss {loss.item():.4f}")

    if step % 500 == 0:
        print(f"{step} loss: {loss.item()} (mse={mse.item():.4f}, reg={reg.item():.4f})")

print("Training finished. Saving...")

# ------------------------------------------------------------------
# Save model + latent codes
# ------------------------------------------------------------------
torch.save(model.state_dict(), "trained_model/deep_siren.pth")

latents_np = latent_codes.detach().cpu().numpy()
np.save("latent_codes/latents.npy", latents_np)

print("Saved model to trained_model/deep_siren.pth")
print("Saved latent codes to latent_codes/latents.npy")
