"""Run once on a machine WITH internet so FID/IS also work on offline GPU nodes.
Caches the InceptionV3 weights Ignite's FID / InceptionScore use (in $TORCH_HOME, default ~/.cache/torch)."""
import torch
from ignite.metrics import FID, InceptionScore

FID(device="cpu")
InceptionScore(device="cpu")
print("InceptionV3 weights cached in", torch.hub.get_dir())
