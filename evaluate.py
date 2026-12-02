"""Generate images with a trained DDPM and compute FID / Inception Score with PyTorch-Ignite, following
https://pytorch-ignite.ai/blog/gan-evaluation-with-fid-and-is/ (images resized to 299x299 for InceptionV3).

    python evaluate.py --ckpt runs/ddpm64/last.pt                         # DDIM, 100 steps (fast)
    python evaluate.py --ckpt runs/ddpm64/last.pt --sampler ddpm          # full 1000-step ancestral DDPM

Outputs in runs/<run>/eval_<ckpt>_<sampler><steps>/:
    metrics.json        FID, IS (+ real-data references), sampler, timing
    generated_grid.png  64 generated images        real_grid.png   64 training images
    nearest_neighbors.png  generated images (top row) and their nearest training image in pixel space
    denoising.png       x_t along the reverse process (DDPM) for a few samples
    individual/         single generated images (--n_individual)
    gen/                generated images as uint8 chunks; sampling resumes from them if interrupted
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from ignite.engine import Engine
from ignite.metrics import FID, InceptionScore
from ignite.metrics.gan.utils import InceptionModel
from torchvision.utils import save_image

from diffusion import GaussianDiffusion
from unet import build_unet


def to_inception(x_uint8):
    """uint8 (B,3,H,W) -> float [0,1], 299x299 (as in the Ignite blog's `interpolate`)."""
    return F.interpolate(x_uint8.float() / 255, size=(299, 299), mode="bilinear", align_corners=False)


def to_uint8(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    args = argparse.Namespace(**ckpt["args"])
    model = build_unet(args)
    model.load_state_dict(ckpt["ema"])     # always evaluate the EMA weights
    return model.to(device).eval(), args, ckpt["step"]


def generate(model, diffusion, args, a, out_dir, device):
    """Generate a.n_samples images in chunks of a.batch_size; finished chunks are kept on disk."""
    gen_dir = os.path.join(out_dir, "gen")
    os.makedirs(gen_dir, exist_ok=True)
    n_chunks = (a.n_samples + a.batch_size - 1) // a.batch_size
    t0 = time.time()
    for c in range(n_chunks):
        path = os.path.join(gen_dir, f"chunk_{c:04d}.npy")
        if os.path.exists(path):
            continue
        bs = min(a.batch_size, a.n_samples - c * a.batch_size)
        g = torch.Generator(device=device).manual_seed(a.seed * 100003 + c)
        with torch.autocast(device.type, dtype=torch.float16, enabled=a.amp):
            x = diffusion.sample(model, (bs, 3, args.img_size, args.img_size), a.sampler, a.steps, generator=g)
        np.save(path + ".tmp.npy", to_uint8(x).cpu().numpy())
        os.replace(path + ".tmp.npy", path)
        done = min((c + 1) * a.batch_size, a.n_samples)
        print(f"generated {done}/{a.n_samples} | {(time.time() - t0) / 60:.1f} min", flush=True)
    return np.concatenate([np.load(p) for p in sorted(glob.glob(os.path.join(gen_dir, "chunk_*.npy")))])[:a.n_samples]


def fid_is(fake, real, device, batch_size, real_is=False):
    """Ignite metrics on uint8 (N,3,H,W) arrays:
      fid        Ignite's default FID (as in the blog): InceptionV3 1000-class softmax outputs as features.
                 Values are much smaller than literature FIDs and only comparable to other Ignite-default FIDs.
      fid_pool3  FID on 2048-d pool3 features (the usual definition; torchvision InceptionV3 weights, so
                 close to but not identical with pytorch-fid / clean-fid numbers).
      is, is_real Inception Score of fake [and real] images."""
    n = min(len(fake), len(real))
    batches = [(fake[i:i + batch_size], real[i:i + batch_size]) for i in range(0, n, batch_size)]

    def step(engine, batch):
        f, r = batch
        return to_inception(torch.from_numpy(f).to(device)), to_inception(torch.from_numpy(r).to(device))

    ev = Engine(step)
    FID(device=device).attach(ev, "fid")
    FID(num_features=2048, feature_extractor=InceptionModel(return_features=True, device=device),
        device=device).attach(ev, "fid_pool3")
    InceptionScore(device=device, output_transform=lambda x: x[0]).attach(ev, "is")
    if real_is:
        InceptionScore(device=device, output_transform=lambda x: x[1]).attach(ev, "is_real")
    ev.run(batches, max_epochs=1)
    return {k: float(v) for k, v in ev.state.metrics.items()}


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", default=None, help="preprocessed .npy (default: the one used for training)")
    p.add_argument("--sampler", choices=["ddim", "ddpm"], default="ddim")
    p.add_argument("--steps", type=int, default=100, help="DDIM steps (ignored for ddpm, which uses all T)")
    p.add_argument("--n_samples", type=int, default=5179, help="generated images (default: size of the dataset)")
    p.add_argument("--batch_size", type=int, default=256, help="sampling batch size")
    p.add_argument("--fid_batch_size", type=int, default=100)
    p.add_argument("--real_is", action="store_true", help="also report IS of real images (reference)")
    p.add_argument("--real_baseline", action="store_true",
                   help="also report FID between two random halves of the real data (a floor for small datasets)")
    p.add_argument("--n_individual", type=int, default=16)
    p.add_argument("--amp", action="store_true", help="fp16 sampling (faster on tensor-core GPUs)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, args, step = load_model(a.ckpt, device)
    diffusion = GaussianDiffusion(args.T, args.schedule, device)
    if a.sampler == "ddpm":
        a.steps = args.T
    tag = f"{os.path.splitext(os.path.basename(a.ckpt))[0]}_{a.sampler}{a.steps}"
    out_dir = os.path.join(os.path.dirname(a.ckpt), f"eval_{tag}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"{a.ckpt} (step {step}) | {a.sampler} {a.steps} steps | {a.n_samples} samples -> {out_dir}")

    t0 = time.time()
    fake = generate(model, diffusion, args, a, out_dir, device)
    t_gen = time.time() - t0

    real = np.load(a.data or args.data).transpose(0, 3, 1, 2)            # uint8 (N,3,H,W)
    rng = np.random.default_rng(a.seed)
    real = real[rng.permutation(len(real))]
    n = min(len(fake), len(real))
    print(f"computing FID / IS on {n} generated vs {n} real images ...")
    m = fid_is(fake[:n], real[:n], device, a.fid_batch_size, a.real_is)
    results = {"ckpt": a.ckpt, "step": step, "sampler": a.sampler, "sampling_steps": a.steps,
               "n_generated": int(len(fake)), "n_real": int(n), "FID": m["fid"], "FID_pool3": m["fid_pool3"], "IS": m["is"],
               "sampling_minutes": round(t_gen / 60, 2)}
    if a.real_is:
        results["IS_real"] = m["is_real"]
    if a.real_baseline:
        h = len(real) // 2
        base = fid_is(real[:h], real[h:2 * h], device, a.fid_batch_size)
        results["FID_real_half_vs_half"] = base["fid"]
        results["FID_pool3_real_half_vs_half"] = base["fid_pool3"]
        results["note"] = "FID_real_half_vs_half uses N/2 images per side, so it is a rough floor, not exact."
    print(json.dumps(results, indent=2))
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    # ---- figures for the report ----
    save_image(torch.from_numpy(fake[:64]).float() / 255, os.path.join(out_dir, "generated_grid.png"), nrow=8)
    save_image(torch.from_numpy(real[:64]).float() / 255, os.path.join(out_dir, "real_grid.png"), nrow=8)
    if a.n_individual:
        ind = os.path.join(out_dir, "individual")
        os.makedirs(ind, exist_ok=True)
        for i in range(min(a.n_individual, len(fake))):
            save_image(torch.from_numpy(fake[i]).float() / 255, os.path.join(ind, f"{i:04d}.png"))

    # memorization check: nearest training image (L2 in pixel space) for 8 generated images
    q = torch.from_numpy(fake[:8]).float().flatten(1).to(device)
    db = torch.from_numpy(real).float().flatten(1).to(device)
    nn_idx = torch.cdist(q, db).argmin(1).cpu().numpy()
    save_image(torch.from_numpy(np.concatenate([fake[:8], real[nn_idx]])).float() / 255,
               os.path.join(out_dir, "nearest_neighbors.png"), nrow=8)

    # reverse-process visualization: x_t at a few timesteps for 6 samples (full DDPM chain)
    record = [999, 800, 600, 400, 300, 200, 100, 50, 0]
    record = [min(t, args.T - 1) for t in record]
    g = torch.Generator(device=device).manual_seed(7)
    _, traj = diffusion.ddpm_sample(model, (6, 3, args.img_size, args.img_size), generator=g, record=record)
    rows = torch.stack([traj[t] for t in record], 1).flatten(0, 1)          # (6*len(record), 3, H, W)
    save_image(rows, os.path.join(out_dir, "denoising.png"), nrow=len(record), normalize=True, value_range=(-1, 1))
    with open(os.path.join(out_dir, "denoising_timesteps.json"), "w") as f:
        json.dump({"columns_t": record}, f)
    print(f"saved metrics and figures to {out_dir} ({(time.time() - t0) / 60:.1f} min total)")


if __name__ == "__main__":
    main()
