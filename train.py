"""Train a DDPM on the preprocessed histopathology array.

    python train.py --data data/histo_64.npy --out runs/ddpm64 --steps 60000
    python train.py --resume runs/ddpm64/last.pt            # continue (optionally with a larger --steps)

Writes to --out:
    args.json        hyperparameters (+ parameter count)
    losses.csv       step, loss (per step mean), loss_ema, lr, img/s, elapsed minutes
    samples/         DDIM-100 sample grids from the EMA model every --sample_every steps
    last.pt          latest checkpoint (model, EMA, optimizer, step) -- written every --ckpt_every steps
    step_XXXXXX.pt   milestone checkpoints (EMA weights only, small) every --keep_every steps
"""
import argparse
import copy
import csv
import json
import math
import os
import time

import numpy as np
import torch
from torchvision.utils import save_image

from diffusion import GaussianDiffusion
from unet import build_unet


def get_args(argv=None):
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data", default="data/histo_64.npy")
    p.add_argument("--out", default="runs/ddpm64")
    p.add_argument("--resume", default=None, help="checkpoint to continue from (its args are reused)")
    # model
    p.add_argument("--ch", type=int, default=64)
    p.add_argument("--ch_mult", type=int, nargs="+", default=[1, 2, 2, 4])
    p.add_argument("--num_res_blocks", type=int, default=2)
    p.add_argument("--attn_res", type=int, nargs="*", default=[16])
    p.add_argument("--dropout", type=float, default=0.1)
    # diffusion
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--schedule", choices=["linear", "cosine"], default="linear")
    # optimization
    p.add_argument("--steps", type=int, default=None, help="total training steps (default 60000, or the checkpoint's)")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--ema_decay", type=float, default=0.9999)
    p.add_argument("--augment", choices=["none", "flip", "dihedral"], default="dihedral",
                   help="dihedral = random flips + 90-degree rotations (tissue has no canonical orientation)")
    p.add_argument("--amp", choices=["auto", "on", "off"], default="auto",
                   help="fp16 mixed precision; auto = on for GPUs with tensor cores (compute capability >= 7)")
    p.add_argument("--max_hours", type=float, default=None, help="stop (and checkpoint) after this wall time")
    # logging
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--sample_every", type=int, default=5000)
    p.add_argument("--ckpt_every", type=int, default=2000)
    p.add_argument("--keep_every", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def augment(x, mode):
    if mode == "none":
        return x
    b = x.shape[0]
    flip = torch.rand(b, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    if mode == "dihedral":
        k = torch.randint(0, 4, (b,), device=x.device)
        x = torch.stack([torch.rot90(xi, int(ki), dims=(1, 2)) for xi, ki in zip(x, k.tolist())])
    return x


@torch.no_grad()
def ema_update(ema, model, decay):
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.lerp_(pm, 1 - decay)
    for be, bm in zip(ema.buffers(), model.buffers()):
        be.copy_(bm)


def main():
    args = get_args()
    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        new_steps, new_hours = args.steps, args.max_hours
        args = argparse.Namespace(**{**ckpt["args"], "resume": args.resume})
        args.steps = new_steps or args.steps      # pass --steps to extend training
        args.max_hours = new_hours
    args.steps = args.steps or 60000
    os.makedirs(os.path.join(args.out, "samples"), exist_ok=True)
    torch.manual_seed(args.seed + (ckpt["step"] if ckpt else 0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_amp = device.type == "cuda" and (
        args.amp == "on" or (args.amp == "auto" and torch.cuda.get_device_capability()[0] >= 7))

    # whole dataset lives on the GPU (5179 x 64 x 64 x 3 uint8 = 64 MB)
    arr = np.load(args.data)
    data = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(device)   # uint8 (N, 3, H, W)
    args.img_size = arr.shape[1]
    n = len(data)

    model = build_unet(args).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = (torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler(enabled=use_amp))
    diffusion = GaussianDiffusion(args.T, args.schedule, device)
    args.n_params = sum(p.numel() for p in model.parameters())
    args.n_images = n
    step = 0
    if ckpt:
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        opt.load_state_dict(ckpt["opt"])
        scaler.load_state_dict(ckpt["scaler"])
        step = ckpt["step"]
        print(f"resumed from {args.resume} at step {step}")
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"{n} images {tuple(data.shape[1:])} | UNet {args.n_params / 1e6:.2f}M params | {gpu} | amp={use_amp}")

    log_path = os.path.join(args.out, "losses.csv")
    kept = []
    if ckpt and os.path.exists(log_path):   # keep only rows up to the checkpoint step
        with open(log_path) as f:
            kept = [r for r in list(csv.reader(f))[1:] if r and int(r[0]) <= step]
    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "loss", "loss_ema", "lr", "img_per_s", "minutes"])
        w.writerows(kept)
    elapsed0 = ckpt.get("elapsed", 0.0) if ckpt else 0.0
    t0, t_log = time.time(), time.time()
    loss_ema = float(kept[-1][2]) if kept else None
    acc, acc_n = 0.0, 0
    fixed_noise_seed = 1234

    def save(path, full=True):
        state = {"ema": ema.state_dict(), "args": vars(args), "step": step,
                 "elapsed": elapsed0 + time.time() - t0}
        if full:
            state.update(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict())
        torch.save(state, path + ".tmp")
        os.replace(path + ".tmp", path)

    model.train()
    while step < args.steps:
        idx = torch.randint(0, n, (args.batch_size,), device=device)
        x0 = augment(data[idx].float().div_(127.5).sub_(1), args.augment)
        lr = args.lr * min(1.0, (step + 1) / args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            loss = diffusion.loss(model, x0)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(opt)
        scaler.update()
        # EMA warmup (as in many DDPM codebases) so early samples are not dominated by the init
        ema_update(ema, model, min(args.ema_decay, (1 + step) / (10 + step)))
        step += 1

        acc += loss.detach()
        acc_n += 1
        if step % args.log_every == 0:
            mean_loss = float(acc) / acc_n
            if not math.isfinite(mean_loss):
                raise RuntimeError(f"loss is {mean_loss} at step {step}")
            loss_ema = mean_loss if loss_ema is None else 0.9 * loss_ema + 0.1 * mean_loss
            now = time.time()
            ips = acc_n * args.batch_size / (now - t_log)
            minutes = (elapsed0 + now - t0) / 60
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([step, f"{mean_loss:.6f}", f"{loss_ema:.6f}", f"{lr:.3e}", f"{ips:.1f}", f"{minutes:.2f}"])
            if step % (args.log_every * 10) == 0:
                eta = (args.steps - step) * args.batch_size / max(ips, 1e-9) / 60
                print(f"step {step:6d}/{args.steps} | loss {mean_loss:.4f} (ema {loss_ema:.4f}) | "
                      f"{ips:.0f} img/s | {minutes:.1f} min | ETA {eta:.0f} min", flush=True)
            acc, acc_n, t_log = 0.0, 0, now

        if step % args.sample_every == 0 or step == args.steps:
            g = torch.Generator(device=device).manual_seed(fixed_noise_seed)   # same noise every time
            imgs = diffusion.sample(ema, (64, 3, args.img_size, args.img_size), "ddim", 100, generator=g)
            save_image(imgs, os.path.join(args.out, "samples", f"step_{step:06d}.png"),
                       nrow=8, normalize=True, value_range=(-1, 1))
        if step % args.ckpt_every == 0 or step == args.steps:
            save(os.path.join(args.out, "last.pt"))
        if step % args.keep_every == 0:
            save(os.path.join(args.out, f"step_{step:06d}.pt"), full=False)
        if args.max_hours and (elapsed0 + time.time() - t0) / 3600 > args.max_hours:
            save(os.path.join(args.out, "last.pt"))
            print(f"--max_hours reached at step {step}; resume with --resume {args.out}/last.pt")
            break

    from plot_losses import plot
    plot(args.out)
    print(f"done: step {step}, {(elapsed0 + time.time() - t0) / 60:.1f} min. Checkpoint: {args.out}/last.pt")


if __name__ == "__main__":
    main()
