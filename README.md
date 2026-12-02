# HW3 — DDPM on Histopathology images (FID / IS with PyTorch-Ignite)

A denoising diffusion probabilistic model (Ho et al., 2020) implemented from scratch and trained on the
Histopathology class (5179 images, 256×256 PNG) of the Kaggle dataset
[`rushilprajapati/data-final`](https://www.kaggle.com/datasets/rushilprajapati/data-final), evaluated with
FID and Inception Score following the [Ignite blog](https://pytorch-ignite.ai/blog/gan-evaluation-with-fid-and-is/).

```
diffusion.py      forward process, L_simple loss, DDPM ancestral sampler (1000 steps), DDIM sampler (fast)
unet.py           U-Net eps-predictor: ResBlocks + timestep embedding, self-attention at 16x16 (17.2M params)
prepare_data.py   PNGs -> data/histo_64.npy (resize + center crop, done once)
train.py          training loop: EMA, warmup, grad clip, dihedral augmentation, losses.csv, sample grids, resume
plot_losses.py    loss_curve.{png,pdf}
evaluate.py       generate N images (resumable), Ignite FID + IS, report figures
scripts/run_all.sh                 download -> preprocess -> train -> evaluate
scripts/download_data.sh           Kaggle download, keeps only data/Histopathology
scripts/fetch_inception_weights.py pre-cache InceptionV3 for offline GPU nodes
report/main.tex                    2-page NeurIPS report template (fill in the XX numbers)
```

`data/histo_64.npy` (5179×64×64×3) is already built, so you can go straight to training.

## Run it
```bash
cd ~/private/ucsd/fa26/ece285/hw3/ddpm-histo
PY=~/vf_env_1080/bin/python          # has torch + ignite; any env with requirements.txt works
$PY scripts/fetch_inception_weights.py   # once, needs internet

# everything (train 60k steps, then evaluate); safe to re-run after a crash: it resumes
PY=$PY nohup bash scripts/run_all.sh > logs/run_all.log 2>&1 &
tail -f logs/run_all.log
```
With a deadline, cap training time: `MAX_HOURS=5 PY=$PY nohup bash scripts/run_all.sh ...` — training stops
and checkpoints at that time, then evaluation runs on that checkpoint. `DDPM_EVAL=1` also runs the slow
1000-step DDPM evaluation after the fast DDIM one.

Individual steps:
```bash
$PY train.py --data data/histo_64.npy --out runs/ddpm64 --steps 60000
$PY train.py --resume runs/ddpm64/last.pt --steps 80000          # continue / extend
$PY evaluate.py --ckpt runs/ddpm64/last.pt --sampler ddim --steps 100 --real_is --real_baseline
$PY evaluate.py --ckpt runs/ddpm64/last.pt --sampler ddpm --real_is           # 1000 steps, ~10x slower
$PY evaluate.py --ckpt runs/ddpm64/step_040000.pt                            # an earlier checkpoint
```

## Defaults (hyperparameter table for the report)
| | |
|---|---|
| Data | 5179 images, 64×64, scaled to [-1, 1]; random flips + 90° rotations |
| Diffusion | T = 1000, linear β 1e-4 → 0.02, ε-prediction, L_simple (MSE) |
| U-Net | base 64 ch, mults (1,2,2,4), 2 ResBlocks/level, attention at 16×16, dropout 0.1, GroupNorm, SiLU; 17.2M params |
| Optimizer | Adam, lr 2e-4, 1000-step linear warmup, batch 64, grad-clip 1.0, 60k steps |
| EMA | decay 0.9999 (with warmup); all samples/metrics use the EMA weights |
| Sampling | DDPM ancestral (1000 steps, σ² = β̃) or DDIM (100 steps, η = 0) |
| Mixed precision | fp16 autocast only on GPUs with tensor cores (off on a 1080 Ti) |

Everything is recorded in `runs/<run>/args.json`. Bigger model: `TRAIN_ARGS="--ch 96"` (38.7M params).

## Report checklist
| Requirement | File |
|---|---|
| 1) Hyperparameters | `runs/ddpm64/args.json` (table above) |
| 2) Training loss curve | `runs/ddpm64/loss_curve.pdf` |
| 3) IS and FID | `runs/ddpm64/eval_last_ddim100/metrics.json` (and `eval_last_ddpm1000/`) |
| 4) Generated examples | `eval_*/generated_grid.png`, `real_grid.png`, `denoising.png`, `samples/step_*.png` (progress) |
| Extra | `eval_*/nearest_neighbors.png`: generated vs closest training image (memorization check, small dataset) |

### Notes on the metrics
- **`FID`** is Ignite's default `FID()`, exactly as in the blog. Its features are InceptionV3's 1000-class
  **softmax outputs**, so values are tiny (~0.01–0.1) and not comparable with published FIDs.
  **`FID_pool3`** uses the usual 2048-d pool3 features (torchvision weights) and is on the familiar scale.
  Report both; say which is which.
- `--real_baseline` adds FID between two random halves of the real data, a floor for this small dataset.
- IS uses ImageNet classes, which say little about tissue images; `IS_real` gives the reference value.
- Real set = all 5179 training images; generated set = 5179 images.

## Timing (rough)
Training throughput is printed every 500 steps together with an ETA. Generated images are saved to
`eval_*/gen/` in chunks of 256 as they are made, so an interrupted evaluation resumes where it stopped.
On a CPU-only machine, set `OMP_NUM_THREADS=8`: this container reports 256 CPUs and PyTorch otherwise oversubscribes.
