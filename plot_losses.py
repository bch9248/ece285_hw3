"""Training-loss curve(s) from runs/<run>/losses.csv -> loss_curve.{png,pdf}.

    python plot_losses.py --run runs/ddpm64
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(run):
    with open(os.path.join(run, "losses.csv")) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    step = [int(r["step"]) for r in rows]
    loss = [float(r["loss"]) for r in rows]
    ema = [float(r["loss_ema"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.6))
    for ax, log in zip(axes, (False, True)):
        ax.plot(step, loss, lw=0.6, alpha=0.4, color="tab:blue", label="per-50-step mean")
        ax.plot(step, ema, lw=1.4, color="tab:blue", label="smoothed")
        ax.set_xlabel("training step")
        ax.set_ylabel(r"$\mathcal{L}_\mathrm{simple}$ (MSE on $\epsilon$)")
        ax.grid(alpha=0.3)
        if log:
            ax.set_yscale("log")
            ax.set_title("log scale", fontsize=9)
        else:
            ax.set_ylim(0, min(max(loss), 3 * sorted(loss)[len(loss) // 2]))
            ax.set_title("linear scale", fontsize=9)
            ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(run, f"loss_curve.{ext}"), dpi=200)
    plt.close(fig)
    print(f"saved {run}/loss_curve.png/.pdf")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    plot(p.parse_args().run)
