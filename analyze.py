
"""
ANALYSIS SCRIPT
"""


import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

RUNS = ["ns", "hinge", "hinge_r1", "ns_r1"]
LABEL = {"ns": "Vanilla NS", "hinge": "Hinge", "hinge_r1": "Hinge + R1", "ns_r1": "NS + R1"}
COLOR = {"ns": "#257de0", "hinge": "#f47230", "hinge_r1": "#00b894", "ns_r1": "#f2a600"}  #fixed order
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
OUT = "figures"
REAL_FD_FLOOR = None  

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "figure.dpi": 130, "savefig.bbox": "tight"})


SUFFIX = "" 


def load(suffix=""):
    H = {}
    for run in RUNS:
        for p in sorted(glob.glob(f"runs/{run}{suffix}_s[0-9]/history.json")):
            H.setdefault(run, []).append(json.load(open(p)))
    return H


def REGIME():
    return "stress: DCGAN init" if SUFFIX else "standard: default init"


def epoch_matrix(hs, key):
    return np.array([[e[key] for e in h["epochs"]] for h in hs], float)


def iter_matrix(hs, key):
    n = min(len(h["iters"]) for h in hs)
    return np.array([[r[key] for r in h["iters"][:n]] for h in hs], float), \
        np.array([r["it"] for r in hs[0]["iters"][:n]])


def smooth(y, k=4):
    return np.convolve(np.pad(y, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, "valid")


# ---------------------------------------------------------------- plots ----
def plot_metrics(H):
    keys = [("fd", "Fréchet distance (classifier features) ↓", True),
            ("precision", "Precision (sample quality) ↑", False),
            ("recall", "Recall (diversity) ↑", False),
            ("modes", "Digit classes produced (of 10) ↑", False)]
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.8))
    for ax, (k, title, logy) in zip(axs, keys):
        for run, hs in H.items():
            M = epoch_matrix(hs, k)[:, 1:]          
            ep = np.arange(1, M.shape[1] + 1)
            mu, sd = M.mean(0), M.std(0)
            ax.plot(ep, mu, color=COLOR[run], label=LABEL[run])
            ax.fill_between(ep, mu - sd, mu + sd, color=COLOR[run], alpha=0.15, lw=0)
            for row in M:                            
                ax.plot(ep, row, color=COLOR[run], lw=0.6, alpha=0.35)
        if k == "fd" and REAL_FD_FLOOR:
            ax.axhline(REAL_FD_FLOOR, color=INK2, lw=1, ls="--")
            ax.text(ep[-1], REAL_FD_FLOOR * 1.1, "real vs real", color=INK2, ha="right", va="bottom", fontsize=8)
        if logy:
            ax.set_yscale("log")
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("epoch (300 iterations each)")
    axs[0].legend(loc="upper right")
    fig.suptitle(f"[{REGIME()}] Metrics vs epoch — mean ± 1 std over 3 seeds (thin lines = individual seeds)", x=0.01, ha="left", color=INK)
    fig.savefig(f"{OUT}/metrics_vs_epoch{SUFFIX}.png"); plt.close(fig)


def plot_losses(H, seed_idx=0):
    keys = [("d_loss", "Discriminator loss"), ("g_loss", "Generator loss"),
            ("gap", "D(real) − D(fake)  (how sure D is)"), ("grad_norm_real", "‖∇ₓD(x_real)‖  (what R1 penalises)")]
    fig, axs = plt.subplots(len(H), 4, figsize=(17, 2.6 * len(H)), sharex=True, squeeze=False)
    for i, (run, hs) in enumerate(H.items()):
        h = hs[seed_idx]
        it = np.array([r["it"] for r in h["iters"]])
        for j, (k, title) in enumerate(keys):
            ax = axs[i, j]
            y = np.array([r["d_real"] - r["d_fake"] if k == "gap" else r[k] for r in h["iters"]])
            ax.plot(it, y, color=COLOR[run], lw=0.8, alpha=0.35)
            ax.plot(it, smooth(y), color=COLOR[run], lw=1.8)
            if k == "grad_norm_real":
                ax.set_yscale("log")
            if i == 0:
                ax.set_title(title, color=INK, fontsize=10, loc="left")
            if j == 0:
                ax.set_ylabel(LABEL[run], color=INK, fontsize=10)
            if i == len(H) - 1:
                ax.set_xlabel("iteration")
    fig.suptitle(f"[{REGIME()}] Training curves, seed {seed_idx} (faint = raw 25-iter averages, bold = smoothed)", x=0.01, ha="left", color=INK)
    fig.savefig(f"{OUT}/loss_curves_seed{seed_idx}{SUFFIX}.png"); plt.close(fig)


def plot_gradnorm_all_seeds(H):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for run, hs in H.items():
        M, it = iter_matrix(hs, "grad_norm_real")
        for s, row in enumerate(M):
            ax.plot(it, smooth(row, 8), color=COLOR[run], lw=1.4, alpha=0.9,
                    label=LABEL[run] if s == 0 else None)
    ax.set_yscale("log"); ax.set_xlabel("iteration")
    ax.set_title(f"[{REGIME()}] Discriminator gradient norm on real images, all seeds", loc="left", color=INK, fontsize=10)
    ax.legend(ncol=4, loc="upper left")
    fig.savefig(f"{OUT}/grad_norm_all_seeds{SUFFIX}.png"); plt.close(fig)


def sample_progression(H, seed=0, epochs=(1, 2, 4, 8, 12, 16, 20)):
    rows = []
    for run in H:
        tiles = []
        for e in epochs:
            p = f"runs/{run}{SUFFIX}_s{seed}/samples/ep{e:03d}.png"
            if not os.path.exists(p):
                continue
            im = Image.open(p).convert("L")
            cell = (im.width - 1) // 8
            tiles.append(np.asarray(im.crop((0, 0, 4 * cell + 1, 4 * cell + 1))))
        rows.append((run, tiles))
    n = max(len(t) for _, t in rows)
    fig, axs = plt.subplots(len(rows), n, figsize=(1.7 * n, 1.85 * len(rows)), squeeze=False)
    for i, (run, tiles) in enumerate(rows):
        for j in range(n):
            ax = axs[i, j]; ax.axis("off")
            if j < len(tiles):
                ax.imshow(tiles[j], cmap="gray", vmin=0, vmax=255)
            if i == 0:
                ax.set_title(f"epoch {epochs[j]}", fontsize=9, color=INK)
        axs[i, 0].text(-0.08, 0.5, LABEL[run], transform=axs[i, 0].transAxes, ha="right", va="center", fontsize=10, color=INK)
    fig.suptitle(f"[{REGIME()}] Samples over training (seed {seed}, same fixed noise in every panel)", x=0.01, ha="left", color=INK)
    fig.savefig(f"{OUT}/samples_over_training_seed{seed}{SUFFIX}.png"); plt.close(fig)


def final_grids(H, epoch=20):
    seeds = max(len(v) for v in H.values())
    fig, axs = plt.subplots(len(H), seeds, figsize=(3.2 * seeds, 3.35 * len(H)), squeeze=False)
    for i, run in enumerate(H):
        for s in range(seeds):
            ax = axs[i, s]; ax.axis("off")
            p = f"runs/{run}{SUFFIX}_s{s}/samples/ep{epoch:03d}.png"
            if os.path.exists(p):
                ax.imshow(Image.open(p).convert("L"), cmap="gray")
            if i == 0:
                ax.set_title(f"seed {s}", fontsize=10, color=INK)
        axs[i, 0].text(-0.04, 0.5, LABEL[run], transform=axs[i, 0].transAxes, ha="right", va="center", fontsize=10, color=INK)
    fig.suptitle(f"[{REGIME()}] Final samples (epoch {epoch}), every seed", x=0.01, ha="left", color=INK)
    fig.savefig(f"{OUT}/final_grids_all_seeds{SUFFIX}.png"); plt.close(fig)


# SUMMARY 

def summary(H, last=5):
    rows = []
    for run, hs in H.items():
        fd, P, R, modes = (epoch_matrix(hs, k) for k in ("fd", "precision", "recall", "modes"))
        g, _ = iter_matrix(hs, "grad_norm_real")
        tail = slice(-last, None)
        # "jitter": how much FD jumps between consecutive epochs late in training (per seed, then averaged)
        jitter = np.abs(np.diff(np.log(fd[:, -last - 1:]), axis=1)).mean(1)
        rows.append(dict(
            run=LABEL[run], n_seeds=len(hs),
            fd_final=(fd[:, -1].mean(), fd[:, -1].std()),
            fd_best=(fd[:, 1:].min(1).mean(), fd[:, 1:].min(1).std()),
            precision=(P[:, -1].mean(), P[:, -1].std()),
            recall=(R[:, -1].mean(), R[:, -1].std()),
            modes=(modes[:, -1].mean(), modes[:, -1].std()),
            fd_jitter=(jitter.mean(), jitter.std()),
            collapsed_epochs=((modes[:, 1:] <= 5).sum(1).mean(), (modes[:, 1:] <= 5).sum(1).std()),
            fd_ep8=(fd[:, 8].mean(), fd[:, 8].std()),
            gradnorm_late=(g[:, -40:].mean(1).mean(), g[:, -40:].mean(1).std())))
    cols = ["fd_final", "fd_best", "precision", "recall", "modes", "collapsed_epochs", "fd_ep8", "fd_jitter", "gradnorm_late"]
    with open(f"{OUT}/summary{SUFFIX}.csv", "w") as f:
        f.write("run,n_seeds," + ",".join(f"{c}_mean,{c}_std" for c in cols) + "\n")
        for r in rows:
            f.write(f"{r['run']},{r['n_seeds']}," + ",".join(f"{r[c][0]:.4f},{r[c][1]:.4f}" for c in cols) + "\n")
    fmt = dict(fd_final="{:.1f} ± {:.1f}", fd_best="{:.1f} ± {:.1f}", precision="{:.3f} ± {:.3f}",
               recall="{:.3f} ± {:.3f}", modes="{:.1f} ± {:.1f}", collapsed_epochs="{:.1f} ± {:.1f}", fd_ep8="{:.0f} ± {:.0f}", fd_jitter="{:.3f} ± {:.3f}", gradnorm_late="{:.2f} ± {:.2f}")
    md = "| Objective | FD final ↓ | FD best ↓ | Precision ↑ | Recall ↑ | Classes ↑ | Collapsed epochs ↓ | FD @ ep 8 ↓ | FD jitter ↓ | ‖∇D‖ late |\n|---|---|---|---|---|---|---|---|---|---|\n"
    for r in rows:
        md += f"| {r['run']} | " + " | ".join(fmt[c].format(*r[c]) for c in cols) + " |\n"
    open(f"{OUT}/summary{SUFFIX}.md", "w").write(md)
    print(md)
    return rows


def main(suffix=""):
    global REAL_FD_FLOOR, SUFFIX
    SUFFIX = suffix
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists("real_floor.json"):
        REAL_FD_FLOOR = json.load(open("real_floor.json"))["fd"]
    H = load(suffix)
    if not H:
        return None
    plot_metrics(H); plot_losses(H, 0); plot_gradnorm_all_seeds(H)
    sample_progression(H, 0); final_grids(H)
    return summary(H)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    for sfx in ["", "_stress"]:
        print(f"== regime: {sfx or 'standard'} ==")
        main(sfx)
