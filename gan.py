"""
OFFICIAL GAN

Small DCGAN on MNIST (32x32) with three discriminator objectives:
Use from the command line:
    python gan.py --config config.yaml --run hinge_r1 --seed 0
"""
import argparse, copy, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torchvision.utils import save_image

from metrics import load_mnist, load_featnet, features_and_preds, evaluate


# NETWORKS
class Generator(nn.Module):
    def __init__(self, z_dim=64, ch=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(z_dim, ch * 4, 4, 1, 0, bias=False), nn.BatchNorm2d(ch * 4), nn.ReLU(True),
            nn.ConvTranspose2d(ch * 4, ch * 2, 4, 2, 1, bias=False), nn.BatchNorm2d(ch * 2), nn.ReLU(True),
            nn.ConvTranspose2d(ch * 2, ch, 4, 2, 1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(True),
            nn.ConvTranspose2d(ch, 1, 4, 2, 1), nn.Tanh())

    def forward(self, z):
        return self.net(z[:, :, None, None])


class Discriminator(nn.Module):
    def __init__(self, ch=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, ch, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(ch, ch * 2, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(ch * 2, ch * 4, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(ch * 4, 1, 4, 1, 0))

    def forward(self, x):
        return self.net(x).view(-1)


def dcgan_init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02); nn.init.zeros_(m.bias)


# LOSSES
def d_loss_fn(kind, real_logits, fake_logits):
    if kind == "ns":     
        return F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean()
    if kind == "hinge":  
        return F.relu(1 - real_logits).mean() + F.relu(1 + fake_logits).mean()
    raise ValueError(kind)


def g_loss_fn(kind, fake_logits):
    if kind == "ns":    
        return F.softplus(-fake_logits).mean()
    if kind == "hinge":
        return -fake_logits.mean()
    raise ValueError(kind)


def real_grad_sq_norm(D, x_real, create_graph):
    x = x_real.detach().requires_grad_(True)
    out = D(x)
    (g,) = torch.autograd.grad(out.sum(), x, create_graph=create_graph, retain_graph=True)
    return g.pow(2).flatten(1).sum(1), out


# CONFIG AND TRAINING
def load_config(path, run, seed=None, **overrides):
    with open(path) as f:
        c = yaml.safe_load(f)
    cfg = copy.deepcopy(c["defaults"])
    cfg.update(c["runs"][run])
    cfg["run"] = run
    if seed is not None:
        cfg["seed"] = seed
    cfg.update(overrides)
    cfg["out_dir"] = os.path.join(cfg["out_root"], f"{run}_s{cfg['seed']}")
    return cfg

def train(cfg, verbose=True):
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    torch.set_num_threads(cfg.get("threads", 1))
    os.makedirs(os.path.join(cfg["out_dir"], "samples"), exist_ok=True)
    with open(os.path.join(cfg["out_dir"], "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    x_train, _ = load_mnist(cfg["data"], "train")
    x_test, _ = load_mnist(cfg["data"], "test")
    featnet = load_featnet(cfg["featnet"])
    real_feats, _ = features_and_preds(featnet, x_test[: cfg["n_eval"]])

    G, D = Generator(cfg["z_dim"], cfg["g_ch"]), Discriminator(cfg["d_ch"])
    if cfg.get("init", "default") == "dcgan":
        G.apply(dcgan_init); D.apply(dcgan_init)
    opt_g = torch.optim.Adam(G.parameters(), cfg["lr_g"], betas=tuple(cfg["betas"]))
    opt_d = torch.optim.Adam(D.parameters(), cfg["lr_d"], betas=tuple(cfg["betas"]))

    gen = torch.Generator().manual_seed(1234)            
    z_fixed = torch.randn(64, cfg["z_dim"], generator=gen)
    z_eval = torch.randn(cfg["n_eval"], cfg["z_dim"], generator=gen)

    B, gamma, every = cfg["batch"], cfg["r1_gamma"], cfg["r1_every"]
    hist = dict(iters=[], epochs=[])
    acc, it, t0 = {}, 0, time.time()

    def log_eval(epoch):
        G.eval()
        with torch.no_grad():
            fake = torch.cat([G(z_eval[i:i + 500]) for i in range(0, len(z_eval), 500)])
            save_image(G(z_fixed) * 0.5 + 0.5, os.path.join(cfg["out_dir"], "samples", f"ep{epoch:03d}.png"), nrow=8, padding=1)
        G.train()
        m = evaluate(featnet, real_feats, fake)
        m.update(epoch=epoch, it=it, time=time.time() - t0)
        hist["epochs"].append(m)
        if verbose:
            print(f"[{cfg['run']} s{cfg['seed']}] ep {epoch:3d} it {it:6d} | FD {m['fd']:7.1f} "
                  f"P {m['precision']:.3f} R {m['recall']:.3f} modes {m['modes']} | {m['time']:.0f}s", flush=True)

    log_eval(0)
    for epoch in range(1, cfg["epochs"] + 1):
        perm = torch.randperm(len(x_train))
        for b in range(cfg["iters_per_epoch"]):
            idx = perm[(b * B) % len(perm):(b * B) % len(perm) + B]
            x_real = x_train[idx]
            if len(x_real) < B:
                continue

            # DISCRIM STEP
            z = torch.randn(B, cfg["z_dim"])
            with torch.no_grad():
                x_fake = G(z)
            do_r1 = gamma > 0 and it % every == 0
            gsq, real_logits = real_grad_sq_norm(D, x_real, create_graph=do_r1)
            fake_logits = D(x_fake)
            loss_d = d_loss_fn(cfg["loss"], real_logits, fake_logits)
            total_d = loss_d + (gamma / 2) * gsq.mean() * every if do_r1 else loss_d   # lazy R1, scaled
            opt_d.zero_grad(set_to_none=True); total_d.backward(); opt_d.step()

            # GEN STEP
            z = torch.randn(B, cfg["z_dim"])
            fake_logits_g = D(G(z))
            loss_g = g_loss_fn(cfg["loss"], fake_logits_g)
            opt_g.zero_grad(set_to_none=True); loss_g.backward(); opt_g.step()

            # LOG
            rec = dict(d_loss=loss_d.item(), g_loss=loss_g.item(),
                       d_real=real_logits.mean().item(), d_fake=fake_logits.mean().item(),
                       grad_norm_real=gsq.detach().sqrt().mean().item())
            for k, v in rec.items():
                acc.setdefault(k, []).append(v)
            it += 1
            if it % cfg["log_every"] == 0:
                hist["iters"].append(dict(it=it, **{k: float(np.mean(v)) for k, v in acc.items()}))
                acc = {}
        log_eval(epoch)

    with open(os.path.join(cfg["out_dir"], "history.json"), "w") as f:
        json.dump(hist, f)
    torch.save(G.state_dict(), os.path.join(cfg["out_dir"], "G.pt"))
    return hist


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int)
    a = ap.parse_args()
    over = {"epochs": a.epochs} if a.epochs else {}
    train(load_config(a.config, a.run, a.seed, **over))
