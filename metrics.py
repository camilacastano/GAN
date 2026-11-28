import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg


# DATA
def load_mnist(path="data/mnist.npz", split="train"):
    d = np.load(path)
    x, y = (d["x"], d["y"]) if split == "train" else (d["xt"], d["yt"])
    x = torch.from_numpy(x).float().div(127.5).sub(1.0).unsqueeze(1)
    x = F.pad(x, (2, 2, 2, 2), value=-1.0)
    return x, torch.from_numpy(y.astype(np.int64))


# FEAT NETW
class FeatNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 16
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 8
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), # 4
            nn.Flatten(), nn.Linear(128 * 16, 128), nn.ReLU())
        self.head = nn.Linear(128, 10)

    def forward(self, x, feats=False):
        h = self.body(x)
        return h if feats else self.head(h)


def train_featnet(data_path="data/mnist.npz", out="featnet.pt", epochs=3, seed=0):
    torch.manual_seed(seed)
    x, y = load_mnist(data_path, "train")
    xt, yt = load_mnist(data_path, "test")
    net = FeatNet()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for ep in range(epochs):
        perm = torch.randperm(len(x))
        for i in range(0, len(x), 128):
            idx = perm[i:i + 128]
            loss = F.cross_entropy(net(x[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            acc = (net(xt).argmax(1) == yt).float().mean().item()
        print(f"featnet epoch {ep+1}: test acc {acc:.4f}")
    torch.save(net.state_dict(), out)
    return net


def load_featnet(path="featnet.pt"):
    net = FeatNet()
    net.load_state_dict(torch.load(path, map_location="cpu"))
    return net.eval()


# METRICS
@torch.no_grad()
def features_and_preds(net, x, bs=500):
    fs, ps = [], []
    for i in range(0, len(x), bs):
        h = net(x[i:i + bs], feats=True)
        fs.append(h); ps.append(net.head(h).argmax(1))
    return torch.cat(fs).numpy().astype(np.float64), torch.cat(ps).numpy()


def frechet_distance(f1, f2):
    mu1, mu2 = f1.mean(0), f2.mean(0)
    eps = 1e-6 * np.eye(f1.shape[1])  
    s1, s2 = np.cov(f1, rowvar=False) + eps, np.cov(f2, rowvar=False) + eps
    covmean = linalg.sqrtm(s1 @ s2)
    covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def _knn_radii(f, k):
    d = torch.cdist(f, f)
    return d.kthvalue(k + 1, dim=1).values 


def precision_recall(real, fake, k=3):
    r, g = torch.from_numpy(real).float(), torch.from_numpy(fake).float()
    rr, rg = _knn_radii(r, k), _knn_radii(g, k)
    d = torch.cdist(g, r)                                   
    precision = (d <= rr[None, :]).any(1).float().mean().item()
    recall = (d.T <= rg[None, :]).any(1).float().mean().item()
    return precision, recall


def evaluate(net, real_feats, fake_imgs):
    ff, preds = features_and_preds(net, fake_imgs)
    fd = frechet_distance(real_feats, ff)
    p, r = precision_recall(real_feats, ff)
    hist = np.bincount(preds, minlength=10) / len(preds)
    modes = int((hist >= 0.02).sum())
    kl = float(np.sum(hist * np.log(np.clip(hist, 1e-12, None) * 10)))
    return dict(fd=fd, precision=p, recall=r, modes=modes, kl_unif=kl)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    net = load_featnet() if os.path.exists("featnet.pt") else train_featnet()
    xt, _ = load_mnist(split="test")
    xr, _ = load_mnist(split="train")
    rf, _ = features_and_preds(net, xt[:2000])
    floor = evaluate(net, rf, xr[:2000])
    print("real-vs-real:", floor)
    import json; json.dump(floor, open("real_floor.json", "w"))
