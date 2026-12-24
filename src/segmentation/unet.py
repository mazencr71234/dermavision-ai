"""U-Net for lesion segmentation, trained on consensus masks, evaluated vs consensus AND each annotator separately."""
from __future__ import annotations
import logging
import re
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from config.settings import MODELS, OUTPUTS, SEED
from src.evaluation.metrics import mean_seg, save_report, seg_metrics
from src.morphology import ops

log = logging.getLogger(__name__)
CKPT = "unet_imapp.pt"


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class UNet(nn.Module):
    """Encoder (contracting path) – bottleneck – decoder (expanding path) with skip connections."""
    def __init__(self, in_ch: int = 3, base: int = 32, depth: int = 4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList([block(in_ch, ch[0])] + [block(ch[i], ch[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([block(ch[i] * 2, ch[i]) for i in reversed(range(depth))])
        self.out = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x)
            if i < len(self.enc) - 1:
                skips.append(x); x = F.max_pool2d(x, 2)
        for up, dec in zip(self.up, self.dec):
            x = up(x); s = skips.pop()
            if x.shape[-2:] != s.shape[-2:]:
                x = F.interpolate(x, s.shape[-2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([s, x], 1))
        return self.out(x)


def dice_loss(logits, y, eps=1.0):
    p = torch.sigmoid(logits); inter = (p * y).sum((1, 2, 3))
    return 1 - ((2 * inter + eps) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + eps)).mean()


def _prep(img_rgb, size):
    x = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return torch.from_numpy(((x - 0.5) / 0.5).transpose(2, 0, 1))


class SegDS(Dataset):
    def __init__(self, table: pd.DataFrame, train: bool, size: int = 256):
        self.t, self.train, self.size = table.reset_index(drop=True), train, size

    def __len__(self): return len(self.t)

    def __getitem__(self, i):
        r = self.t.iloc[i]
        img = cv2.cvtColor(cv2.imread(r.image_path), cv2.COLOR_BGR2RGB)
        m = cv2.imread(r.consensus_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        m = cv2.resize(m, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        if self.train:
            if np.random.rand() < .5: img, m = img[:, ::-1], m[:, ::-1]
            if np.random.rand() < .5: img, m = img[::-1], m[::-1]
            k = np.random.randint(4); img, m = np.rot90(img, k), np.rot90(m, k)
            img = np.clip(img.astype(np.float32) * np.random.uniform(.9, 1.1) + np.random.uniform(-10, 10), 0, 255).astype(np.uint8)
        x = _prep(np.ascontiguousarray(img), self.size)
        return x, torch.from_numpy((np.ascontiguousarray(m) > 127).astype(np.float32))[None]


@torch.no_grad()
def predict_prob(model, rgb: np.ndarray, size: int, dev) -> np.ndarray:
    """Return probability map at the ORIGINAL image resolution."""
    model.eval()
    p = torch.sigmoid(model(_prep(rgb, size)[None].to(dev)))[0, 0].cpu().numpy()
    return cv2.resize(p, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)


def postprocess(prob: np.ndarray, thr: float = 0.5) -> np.ndarray:
    m = ((prob >= thr) * 255).astype(np.uint8)
    return ops.largest_component(ops.fill_regions(m)) if m.any() else m


def evaluate(model, table: pd.DataFrame, size: int, dev) -> dict:
    """Metrics vs consensus and vs each annotator separately (never averaged into one 'truth')."""
    cons, per_ann = [], {}
    for r in table.itertuples():
        rgb = cv2.cvtColor(cv2.imread(r.image_path), cv2.COLOR_BGR2RGB)
        pm = postprocess(predict_prob(model, rgb, size, dev))
        cons.append(seg_metrics(pm, cv2.imread(r.consensus_path, cv2.IMREAD_GRAYSCALE)))
        for k, mp in enumerate(str(r.annotator_paths).split("|")):
            gt = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
            gt = cv2.resize(gt, (pm.shape[1], pm.shape[0]), interpolation=cv2.INTER_NEAREST)
            mm = re.search(r"_(A\d{2})_", Path(mp).name)     # official IMA++ file name: ISIC_x_A04_T3_S1_<id>.png
            name = mm.group(1) if mm else (Path(mp).stem.replace(r.isic_id, "").strip("_- ") or f"annotator_{k}")
            per_ann.setdefault(name, []).append(seg_metrics(pm, gt))
    return {"vs_consensus": mean_seg(cons), "vs_each_annotator": {k: mean_seg(v) for k, v in per_ann.items()}}


def train(train_t, val_t, test_t=None, out_dir: Path = MODELS, rep_dir: Path = OUTPUTS / "reports", epochs: int = 40, batch: int = 8,
          lr: float = 1e-3, size: int = 256, base: int = 32, workers: int = 2, patience: int = 8, smoke: bool = False) -> dict:
    torch.manual_seed(SEED); np.random.seed(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(base=base).to(dev)
    dl = DataLoader(SegDS(train_t, True, size), batch, shuffle=True, num_workers=workers, drop_last=len(train_t) > batch)
    dv = DataLoader(SegDS(val_t, False, size), batch, num_workers=workers)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.5, patience=3)
    bce = nn.BCEWithLogitsLoss(); best, bad, hist, t0 = -1.0, 0, [], time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    for ep in range(epochs):
        model.train(); tl = 0.0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev); opt.zero_grad(); o = model(x)
            loss = bce(o, y) + dice_loss(o, y); loss.backward(); opt.step(); tl += loss.item() * len(x)
        model.eval(); d = []
        with torch.no_grad():
            for x, y in dv:
                o = (torch.sigmoid(model(x.to(dev))) > .5).float().cpu().numpy(); yy = y.numpy()
                d += [seg_metrics(a, b)["dice"] for a, b in zip(o, yy)]
        vd = float(np.mean(d)); sch.step(1 - vd)
        hist.append({"epoch": ep + 1, "train_loss": tl / len(train_t), "val_dice": vd}); log.info("ep%d dice %.4f", ep + 1, vd)
        if vd > best:
            best, bad = vd, 0
            torch.save({"state_dict": model.state_dict(), "size": size, "base": base, "meta": {"smoke_test": smoke, "epoch": ep + 1, "val_dice": vd, "seed": SEED}}, out_dir / CKPT)
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(torch.load(out_dir / CKPT, map_location=dev)["state_dict"])
    res = {"model": "U-Net", "trained": True, "smoke_test": smoke, "device": str(dev), "seed": SEED, "n_train": len(train_t), "n_val": len(val_t),
           "history": hist, "seconds": round(time.time() - t0, 1), "val": evaluate(model, val_t, size, dev),
           "train_mask": "consensus (pixel-wise majority vote)"}
    if test_t is not None:
        res["test"] = evaluate(model, test_t, size, dev)
    save_report(res, rep_dir / "unet_metrics.json")
    return res


class UNetPredictor:
    def __init__(self, path: Path | None = None, device: str | None = None):
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(path or MODELS / CKPT, map_location=self.dev)
        self.size, self.meta = ck["size"], ck["meta"]
        self.model = UNet(base=ck["base"]).to(self.dev); self.model.load_state_dict(ck["state_dict"]); self.model.eval()

    def predict(self, rgb: np.ndarray) -> dict:
        prob = predict_prob(self.model, rgb, self.size, self.dev)
        mask = postprocess(prob)
        return {"prob": prob, "mask": mask, "area_fraction": float((mask > 0).mean())}
