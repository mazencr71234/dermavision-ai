"""EfficientNetB0 (torchvision) with transfer learning + fine-tuning on RGB dermoscopic images."""
from __future__ import annotations
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms as T

from config.settings import HAM_CLASSES, MODELS, OUTPUTS, SEED
from src.evaluation.metrics import classification_metrics, plot_confusion, save_report

log = logging.getLogger(__name__)
CKPT = "efficientnet_b0_ham10000.pt"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def build_model(num_classes: int = len(HAM_CLASSES), pretrained: bool = True, weights_file: str | None = None) -> nn.Module:
    if pretrained and not weights_file:
        try:
            m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        except Exception as e:
            raise RuntimeError("Could not download ImageNet weights (no network?). Use --weights-file <local .pth> or --no-pretrained. "
                               f"Original error: {e}")
    else:
        m = models.efficientnet_b0(weights=None)
        if weights_file:
            m.load_state_dict(torch.load(weights_file, map_location="cpu"))
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)   # new classification head
    return m


def transforms(train: bool, size: int = 224):
    if train:
        return T.Compose([T.Resize((size, size)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(30),
                          T.ColorJitter(0.15, 0.15, 0.1, 0.02), T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])


class HamDS(Dataset):
    def __init__(self, df: pd.DataFrame, train: bool, size: int = 224, path_col: str = "path"):
        self.p, self.y = df[path_col].tolist(), [HAM_CLASSES.index(d) for d in df["dx"]]
        self.t = transforms(train, size)

    def __len__(self): return len(self.p)

    def __getitem__(self, i):
        return self.t(Image.open(self.p[i]).convert("RGB")), self.y[i]   # RGB is preserved (no grayscale)


def class_weights(y: list[int], k: int = len(HAM_CLASSES)) -> torch.Tensor:
    n = np.bincount(y, minlength=k).astype(float)
    w = (n.sum() / (k * np.maximum(n, 1))) ** 0.5       # sqrt-inverse-frequency: balances without exploding rare-class loss
    return torch.tensor(w / w.mean(), dtype=torch.float32)


@torch.no_grad()
def predict_loader(model, dl, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval(); P, Y = [], []
    for x, y in dl:
        P.append(torch.softmax(model(x.to(device)), 1).cpu().numpy()); Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)


def train(train_df, val_df, test_df=None, out_dir: Path = MODELS, rep_dir: Path = OUTPUTS / "reports", epochs_head: int = 3,
          epochs_ft: int = 12, batch: int = 32, lr_head: float = 1e-3, lr_ft: float = 1e-4, size: int = 224, pretrained: bool = True,
          weights_file: str | None = None, patience: int = 5, workers: int = 2, smoke: bool = False, sampler: bool = False, resume: bool = False) -> dict:
    torch.manual_seed(SEED); np.random.seed(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=pretrained, weights_file=weights_file).to(dev)
    ytr = [HAM_CLASSES.index(d) for d in train_df["dx"]]
    cw = class_weights(ytr).to(dev)
    samp = WeightedRandomSampler(cw.cpu().numpy()[ytr], len(ytr), generator=torch.Generator().manual_seed(SEED)) if sampler else None
    dl_tr = DataLoader(HamDS(train_df, True, size), batch, shuffle=samp is None, sampler=samp, num_workers=workers, drop_last=len(train_df) > batch)
    dl_va = DataLoader(HamDS(val_df, False, size), batch, num_workers=workers)
    crit = nn.CrossEntropyLoss(weight=None if sampler else cw)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    hist, best_f1, bad, t0 = [], -1.0, 0, time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    last = out_dir / "efficientnet_b0_last.pt"          # full training state, written after every epoch
    state = torch.load(last, map_location=dev, weights_only=False) if resume and last.exists() else None
    if state and (state["n_train"], state["smoke"]) != (len(ytr), smoke):
        log.warning("ignoring %s: it belongs to a different run", last); state = None
    if state:
        if state.get("scaler"):
            scaler.load_state_dict(state["scaler"])          # empty on CPU
        model.load_state_dict(state["model"]); hist, best_f1, bad = state["hist"], state["best_f1"], state["bad"]
        log.info("resuming after %s epoch %d", state["stage"], state["epoch"])

    def run_stage(name, epochs, params, lr):
        nonlocal best_f1, bad
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(epochs, 1))
        start = 0
        if state and state["stage"] == name:
            opt.load_state_dict(state["opt"]); sch.load_state_dict(state["sch"]); start = state["epoch"]
            if bad >= patience: return
        for ep in range(start, epochs):
            model.train(); tot = 0.0
            for x, y in dl_tr:
                x, y = x.to(dev), y.to(dev); opt.zero_grad()
                with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                    loss = crit(model(x), y)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tot += loss.item() * len(y)
            sch.step()
            P, Y = predict_loader(model, dl_va, dev)
            f1 = f1_score(Y, P.argmax(1), average="macro", zero_division=0)
            hist.append({"stage": name, "epoch": ep + 1, "train_loss": tot / len(ytr), "val_macro_f1": float(f1)})
            log.info("%s ep%d loss %.4f val macroF1 %.4f", name, ep + 1, tot / len(ytr), f1)
            if f1 > best_f1:
                best_f1, bad = f1, 0
                best_tmp = out_dir / (CKPT + ".tmp")          # a disconnect during a save must not corrupt the best model
                torch.save({"state_dict": model.state_dict(), "classes": HAM_CLASSES, "img_size": size, "mean": MEAN, "std": STD,
                            "meta": {"smoke_test": smoke, "pretrained": pretrained, "epoch_info": hist[-1], "seed": SEED}}, best_tmp)
                best_tmp.replace(out_dir / CKPT)
            else:
                bad += 1
            tmp = last.with_suffix(".tmp")
            torch.save({"stage": name, "epoch": ep + 1, "model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(), "scaler": scaler.state_dict(),
                        "hist": hist, "best_f1": best_f1, "bad": bad, "n_train": len(ytr), "smoke": smoke}, tmp)
            tmp.replace(last)
            if bad >= patience:
                return

    for p in model.features.parameters(): p.requires_grad = False          # stage 1: train new head only
    if not (state and state["stage"] == "finetune"):
        run_stage("head", epochs_head, model.classifier.parameters(), lr_head)
    for p in model.features[5:].parameters(): p.requires_grad = True       # stage 2: fine-tune last blocks, lower LR
    if not (state and state["stage"] == "finetune"):
        bad = 0
    run_stage("finetune", epochs_ft, [p for p in model.parameters() if p.requires_grad], lr_ft)

    ck = torch.load(out_dir / CKPT, map_location=dev); model.load_state_dict(ck["state_dict"])   # best-on-val weights
    P, Y = predict_loader(model, dl_va, dev)
    res = {"model": "EfficientNetB0", "trained": True, "smoke_test": smoke, "pretrained": pretrained, "device": str(dev), "seed": SEED,
           "n_train": len(train_df), "n_val": len(val_df), "history": hist, "seconds": round(time.time() - t0, 1),
           "val": classification_metrics(Y, P.argmax(1), HAM_CLASSES)}
    if test_df is not None:                                                   # test set is touched only here, after selection
        Pt, Yt = predict_loader(model, DataLoader(HamDS(test_df, False, size), batch, num_workers=workers), dev)
        res["test"] = classification_metrics(Yt, Pt.argmax(1), HAM_CLASSES)
        plot_confusion(res["test"]["confusion_matrix"], HAM_CLASSES, rep_dir / "efficientnet_confusion_test.png", "EfficientNetB0 – test")
    save_report(res, rep_dir / "efficientnet_metrics.json")
    return res


class EfficientNetPredictor:
    def __init__(self, path: Path | None = None, device: str | None = None):
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(path or MODELS / CKPT, map_location=self.dev)
        self.classes, self.size, self.meta = list(ck["classes"]), int(ck["img_size"]), ck.get("meta", {})
        if self.classes != list(HAM_CLASSES):
            raise ValueError(f"EfficientNet class mapping mismatch: expected {HAM_CLASSES}, checkpoint has {self.classes}")
        if self.size <= 0:
            raise ValueError(f"Invalid EfficientNet input size in checkpoint: {self.size}")
        self.model = build_model(len(self.classes), pretrained=False).to(self.dev)
        self.model.load_state_dict(ck["state_dict"]); self.model.eval()
        self.tf = transforms(False, self.size)

    @torch.no_grad()
    def predict(self, rgb: np.ndarray) -> dict:
        x = self.tf(Image.fromarray(rgb)).unsqueeze(0).to(self.dev)
        p = torch.softmax(self.model(x), 1)[0].cpu().numpy()
        i = int(p.argmax())
        return {"label": self.classes[i], "confidence": float(p[i]), "probabilities": {c: float(v) for c, v in zip(self.classes, p)}}
