"""Train and evaluate one OrthoScan branch with full logging for the paper.

Reuses the OrthoScan snapshot (`orthoscan/app/ml/architectures.py`,
`orthoscan/ml/dataset.py`) so the paper describes exactly the shipped system,
and adds what a publication needs: fixed seeds, ablation switches, a held-out
test evaluation with the best-validation checkpoint, saved per-sample
predictions and probabilities, and a JSON record of every setting.

Example
-------
    python train_classifier.py --task knee --data ../data/knee --backbone densenet121 \
        --image-size 224 --epochs 20 --seed 0 --tag e1_densenet121_s0
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common import (  # noqa: E402  (sets sys.path for orthoscan)
    RESULTS_DIR,
    Stopwatch,
    classification_metrics,
    regression_metrics,
    save_json,
    seed_everything,
)

from app.ml.architectures import SUPPORTED_BACKBONES, RegionRouter, build_model  # noqa: E402
from ml.dataset import RadiographDataset  # noqa: E402

class CachedRadiographDataset(RadiographDataset):
    """RadiographDataset with the deterministic preprocessing cached in RAM.

    decode -> border crop -> CLAHE -> bilateral -> letterbox is identical for every
    epoch, so it is computed once per image (thread pool; OpenCV releases the GIL).
    Augmentation and tensor conversion still run per sample. Output is bit-identical
    to the uncached path: `_to_tensor(display_gray)` performs exactly the
    standardisation + ImageNet normalisation that `preprocess()` applies.
    """

    def build_cache(self) -> None:
        # Sequential on purpose: the module-level cv2 CLAHE object in preprocess.py is not
        # thread-safe (a thread pool produced different pixels). ~10-15 ms per image.
        from app.ml.preprocess import preprocess as _pre
        self._cache = [_pre(p.read_bytes(), size=self.image_size, enhance=True).display_gray
                       for p, _ in self.samples]

    def __getitem__(self, index: int) -> dict:
        path, label = self.samples[index]
        gray = self._cache[index]
        if self.train:
            gray = self._augment(gray.copy())
        tensor = self._to_tensor(gray)
        angle = self.angles.get(path.name, -1.0)
        return {"image": tensor, "label": torch.tensor(label, dtype=torch.long),
                "angle": torch.tensor(angle, dtype=torch.float32),
                "has_angle": torch.tensor(angle >= 0.0), "path": str(path)}


class WeightEMA:
    """Exponential moving average of the weights; the averaged model is what gets evaluated."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.steps = 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.steps += 1
        decay = min(self.decay, (1 + self.steps) / (10 + self.steps))  # fast start, then full decay
        for key, value in model.state_dict().items():
            if value.dtype.is_floating_point:
                self.shadow[key].mul_(decay).add_(value.detach(), alpha=1 - decay)
            else:
                self.shadow[key].copy_(value)


SELECT_METRICS = {"bacc": "balanced_accuracy", "acc": "accuracy", "qwk": "quadratic_kappa"}

TASKS = {
    # task -> (branch for build_model, class codes, allow horizontal flip)
    "knee": ("knee", ["kl0", "kl1", "kl2", "kl3", "kl4"], True),
    "spine_bands": ("spine", ["normal", "mild", "moderate", "severe"], False),
    "spine_just3": ("knee", ["normal", "scoliosis", "spondylolisthesis"], False),  # plain head, no angle
    "spine_just2": ("knee", ["normal", "scoliosis"], False),
    "router": ("router", ["spine", "knee"], True),
}


def make_model(task: str, backbone: str, num_classes: int, with_angle: bool):
    if task == "router":
        return RegionRouter(num_classes, pretrained=True)
    branch = "spine" if with_angle else "knee"
    return build_model(branch, backbone, num_classes, pretrained=True)


def forward_logits(model, images, is_router):
    out = model(images)
    if is_router:
        return out, None
    return out["logits"], out.get("angle")


@torch.no_grad()
def predict(model, loader, device, is_router, tta_hflip=False):
    model.eval()
    ys, preds, probs, angles_t, angles_p, has_angle, paths = [], [], [], [], [], [], []
    for batch in loader:
        images = batch["image"].to(device)
        logits, angle = forward_logits(model, images, is_router)
        p = torch.softmax(logits.float(), dim=1)
        if tta_hflip:
            # test-time augmentation: average with the mirrored image (valid for knees only)
            flipped, _ = forward_logits(model, torch.flip(images, dims=[3]), is_router)
            p = (p + torch.softmax(flipped.float(), dim=1)) / 2
        p = p.cpu().numpy()
        probs.append(p)
        preds.extend(p.argmax(1).tolist())
        ys.extend(batch["label"].tolist())
        paths.extend(batch["path"])
        if angle is not None:
            angles_p.extend(angle.cpu().tolist())
            angles_t.extend(batch["angle"].tolist())
            has_angle.extend(batch["has_angle"].tolist())
    return {
        "y_true": np.array(ys),
        "y_pred": np.array(preds),
        "probs": np.concatenate(probs) if probs else np.zeros((0, 1)),
        "angle_true": np.array(angles_t),
        "angle_pred": np.array(angles_p),
        "has_angle": np.array(has_angle, dtype=bool),
        "paths": paths,
    }


def summarise(pred, class_names):
    m = classification_metrics(pred["y_true"], pred["y_pred"], pred["probs"], class_names)
    if pred["has_angle"].size and pred["has_angle"].any():
        mask = pred["has_angle"]
        m["angle"] = regression_metrics(pred["angle_true"][mask], pred["angle_pred"][mask])
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--data", required=True, type=Path, help="dir with train/ val/ [test/]")
    ap.add_argument("--backbone", default="densenet121", choices=list(SUPPORTED_BACKBONES))
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--angle-weight", type=float, default=0.02)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--no-class-weights", action="store_true", help="ablation: plain CE")
    ap.add_argument("--no-balanced-sampler", action="store_true", help="ablation: shuffle only")
    ap.add_argument("--with-angle-head", action="store_true", help="spine: also regress Cobb angle")
    ap.add_argument("--max-train", type=int, default=0, help="cap training samples (stratified round-robin)")
    ap.add_argument("--max-val", type=int, default=0, help="cap validation samples used for early stopping")
    ap.add_argument("--cache", action="store_true", help="cache deterministic preprocessing in RAM (GPU boxes with few CPU cores)")
    ap.add_argument("--ordinal-weight", type=float, default=0.0,
                    help="add lambda * E_p[|k - y|] (distance-weighted ordinal penalty) to the CE loss")
    ap.add_argument("--amp", action="store_true", help="mixed precision on CUDA (about 2x faster on a T4)")
    ap.add_argument("--ema-decay", type=float, default=0.0, help="evaluate an EMA of the weights (0 = off)")
    ap.add_argument("--tta-hflip", action="store_true", help="average predictions with the mirrored image at eval")
    ap.add_argument("--select-metric", default="bacc", choices=list(SELECT_METRICS),
                    help="validation metric used for early stopping and checkpoint selection")
    ap.add_argument("--tag", required=True, help="name of the results sub-folder")
    args = ap.parse_args()

    seed_everything(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    branch, codes, allow_hflip = TASKS[args.task]
    is_router = args.task == "router"
    out_dir = RESULTS_DIR / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    log = open(out_dir / "train_log.txt", "a", encoding="utf-8")

    def say(msg: str) -> None:
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    say(f"=== {args.tag} === {datetime.now(timezone.utc).isoformat()}")
    say(f"args: {json.dumps(vars(args) | {'data': str(args.data)})}")
    say(f"device={device} torch={torch.__version__} python={platform.python_version()}")

    DS = CachedRadiographDataset if args.cache else RadiographDataset
    train_set = DS(args.data / "train", codes, image_size=args.image_size,
                   train=True, allow_hflip=allow_hflip)
    def cap(dataset, n):
        # keep class proportions: interleave the classes, then cut
        if not n or n >= len(dataset.samples):
            return
        rng = __import__("random").Random(args.seed)
        by_class = {}
        for s in dataset.samples:
            by_class.setdefault(s[1], []).append(s)
        for v in by_class.values():
            rng.shuffle(v)
        total = len(dataset.samples)
        picked = []
        for c, v in by_class.items():
            picked += v[: max(1, round(n * len(v) / total))]
        rng.shuffle(picked)
        dataset.samples = picked[:n]

    cap(train_set, args.max_train)
    val_set = DS(args.data / "val", codes, image_size=args.image_size, train=False)
    cap(val_set, args.max_val)
    test_set = None
    if (args.data / "test").is_dir():
        test_set = DS(args.data / "test", codes, image_size=args.image_size, train=False)
    if args.cache:
        t0 = time.perf_counter()
        for ds in (train_set, val_set, test_set):
            if ds is not None:
                ds.build_cache()
        say(f"preprocessing cached in RAM in {(time.perf_counter()-t0)/60:.1f} min")
    say(f"train={len(train_set)} {dict(zip(codes, train_set.class_counts()))}")
    say(f"val={len(val_set)} {dict(zip(codes, val_set.class_counts()))}")
    if test_set:
        say(f"test={len(test_set)} {dict(zip(codes, test_set.class_counts()))}")

    sampler = None if args.no_balanced_sampler else train_set.sampler()
    train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=sampler,
                              shuffle=sampler is None, num_workers=args.workers,
                              drop_last=len(train_set) > args.batch_size, persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers) if test_set else None

    model = make_model(args.task, args.backbone, len(codes), args.with_angle_head).to(device)
    head_params = list(model.classifier.parameters())
    if getattr(model, "angle_head", None) is not None:
        head_params += list(model.angle_head.parameters())
    trunk_params = list(model.features.parameters())
    say(f"params total={sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    weight = None if args.no_class_weights else train_set.class_weights().to(device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=args.label_smoothing)
    optimiser = torch.optim.AdamW([{"params": head_params, "lr": args.head_lr},
                                   {"params": trunk_params, "lr": 0.0}], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=max(1, args.epochs - args.warmup_epochs), eta_min=1e-6)
    for p in trunk_params:
        p.requires_grad = False

    use_amp = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = WeightEMA(model, args.ema_decay) if args.ema_decay > 0 else None
    eval_model = copy.deepcopy(model) if ema else model
    tta = bool(args.tta_hflip and allow_hflip)
    select_key = SELECT_METRICS[args.select_metric]
    say(f"amp={use_amp} ema={args.ema_decay} tta_hflip={tta} select={select_key}")

    best_score, best_state, best_epoch, stale = -1.0, None, 0, 0
    history = []
    watch = Stopwatch()
    for epoch in range(1, args.epochs + 1):
        if epoch == args.warmup_epochs + 1:
            say("-- unfreezing backbone --")
            for p in trunk_params:
                p.requires_grad = True
            optimiser.param_groups[1]["lr"] = args.lr
        model.train()
        t0 = time.perf_counter()
        running, correct, seen = 0.0, 0, 0
        for batch in train_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=use_amp):
                logits, angle = forward_logits(model, images, is_router)
            logits = logits.float()
            if angle is not None:
                angle = angle.float()
            loss = criterion(logits, labels)
            if args.ordinal_weight > 0:
                # expected absolute grade distance under the predicted distribution:
                # penalises far-off grades more than adjacent ones (ordinal scale)
                grades = torch.arange(logits.shape[1], device=device, dtype=torch.float32)
                dist = (grades[None, :] - labels[:, None].float()).abs()
                loss = loss + args.ordinal_weight * (torch.softmax(logits, 1) * dist).sum(1).mean()
            if angle is not None:
                has = batch["has_angle"].to(device)
                if bool(has.any()):
                    loss = loss + args.angle_weight * nn.functional.smooth_l1_loss(
                        angle[has], batch["angle"].to(device)[has])
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimiser)
            scaler.update()
            if ema is not None:
                ema.update(model)
            running += float(loss.item()) * images.size(0)
            correct += int((logits.argmax(1) == labels).sum().item())
            seen += images.size(0)
        if epoch > args.warmup_epochs:
            scheduler.step()

        if ema is not None:
            eval_model.load_state_dict(ema.shadow)
        val_pred = predict(eval_model, val_loader, device, is_router, tta)
        val_m = summarise(val_pred, codes)
        score = val_m[select_key]
        entry = {"epoch": epoch, "loss": running / max(1, seen), "train_acc": correct / max(1, seen),
                 "val_acc": val_m["accuracy"], "val_bacc": val_m["balanced_accuracy"], "val_macro_f1": val_m["macro_f1"],
                 "val_qwk": val_m["quadratic_kappa"], "epoch_minutes": (time.perf_counter() - t0) / 60}
        if "angle" in val_m:
            entry["val_angle_mae"] = val_m["angle"]["mae"]
        history.append(entry)
        say(f"epoch {epoch:3d} loss={entry['loss']:.4f} train_acc={entry['train_acc']:.4f} "
            f"val_acc={entry['val_acc']:.4f} val_bacc={entry['val_bacc']:.4f} val_f1={entry['val_macro_f1']:.4f} "
            f"qwk={entry['val_qwk']:.4f} ({entry['epoch_minutes']:.1f} min)")
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in eval_model.state_dict().items()}
            say(f"    new best val {select_key}={score:.4f}")
        else:
            stale += 1
            if stale >= args.patience:
                say(f"early stop at epoch {epoch}")
                break
        save_json(history, out_dir / "history.json")

    model.load_state_dict(best_state)
    torch.save({"task": args.task, "backbone": args.backbone, "class_codes": codes,
                "image_size": args.image_size, "tta_hflip": tta, "state_dict": best_state, "args": vars(args) | {"data": str(args.data)},
                "best_epoch": best_epoch}, out_dir / "best.pt")

    report = {"tag": args.tag, "task": args.task, "backbone": args.backbone, "seed": args.seed,
              "image_size": args.image_size, "best_epoch": best_epoch, "epochs_run": len(history),
              "train_minutes": watch.minutes(), "class_codes": codes,
              "train_distribution": dict(zip(codes, train_set.class_counts())),
              "ablation": {"class_weights": not args.no_class_weights,
                           "balanced_sampler": not args.no_balanced_sampler,
                           "label_smoothing": args.label_smoothing},
              "args": vars(args) | {"data": str(args.data)}}
    report["recipe"] = {"amp": use_amp, "ema_decay": args.ema_decay, "tta_hflip": tta,
                        "select_metric": select_key, "ordinal_weight": args.ordinal_weight}
    val_pred = predict(model, val_loader, device, is_router, tta)
    report["val"] = summarise(val_pred, codes)
    np.savez(out_dir / "val_predictions.npz", **{k: v for k, v in val_pred.items() if k != "paths"},
             paths=np.array(val_pred["paths"]))
    if test_loader:
        test_pred = predict(model, test_loader, device, is_router, tta)
        report["test"] = summarise(test_pred, codes)
        np.savez(out_dir / "test_predictions.npz", **{k: v for k, v in test_pred.items() if k != "paths"},
                 paths=np.array(test_pred["paths"]))
        say(f"TEST acc={report['test']['accuracy']:.4f} bacc={report['test']['balanced_accuracy']:.4f} "
            f"macroF1={report['test']['macro_f1']:.4f} qwk={report['test']['quadratic_kappa']:.4f}")
    save_json(report, out_dir / "report.json")
    say(f"done in {watch.minutes():.1f} min; best epoch {best_epoch}")
    log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
