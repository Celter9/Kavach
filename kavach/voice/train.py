"""Train and evaluate a fake-voice detector.

  python -m kavach.voice.train --model cnn --name cnn_phone
  python -m kavach.voice.train --model cnn --no-augment --name cnn_clean
  python -m kavach.voice.train --model w2v --epochs 6 --batch 8 --name w2v_phone
  python -m kavach.voice.train --model student --teacher models/w2v_phone.pt --name student_kd

Evaluation (on the eval split, whose 13 attack types are never seen in training):
  - EER under each phone condition (clean, landline, mobile, noisy_voip)
  - early-warning curve: EER on the mobile condition with 1, 2, 3 and 4 seconds of audio
  - model size and CPU time per 4-second clip
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from kavach.voice.dataset import SpoofDataset
from kavach.voice.metrics import eer
from kavach.voice.models import build, n_params
from kavach.voice.telephony import PRESETS

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    scores, labels = [], []
    for wave, y in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logit = model(wave.to(device))
        scores.append(torch.sigmoid(logit.float()).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(labels), np.concatenate(scores)


def evaluate(model, device, split: str, preset: str, seconds: float, batch: int) -> float:
    ds = SpoofDataset(split, seconds=seconds, train=False, preset=preset)
    labels, scores = predict(model, DataLoader(ds, batch_size=batch), device)
    return round(100 * eer(labels, scores)[0], 2)


def cpu_ms_per_clip(model, seconds: float = 4.0, runs: int = 20) -> float:
    m = model.to("cpu").eval()
    x = torch.randn(1, int(16000 * seconds))
    with torch.no_grad():
        m(x)
        t = time.perf_counter()
        for _ in range(runs):
            m(x)
    return round((time.perf_counter() - t) / runs * 1000, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "student", "w2v"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--teacher", default=None, help="checkpoint of a trained w2v model for distillation")
    ap.add_argument("--kd-weight", type=float, default=0.7)
    ap.add_argument("--eval-only", action="store_true", help="re-score models/<name>.pt without training")
    args = ap.parse_args()

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build(args.model).to(device)
    lr = args.lr or (3e-5 if args.model == "w2v" else 1e-3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    teacher = None
    if args.teacher:
        teacher = build("w2v").to(device)
        teacher.load_state_dict(torch.load(args.teacher, map_location=device))
        teacher.eval()

    if args.eval_only:
        model.load_state_dict(torch.load(MODELS / f"{args.name}.pt", map_location=device))
        old = json.loads((MODELS / f"results_{args.name}.json").read_text())
        old["eval_eer_by_condition"] = {p: evaluate(model, device, "eval", p, args.seconds, args.batch)
                                        for p in PRESETS}
        (MODELS / f"results_{args.name}.json").write_text(json.dumps(old, indent=2))
        print(json.dumps(old["eval_eer_by_condition"], indent=2), flush=True)
        return

    train_ds = SpoofDataset("train", seconds=args.seconds, train=True, augment=not args.no_augment)
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=True)
    steps = args.epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    print(f"{args.name}: {args.model}, {n_params(model) / 1e6:.2f}M params, {len(train_ds)} train clips, "
          f"augment={not args.no_augment}, teacher={bool(teacher)}", flush=True)
    best, best_state, history = 101.0, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for wave, y in loader:
            wave, y = wave.to(device), y.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logit = model(wave)
                loss = F.binary_cross_entropy_with_logits(logit.float(), y)
                if teacher is not None:
                    with torch.no_grad():
                        soft = torch.sigmoid(teacher(wave).float())
                    kd = F.binary_cross_entropy_with_logits(logit.float(), soft)
                    loss = (1 - args.kd_weight) * loss + args.kd_weight * kd
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()

        dev_eer = evaluate(model, device, "dev", "mobile", args.seconds, args.batch)
        history.append({"epoch": epoch, "loss": round(total / len(loader), 4), "dev_eer_mobile": dev_eer})
        print(f"  epoch {epoch:>2}  loss {total / len(loader):.4f}  dev EER (mobile) {dev_eer:5.2f}%  "
              f"[{time.time() - t0:.0f}s]", flush=True)
        if dev_eer <= best:
            best, best_state = dev_eer, {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    MODELS.mkdir(exist_ok=True)
    torch.save(best_state, MODELS / f"{args.name}.pt")

    results = {
        "name": args.name, "model": args.model, "params_M": round(n_params(model) / 1e6, 3),
        "augment": not args.no_augment, "distilled_from": args.teacher, "best_dev_eer_mobile": best,
        "eval_eer_by_condition": {p: evaluate(model, device, "eval", p, args.seconds, args.batch) for p in PRESETS},
        "early_warning_eer_mobile": {f"{s}s": evaluate(model, device, "eval", "mobile", s, args.batch)
                                     for s in (1, 2, 3, 4)},
        "history": history,
    }
    results["cpu_ms_per_4s_clip"] = cpu_ms_per_clip(model)
    with open(MODELS / f"results_{args.name}.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({k: v for k, v in results.items() if k != "history"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
