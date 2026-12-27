"""Train a small I-JEPA. Labels are never used for training, only for the k-NN check.

    python train.py --limit 2000 --epochs 2 --name quick   # does it run?
    python train.py                                         # CIFAR-10
    python train.py --data ~/my_images --img-size 64 --patch 8
"""
import argparse
import csv
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import data
from evaluate import features, knn_accuracy, pick_device
from jepa import IJEPA, sample_masks


class Collate:
    """Stacks images and draws masks in the loader workers."""

    def __init__(self, grid):
        self.grid = grid

    def __call__(self, batch):
        imgs = torch.stack([b[0] for b in batch])
        return (imgs, *sample_masks(len(imgs), self.grid))


def param_groups(model, weight_decay):
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.ndim > 1 else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


def lr_at(step, total, warmup, base):
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress)))


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    for ax, key, title in zip(axes, ("loss", "spread", "knn"),
                              ("Loss", "Embedding spread (near 0 = collapse)",
                               "k-NN accuracy")):
        points = [(e, r[key]) for e, r in zip(epochs, rows) if r[key] != ""]
        if points:
            ax.plot(*zip(*points), marker=".")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="cifar10",
                   help="'cifar10', 'imagenette' or an image folder")
    p.add_argument("--limit", type=int, default=0, help="use only N training images")
    p.add_argument("--name", default="default", help="results go to runs/<name>")
    p.add_argument("--resume", action="store_true",
                   help="continue runs/<name>; use the same settings as before")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--momentum", type=float, default=0.996,
                   help="starting target-encoder momentum; rises to 1")
    p.add_argument("--img-size", type=int, default=32)
    p.add_argument("--patch", type=int, default=4)
    p.add_argument("--dim", type=int, default=192)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--heads", type=int, default=3)
    p.add_argument("--pred-dim", type=int, default=96)
    p.add_argument("--pred-depth", type=int, default=3)
    p.add_argument("--eval-every", type=int, default=5, help="epochs between k-NN checks")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    out = Path("runs") / args.name
    ckpt_path = out / "checkpoint.pt"
    if ckpt_path.exists() and not args.resume:
        raise SystemExit(f"{ckpt_path} exists. Pass --resume or another --name.")

    train_aug, train_plain, test, classes = data.load(args.data, args.img_size, args.limit)
    model = IJEPA(args.img_size, args.patch, args.dim, args.depth, args.heads,
                  args.pred_dim, args.pred_depth).to(device)
    opt = torch.optim.AdamW(param_groups(model, args.weight_decay), lr=args.lr,
                            betas=(0.9, 0.95))
    batch = min(args.batch, len(train_aug))
    loader = DataLoader(train_aug, batch_size=batch, shuffle=True, drop_last=True,
                        num_workers=args.workers, collate_fn=Collate(model.encoder.grid),
                        pin_memory=device.type == "cuda",
                        persistent_workers=args.workers > 0)

    start, rows = 0, []
    if args.resume:
        if not ckpt_path.exists():
            raise SystemExit(f"Nothing to resume at {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if ckpt["config"] != model.config:
            raise SystemExit(f"Model settings differ from the checkpoint: {ckpt['config']}")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        start, rows = ckpt["epoch"], ckpt["history"]

    total = args.epochs * len(loader)
    warmup = max(1, total // 10)
    n_params = sum(x.numel() for x in model.encoder.parameters())
    print(f"device {device} | encoder {n_params / 1e6:.1f}M parameters | "
          f"{len(train_aug)} images | {len(loader)} steps per epoch")
    out.mkdir(parents=True, exist_ok=True)

    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    step = start * len(loader)
    for epoch in range(start + 1, args.epochs + 1):
        began, loss_sum, spread_sum = time.time(), 0.0, 0.0
        for imgs, ctx_idx, tgt_idx in loader:
            for group in opt.param_groups:
                group["lr"] = lr_at(step, total, warmup, args.lr)
            imgs, ctx_idx, tgt_idx = (t.to(device, non_blocking=True)
                                      for t in (imgs, ctx_idx, tgt_idx))
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss, spread = model(imgs, ctx_idx, tgt_idx)
            if not torch.isfinite(loss):
                raise SystemExit("Loss became NaN/inf. Try a lower --lr.")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.update_target(args.momentum + (1 - args.momentum) * step / total)
            step += 1
            loss_sum += loss.item()
            spread_sum += spread.item()

        row = {"epoch": epoch, "loss": loss_sum / len(loader),
               "spread": spread_sum / len(loader), "knn": ""}
        line = (f"epoch {epoch:>3}/{args.epochs}  loss {row['loss']:.4f}  "
                f"spread {row['spread']:.4f}  {time.time() - began:.0f}s")
        if classes and (epoch % args.eval_every == 0 or epoch == args.epochs):
            xtr, ytr = features(model.target, train_plain, device, args.workers)
            xte, yte = features(model.target, test, device, args.workers)
            row["knn"] = knn_accuracy(xtr, ytr, xte, yte, len(classes))
            line += f"  k-NN {row['knn']:.1%}"
        print(line, flush=True)
        rows.append(row)

        tmp = ckpt_path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "config": model.config, "epoch": epoch, "history": rows,
                    "data": args.data, "limit": args.limit}, tmp)
        tmp.replace(ckpt_path)
        with open(out / "history.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        plot(rows, out / "curves.png")

    print(f"\nSaved to {out}/. Next: python evaluate.py {ckpt_path}")


if __name__ == "__main__":
    main()
