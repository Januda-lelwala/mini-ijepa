"""Measure what a trained I-JEPA learned.

    python evaluate.py runs/default/checkpoint.pt

The encoder is frozen. Two simple classifiers are fitted on its features (k-NN
and a linear probe) and compared with the same encoder before any training.
The gap over that untrained encoder is what JEPA training contributed.
"""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import data
from jepa import IJEPA


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def features(encoder, dataset, device, workers=4, batch=256):
    """Mean-pooled embedding of every image, on the CPU."""
    was_training = encoder.training
    encoder.eval()
    feats, labels = [], []
    for imgs, y in DataLoader(dataset, batch_size=batch, num_workers=workers):
        feats.append(encoder(imgs.to(device)).mean(1).float().cpu())
        labels.append(y)
    encoder.train(was_training)
    return torch.cat(feats), torch.cat(labels)


def standardize(train, test):
    mean, std = train.mean(0), train.std(0) + 1e-6
    return (train - mean) / std, (test - mean) / std


def knn_accuracy(xtr, ytr, xte, yte, n_classes, k=20, temperature=0.07):
    xtr, xte = standardize(xtr, xte)
    xtr, xte = F.normalize(xtr, dim=1), F.normalize(xte, dim=1)
    k = min(k, len(xtr))
    votes_for = F.one_hot(ytr, n_classes).float()
    correct = 0
    for x, y in zip(xte.split(512), yte.split(512)):
        sim, idx = (x @ xtr.T).topk(k, dim=1)
        weight = (sim / temperature).exp().unsqueeze(-1)
        correct += ((votes_for[idx] * weight).sum(1).argmax(1) == y).sum().item()
    return correct / len(yte)


def linear_accuracy(xtr, ytr, xte, yte, n_classes, epochs=50, batch=512):
    """Returns (accuracy, predictions). Fixed epochs: test data picks nothing."""
    xtr, xte = standardize(xtr, xte)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        head = torch.nn.Linear(xtr.size(1), n_classes)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for _ in range(epochs):
            for idx in torch.randperm(len(xtr)).split(batch):
                opt.zero_grad()
                F.cross_entropy(head(xtr[idx]), ytr[idx]).backward()
                opt.step()
            sched.step()
    with torch.no_grad():
        pred = head(xte).argmax(1)
    return (pred == yte).float().mean().item(), pred


def neighbour_plot(xtr, xte, train, test, path, rows=8, k=6):
    """Test images beside the training images the model finds most similar."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xtr, xte = standardize(xtr, xte)
    rows, k = min(rows, len(xte)), min(k, len(xtr))
    sim = F.normalize(xte[:rows], dim=1) @ F.normalize(xtr, dim=1).T
    nearest = sim.topk(k, dim=1).indices
    mean = torch.tensor(data.MEAN)[:, None, None]
    std = torch.tensor(data.STD)[:, None, None]
    fig, axes = plt.subplots(rows, k + 1, figsize=(k + 1, rows), squeeze=False)
    for r in range(rows):
        images = [test[r][0]] + [train[i][0] for i in nearest[r].tolist()]
        for c, img in enumerate(images):
            axes[r, c].imshow((img * std + mean).clamp(0, 1).permute(1, 2, 0).numpy())
            axes[r, c].axis("off")
    axes[0, 0].set_title("query", fontsize=8)
    axes[0, 1].set_title("most similar →", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--data", help="defaults to the data used for training")
    p.add_argument("--limit", type=int, help="defaults to the training limit; 0 = all")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    device = pick_device()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    trained = IJEPA(**ckpt["config"])
    trained.load_state_dict(ckpt["model"])
    torch.manual_seed(0)
    untrained = IJEPA(**ckpt["config"])

    source = args.data or ckpt["data"]
    limit = ckpt["limit"] if args.limit is None else args.limit
    _, train, test, classes = data.load(source, ckpt["config"]["img_size"], limit)
    print(f"{len(train)} training images, {len(test)} test images, "
          f"trained for {ckpt['epoch']} epochs")

    out = Path(args.checkpoint).parent
    results = {}
    for name, model in (("untrained", untrained), ("trained", trained)):
        encoder = model.target.to(device)
        xtr, ytr = features(encoder, train, device, args.workers)
        xte, yte = features(encoder, test, device, args.workers)
        if classes:
            n = len(classes)
            knn = knn_accuracy(xtr, ytr, xte, yte, n)
            linear, pred = linear_accuracy(xtr, ytr, xte, yte, n)
            results[name] = (knn, linear)

    # The loop ends on the trained model, so these features are its own.
    neighbour_plot(xtr, xte, train, test, out / "neighbours.png")
    if classes:
        majority = yte.bincount(minlength=n).max().item() / len(yte)
        print(f"\n{'encoder':<22}{'k-NN':>8}{'linear':>9}")
        for name, (knn, linear) in results.items():
            print(f"{name:<22}{knn:>8.1%}{linear:>9.1%}")
        print(f"{'always top class':<22}{majority:>8.1%}{majority:>9.1%}")
        print("\nLinear probe accuracy per class (trained):")
        for i, c in enumerate(classes):
            of_class = yte == i
            if of_class.any():
                print(f"  {c:<20}{(pred[of_class] == i).float().mean():>7.1%}")
    print(f"\nSimilar-image grid: {out / 'neighbours.png'}")


if __name__ == "__main__":
    main()
