# mini-ijepa

A small I-JEPA (Image Joint-Embedding Predictive Architecture) in PyTorch that
trains on CIFAR-10 or your own image folder, locally or on a
[Modal](https://modal.com) GPU.

The model sees part of an image and predicts the *embeddings* of the hidden
parts, not their pixels. No labels are used for training. This is an independent,
learning-sized implementation of the idea in
[Assran et al., 2023](https://arxiv.org/abs/2301.08243).

## Results

CIFAR-10, all 50,000 training images, 50 epochs, default settings (2.7M-parameter
encoder). Accuracy is on the 10,000 test images with the encoder frozen.

| Encoder | k-NN | Linear probe |
|---|---|---|
| Untrained | 30.5% | 39.8% |
| Trained | **61.1%** | **63.9%** |

These are from a single run with one seed. The k-NN curve below was monitored on
the test set, but nothing was selected with it.

![Training curves](assets/curves.png)

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train.py --limit 2000 --epochs 2 --name quick   # quick check
python train.py --name full                            # CIFAR-10, 50 epochs
python evaluate.py runs/full/checkpoint.pt
```

It uses an NVIDIA GPU or Apple MPS if available, otherwise the CPU (slow).
Continue a stopped run by repeating its command with `--resume`.

## Run on Modal

Modal bills your account for GPU time.

```bash
pip install modal && modal setup
modal run modal_app.py --name quick --epochs 2 --limit 2000
modal run --detach modal_app.py --name full
```

## Your own images

Use one subfolder per class to get accuracy numbers. Unsorted images also work
for training.

```bash
python train.py --data path/to/images --img-size 64 --patch 8 --name mine
```

## Files

| File | Purpose |
|---|---|
| `jepa.py` | Encoders, predictor, loss, multi-block masking |
| `data.py` | CIFAR-10 and image-folder loading |
| `train.py` | Training, checkpoints, resuming, plots |
| `evaluate.py` | k-NN and linear probe against an untrained encoder |
| `modal_app.py` | Training and evaluation on a Modal GPU |
