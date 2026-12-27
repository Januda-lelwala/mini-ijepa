# mini-ijepa

A small I-JEPA (Image Joint-Embedding Predictive Architecture) in PyTorch that
trains on CIFAR-10 or your own image folder, locally or on a
[Modal](https://modal.com) GPU.

The model sees part of an image and predicts the *embeddings* of the hidden
parts, not their pixels. No labels are used for training. This is an independent,
learning-sized implementation of the idea in
[Assran et al., 2023](https://arxiv.org/abs/2301.08243).

## Results

CIFAR-10, all 50,000 training images, default settings (2.7M-parameter encoder).
Accuracy is on the 10,000 test images with the encoder frozen. Labels are used
only to fit the two simple classifiers, never to train the encoder.

| Encoder | k-NN | Linear probe | Time on a Modal L4 |
|---|---|---|---|
| Untrained | 30.5% | 39.8% | |
| Trained, 50 epochs | 61.1% | 63.9% | about 9 min |
| Trained, 200 epochs | **69.7%** | **73.0%** | about 30 min |

Always guessing one class scores 10%. Times include evaluation. By Modal's prices
in December 2026, the runs cost an estimated $0.17 and $0.58.

Linear probe accuracy per class:

| Class | 50 epochs | 200 epochs |
|---|---|---|
| airplane | 65.8% | 77.3% |
| automobile | 74.1% | 84.3% |
| bird | 53.1% | 59.8% |
| cat | 43.8% | 51.3% |
| deer | 59.5% | 68.7% |
| dog | 54.5% | 61.9% |
| frog | 75.5% | 83.2% |
| horse | 68.4% | 75.7% |
| ship | 75.6% | 85.0% |
| truck | 69.0% | 82.5% |

Each result is a single run with one seed. The k-NN curves were monitored on the
test set, but nothing was selected with them.

200 epochs:

![Training curves, 200 epochs](assets/curves-200-epochs.png)

50 epochs:

![Training curves, 50 epochs](assets/curves-50-epochs.png)

The loss falls, rises, then levels off. That is not a failure: the target encoder
changes during training, so the loss alone does not show quality. Watch the
accuracy, and the embedding spread, which would approach 0 if the model collapsed.

## How it works

1. A 32x32 image is cut into 64 patches of 4x4 pixels.
2. Four hidden blocks are chosen, each about 15-20% of the image.
3. The context encoder sees only patches outside those blocks.
4. The predictor guesses the embeddings of the hidden blocks.
5. The target encoder sees the whole image and supplies the true embeddings. It is
   a slow moving average of the context encoder, which helps prevent collapse.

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
modal run --detach modal_app.py --name full                    # 50 epochs
modal run --detach modal_app.py --name full200 --epochs 200
```

Checkpoints stay on a Modal volume named `jepa`; plots are copied to
`modal_runs/<name>/`. Download a checkpoint with:

```bash
modal volume get jepa runs/full200/checkpoint.pt .
```

## Your own images

Use one subfolder per class to get accuracy numbers. Unsorted images also work
for training.

```bash
python train.py --data path/to/images --img-size 64 --patch 8 --name mine
```

On Modal, upload the folder once and then name it:

```bash
modal volume put jepa path/to/images /images/my_images
modal run --detach modal_app.py --name mine --images my_images --extra="--img-size 64 --patch 8"
```

## Files

| File | Purpose |
|---|---|
| `jepa.py` | Encoders, predictor, loss, multi-block masking |
| `data.py` | CIFAR-10 and image-folder loading |
| `train.py` | Training, checkpoints, resuming, plots |
| `evaluate.py` | k-NN and linear probe against an untrained encoder |
| `modal_app.py` | Training and evaluation on a Modal GPU |
