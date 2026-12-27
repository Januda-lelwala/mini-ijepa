"""Image loading: CIFAR-10, Imagenette, or your own folder of images.

Accepted folder layouts:
  images/cat/1.jpg, images/dog/2.jpg      one subfolder per class (10% held out)
  images/train/cat/..., images/val/cat/...  your own split
  images/1.jpg, images/2.jpg              no labels: trains, but no accuracy
"""
import os
import random
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset, Subset
from torchvision import datasets
from torchvision import transforms as T

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def make_transform(img_size, augment):
    if augment:
        steps = [T.RandomResizedCrop(img_size, scale=(0.3, 1.0)),
                 T.RandomHorizontalFlip()]
    else:
        steps = [T.Resize(img_size), T.CenterCrop(img_size)]
    return T.Compose(steps + [T.ToTensor(), T.Normalize(MEAN, STD)])


class ImageFiles(Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        with Image.open(path) as im:
            return self.transform(im.convert("RGB")), label


def _find(root):
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTENSIONS)


def _label(paths, root, classes):
    index = {c: i for i, c in enumerate(classes)}
    items = []
    for p in paths:
        parts = p.relative_to(root).parts
        items.append((p, index.get(parts[0], -1) if len(parts) > 1 else -1))
    return items


def _class_names(paths, root):
    return sorted({p.relative_to(root).parts[0] for p in paths
                   if len(p.relative_to(root).parts) > 1})


def _limit(ds, n, seed=0):
    if not n or n >= len(ds):
        return ds
    return Subset(ds, random.Random(seed).sample(range(len(ds)), n))


def load(data, img_size, limit=0):
    """Returns (train_augmented, train_plain, test_plain, class_names).

    class_names is empty when the images carry no usable labels.
    """
    aug, plain = make_transform(img_size, True), make_transform(img_size, False)
    if data in ("cifar10", "imagenette"):
        root = Path(os.environ.get("JEPA_DATASETS",
                                   Path(__file__).parent / "datasets"))
    if data == "cifar10":
        train_aug = datasets.CIFAR10(root, train=True, transform=aug, download=True)
        train = datasets.CIFAR10(root, train=True, transform=plain)
        test = datasets.CIFAR10(root, train=False, transform=plain)
        classes = train.classes
    elif data == "imagenette":
        def split(name, transform):
            return datasets.Imagenette(root, name, size="160px", download=True,
                                       transform=transform)
        train_aug, train = split("train", aug), split("train", plain)
        test = split("val", plain)
        classes = [names[0] for names in train.classes]
    else:
        root = Path(data).expanduser()
        if not root.is_dir():
            raise SystemExit(f"No such image folder: {root}")
        if (root / "train").is_dir() and (root / "val").is_dir():
            tr_root, te_root = root / "train", root / "val"
            tr, te = _find(tr_root), _find(te_root)
            classes = _class_names(tr, tr_root)
            tr, te = _label(tr, tr_root, classes), _label(te, te_root, classes)
        else:
            paths = _find(root)
            classes = _class_names(paths, root)
            items = _label(paths, root, classes)
            random.Random(0).shuffle(items)
            n_test = max(1, len(items) // 10)
            te, tr = items[:n_test], items[n_test:]
        if len(tr) < 2 or not te:
            raise SystemExit(f"Not enough images found in {root}")
        if len(classes) < 2 or any(label < 0 for _, label in tr + te):
            print("Images are not all sorted into class folders: "
                  "training works, but accuracy cannot be measured.")
            classes = []
        train_aug, train = ImageFiles(tr, aug), ImageFiles(tr, plain)
        test = ImageFiles(te, plain)
    return (_limit(train_aug, limit), _limit(train, limit),
            _limit(test, limit // 5 if limit else 0), classes)
