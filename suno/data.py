"""
Datasets and the image transform.

* HomonymDataset : one folder per sense (``<root>/<homonym>_<sense>/*.jpg``); every image is paired with
                   its coarse prompt "a photo of <homonym>" (homonym setting). ``exclude_classes`` drops
                   whole sense folders (author decision: bat_baseball is excluded everywhere).
* Cifar100       : CIFAR-100 with the same interface (prompt "a photo of <class>", 100-way gallery).
* MergedCifar100 : CIFAR-100 with several classes merged under one text label (synthetic homonyms,
                   App. C: ElephantAndWhale, reptile).
* make_transform : Resize((224, 224)) + ToTensor + Normalize with the rounded CLIP mean/std, exactly
                   as in the original scripts (not CLIP's own resize + center-crop preprocess).
"""

import copy
import os

import numpy as np
from torch.utils.data import Dataset
from torchvision import datasets, transforms
from torchvision.datasets import ImageFolder

from . import config as _cfg


def make_transform(image_size=_cfg.IMAGE_SIZE, mean=_cfg.NORM_MEAN, std=_cfg.NORM_STD):
    """Transform of mia_evaluation.py:main (and every script importing it)."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)), transforms.ToTensor(),
        transforms.Normalize(tuple(mean), tuple(std)),
    ])


class _ImageFolderExcluding(ImageFolder):
    """ImageFolder that ignores the sense folders in ``exclude``. Samples of the remaining classes keep
    their original (sorted) order, so index sets select the same images as filtering the full folder."""

    def __init__(self, root, transform=None, exclude=()):
        self._exclude = set(exclude or ())
        super().__init__(root=root, transform=transform)

    def find_classes(self, directory):
        classes, _ = super().find_classes(directory)
        classes = [c for c in classes if c not in self._exclude]
        if not classes:
            raise FileNotFoundError(f"No class folders left in {directory} after excluding {sorted(self._exclude)}")
        return classes, {c: i for i, c in enumerate(classes)}


# from mia_evaluation.py:HomonymDataset (+ exclude_classes, as mia_all_homonyms.py:EXCLUDE)
class HomonymDataset(Dataset):
    """Every image is paired with its coarse prompt 'a photo of <coarse>' (homonym setting)."""

    def __init__(self, root, transform, exclude_classes=()):
        present = set(os.listdir(root)) if os.path.isdir(root) else set()
        self.excluded = sorted(c for c in (exclude_classes or ()) if c in present)
        self.ds = _ImageFolderExcluding(root=root, transform=transform, exclude=self.excluded)
        self.classes = self.ds.classes
        self.class_to_idx = self.ds.class_to_idx
        self.targets = np.array(self.ds.targets)
        self.paths = [p for p, _ in self.ds.samples]
        self.coarse_names = sorted({c.split("_")[0] for c in self.classes})
        self.coarse_of_class = np.array([self.coarse_names.index(c.split("_")[0]) for c in self.classes])
        self.coarse_targets = self.coarse_of_class[self.targets]

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        img, label = self.ds[idx]
        return img, f"a photo of {self.classes[label].split('_')[0]}", label

    def idx_of(self, cls):
        return np.where(self.targets == self.class_to_idx[cls])[0]

    def senses_of(self, homonym):
        """Sense (class) names of one homonym, in class order."""
        return [c for c in self.classes if c.split("_")[0] == homonym]


def homonym_datasets(cfg, transform=None):
    """(train_ds, test_ds) from cfg paths.data_root/{train,test} with cfg data.exclude_classes."""
    d = cfg["data"]
    tfm = transform or make_transform(d["image_size"], d["mean"], d["std"])
    ex = d.get("exclude_classes") or ()
    train_ds = HomonymDataset(_cfg.train_root(cfg), tfm, ex)
    test_ds = HomonymDataset(_cfg.test_root(cfg), tfm, ex)
    assert train_ds.classes == test_ds.classes, "train/test sense folders differ"
    return train_ds, test_ds


# from mia_evaluation.py:coarse_prompts
def coarse_prompts(ds):
    return [f"a photo of {c}" for c in ds.coarse_names]


# from mia_shadow.py:concat_datasets
def concat_datasets(train_ds, test_ds):
    """One HomonymDataset holding train then test images (index i<Ntr -> train, else test)."""
    c = copy.copy(train_ds)
    c.ds = copy.copy(train_ds.ds)
    c.ds.samples = list(train_ds.ds.samples) + list(test_ds.ds.samples)
    c.ds.imgs = c.ds.samples
    c.ds.targets = [t for _, t in c.ds.samples]
    c.targets = np.array(c.ds.targets)
    c.paths = [p for p, _ in c.ds.samples]
    c.coarse_targets = c.coarse_of_class[c.targets]
    return c


def _cifar_root(root):
    if root is None:
        root = os.environ.get(_cfg.ENV_PATHS["cifar_root"]) or _cfg.FALLBACK_PATHS["cifar_root"]
    return root


# from cifar100_class_unlearning.py:Cifar100 (root from config, download=True)
class Cifar100(Dataset):
    """Same interface as HomonymDataset (classes, targets, coarse_*, idx_of, (img, prompt, y))."""

    def __init__(self, train, transform, root=None, download=True):
        self.ds = datasets.CIFAR100(root=_cifar_root(root), train=train, download=download, transform=transform)
        self.classes = [c.replace("_", " ") for c in self.ds.classes]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.targets = np.array(self.ds.targets)
        self.coarse_names, self.coarse_targets = self.classes, self.targets   # 100-way zero-shot classifier

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        img, y = self.ds[i]
        return img, f"a photo of {self.classes[y]}", y

    def idx_of(self, c):
        return np.where(self.targets == self.class_to_idx[c])[0]


class MergedCifar100(Dataset):
    """CIFAR-100 with the classes in ``merge`` sharing one text label (synthetic homonym, App. C).

    merge: {label: [cifar class, ...]}, e.g. {"ElephantAndWhale": ["elephant", "whale"]} or
           {"reptile": ["crocodile", "dinosaur", "lizard", "snake", "turtle"]}.
    classes / targets stay the 100 fine CIFAR classes (underscores -> spaces, as Cifar100), so
    idx_of(<fine class>) and sense purity work unchanged. Prompts and the zero-shot gallery use the
    coarse labels: each merged label once (at the position of its first member class) plus every
    other class, i.e. 99 labels for a two-class merge and 96 for the 5-class reptile merge.
    A prediction is correct iff it equals the image's coarse label.
    """

    def __init__(self, train, transform, merge, root=None, download=True):
        self.ds = datasets.CIFAR100(root=_cifar_root(root), train=train, download=download, transform=transform)
        self.classes = [c.replace("_", " ") for c in self.ds.classes]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.targets = np.array(self.ds.targets)
        self.merge = {lab: [m.replace("_", " ") for m in members] for lab, members in merge.items()}
        label_of = {c: c for c in self.classes}
        for lab, members in self.merge.items():
            for m in members:
                assert m in self.class_to_idx, f"unknown CIFAR-100 class '{m}'"
                label_of[m] = lab
        self.coarse_names = []
        for c in self.classes:
            if label_of[c] not in self.coarse_names:
                self.coarse_names.append(label_of[c])
        self.coarse_of_class = np.array([self.coarse_names.index(label_of[c]) for c in self.classes])
        self.coarse_targets = self.coarse_of_class[self.targets]

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        img, y = self.ds[i]
        return img, f"a photo of {self.coarse_names[self.coarse_of_class[y]]}", y

    def idx_of(self, c):
        return np.where(self.targets == self.class_to_idx[c])[0]

    def merged_idx(self, label):
        """Indices of all images whose classes are merged under ``label``."""
        return np.where(np.isin(self.targets, [self.class_to_idx[m] for m in self.merge[label]]))[0]
