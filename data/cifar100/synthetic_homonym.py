"""
Synthetic homonyms on CIFAR-100 (paper Appendix C / Table 3).

A synthetic homonym is a label remapping: several CIFAR-100 classes share one text label, so their images
are all paired with the prompt "a photo of <label>", while every other class keeps its own label and forms
the global-retain set.

  * ElephantAndWhale (App. C.1, Table C2): elephant + whale -> "ElephantAndWhale"; 98 global-retain classes;
    two forget directions (forget whale / keep elephant, and forget elephant / keep whale).
  * reptile (Table 3, App. C.2): crocodile, dinosaur, lizard, snake, turtle -> "reptile"; forget snake;
    95 global-retain classes.

The merges are plain dicts {label: [cifar classes]} and are passed unchanged as ``merge`` to
``suno.data.MergedCifar100`` (core API). That class defines the prompts and the zero-shot gallery (each merged
label once, at the position of its first member class, plus every other class), so the 100-way problem
becomes 99-way for ElephantAndWhale and 96-way for reptile. A prediction counts as correct iff it equals the
image's coarse label. :func:`coarse_mapping` reproduces the same remapping with the standard library only, for
inspection and tests without torch.

Usage:
    from data.cifar100.synthetic_homonym import SYNTHETIC_HOMONYMS, make_datasets
    train_ds, test_ds = make_datasets("elephant_and_whale", transform)       # needs torch / torchvision
    python data/cifar100/synthetic_homonym.py                                 # print the mappings
"""

# The 100 CIFAR-100 fine classes in torchvision order (datasets.CIFAR100(...).classes), used only by the
# stdlib helpers below. MergedCifar100 reads the class list from the dataset itself.
CIFAR100_CLASSES = [
    "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle", "bicycle", "bottle",
    "bowl", "boy", "bridge", "bus", "butterfly", "camel", "can", "castle", "caterpillar", "cattle",
    "chair", "chimpanzee", "clock", "cloud", "cockroach", "couch", "crab", "crocodile", "cup", "dinosaur",
    "dolphin", "elephant", "flatfish", "forest", "fox", "girl", "hamster", "house", "kangaroo", "keyboard",
    "lamp", "lawn_mower", "leopard", "lion", "lizard", "lobster", "man", "maple_tree", "motorcycle", "mountain",
    "mouse", "mushroom", "oak_tree", "orange", "orchid", "otter", "palm_tree", "pear", "pickup_truck", "pine_tree",
    "plain", "plate", "poppy", "porcupine", "possum", "rabbit", "raccoon", "ray", "road", "rocket",
    "rose", "sea", "seal", "shark", "shrew", "skunk", "skyscraper", "snail", "snake", "spider",
    "squirrel", "streetcar", "sunflower", "sweet_pepper", "table", "tank", "telephone", "television", "tiger", "tractor",
    "train", "trout", "tulip", "turtle", "wardrobe", "whale", "willow_tree", "wolf", "woman", "worm",
]

SYNTHETIC_HOMONYMS = {
    "elephant_and_whale": {
        "paper": "Appendix C.1, Table C2",
        "merge": {"ElephantAndWhale": ["elephant", "whale"]},
        # forget directions: (forget sense, retained senses of the same label)
        "directions": [("whale", ["elephant"]), ("elephant", ["whale"])],
    },
    "reptile": {
        "paper": "Table 3 (Appendix C.2)",
        "merge": {"reptile": ["crocodile", "dinosaur", "lizard", "snake", "turtle"]},
        "directions": [("snake", ["crocodile", "dinosaur", "lizard", "turtle"])],
    },
}


def get_merge(name):
    """{label: [cifar classes]} for a synthetic homonym (the ``merge`` argument of MergedCifar100)."""
    return {k: list(v) for k, v in SYNTHETIC_HOMONYMS[name]["merge"].items()}


def get_directions(name):
    """[(forget class, [retained classes of the same label]), ...]."""
    return [(f, list(r)) for f, r in SYNTHETIC_HOMONYMS[name]["directions"]]


def coarse_mapping(merge, classes=None):
    """Stdlib version of the MergedCifar100 remapping.

    Returns (coarse_names, coarse_of_class): coarse_names lists every text label once (a merged label sits at
    the position of its first member class), and coarse_of_class[i] is the coarse index of fine class i.
    Class names use spaces instead of underscores, as in suno.data.Cifar100 / MergedCifar100.
    """
    classes = [c.replace("_", " ") for c in (classes or CIFAR100_CLASSES)]
    label_of = {c: c for c in classes}
    for lab, members in merge.items():
        for m in members:
            m = m.replace("_", " ")
            if m not in label_of:
                raise KeyError(f"unknown CIFAR-100 class '{m}'")
            label_of[m] = lab
    coarse_names = []
    for c in classes:
        if label_of[c] not in coarse_names:
            coarse_names.append(label_of[c])
    coarse_of_class = [coarse_names.index(label_of[c]) for c in classes]
    return coarse_names, coarse_of_class


def remap_targets(fine_targets, merge, classes=None):
    """Fine CIFAR-100 targets -> coarse targets of the synthetic homonym (list of ints)."""
    _, coarse_of_class = coarse_mapping(merge, classes)
    return [coarse_of_class[int(t)] for t in fine_targets]


def make_datasets(name, transform, root=None, download=True):
    """(train_ds, test_ds) = suno.data.MergedCifar100 with this synthetic homonym's merge.
    root=None uses $SUNO_CIFAR_ROOT (or the fallback data/cifar100); the data is downloaded if missing."""
    from suno.data import MergedCifar100
    merge = get_merge(name)
    return (MergedCifar100(True, transform, merge, root=root, download=download),
            MergedCifar100(False, transform, merge, root=root, download=download))


if __name__ == "__main__":
    for name, spec in SYNTHETIC_HOMONYMS.items():
        names, _ = coarse_mapping(spec["merge"])
        print(f"{name} ({spec['paper']}): merge={spec['merge']}  -> {len(names)} text labels; "
              f"global retain = {100 - sum(len(v) for v in spec['merge'].values())} classes; "
              f"directions = {spec['directions']}")
