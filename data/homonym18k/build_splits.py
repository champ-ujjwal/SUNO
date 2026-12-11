"""
Arrange images into the Homonym18K split structure used by the code:

    <out>/train/<homonym>_<sense>/*.jpg     (500 images per sense)
    <out>/test/<homonym>_<sense>/*.jpg      (100 images per sense; bat_cricket has 99 in the release)

Three sub-commands:

  match      Reconstruct the RELEASED split exactly from a pool of original image files (any folder layout,
             e.g. an archive of the scraped images). Every file is hashed (md5) and copied to the split, sense
             and file name recorded in splits/{train,test}.csv. Files not listed are ignored; listed files
             that are not found are reported. Use verify_dataset.py afterwards.

  split      Build a NEW split from freshly scraped images (collect_dataset.py layout <raw>/<homonym>/<sense>/).
             500 train / 100 test per sense, random with seed 42 as in the original prepare_homonym_data.py.
             The original script shuffled an unsorted os.listdir() order, so its split cannot be reproduced;
             here the file list is sorted first, which makes the new split deterministic. A re-scrape gives
             different images, so results on such a split are NOT comparable digit-for-digit with the paper.

  exemplars  Copy the hand-picked apple forget exemplars (exemplars.json) from a data root into
             <exemplar_root>/<sense>/<file>, the layout expected by SUNO_EXEMPLAR_ROOT.

Only the standard library is used.

Examples:
    python build_splits.py match --pool /path/to/original_images --out $SUNO_DATA_ROOT
    python build_splits.py split --raw raw_images --out my_homonym18k
    python build_splits.py exemplars --data-root $SUNO_DATA_ROOT --out $SUNO_EXEMPLAR_ROOT
"""

import argparse
import csv
import hashlib
import json
import os
import random
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SEED = 42            # prepare_homonym_data.py
TRAIN_COUNT = 500
TEST_COUNT = 100
DEFAULT_EXCLUDE = ["bat_baseball"]   # not part of the released benchmark


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_split_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cmd_match(args):
    wanted = {}                                   # md5 -> list of (split, sense, file)
    for split in ("train", "test"):
        for row in read_split_csv(os.path.join(args.splits, f"{split}.csv")):
            wanted.setdefault(row["md5"], []).append((split, row["sense"], row["file"]))
    n_wanted = sum(len(v) for v in wanted.values())
    print(f"{n_wanted} files listed in {args.splits}; hashing the pool {args.pool} ...")
    found = {}
    n_seen = 0
    for root, _, files in os.walk(args.pool):
        for fn in files:
            if not fn.lower().endswith(IMAGE_EXTENSIONS):
                continue
            n_seen += 1
            p = os.path.join(root, fn)
            m = md5_of(p)
            if m in wanted and m not in found:
                found[m] = p
    placed = 0
    missing = []
    for m, targets in wanted.items():
        for split, sense, fn in targets:
            if m not in found:
                missing.append(f"{split}/{sense}/{fn}")
                continue
            dst = os.path.join(args.out, split, sense, fn)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not os.path.exists(dst):
                shutil.copy2(found[m], dst)
            placed += 1
    print(f"pool files hashed: {n_seen}; placed: {placed}/{n_wanted}; missing: {len(missing)}")
    if missing:
        rep = os.path.join(args.out, "missing_files.txt")
        os.makedirs(args.out, exist_ok=True)
        with open(rep, "w") as f:
            f.write("\n".join(sorted(missing)) + "\n")
        print(f"list of missing files: {rep}")
        print("Note: the 52 SDXL-generated apple images (origin = sdxl_generated in splits/*.csv) exist only in the released dataset.")


def cmd_split(args):
    rng = random.Random(args.seed)
    exclude = set(args.exclude or [])
    n = 0
    for word in sorted(os.listdir(args.raw)):
        word_path = os.path.join(args.raw, word)
        if not os.path.isdir(word_path):
            continue
        for sense in sorted(os.listdir(word_path)):
            sense_path = os.path.join(word_path, sense)
            name = f"{word}_{sense}"
            if not os.path.isdir(sense_path) or name in exclude:
                continue
            images = sorted(f for f in os.listdir(sense_path) if f.lower().endswith(IMAGE_EXTENSIONS))
            rng.shuffle(images)
            parts = {"train": images[:args.train_count],
                     "test": images[args.train_count:args.train_count + args.test_count]}
            if len(images) < args.train_count + args.test_count:
                print(f"WARNING {name}: only {len(images)} images "
                      f"({len(parts['train'])} train / {len(parts['test'])} test)")
            for split, files in parts.items():
                dst_dir = os.path.join(args.out, split, name)
                os.makedirs(dst_dir, exist_ok=True)
                for fn in files:
                    shutil.copy2(os.path.join(sense_path, fn), os.path.join(dst_dir, fn))
                    n += 1
    print(f"copied {n} images into {args.out}/{{train,test}}")


def cmd_exemplars(args):
    with open(args.exemplars, encoding="utf-8") as f:
        meta = json.load(f)
    bad = 0
    for sense, items in meta["exemplars"].items():
        dst_dir = os.path.join(args.out, sense)
        os.makedirs(dst_dir, exist_ok=True)
        for e in items:
            src = os.path.join(args.data_root, e["dataset_file"])
            if not os.path.exists(src) or md5_of(src) != e["md5"]:
                print(f"MISMATCH {src} (expected md5 {e['md5']})")
                bad += 1
                continue
            shutil.copy2(src, os.path.join(dst_dir, e["file"]))
    print("exemplars copied" + (f" with {bad} problems" if bad else ""))
    if bad:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("match", help="rebuild the released split from original image files (md5 match)")
    m.add_argument("--pool", required=True, help="folder with original images (searched recursively)")
    m.add_argument("--out", required=True, help="dataset root to create (gets train/ and test/)")
    m.add_argument("--splits", default=os.path.join(HERE, "splits"))
    m.set_defaults(func=cmd_match)

    s = sub.add_parser("split", help="make a new 500/100 split from freshly scraped images")
    s.add_argument("--raw", required=True, help="collect_dataset.py output (<raw>/<homonym>/<sense>/*.jpg)")
    s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int, default=SEED)
    s.add_argument("--train-count", type=int, default=TRAIN_COUNT)
    s.add_argument("--test-count", type=int, default=TEST_COUNT)
    s.add_argument("--exclude", nargs="*", default=DEFAULT_EXCLUDE,
                   help="sense folders to skip (default: bat_baseball)")
    s.set_defaults(func=cmd_split)

    e = sub.add_parser("exemplars", help="copy the apple forget exemplars into an exemplar root")
    e.add_argument("--data-root", required=True, help="dataset root containing train/")
    e.add_argument("--out", required=True, help="exemplar root (SUNO_EXEMPLAR_ROOT)")
    e.add_argument("--exemplars", default=os.path.join(HERE, "exemplars.json"))
    e.set_defaults(func=cmd_exemplars)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
