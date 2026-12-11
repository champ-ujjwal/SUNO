"""
Check a local copy of Homonym18K against the released file lists.

For every row of splits/train.csv and splits/test.csv the file <data_root>/<split>/<sense>/<file> must exist
and have the recorded md5 and size. Image files that are present but not listed are reported as "extra"
(e.g. the excluded bat_baseball folder, which the code ignores through data.exclude_classes).
With --exemplar-root the apple forget exemplars (exemplars.json) are checked as well.

Exit status 0 = everything listed is present and identical, 1 = otherwise. Only the standard library is used.

    python verify_dataset.py --data-root $SUNO_DATA_ROOT [--exemplar-root $SUNO_EXEMPLAR_ROOT]
"""

import argparse
import csv
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=os.environ.get("SUNO_DATA_ROOT"),
                    help="dataset root with train/ and test/ (default: $SUNO_DATA_ROOT)")
    ap.add_argument("--exemplar-root", default=None, help="check the apple forget exemplars in this folder")
    ap.add_argument("--splits", default=os.path.join(HERE, "splits"))
    ap.add_argument("--exemplars", default=os.path.join(HERE, "exemplars.json"))
    ap.add_argument("--max-report", type=int, default=20, help="how many problems to print per category")
    args = ap.parse_args()
    if not args.data_root:
        raise SystemExit("Give --data-root or set SUNO_DATA_ROOT.")

    missing, wrong_md5, wrong_size, extra = [], [], [], []
    n_ok = 0
    listed = set()
    for split in ("train", "test"):
        with open(os.path.join(args.splits, f"{split}.csv"), newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            rel = os.path.join(split, row["sense"], row["file"])
            listed.add(rel)
            p = os.path.join(args.data_root, rel)
            if not os.path.isfile(p):
                missing.append(rel)
                continue
            if os.path.getsize(p) != int(row["size_bytes"]):
                wrong_size.append(rel)
            if md5_of(p) != row["md5"]:
                wrong_md5.append(rel)
            else:
                n_ok += 1
        split_dir = os.path.join(args.data_root, split)
        if os.path.isdir(split_dir):
            for sense in sorted(os.listdir(split_dir)):
                d = os.path.join(split_dir, sense)
                if not os.path.isdir(d):
                    continue
                for fn in sorted(os.listdir(d)):
                    rel = os.path.join(split, sense, fn)
                    if fn.lower().endswith(IMAGE_EXTENSIONS) and rel not in listed:
                        extra.append(rel)

    ex_bad = []
    if args.exemplar_root:
        with open(args.exemplars, encoding="utf-8") as f:
            meta = json.load(f)
        for sense, items in meta["exemplars"].items():
            for e in items:
                p = os.path.join(args.exemplar_root, sense, e["file"])
                if not os.path.isfile(p) or md5_of(p) != e["md5"]:
                    ex_bad.append(os.path.join(sense, e["file"]))

    def report(name, items):
        print(f"{name}: {len(items)}")
        for x in items[:args.max_report]:
            print(f"    {x}")
        if len(items) > args.max_report:
            print(f"    ... ({len(items) - args.max_report} more)")

    print(f"listed files: {len(listed)}; identical: {n_ok}")
    report("missing", missing)
    report("md5 mismatch", wrong_md5)
    report("size mismatch", wrong_size)
    extra_senses = sorted({x.split(os.sep)[1] for x in extra})
    print(f"extra (unlisted) image files: {len(extra)}" + (f" in {extra_senses}" if extra else ""))
    if args.exemplar_root:
        report("exemplar problems", ex_bad)

    ok = not (missing or wrong_md5 or wrong_size or ex_bad)
    print("OK" if ok else "FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
