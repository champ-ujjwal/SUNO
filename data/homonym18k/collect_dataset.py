"""
Re-scrape Homonym18K-style images from Google Images through the Apify actor used for the paper.

This is the cleaned version of the original collection script:
  * the Apify API token is read from the environment variable APIFY_TOKEN (never hard-coded),
  * the output folder is a command-line argument,
  * the search queries come from queries.json (recovered from the original script),
  * every saved image is logged with its query and source URL in <out>/manifest.csv
    (the original script did NOT record URLs, which is why the released dataset has no per-image source list).

The download logic itself is unchanged: up to 600 images per sense, at most 3x that many results per query,
images narrower than 80 px are skipped, everything else is converted to RGB, resized to 224x224 (aspect ratio
not kept) and saved as <out>/<homonym>/<sense>/<count>.jpg. If a sense is still short after the main queries,
the "fill" queries (each base query + a suffix from queries.json) are tried.

IMPORTANT: Google Images results change over time, so a re-scrape gives DIFFERENT images from the released
dataset. Use verify_dataset.py to check a copy of the original images, and build_splits.py to arrange either.

Usage:
    export APIFY_TOKEN=...            # your own Apify token
    python collect_dataset.py --out raw_images                    # all senses used in the paper
    python collect_dataset.py --out raw_images --senses apple/fruit apple/company --variant last
After downloading, split with:  python build_splits.py split --raw raw_images --out $SUNO_DATA_ROOT

Requires: pip install apify-client requests pillow tqdm
"""

import argparse
import csv
import json
import os
from io import BytesIO

HERE = os.path.dirname(os.path.abspath(__file__))


def load_queries(path, variant="last"):
    """{'<homonym>/<sense>': [queries]} from queries.json; variant = 'last' | 'first' | 'all' | <int index>."""
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    out = {}
    for folder, info in meta["senses"].items():
        vs = info["variants"]
        if variant == "last":
            qs = vs[-1]["queries"]
        elif variant == "first":
            qs = vs[0]["queries"]
        elif variant == "all":
            qs = []
            for v in vs:
                qs += [q for q in v["queries"] if q not in qs]
        else:
            qs = vs[min(int(variant), len(vs) - 1)]["queries"]
        out[folder] = {"queries": qs, "used_in_experiments": info["used_in_experiments"]}
    return meta, out


class Collector:
    def __init__(self, token, actor_id, images_per_class, min_width, size, manifest_path,
                 max_pages=120, fill_max_pages=30, max_images_factor=3):
        from apify_client import ApifyClient
        self.client = ApifyClient(token)
        self.actor_id = actor_id
        self.images_per_class = images_per_class
        self.min_width = min_width
        self.size = tuple(size)
        self.max_pages = max_pages
        self.fill_max_pages = fill_max_pages
        self.max_images_factor = max_images_factor
        new = not os.path.exists(manifest_path)
        self.manifest = open(manifest_path, "a", newline="", encoding="utf-8")
        self.writer = csv.writer(self.manifest)
        if new:
            self.writer.writerow(["sense_folder", "file", "query", "url"])

    def close(self):
        self.manifest.close()

    def _run_query(self, query, max_images, max_pages, save_folder, folder, count, seen_urls, timeout):
        import requests
        from PIL import Image

        run = self.client.actor(self.actor_id).call(
            run_input={"query": query, "maxImages": max_images, "maxPagesPerQuery": max_pages})
        dataset_id = run["defaultDatasetId"]
        for item in self.client.dataset(dataset_id).iterate_items():
            if count >= self.images_per_class:
                break
            url = item.get("imageUrl") or item.get("url")
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            try:
                response = requests.get(url, timeout=timeout)
                if response.status_code != 200:
                    continue
                img = Image.open(BytesIO(response.content)).convert("RGB")
                if img.size[0] < self.min_width:
                    continue
                img = img.resize(self.size)
                fname = f"{count}.jpg"
                img.save(os.path.join(save_folder, fname))
                self.writer.writerow([folder, fname, query, url])
                self.manifest.flush()
                count += 1
            except Exception:
                continue
        return count

    def download(self, folder, queries, fill_suffixes, out_root):
        """Original download_images_multi(): main queries, then fill-up queries if still short."""
        save_folder = os.path.join(out_root, folder)
        os.makedirs(save_folder, exist_ok=True)
        count = len(os.listdir(save_folder))
        print(f"[{folder}] existing: {count}/{self.images_per_class}")
        seen_urls = set()

        for query in queries:
            if count >= self.images_per_class:
                break
            print(f"[{folder}] query: {query}")
            count = self._run_query(query, self.images_per_class * self.max_images_factor, self.max_pages,
                                    save_folder, folder, count, seen_urls, timeout=12)

        if count < self.images_per_class:
            remaining = self.images_per_class - count
            print(f"[{folder}] filling {remaining} more images")
            for base_query in queries:
                for suffix in fill_suffixes:
                    if count >= self.images_per_class:
                        break
                    extra_query = base_query + suffix
                    print(f"[{folder}] extra query: {extra_query}")
                    count = self._run_query(extra_query, remaining * self.max_images_factor, self.fill_max_pages,
                                            save_folder, folder, count, seen_urls, timeout=10)
        print(f"[{folder}] final count: {count}")
        return count


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output folder (<out>/<homonym>/<sense>/<n>.jpg)")
    ap.add_argument("--queries", default=os.path.join(HERE, "queries.json"))
    ap.add_argument("--senses", nargs="*", default=None,
                    help="'<homonym>/<sense>' folders to download (default: all senses used in the experiments)")
    ap.add_argument("--include-excluded", action="store_true",
                    help="also download senses excluded from the experiments (bat/baseball)")
    ap.add_argument("--variant", default="last",
                    help="which query list per sense: last (default) | first | all | <index>")
    ap.add_argument("--images-per-class", type=int, default=None, help="default: value in queries.json (600)")
    args = ap.parse_args()

    token = os.environ.get("APIFY_TOKEN")
    if not token:
        raise SystemExit("Set the environment variable APIFY_TOKEN to your Apify API token.")

    meta, queries = load_queries(args.queries, args.variant)
    if args.senses:
        unknown = [s for s in args.senses if s not in queries]
        if unknown:
            raise SystemExit(f"No queries for {unknown}. Known: {sorted(queries)}")
        todo = args.senses
    else:
        todo = [s for s, q in queries.items() if q["used_in_experiments"] or args.include_excluded]
    missing = meta.get("missing_senses", [])
    if missing:
        print(f"NOTE: no recorded queries for {missing}; they cannot be re-scraped with this script.")

    os.makedirs(args.out, exist_ok=True)
    sc = meta["scraper"]
    col = Collector(token, sc["actor"], args.images_per_class or meta["images_per_sense_target"],
                    meta["min_width_px"], meta["resize_to"], os.path.join(args.out, "manifest.csv"),
                    max_pages=sc["maxPagesPerQuery"], fill_max_pages=sc["fill_maxPagesPerQuery"],
                    max_images_factor=sc["maxImages_factor"])
    try:
        for folder in todo:
            col.download(folder, queries[folder]["queries"], meta["fill_suffixes"], args.out)
    finally:
        col.close()


if __name__ == "__main__":
    main()
