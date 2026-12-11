# Homonym18K: metadata, provenance and reconstruction tools

This folder holds **metadata only**. No images are distributed with the code (see *Data availability*).

Homonym18K has 15 two-sense homonyms (30 senses), 500 training and 100 test images per sense
(bat_cricket: 99 test images), 17,999 images in total. On disk the code expects

```
$SUNO_DATA_ROOT/train/<homonym>_<sense>/<n>.jpg
$SUNO_DATA_ROOT/test/<homonym>_<sense>/<n>.jpg
```

Every image is paired with the coarse prompt `"a photo of <homonym>"`. The sense label is used only to
organise the data and to evaluate; SUNO never sees it.

The working copy of the dataset (`NewHomonym100`) also contains a third bat sense, `bat_baseball`
(500/100 images). **It is not part of the benchmark used in the paper.** The code drops it through the
config key `data.exclude_classes: [bat_baseball]`, applied to training, test, Stage 1 and the global-retain
set. It is not listed in `splits/`, and `verify_dataset.py` reports its files as "extra".

## Files

| file | content |
|---|---|
| `labels.csv` | sense -> homonym, sense name, the class index (`sense_label`) and homonym index (`homonym_label`) that the code assigns (sorted folder order after the exclusion), and image counts. bat_baseball is listed but marked as excluded. |
| `splits/train.csv`, `splits/test.csv` | One row per image: `sense, file, md5, size_bytes, origin`. `origin` is `web_scraped`, `sdxl_generated` (see below) or `web_scraped_modified` (see *Known issues*). |
| `queries.json` | Search queries per sense, recovered from the original collection script, plus the scraper settings and the fill-up query suffixes. |
| `exemplars.json` | The hand-picked forget exemplars of `apple_company` and `apple_fruit` (the `SUNO_EXEMPLAR_ROOT` folders), each mapped by md5 to the training image it copies. |
| `sdxl_generated.csv` | The 52 SDXL-generated apple images: file, md5, whether the image replaced a scraped one or was added, the md5 of the replaced image, generator, seed and prompt. |
| `duplicates.csv` | The 286 test images that have a byte-identical copy (same md5) in the training split. |
| `within_split_duplicates.csv` | Groups of byte-identical files inside the same split (713 redundant copies in train, 28 in test). |
| `collect_dataset.py` | Cleaned scraper (Apify token from `APIFY_TOKEN`, queries from `queries.json`, writes a URL manifest). |
| `build_splits.py` | `match`: rebuild the released split from original files by md5. `split`: make a new 500/100 split from a fresh scrape. `exemplars`: copy the apple exemplars into an exemplar root. |
| `verify_dataset.py` | Check a local copy against `splits/*.csv` (and, optionally, the exemplars). |

Quick check of a local copy:

```bash
python data/homonym18k/verify_dataset.py --data-root $SUNO_DATA_ROOT --exemplar-root $SUNO_EXEMPLAR_ROOT
```

To create the exemplar folders from the dataset:

```bash
python data/homonym18k/build_splits.py exemplars --data-root $SUNO_DATA_ROOT --out $SUNO_EXEMPLAR_ROOT
```

## Provenance (please read before re-collecting)

1. **Collection.** We scraped images from Google Images with the Apify actor `damilo/google-images-scraper`
   (one actor run per query, `maxPagesPerQuery` 120 and at most 3 x 600 results per query). The queries are in
   `queries.json`. Images narrower than 80 px were skipped. All others were converted to RGB, resized to
   224 x 224 without keeping the aspect ratio, and saved as `<count>.jpg`, up to 600 per sense. If a sense had
   fewer than 600 images after its main queries, we ran fill-up queries (each query plus a suffix such as
   `" unsplash stock photo"`).
2. **Source URLs were not recorded.** The original script kept image URLs only in memory, to skip repeated
   URLs. No per-image URL, licence or query list exists. Google Images results change over time, so
   **re-running the scraper gives different images**. A re-scraped dataset is a new dataset, and its numbers
   are not comparable digit-for-digit with the paper. The cleaned `collect_dataset.py` now writes
   `manifest.csv` (sense, file, query, URL) so that new collections are traceable.
3. **Queries.** The original script kept one `QUERIES` dictionary per homonym and commented out all but the one
   being downloaded. Most senses therefore have two query lists, a short first draft and a longer list, and
   bat_cricket has a third. All of them are kept in `queries.json` (`variants`, in file order). Which list
   produced the released images was not recorded. `collect_dataset.py --variant last` (the default) uses the
   last one. **The queries for `court_legal` and `court_sports` are not in the original script and could not
   be recovered.**
4. **Filtering and split.** Images were inspected manually. The split was made per sense with a random
   shuffle (seed 42) into 500 train / 100 test. The original shuffle ran over an unsorted directory listing,
   so it cannot be regenerated. The exact released split is the one in `splits/*.csv`.
   `build_splits.py match` restores it from original files, and `build_splits.py split` makes a new
   deterministic split of new images (it sorts the file list before shuffling).
5. **AI-generated images (52 files, all apple).** An audit of the apple senses found images that did not
   show the labelled sense, for example fruit photos in `apple_company`. We replaced them with images
   generated by Stable Diffusion XL base 1.0. Candidates were scored by a vision-language judge
   (Qwen2.5-VL-7B), then selected by hand.
   * train/apple_company: 33 images replaced
   * test/apple_company: 4 images replaced and 13 images added (`600.jpg`-`612.jpg`), because only 587
     apple_company images had been scraped (the test split had 87)
   * test/apple_fruit: 2 images replaced (`20.jpg` plums, `268.jpg` flat peaches)

   They are listed by md5, with prompt and seed, in `sdxl_generated.csv`, and marked
   `origin = sdxl_generated` in `splits/*.csv`. All results produced before this correction used the earlier
   apple images.
6. **Exemplars.** The apple forget exemplars (`forget_exemplars/apple_company`: 0, 1, 3, 4, 5, 6, 10, 11, 12,
   13.jpg; `forget_exemplars/apple_fruit`: 0-9.jpg) were copied from the **training** split of the same sense
   by hand. The code uses the first M files in lexicographic order (M = 5: company 0, 1, 10, 11, 12; fruit
   0-4). No exemplar folders exist for the other homonyms.

## Known issues (kept as released, so that the paper's numbers are reproduced)

* **Train/test duplicates:** 286 test images have a byte-identical copy in train (`duplicates.csv`; largest:
  crane_machine 43, apple_fruit 27, nail_fingernail 16, palm_hand 16). One of them involves only the excluded
  bat_baseball, so **285** affect the 30-sense benchmark. In 3 cases the copies carry different sense labels:
  test/bat_animal/477 = train/bat_cricket/595; test/palm_hand/503 = train/nail_fingernail/425;
  test/spring_coil/367 = 4 training files of other senses. The membership-inference evaluation removes
  duplicates from its member/non-member pools. The accuracy tables use the split as released.
* **Duplicates inside a split:** `within_split_duplicates.csv` (this file includes bat_baseball).
* **Undocumented manual edits:** 10 test images of `bat_cricket` (257, 321, 459, 497, 515, 540, 555, 563, 587,
  589.jpg) differ from the scraped originals. They were edited by hand after the split and are marked
  `origin = web_scraped_modified`. `test/bat_cricket/504.jpg` was removed, which is why bat_cricket has 99
  test images. Three bat_baseball test images were also edited, but that sense is excluded.
* **Licensing:** the scraped images are third-party content of unknown licence. See below.

## Data availability

The images are not distributed with this code: they are third-party web content of unknown licence. This
release provides the collection pipeline (`collect_dataset.py`), the queries, the exact file lists with md5
checksums, and the tools to verify (`verify_dataset.py`) or rebuild (`build_splits.py`) the dataset.
