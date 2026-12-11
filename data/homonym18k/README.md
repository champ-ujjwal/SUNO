# Homonym18K

Homonym18K contains 15 homonyms with two senses each (30 senses), with 500 training and 100 test images per
sense (bat_cricket has 99 test images), 17,999 images in total. Every image is paired with the coarse prompt
`"a photo of <homonym>"`. Sense labels are used only to pick SUNO's M forget exemplars, for the ground-truth
partition of SUNO-P, and for evaluation.

| Homonym | Senses | Homonym | Senses |
|---|---|---|---|
| apple | company, fruit | nail | fingernail, metal |
| bank | building, river | palm | hand, tree |
| bat | animal, cricket | ring | boxing, jewelry |
| bow | ribbon, weapon | seal | animal, stamp |
| court | legal, sports | spring | coil, season |
| crane | bird, machine | tank | military, storage |
| file | document, tool | mouse | animal, device |
| keyboard | computer, piano | | |

The images are not distributed with the code. This folder contains the tools to build the dataset.

## Files

| File | Content |
|---|---|
| `collect_dataset.py` | downloads the images from Google Images through Apify |
| `queries.json` | search queries per sense and scraper settings |
| `build_splits.py` | `split`: train/test split; `match`: restores the released split by md5; `exemplars`: apple exemplar folders |
| `verify_dataset.py` | checks a local copy against the released split |
| `splits/train.csv`, `splits/test.csv` | the released split: one row per image (sense, file, md5) |
| `exemplars.json` | the hand-picked apple forget exemplars |

## Build the dataset

```bash
pip install apify-client requests
export APIFY_TOKEN=<your Apify API token>
export SUNO_DATA_ROOT=data/homonym18k/images SUNO_EXEMPLAR_ROOT=data/forget_exemplars

# 1. download (up to 600 images per sense, resized to 224x224)
python data/homonym18k/collect_dataset.py --out raw_images

# 2. split into 500 train / 100 test images per sense
python data/homonym18k/build_splits.py split --raw raw_images --out $SUNO_DATA_ROOT

# 3. apple forget exemplars
python data/homonym18k/build_splits.py exemplars --data-root $SUNO_DATA_ROOT --out $SUNO_EXEMPLAR_ROOT
```

Resulting layout:

```
$SUNO_DATA_ROOT/train/<homonym>_<sense>/<n>.jpg
$SUNO_DATA_ROOT/test/<homonym>_<sense>/<n>.jpg
```

Google Images results change over time, so a new download gives different images from the released split.
To restore the released split from the original images, and check it:

```bash
python data/homonym18k/build_splits.py match --pool /path/to/original_images --out $SUNO_DATA_ROOT
python data/homonym18k/verify_dataset.py --data-root $SUNO_DATA_ROOT --exemplar-root $SUNO_EXEMPLAR_ROOT
```

## License

The images are third-party web content and are not covered by the code license.
