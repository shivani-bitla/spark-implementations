# Saree Design Extraction

**Status:** pipeline built and tested on synthetic images. Not yet run on the real photo collection. See [Results so far](#results-so-far) and [Not tested yet](#not-tested-yet).

A pipeline that turns a large, unsorted collection of saree photos into structured design data: border band structures, motif repeats, body placement and colour combinations. Public image sets and museum archives are joined in for scale and comparison. The final output is a library of **layered design specs** that can be recombined into new designs.

## Quick start

```bash
cd saree-design-extraction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # Java 17 or 21 must be on PATH for Spark

python -m saree_design.cli demo --work work/demo    # whole pipeline on synthetic photos
pytest                                              # 30 tests
```

`demo` writes synthetic "folded saree" photos with known structure, runs every step, prints the mined combinations, border families and an accuracy report, and renders swatches under `work/demo/swatches/`.

On real photos, run the steps one by one (or use [notebooks/colab_pipeline.ipynb](notebooks/colab_pipeline.ipynb)):

```bash
python -m saree_design.cli features   --input PHOTOS --work WORK   # hashes, EXIF date, blur
python -m saree_design.cli tag        --input PHOTOS --work WORK   # optional, GPU: CLIP view + tags
python -m saree_design.cli sort       --input PHOTOS --work WORK   # Spark: dedupe, quality, views, contact sheets
python -m saree_design.cli borders    --input PHOTOS --work WORK   # bands, repeat tiles, body layout
python -m saree_design.cli embed      --work WORK                  # optional, GPU: DINOv2 tile embeddings
python -m saree_design.cli ingest-met --work WORK --limit 500      # public-domain Met records
python -m saree_design.cli catalog    --work WORK [--indofashion META.json]   # Spark: all sources
python -m saree_design.cli mine       --work WORK --k 8            # Spark MLlib: FP-Growth, KMeans
python -m saree_design.cli specs      --work WORK                  # Spark: layered specs + swatches
```

Every Python step writes chunked Parquet and skips work already done, so a dropped Colab session resumes. Manual corrections go in `WORK/reviews.csv` (`path,view`) and are applied by the next `sort`.

## Code map

| Module | Step | Runs in |
|---|---|---|
| `features.py` | SHA-256, perceptual hash, size, EXIF date, blur, brightness | Python |
| `models.py` | CLIP zero-shot view and tags; DINOv2 tile embeddings (optional) | Python + PyTorch |
| `spark/dedupe.py` | near-duplicate candidates by hash banding, connected components, canonical pick | Spark |
| `spark/manifest.py` | quality flags, views, review overrides, `use_for_borders` | Spark |
| `contact_sheet.py` | thumbnail grids per view and an HTML index for review | Python |
| `bands.py` | straighten, find border strips, split into bands, repeat period, repeat unit | Python + OpenCV |
| `body_repeat.py` | 2D autocorrelation lattice → grid / half-drop / half-brick / diagonal / scattered | Python |
| `palette.py` | dominant colours (k-means in CIELAB) and colour names | Python |
| `extract.py` | runs `bands` and `body_repeat` over the manifest, writes tables and tiles | Python |
| `ingest/met.py`, `ingest/indofashion.py` | public data | Python / Spark |
| `spark/catalog.py` | unify sources, normalise saree-type names, broadcast-join regions, licence flag | Spark |
| `spark/mining.py` | design baskets + FP-Growth rules; border feature vectors + KMeans families; motif clusters | Spark MLlib |
| `spark/specs.py` | layered design spec per saree as JSON | Spark |
| `render.py` | render specs as swatches; recolour and recombine specs into new designs | Python |
| `synthetic.py`, `evaluate.py` | synthetic photos with ground truth, accuracy report | Python |

## How the border analysis works

1. **Straighten.** Long straight edges (Hough transform) give the fold and border angle. The photo is rotated so borders run horizontally.
2. **Find strips.** The photo is read row by row (mean colour and texture in CIELAB) and cut into segments with optimal piecewise-constant segmentation. A border strip is a run of narrow segments that contains a repeating motif. Tall segments are body or background.
3. **Split into bands.** The same segmentation runs inside the strip, followed by merge rules: slices of one motif band share its period; a slice that straddles two motif bands repeats at a multiple of a neighbour's period; plain margins in a motif band's ground colour belong to that band; slivers join a neighbour.
4. **Repeat period.** Row autocorrelation along the band, over all three CIELAB channels (so gold on mustard still counts), gives the period and how strongly the band repeats. One period is cut out as the band's repeat-unit tile.
5. **Body layout.** The 2D autocorrelation of a body panel has peaks on the repeat lattice. The two shortest independent peak vectors name the layout.

## Results so far

On 24 synthetic folded-saree photos with known structure (`demo --n 24`):

| Measure | Result |
|---|---|
| Motif repeat period within 1 px | 96% |
| Body layout (per panel) | 96% |
| Border structure exactly right (band kinds in order) | 79% |

Four of the five border-structure misses were one case: a **gold line next to a mustard body**, where the two colours are too close to separate. The fifth was a photo wrongly grouped as a near-duplicate, so it was never analysed (see the decision log). These numbers say the method works on clean input. They are not a measure of accuracy on real photos, which still needs a hand-labelled sample (`evaluate --truth`).

## Not tested yet

- **Real photos.** Thresholds (`PLAIN_TEXTURE`, `MOTIF_PERIODICITY`, segmentation penalty, blur and near-duplicate limits) are tuned on synthetic images and need checking on a ~100-photo sample.
- **`models.py`** (CLIP and DINOv2) is written against the open_clip and torch.hub APIs but has not been run in this environment, which has no GPU or model weights.
- **`ingest-met`** is tested against a fake API session, not the live API.
- **Generation** with an image model (Phase 8) is not built. `render.py` covers rule-based recombination and recolouring.

## Why this project

- **Real, personal data.** The core input is a private collection of roughly 4k–10k saree photos, mostly folded or compact views, taken over years with no naming or folder structure.
- **A real problem.** Designers think in layers: motif, placement and colour, applied to the body, border and pallu. The photos hold that information, but not in a form anyone can query or reuse.
- **Spark where it fits.** Image decoding and model inference run in Python on a GPU. Everything after that (deduplication, joins across sources, pattern mining, clustering, building templates) is table work, and that runs in Spark. With public data added, the catalog reaches 150k+ images.

## What comes out

### 1. Layered design spec (one per saree, and per generated design)

```yaml
design: kanjeevaram_style_042
source: personal            # personal | indofashion | met | cleveland | ...
licence: private
palette:
  ground: deep maroon
  zari: antique gold
  accent: bottle green
contrast: high              # border vs body
layers:
  - ground: { colour: ground, texture: plain silk }
  - body:   { motif: small_butti, repeat: half-drop, spacing: 0.06, scale: small, colour: zari }
  - border:
      bands:                # inside edge -> outside edge, widths as share of border width
        - { type: line,          width: 0.05, colour: zari }
        - { motif: temple_teeth, repeat: linear,          period: 0.03, width: 0.45, colour: zari_on_accent }
        - { motif: creeper,      repeat: linear-mirrored, period: 0.04, width: 0.40, colour: zari }
        - { type: line,          width: 0.10, colour: zari }
  - pallu:  { layout: stripes_and_motif_rows, colour: zari }
```

Each spec comes with rendered swatches: a border strip tile and a body repeat tile.

### 2. Libraries built from all specs
- **Border families:** clusters of band structures (band count, width ratios, motif types).
- **Motif library:** clusters of motif patches, named during manual review.
- **Placement templates:** body repeat types (grid, half-drop, diagonal, scattered, all-over jaal) with spacing and scale.
- **Colour combinations:** frequent palettes and contrast pairings, mined with FP-Growth.

## Design decisions

| Decision | Reason |
|---|---|
| **Border first** | The border is the most visible part of a saree, and in folded photos it appears as straight strips along fold edges. Straightening a strip and reading its bands is a well-defined problem, which makes it a reliable first target. |
| **Folded and compact photos are the main input** | That's most of the collection. They show the border and flat body panels. Draped or worn photos bend the geometry, so they feed the motif library but not placement. |
| **Hybrid: Python for pixels, Spark for tables** | With one GPU machine, PyTorch batch inference is simpler and faster than running models inside Spark. Spark handles the joins, mining and clustering over the combined catalog. |
| **Cloud processing (Colab + Google Drive)** | Photos upload once to Drive. Processing runs in Colab, so the local machine only uploads. |
| **Never move or modify originals** | Sorting produces a manifest table and a sorted view. The raw folder stays as it was. |
| **No images in git** | The collection is private. The repo holds code, notebooks and small synthetic test fixtures only. |
| **Models run locally** | No photo is sent to a third-party API. |
| **Track source and licence per image** | Public data comes under mixed licences. A licence column lets generation use only CC0 and personal images. |

## Data sources

| Source | Contents | Use | Licence |
|---|---|---|---|
| Personal collection | ~4k–10k photos, mostly folded or compact | primary input for borders, body, colours | private |
| IndoFashion (Kaggle/GitHub) | ~106k labelled images of Indian ethnic wear, sarees included | train and evaluate the saree and photo-view classifiers; scale motif clustering | research use; check terms |
| Fashion Product Images (Kaggle) | ~44k e-commerce products with colour, category and season tags | compare personal palettes with market palettes | check terms; analysis only |
| The Met Open Access API | historical Indian saris and textiles with date, region and technique | heritage motif library; trace border styles back in time | CC0 |
| Cleveland Museum of Art Open Access | historical textiles | same as above | CC0 |
| V&A Collections API | Indian textiles collection | same as above | V&A terms |
| India GI registry | official saree types and their regions | reference table: type → region → craft | public record |
| data.gov.in (Handloom Census) | weavers and production by state | regional context | Government Open Data Licence |
| Google Trends | search interest over time by saree type and colour | seasonality of demand | terms of service |
| XKCD colour survey | RGB → human colour names | readable palette names | CC0 |

Licences and terms will be checked again when each source is added.

## Architecture

```
Google Drive: saree_raw/ (unsorted originals, never modified)
   │
   ▼
[0] Copy in chunks to Colab local disk            Python
   │
   ▼
[1] Image features                                Python + PyTorch (GPU)
    sha256, perceptual hash, size, EXIF, blur score
    CLIP: saree / not saree, photo view, rough tags
   │  → bronze/images.parquet
   ▼
[2] Sort and dedupe                               Spark
    exact + near-duplicate groups, quality flags, view categories
   │  → silver/manifest  (+ contact sheets for manual review)
   ▼
[3] Border extraction (folded + close-up only)    Python + OpenCV / segmentation
    fold-edge detection → straighten strip → band split (cross profile)
    → repeat period per band (autocorrelation) → repeat unit tile
   │  → bronze/border_bands.parquet, tiles/
   ▼
[4] Patch embeddings                              Python + DINOv2 (GPU)
   │  → bronze/patch_embeddings.parquet
   ▼
[5] Public data ingest                            Spark
    IndoFashion, product metadata, museum APIs, GI, trends
    schema reconciliation, saree-type name matching
   │  → silver/catalog  (Parquet, partitioned by source)
   ▼
[6] Mining and clustering                         Spark MLlib
    KMeans: motifs, border families, body repeats
    FP-Growth: colour combinations, band sequences, motif pairings
   │  → gold/border_families, gold/motif_library, gold/colour_rules, ...
   ▼
[7] Layered specs and rendering                   Spark (specs) + Python (render)
   │  → gold/design_specs, swatches/
   ▼
[8] Generation (later)                            GPU, outside Spark
    recombine templates + motifs + palettes; LoRA for new motif artwork
```

The Colab notebooks record progress in the manifest. A dropped session resumes where it stopped instead of starting over.

## Phases

| # | Phase | Main output | Spark part |
|---|---|---|---|
| 1 | Ingest, dedupe, sort (~100-photo sample, then full set) | manifest table, contact sheets | dedupe grouping, manifest, category stats |
| 2 | **Border extraction (MVP)** | band structures and repeat-unit tiles | band tables, border feature vectors |
| 3 | Colour combinations | palettes per layer, frequent combinations | FP-Growth, association rules |
| 4 | Body repeats | repeat type, spacing, scale per saree | placement features, clustering |
| 5 | Motif library | named motif clusters | KMeans on embeddings |
| 6 | Public data | unified catalog, comparisons | multi-source joins, broadcast join, partitioning |
| 7 | Layered specs and templates | spec per saree, template library | spec assembly, template clustering |
| 8 | Generation | new specs and rendered designs | none |

Phases 1–7 are built. Phase 8 exists only as rule-based recombination and recolouring (`render.py`). On real photos, Phase 1 starts on a sample of about 100 photos so the categories and thresholds can be checked by eye before scaling up.

## Tables

| Table | Layer | Key columns |
|---|---|---|
| `images` | bronze | image_id, path, source, licence, sha256, phash, width, height, taken_at, blur_score, clip_view, clip_tags |
| `manifest` | silver | image_id, dup_group, is_canonical, quality_flag, view (folded, close_up, flat, draped, not_saree), reviewed |
| `border_bands` | bronze/silver | image_id, band_index, kind (line, motif), width_ratio, period, dominant_colours, tile_path |
| `patch_embeddings` | bronze | patch_id, image_id, part (border, body, pallu), bbox, embedding |
| `catalog` | silver | unified image records across all sources |
| `motif_library` | gold | motif_id, name, cluster_size, example_patches, sources |
| `border_families` | gold | family_id, band_pattern, width_profile, members |
| `colour_rules` | gold | antecedent, consequent, support, confidence, lift |
| `design_specs` | gold | design_id, spec (JSON), source, licence |

## Stack

- PySpark 4.x (local mode in Colab), Spark MLlib, Parquet (Delta Lake is a planned next step for incremental catalog updates)
- PyTorch, open_clip (CLIP), DINOv2, OpenCV, Pillow, imagehash
- Google Colab (GPU) and Google Drive
- pytest, using small synthetic fixtures (generated border strips with known band widths and repeat periods)

## Open questions

- Colab access for the Drive account that holds the photos (some Workspace accounts disable it).
- Thresholds for near-duplicates and blur, to be set from the sample.
- Whether manual review of motif clusters needs a small labelling page or a contact sheet is enough.
- How much pallu data folded photos contain; a few spread-out photos may be needed.

## Decision log

Decisions and their reasons, including things that were tried and dropped, get recorded here as the project goes.

- **Plan:** border-first, hybrid Python/Spark, cloud processing, no images in git.
- **Bands are found from the row profile, not edge detection.** Optimal piecewise-constant segmentation of per-row colour and texture is simple to reason about and has a single penalty to tune. Strip heights are resized to a fixed number of rows so the penalty means the same thing for every photo.
- **Segmentation alone over-splits motif bands.** Row means change across a motif's shape (the tip of a temple tooth versus its base). Fixed by merging slices that repeat with the same period.
- **First version of the ground-margin rule backfired.** Using a motif band's overall dominant colour as its "ground" merged real gold lines into gold-dense motif bands (structure accuracy dropped to 33%). Using the colour of the band's edge rows, where shapes are thinnest, fixed it (79%).
- **Plain lines can look periodic.** Normalised autocorrelation is scale-free, so faint structure in a plain line scores high. Merging now also requires texture.
- **Lightness alone misses gold on mustard.** Repeat detection was switched from the L channel to all three CIELAB channels; body layout accuracy on those photos went from "scattered" to correct.
- **Perceptual hashes can't be tuned on synthetic images.** Synthetic stripe photos all look alike to pHash, aHash and dHash (distinct images 6–10 bits apart, resized copies 16 bits apart). Near-duplicate detection is unit-tested with crafted hashes, and its threshold must be set on real photos.
