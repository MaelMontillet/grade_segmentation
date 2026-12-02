# grade_segmentation

 Grade segmentation

Pipeline de segmentation of the grade.
Training of an interpretable model on METU-CCTGS dataset.


# METU-CCTGS dataset

## Reference

Arslan, D., Sehlaver, S., Guder, E., Temena, M. A., Bahcekapili, A., Ozdemir, U., Turkay, D., Guner, G., Guresci, S., Sokmensuer, C., Akbas, E., & Acar, A. (2025). Colorectal Cancer Tumor Grade Segmentation: A new dataset and baseline results. *Heliyon*, 11, e42467. [https://doi.org/10.1016/j.heliyon.2025.e42467](https://doi.org/10.1016/j.heliyon.2025.e42467)

## Access
The dataset is available for academic research after filling a request and data sharing form in https://eakbas.github.io/metu-cctgs/.

## Grand challenge
This dataset was used for a grand challenge in 2025:
You can check the results of ICIP 2025 Grand Challenge: Colorectal Cancer Tumor Grading and Segmentation at https://arxiv.org/abs/2507.04681

Segmentation of the colorectal adenocarcinoma grade (T-G1, T-G2, T-G3), normal
mucosa and other tissue on the whole-slide images of METU-CCTGS, for the
challenge's submission format.

The baseline does not look at pixels directly. Each slide becomes a small
multi-channel image where **one pixel is one patch** (224 px at 0.25 MPP,
56 µm). The channels describe the patch's tissue type and the epithelial cells
it contains. A small U-Net trained from scratch segments this image.

Everything runs as Python functions in the primacode environment
(`/home/montillet.m/primacode/.venv`), from a notebook after
`sys.path.insert(0, "/data/montillet.m/models/grade_segmentation")`.

## Pipeline

| Step | Function | Output (one folder per slide, keyed by the .svs stem) |
|---|---|---|
| 1. Tissue mask + Virchow2 features | `extract_features.extract_features` | `features.pt`, `coords.pt`, `mask.png`, `meta.json` |
| 2. Tissue-type maps (STARC-9) | `tissue_type_maps.extract_score_maps` | `scores.pt` (H, W, 9), `mask.pt`, `meta.json` |
| 3. Nuclei (HoVerNeXt) | `segment_cells.segment_cells` | `cells.parquet`, QuPath GeoJSON |
| 4. Training + submission | `train_grade.run_pipeline` | checkpoints, metrics, figures, `submission.zip`, MLflow run |

`cell_graph.export_graph_geojson` exports the epithelial cell graph of one
region to QuPath, to inspect the graph parameters.

### 1. Patches and features
- Every slide is tiled into **non-overlapping 224 px patches at 0.25 MPP**
  (stride = patch size). Each tile is read at **0.5 MPP** and upsampled, so
  0.25 and 0.5 MPP slides carry the same information.
- A slide is accepted only if its level-0 MPP is within 0.02 of 0.25 or 0.5.
  Otherwise it is logged and skipped; the MPP is never overridden.
- Tissue regions smaller than 0.5 mm² are dropped.
- Virchow2 features are 2560-d, fp16; the extractor name recorded in
  `meta.json` is `virchow2_from_0.5mpp`.

### 2. Tissue types
- STARC-9 head on the Virchow2 features: 9 independent sigmoids (ADI, BLD,
  FCT, LYM, MUC, MUS, NCS, NOR, TUM).
- The head was trained with partial labels and entropy maximisation, so a
  score below 0.5 already means "not this class".

### 3. Nuclei
- HoVerNeXt (`lizard_convnextv2_base`, 8 test-time augmentation views, read
  at 0.5 MPP), restricted to the tissue mask of step 1.
- Lizard classes, among them epithelial and connective-tissue cells.
- Output: level-0 centroids, class scores and morphology (area, eccentricity,
  ...).
- If the run is killed for lack of memory, lower `hn_params` (`inf_workers`,
  `pp_workers`).

### 4. Input channels (`patch_features.py`)

18 channels per patch:

| Channels | Content | Normalisation |
|---|---|---|
| 9 STARC-9 scores + tissue mask | as produced | none |
| `epi_count`, `conn_count` | epithelial / connective nuclei whose centre is in the patch | z-score over tissue patches |
| `epi_area`, `epi_eccentricity` | mean over the patch's epithelial nuclei | z-score over patches where defined |
| `epi_degree`, `epi_clustering`, `epi_katz`, `epi_harmonic` | mean over the patch's epithelial nuclei of the cell-graph measures | z-score over patches where defined |

- **When cell features are defined:** only in patches with at least 3
  epithelial nuclei. Elsewhere they are set to 0, the mean after
  normalisation. NaN values of single nuclei are skipped.
- **Background patches:** 0 in every channel.
- **Normalisation statistics:** computed on the training slides only.
- **Cache:** raw maps are stored in `feature_cache/`, and recomputed when the
  graph parameters change.

**Cell graph** (`cell_graph.py`), after Zamanitajeddin et al., *Cells are
Actors* (MICCAI 2021). The paper gives no values for k or the radius; ours
were chosen on synthetic tissue.
- **Nodes and edges:** the nodes are the epithelial nuclei of the whole slide.
  i–j is an edge if their distance is < d and j is among the k nearest
  neighbours of i.
- **Direction:** the graph is undirected; an edge is kept if either end chose
  the other.
- **Parameters:**
  - **k = 10, d = 20 µm.** At this d, neighbouring glands are not joined, and
    a gland wall (degree ≈ 7) differs from a solid sheet (degree capped near
    k).
  - **Katz centrality**, without normalisation (x = 1 + αAx), with
    **α = 1/(2k) = 0.05**: it converges, and it acts like a degree smoothed
    over about 3 hops.
  - **Harmonic centrality truncated at 5 hops** (about 55 µm, one patch): it
    separates gland walls (1-D), solid sheets (2-D) and isolated buds.
  - **Clustering coefficient:** undefined (NaN) below degree 2.
- **Speed:** about 30 s per million nuclei.

### 5. Training targets (`annotations.py`)

The GeoJSON annotations are drawn on the patch grid, each patch taking the
annotation under its centre.

- **Class names:** T-G1, T-G2, T-G3 and Normal mucosa keep their class. Any
  other name (AT, LP, MP, Stroma, ...) is **Others, with certainty**.
- **Partial annotation:** only Others is partially annotated. Normal mucosa is
  considered fully annotated.

| Patch | Target |
|---|---|
| background | none |
| T-Gk annotation, STARC-9 TUM ≥ 0.5 | tumour, grade Gk |
| T-Gk annotation, TUM < 0.5 | ignored |
| Normal mucosa | normal |
| other annotation (AT, LP, MP, Stroma, ...) | other |
| not annotated, ≥ 3 epithelial nuclei and TUM > 0.85 | tumour, grade in the set annotated on the slide (all three if none) |
| not annotated, otherwise | other |
| covered by annotations of different classes | ignored (counted in a warning) |
| unclassified annotation (no class name) | ignored, unless set with `unclassified_as` |

- **Boundary band:** patches within `band` patches of an annotation boundary
  can be ignored, to absorb the two annotators' styles (smooth or tight
  outlines). The baseline uses `band = 0`.
- **Annotation checks:** the run logs every class name with what it becomes,
  the files with unclassified annotations, the overlaps, and the agreement
  between the official masks and our drawing of the GeoJSON. See
  `annotation_classes.csv`, `annotation_check.csv`, `label_check.csv` and
  `gt_check.csv`.

### 6. Model and loss (`grade_unet.py`)
- **Architecture:** U-Net with 3 downsamplings, widths 32-64-96-128,
  BatchNorm, Dropout2d 0.1 in the bottleneck; 0.91M parameters.
- **Receptive field:** 108 × 108 patches (≈ 6 mm) in theory; the field a
  trained network actually uses is a fraction of it. A 4th level would give
  about 12 mm and invite slide-level shortcuts.
- **Two heads:**
  - softmax over {Other, Normal, Tumour};
  - a cumulative-link (ordinal) grade head conditional on tumour:
    P(grade ≤ k | T) = σ(θ_k − f(x)), with θ1 < θ2 learned.

  The grades are ordered, but every error costs the same.
- **Loss per patch:**
  - −log P(Other) for other patches;
  - −log P(Normal) for normal patches;
  - −log [P(T) · Σ_{k∈S} P(Gk | T)] for tumour patches, where S is the
    allowed set of grades: one grade for annotated tumour, the slide's grades
    for pseudo-labels.
- **Prediction:** the 5-class map is the argmax of Others, P(T)·P(G1|T),
  P(T)·P(G2|T), P(T)·P(G3|T) and Normal. Background patches are Others.

### 7. Training and evaluation (`train_grade.py`)
- **Split:** the authors' patient-level split, read from the downsampled PNGs
  (`images/train`, `images/validation`, `images/test`). There are 71 train,
  16 validation and 16 test slides.
- **Optimisation:**
  - Adam, OneCycle (max lr 1e-3), 150 epochs;
  - each epoch, 8 random 192 × 192 crops per training slide, centred on a
    patch that has a target;
  - batch 16, with the 8 flips and 90° rotations as augmentation.
- **Validation:** every epoch, on the **official annotation PNGs**
  (`annotations/validation`, about 15 µm per pixel). White pixels
  (unannotated) are ignored. The best epoch is the one with the best mFscore.
- **Metrics:** mFscore, mIoU, mPrecision, mRecall and aAcc, computed as in
  mmseg, which the dataset paper used:
  - counts are summed over all validation slides;
  - per-class values are averaged with equal weight per class;
  - an absent class counts as 0.
- **Submission:** one PNG per test image, at its size and under its name, in
  the BGR palette (Others 0,0,0; T-G1 0,192,0; T-G2 32,224,255; T-G3 0,0,255;
  Normal 255,32,0), zipped without a folder (`submission.zip`).
- **MLflow:** everything is logged to the local server
  (`http://127.0.0.1:8080`):
  - parameters, per-epoch metrics (`loss/train`, `lr`, `val/...`),
    `best_model/val/...`;
  - figures (learning curves, per-class curves, confusion matrix, annotation
    vs prediction for each validation slide);
  - the CSV/JSON files, the log, the submission and the code.

  The checkpoints (`best.pt`, `last.pt`, each with the weights, normalisation
  statistics and configuration) stay in `out_dir/checkpoints/`.
- **Caveat:** some patients have two slides, so validation metrics may be
  optimistic.

## Usage

```python
import sys
sys.path.insert(0, "/data/montillet.m/models/grade_segmentation")
from train_grade import run_pipeline

result = run_pipeline(
    slide_paths, geojson_paths,
    split_dir=".../images",                      # train/ validation/ test/
    features_dir="/data/montillet.m/tiling/METU_CCTGS/virchow2_025",
    score_dir=".../<starc9 head>/virchow2_025",  # folder holding <stem>/scores.pt
    cells_dir="/data/montillet.m/tiling/METU_CCTGS/cell_predictions/...",
    out_dir=".../runs/baseline",
    unclassified_as={"<file>.geojson": "T-G1"},  # checked with a pathologist
    run_name="baseline", device="cuda:0")
```

Patient data: the slides and annotations are never committed or printed
outside the user's own logs and MLflow server.
