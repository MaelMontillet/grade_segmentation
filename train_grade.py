"""
Baseline grade segmentation of METU-CCTGS: a small U-Net (`grade_unet`) on
the patch-grid feature maps (`patch_features`), trained on the official
train split, best epoch chosen on the official validation split, then the
challenge submission for the official test split; everything traced in MLflow.

Usage (primacode environment, MLflow server at 127.0.0.1:8080):

    from train_grade import run_pipeline
    result = run_pipeline(slide_paths, geojson_paths,
                          split_dir=".../images",       # train/ validation/ test/
                          features_dir=".../virchow2_025",
                          score_dir=".../<starc9 head>/virchow2_025",
                          cells_dir=".../cell_predictions/...",
                          out_dir=".../runs/baseline", run_name="baseline")

Split: the downsampled PNGs of the dataset (``split_dir/train``,
``/validation``, ``/test``; patient-level split of the authors). A PNG goes
with the slide whose stem is its name, or starts it. Each PNG also gives the
grid of the challenge masks: the masks are written at its size and under its
name. Validation is scored on the dataset's official annotation PNGs
(``annotations_dir/validation``, default ``split_dir/../annotations``), the
same masks as the challenge's; each official mask (train and validation) is
also compared with the GeoJSON rasterised on the same grid (``gt_check.csv``:
alignment / colour-decoding check).

Steps:
  1. split from the PNGs, GeoJSON paired with its slide (name starts with
     the slide stem, as in the authors' script); train / validation slides
     must have one;
  2. check the annotations (overlaps, invalid, non-polygonal) -> log + csv;
  3. feature maps (cached), labels and training targets (`annotations`);
  4. normaliser fitted on the training slides;
  5. Adam + OneCycle; each epoch ``crops_per_slide`` random crops per
     training slide, centred on a patch with a target, 8 flips/rotations;
     validation every epoch on the official annotation PNGs (no band, no
     TUM rule, no pseudo-labels; white = unannotated, ignored), best epoch =
     best mFscore;
  6. with the best epoch: validation metrics (mFscore, mIoU, mPrecision,
     mRecall, mmseg-style: confusion summed over the validation slides,
     per-class then macro mean, NaN -> 0), figures, masks; test masks + zip.

MLflow (experiment ``experiment``, one run): parameters (data, features,
graph, labels, model, training), per-epoch metrics (``loss/train``, ``lr``,
``val/<macro metric>``, ``val/<metric>/<class>``), ``best_epoch`` and
``best_model/val/...``, figures (``plots/``), the files below except the
checkpoints and the feature cache (kept in ``out_dir`` only), the code.

Output (``out_dir``):
    train.log, annotation_check.csv, split.json, normaliser.json
    feature_cache/<stem>.npz        raw feature maps
    checkpoints/best.pt, last.pt    model + normaliser + config
    history.csv                     loss and validation metrics per epoch
    val_metrics.json, val_per_class.csv, val_confusion.csv
    annotation_classes.csv          every annotated class name and what it becomes
    gt_check.csv                    official mask vs GeoJSON, per slide
    label_check.csv                 patches ignored for overlaps / unclassified, per slide
    plots/                          figures (also in MLflow)
    val_masks/<png name>            same format as the submission
    test_masks/<png name>           BGR palette, size of the test PNG
    submission.zip                  the test masks, at the root of the zip
"""

import json
import logging
import time
import zipfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import openslide
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm.auto import tqdm

import annotations as ann
import cell_graph as cg
import grade_plots as gp
import patch_features as pf
from grade_unet import GradeUNet, grade_probs, receptive_field

log = logging.getLogger("train_grade")
log.setLevel(logging.INFO)
if not log.handlers:
    _console = logging.StreamHandler()
    _console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(_console)

TRACKING_URI = "http://127.0.0.1:8080"
SPLIT_FOLDERS = {"train": ("train",), "val": ("validation", "val"), "test": ("test",)}
CODE_FILES = ("train_grade.py", "grade_unet.py", "grade_plots.py", "annotations.py",
              "patch_features.py", "cell_graph.py")


N_CLASSES = len(ann.CLASSES)


# --------------------------------------------------------------------------- #
# metrics (mmseg `eval_metrics`, nan_to_num=0)
# --------------------------------------------------------------------------- #
def confusion(gt, pred, n=N_CLASSES):
    """Confusion matrix (rows: ground truth, columns: prediction), ignoring
    ``ann.UNANNOTATED``."""
    ok = gt != ann.UNANNOTATED
    return np.bincount(gt[ok].astype(np.int64) * n + pred[ok], minlength=n * n).reshape(n, n)


def segmentation_metrics(conf):
    tp = np.diag(conf).astype(np.float64)
    pred, label = conf.sum(0), conf.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = tp / (pred + label - tp)
        precision = tp / pred
        recall = tp / label
        fscore = 2 * precision * recall / (precision + recall)
    per_class = pd.DataFrame({"IoU": iou, "Fscore": fscore, "Precision": precision,
                              "Recall": recall}, index=list(ann.CLASSES)).fillna(0.0)
    summary = {"aAcc": float(tp.sum() / max(conf.sum(), 1)),
               **{f"m{c}": float(per_class[c].mean()) for c in per_class.columns}}
    return summary, per_class


# --------------------------------------------------------------------------- #
# model I/O
# --------------------------------------------------------------------------- #
def _pad8(x, multiple=8):
    H, W = x.shape[-2:]
    ph, pw = -H % multiple, -W % multiple
    return F.pad(x, (0, pw, 0, ph)), (H, W)


@torch.no_grad()
def predict_probs(model, x, device):
    """Normalised (C, H, W) map -> (5, H, W) probabilities in ``ann.CLASSES``
    order: Others, T-G1..3 = P(T) P(Gk | T), Normal."""
    model.eval()
    t, (H, W) = _pad8(torch.from_numpy(x)[None].to(device))
    tissue, cum = model(t)
    pt = tissue.softmax(1)[0, :, :H, :W]
    pg = grade_probs(cum)[0, :, :H, :W]
    p = torch.stack([pt[0], pt[2] * pg[0], pt[2] * pg[1], pt[2] * pg[2], pt[1]])
    return p.float().cpu().numpy()


def predict_labels(model, x, device):
    """(H, W) uint8 class map; background patches -> Others."""
    lab = predict_probs(model, x, device).argmax(0).astype(np.uint8)
    lab[x[pf.CH["tissue"]] <= 0] = 0
    return lab


def ordinal_loss(tissue_logits, cum_logits, target, gset):
    """-log P(Other) / -log P(Normal) / -log [P(T) sum_{k in S} P(Gk | T)],
    averaged over the patches with a target."""
    valid = target >= 0
    if not valid.any():
        return tissue_logits.sum() * 0.0
    t = target.clamp(min=0).long()
    nll = -F.log_softmax(tissue_logits, 1).gather(1, t[:, None])[:, 0]
    bits = (gset[:, None].long() >> torch.arange(3, device=gset.device)[None, :, None, None]) & 1
    p_set = (grade_probs(cum_logits) * bits).sum(1).clamp_min(1e-7)
    nll = nll + torch.where(t == ann.TUMOUR, -p_set.log(), torch.zeros_like(nll))
    return nll[valid].mean()


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def pair_geojsons(slide_paths, geojson_paths):
    """``{stem: geojson path}``: the GeoJSON whose name starts with the slide
    stem (the longest stem wins if several match)."""
    stems = sorted({Path(p).stem for p in slide_paths}, key=len, reverse=True)
    pairs = {}
    for g in geojson_paths:
        g = Path(g)
        match = next((s for s in stems if g.name.startswith(s)), None)
        if match is None:
            log.warning("GeoJSON without slide: %s", g.name)
            continue
        if match in pairs:
            raise ValueError(f"two GeoJSON files for slide {match}")
        pairs[match] = g
    return pairs


def _crop(arr, cy, cx, size, fill):
    """``arr[..., cy - size//2 : +size, cx - size//2 : +size]`` padded with fill."""
    H, W = arr.shape[-2:]
    out = np.full(arr.shape[:-2] + (size, size), fill, arr.dtype)
    y0, x0 = cy - size // 2, cx - size // 2
    ys, xs = max(y0, 0), max(x0, 0)
    ye, xe = min(y0 + size, H), min(x0 + size, W)
    out[..., ys - y0:ye - y0, xs - x0:xe - x0] = arr[..., ys:ye, xs:xe]
    return out


def _d4(arrays, rng):
    k, flip = int(rng.integers(4)), bool(rng.integers(2))
    out = []
    for a in arrays:
        a = np.rot90(a, k, axes=(-2, -1))
        if flip:
            a = a[..., ::-1]
        out.append(np.ascontiguousarray(a))
    return out


def read_split(split_dir, stems):
    """``({stem: (split, png path)}, unmatched png names)`` from the dataset's
    ``train`` / ``validation`` / ``test`` folders of downsampled PNGs."""
    split_dir = Path(split_dir)
    by_len = sorted(stems, key=len, reverse=True)
    out, unmatched = {}, []
    for key, names in SPLIT_FOLDERS.items():
        folder = next((split_dir / n for n in names if (split_dir / n).is_dir()), None)
        if folder is None:
            raise FileNotFoundError(f"no '{names[0]}' folder in {split_dir}")
        for png in sorted(folder.rglob("*.png")):
            stem = png.stem if png.stem in stems else next(
                (s for s in by_len if png.stem.startswith(s)), None)
            if stem is None:
                unmatched.append(png.name)
                continue
            if stem in out:
                raise ValueError(f"slide {stem} has two PNGs ({out[stem][1].name}, {png.name})")
            out[stem] = (key, png)
    return out, unmatched


def find_official_masks(annotations_dir, split):
    """``{stem: annotation png}`` for the train / validation slides: the PNG of
    ``annotations_dir/<split folder>`` with the image's name, or whose name
    starts with the image's stem."""
    annotations_dir = Path(annotations_dir)
    out = {}
    for key in ("train", "val"):
        folder = next((annotations_dir / n for n in SPLIT_FOLDERS[key]
                       if (annotations_dir / n).is_dir()), None)
        if folder is None:
            continue
        files = sorted(folder.rglob("*.png"))
        for stem, (k, png) in split.items():
            if k != key:
                continue
            match = next((f for f in files if f.name == png.name), None) or next(
                (f for f in files if f.stem.startswith(png.stem)), None)
            if match is not None:
                out[stem] = match
    return out


def png_size(path):
    """(width, height) from the PNG header (the pixels are not read)."""
    with Image.open(path) as im:
        return im.size


# --------------------------------------------------------------------------- #
# masks
# --------------------------------------------------------------------------- #
def slide_dimensions(slide_path):
    with openslide.OpenSlide(str(slide_path)) as s:
        return s.dimensions


def labels_to_size(labels, stride, level0_wh, size_wh):
    """Patch-grid labels -> (h, w) labels of an image covering the whole slide,
    each pixel taking the class of the patch under its centre (outside the
    grid: Others)."""
    (W0, H0), (w, h) = level0_wh, size_wh
    H, W = labels.shape
    cols = np.floor((np.arange(w) + 0.5) * (W0 / w) / stride).astype(np.int64)
    rows = np.floor((np.arange(h) + 0.5) * (H0 / h) / stride).astype(np.int64)
    mask = np.zeros((h, w), np.uint8)
    rc, cc = rows < H, cols < W
    mask[np.ix_(rc, cc)] = labels[np.ix_(rows[rc], cols[cc])]
    return mask


def write_mask(mask, path):
    """(h, w) class map -> BGR palette PNG (what the challenge reads with cv2)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), ann.PALETTE_BGR[mask]):
        raise IOError(f"could not write {path}")
    return path


# --------------------------------------------------------------------------- #
# MLflow
# --------------------------------------------------------------------------- #
def _epoch_metrics(row, per_class):
    m = {"loss/train": row["loss"], "lr": row["lr"]}
    m.update({f"val/{k}": v for k, v in row.items() if k not in ("epoch", "loss", "lr")
              and "/" not in k})
    if per_class is not None:
        for metric in per_class.columns:
            for cls, v in per_class[metric].items():
                m[f"val/{metric}/{cls}"] = float(v)
    return m


def _log_figure(fig, out, name):
    path = out / "plots" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    mlflow.log_artifact(str(path), artifact_path=str(Path("plots") / Path(name).parent)
                        if Path(name).parent != Path(".") else "plots")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# pipeline
# --------------------------------------------------------------------------- #
def run_pipeline(slide_paths, geojson_paths, split_dir, features_dir, score_dir, cells_dir,
                 out_dir, annotations_dir=None, unclassified_as=None, experiment="grade_segmentation", run_name=None,
                 description=None,
                 tracking_uri=TRACKING_URI,
                 k=10, d_um=20.0, alpha=None, hops=5, min_epi=pf.MIN_EPI,
                 band=0, tum_in_grade=0.5, tum_pseudo=0.85,
                 seed=0, epochs=150, crops_per_slide=8, crop=192,
                 batch_size=16, max_lr=1e-3, weight_decay=0.0,
                 widths=(32, 64, 96, 128), dropout=0.1, device="cuda", progress=True):
    """Train the baseline and write the submission (module docstring).

    Args:
        slide_paths: the .svs of every slide (at least those of the split).
        geojson_paths: the annotations (train and validation slides need one).
        split_dir: the dataset's ``images`` folder (``train``, ``validation``,
            ``test`` sub-folders of downsampled PNGs).
        annotations_dir: the dataset's ``annotations`` folder (``train``,
            ``validation``); default ``split_dir/../annotations``.
        features_dir, score_dir, cells_dir: outputs of `extract_features`,
            `tissue_type_maps` (the folder holding ``<stem>/scores.pt``) and
            `segment_cells`.
        experiment, run_name, description, tracking_uri: MLflow.
        k, d_um, alpha, hops: cell graph (`cell_graph`); min_epi: epithelial
            nuclei for the cell channels and the pseudo-labels.
        unclassified_as: ``{GeoJSON file name: class name}`` for the
            annotations of that file that have no class (checked with a
            pathologist); other unclassified annotations are ignored.
        band, tum_in_grade, tum_pseudo: training targets (`annotations`);
            band = patches ignored on each side of annotation boundaries
            (0 in the baseline).
    """
    t_start = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(out / "train.log")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    for lg in (log, cg.log):
        lg.addHandler(fh)
    cg.log.setLevel(logging.WARNING)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    try:
        with mlflow.start_run(run_name=run_name, description=description):
            try:
                return _run(slide_paths, geojson_paths, split_dir, features_dir, score_dir,
                            cells_dir, out, annotations_dir, unclassified_as or {}, k, d_um, alpha, hops, min_epi, band, tum_in_grade,
                            tum_pseudo, seed, epochs, crops_per_slide, crop, batch_size, max_lr,
                            weight_decay, widths, dropout, device, progress, t_start)
            except Exception as e:
                from primacode.logging.mlflow import log_exception_to_mlflow
                log.exception("run failed")
                log_exception_to_mlflow(e)
                raise
            finally:
                fh.flush()
                mlflow.log_artifact(str(out / "train.log"))
    finally:
        for lg in (log, cg.log):
            lg.removeHandler(fh)
        fh.close()


def _run(slide_paths, geojson_paths, split_dir, features_dir, score_dir, cells_dir, out,
         annotations_dir, unclassified_as, k, d_um, alpha, hops, min_epi, band, tum_in_grade, tum_pseudo, seed, epochs,
         crops_per_slide, crop, batch_size, max_lr, weight_decay, widths, dropout, device,
         progress, t_start):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    slide_paths = list(slide_paths)
    slides = {Path(p).stem: Path(p) for p in slide_paths}
    if len(slides) != len(slide_paths):
        raise ValueError("slide stems must be unique")

    # split + annotations
    split, unmatched = read_split(split_dir, slides)
    if unmatched:
        raise ValueError(f"{len(unmatched)} PNG(s) of {split_dir} match no slide, e.g. "
                         f"{unmatched[:3]}")
    train = sorted(s for s, (key, _) in split.items() if key == "train")
    val = sorted(s for s, (key, _) in split.items() if key == "val")
    test = sorted(s for s, (key, _) in split.items() if key == "test")
    pairs = pair_geojsons(slides, geojson_paths)
    missing = [s for s in train + val if s not in pairs]
    if missing:
        raise ValueError(f"{len(missing)} train/validation slide(s) without GeoJSON, e.g. "
                         f"{missing[:3]}")
    n_out = len(set(slides) - set(split))
    log.info("official split: %d train, %d validation, %d test (%d slide(s) in no split, "
             "unused)", len(train), len(val), len(test), n_out)
    (out / "split.json").write_text(json.dumps(
        {key: {s: split[s][1].name for s in stems}
         for key, stems in (("train", train), ("val", val), ("test", test))}, indent=1))

    annotations_dir = Path(annotations_dir) if annotations_dir is not None else \
        Path(split_dir).resolve().parent / "annotations"
    official = find_official_masks(annotations_dir, split)
    missing = [s for s in val if s not in official]
    if missing:
        raise ValueError(f"{len(missing)} validation slide(s) without an official annotation "
                         f"PNG in {annotations_dir}, e.g. {missing[:3]}")
    log.info("official annotation PNGs: %d / %d train, %d / %d validation",
             sum(s in official for s in train), len(train), len(val), len(val))

    annotated = train + val
    check = ann.check_annotations([pairs[s] for s in annotated])
    check.to_csv(out / "annotation_check.csv", index=False)
    log.info("annotations: %d files with overlaps, %d invalid geometries, %d non-polygonal, "
             "%d unclassified (annotation_check.csv)",
             int((check["overlapping_pairs"] > 0).sum()), int(check["invalid"].sum()),
             int(check["non_polygonal"].sum()), int(check["unclassified"].sum()))
    summary_cls = ann.class_summary(check)
    summary_cls.to_csv(out / "annotation_classes.csv", index=False)
    log.info("annotated class names:\n%s", summary_cls.to_string(index=False))
    unknown = set(unclassified_as) - {pairs[s].name for s in annotated}
    if unknown:
        raise ValueError(f"unclassified_as names no train/validation GeoJSON: {sorted(unknown)}")
    uncl = check.loc[check["unclassified"] > 0, ["file", "unclassified"]]
    if len(uncl):
        log.warning("GeoJSON files with unclassified annotations (no class name):\n%s",
                    "\n".join(f"  {f}: {int(n)} annotation(s) -> "
                               f"{unclassified_as.get(f, 'ignored for training')}"
                               for f, n in uncl.itertuples(index=False)))

    maps = pf.feature_maps(annotated + test, features_dir, score_dir, cells_dir,
                           out / "feature_cache", k, d_um, alpha, hops, min_epi, progress)

    # geometry, labels, targets, ground truth (on the PNG grid)
    data = {}
    for s in annotated + test:
        H, W, stride, _ = pf.load_grid(features_dir, s)
        data[s] = dict(stride=stride, wh0=slide_dimensions(slides[s]),
                       size=png_size(split[s][1]), png=split[s][1].name)
    gt_rows, label_rows = [], []
    for s in tqdm(annotated, desc="labels", disable=not progress):
        a = ann.read_annotations(pairs[s], unclassified_as.get(pairs[s].name))
        x = maps[s]
        H, W, stride, _ = pf.load_grid(features_dir, s)
        labels = ann.rasterise(a, H, W, stride)
        grades = sorted({r["code"] for r in a if r["code"] in (1, 2, 3)})
        bits = ann.class_bits(a, H, W, stride)
        conflict = ann.overlap_conflicts(bits)
        tissue = x[pf.CH["tissue"]] > 0
        target, gset = ann.training_targets(
            labels, x[pf.CH["TUM"]], x[pf.CH["epi_count"]], x[pf.CH["tissue"]], grades,
            band, tum_in_grade, tum_pseudo, min_epi, conflict)
        label_rows.append({"slide": s, "split": split[s][0],
                           "annotated_tissue_patches": int((tissue & (bits > 0)).sum()),
                           "overlap_tissue_patches": int((tissue & conflict).sum()),
                           "unclassified_tissue_patches":
                               int((tissue & (labels == ann.UNCLASSIFIED)).sum()),
                           **{f"overlap: {k_}": v for k_, v in
                              ann.conflict_pairs(bits, tissue).items()}})
        data[s].update(target=target, gset=gset,
                       n_pseudo=int(((target == ann.TUMOUR) & (labels == ann.UNANNOTATED)).sum()))
        if s in official:
            gt, dec = ann.decode_mask(official[s])
            if gt.shape[::-1] != tuple(data[s]["size"]):
                raise ValueError(f"{s}: annotation PNG {gt.shape[::-1]} != image PNG "
                                 f"{data[s]['size']}")
            geo = ann.rasterise_to_size(a, data[s]["wh0"], data[s]["size"])
            both = (gt != ann.UNANNOTATED) & (geo != ann.UNANNOTATED) & \
                (geo != ann.UNCLASSIFIED)
            gt_rows.append({"slide": s, "split": split[s][0], **dec,
                            "annotated_official": float((gt != ann.UNANNOTATED).mean()),
                            "annotated_geojson": float((geo != ann.UNANNOTATED).mean()),
                            "agreement": float((gt[both] == geo[both]).mean())
                            if both.any() else float("nan")})
            if s in val:
                data[s]["gt"] = gt

    label_check = pd.DataFrame(label_rows).fillna(0)
    label_check.to_csv(out / "label_check.csv", index=False)
    n_ann = int(label_check["annotated_tissue_patches"].sum())
    n_over = int(label_check["overlap_tissue_patches"].sum())
    n_uncl = int(label_check["unclassified_tissue_patches"].sum())
    pair_cols = [c for c in label_check.columns if c.startswith("overlap: ")]
    if n_over:
        log.warning("%d tissue patches (%.2f%% of the annotated tissue patches, %d slides) "
                    "ignored for training: covered by annotations of different classes; "
                    "by classes: %s (label_check.csv)", n_over, 100 * n_over / max(n_ann, 1),
                    int((label_check["overlap_tissue_patches"] > 0).sum()),
                    {c[9:]: int(label_check[c].sum()) for c in pair_cols})
    if n_uncl:
        log.warning("%d tissue patches (%d slides) ignored for training: unclassified "
                    "annotation", n_uncl,
                    int((label_check["unclassified_tissue_patches"] > 0).sum()))
    gt_check = pd.DataFrame(gt_rows)
    gt_check.to_csv(out / "gt_check.csv", index=False)
    tot = gt_check[["pixels", "exact", "white", "nearest", "unknown"]].sum()
    log.info("official masks: %.4f%% of pixels not an exact palette colour (%.4f%% unknown); "
             "agreement with the GeoJSON on pixels annotated in both: median %.4f, "
             "min %.4f (gt_check.csv)", 100 * (tot["nearest"] + tot["unknown"]) / tot["pixels"],
             100 * tot["unknown"] / tot["pixels"], gt_check["agreement"].median(),
             gt_check["agreement"].min())

    stats = pf.fit_normaliser([maps[s] for s in train])
    (out / "normaliser.json").write_text(json.dumps(stats, indent=1))
    X = {s: pf.normalise(maps[s], stats) for s in maps}
    del maps
    tgt_count = np.asarray(sum(np.bincount(data[s]["target"][data[s]["target"] >= 0]
                                           .astype(np.int64), minlength=3) for s in train))
    n_pseudo = sum(data[s]["n_pseudo"] for s in train)
    log.info("training targets (patches): other %d, normal %d, tumour %d (of which %d "
             "pseudo-labelled)", *tgt_count.tolist(), n_pseudo)

    # model
    model = GradeUNet(len(pf.CHANNELS), tuple(widths), dropout).to(device)
    rf = receptive_field(model.cpu(), len(pf.CHANNELS), 256)[0]
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=max_lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, int(np.ceil(len(train) * crops_per_slide / batch_size)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, epochs=epochs,
                                                steps_per_epoch=steps_per_epoch)
    config = dict(in_channels=len(pf.CHANNELS), widths=list(widths), dropout=dropout,
                  channels=list(pf.CHANNELS), k=k, d_um=d_um, alpha=alpha, hops=hops,
                  min_epi=min_epi, band=band, tum_in_grade=tum_in_grade,
                  tum_pseudo=tum_pseudo, seed=seed)

    mlflow.set_tags({"task": "grade_segmentation", "dataset": "METU-CCTGS",
                     "split": "official (images/train|validation|test)"})
    mlflow.log_params({
        "data/n_train": len(train), "data/n_val": len(val), "data/n_test": len(test),
        "data/split_dir": str(split_dir), "data/features_dir": str(features_dir),
        "data/score_dir": str(score_dir), "data/cells_dir": str(cells_dir),
        "features/channels": ",".join(pf.CHANNELS),
        "features/normalised": ",".join(pf.NORMALISED), "features/min_epi": min_epi,
        "graph/k": k, "graph/d_um": d_um, "graph/symmetrize": "union",
        "graph/katz_alpha": alpha if alpha is not None else 1.0 / (2 * k),
        "graph/harmonic_hops": hops,
        "labels/band_patches": band, "labels/tum_in_grade": tum_in_grade,
        "labels/tum_pseudo": tum_pseudo, "labels/overlap_rule": "ignore",
        "labels/unclassified_rule": "ignore" + (f", set: {json.dumps(unclassified_as)}"
                                                  if unclassified_as else ""),
        "labels/overlap_tissue_patches": n_over, "labels/unclassified_tissue_patches": n_uncl,
        "labels/targets_other": int(tgt_count[0]), "labels/targets_normal": int(tgt_count[1]),
        "labels/targets_tumour": int(tgt_count[2]), "labels/targets_pseudo": n_pseudo,
        "model/name": "GradeUNet", "model/widths": ",".join(map(str, widths)),
        "model/dropout": dropout,
        "model/n_params": sum(p.numel() for p in model.parameters()),
        "model/receptive_field_patches": rf,
        "training/optimizer": "Adam", "training/scheduler": "onecycle",
        "training/max_lr": max_lr, "training/weight_decay": weight_decay,
        "training/epochs": epochs, "training/batch_size": batch_size,
        "training/crop": crop, "training/crops_per_slide": crops_per_slide,
        "training/steps_per_epoch": steps_per_epoch, "training/augmentation": "D4",
        "training/loss": "CE(other/normal/tumour) + cumulative-link set NLL",
        "training/selection_metric": "val/mFscore", "training/seed": seed,
    })
    for f in CODE_FILES:
        p = Path(__file__).with_name(f)
        if p.exists():
            mlflow.log_artifact(str(p), artifact_path="code")
    mlflow.log_params({"data/annotations_dir": str(annotations_dir),
                       "data/val_ground_truth": "official annotation PNGs"})
    mlflow.log_metrics({"gt_check/agreement_median": float(gt_check["agreement"].median()),
                        "gt_check/agreement_min": float(gt_check["agreement"].min()),
                        "gt_check/non_palette_fraction":
                            float((tot["nearest"] + tot["unknown"]) / tot["pixels"])})
    for f in ("split.json", "normaliser.json", "annotation_check.csv", "annotation_classes.csv",
              "gt_check.csv", "label_check.csv"):
        mlflow.log_artifact(str(out / f))

    centres = {s: np.argwhere(data[s]["target"] >= 0) for s in train}
    train_ok = [s for s in train if len(centres[s])]
    ckpt_dir = out / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    def save(path, epoch, metrics):
        torch.save({"model": model.state_dict(), "normaliser": stats, "config": config,
                    "epoch": epoch, "val": metrics}, path)

    def val_predictions():
        return {s: labels_to_size(predict_labels(model, X[s], device), data[s]["stride"],
                                  data[s]["wh0"], data[s]["size"]) for s in val}

    def validate(preds=None):
        preds = preds or val_predictions()
        conf = np.zeros((N_CLASSES, N_CLASSES), np.int64)
        for s in val:
            conf += confusion(data[s]["gt"], preds[s])
        summary, per_class = segmentation_metrics(conf)
        return summary, per_class, conf

    history, best = [], (-1.0, -1)
    bar = tqdm(range(epochs), desc="epochs", disable=not progress)
    for epoch in bar:
        model.train()
        losses = []
        for _ in range(steps_per_epoch):
            xb, tb, gb = [], [], []
            for _ in range(batch_size):
                s = train_ok[rng.integers(len(train_ok))]
                cy, cx = centres[s][rng.integers(len(centres[s]))]
                x, t, g = _d4([_crop(X[s], cy, cx, crop, 0.0),
                               _crop(data[s]["target"], cy, cx, crop, ann.IGNORE),
                               _crop(data[s]["gset"], cy, cx, crop, 0)], rng)
                xb.append(x), tb.append(t), gb.append(g)
            xb = torch.from_numpy(np.stack(xb)).to(device)
            tb = torch.from_numpy(np.stack(tb)).to(device)
            gb = torch.from_numpy(np.stack(gb)).to(device)
            tissue, cum = model(xb)
            loss = ordinal_loss(tissue, cum, tb, gb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        summary, per_class, _ = validate()
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "lr": sched.get_last_lr()[0],
               **summary,
               **{f"{m}/{c}": float(v) for m in per_class.columns
                  for c, v in per_class[m].items()}}
        history.append(row)
        mlflow.log_metrics(_epoch_metrics({k_: v for k_, v in row.items() if "/" not in k_},
                                          per_class), step=epoch)
        if summary["mFscore"] > best[0]:
            best = (summary["mFscore"], epoch)
            save(ckpt_dir / "best.pt", epoch, summary)
        bar.set_postfix_str(f"loss {row['loss']:.3f} mF {summary['mFscore']:.3f} "
                            f"best {best[0]:.3f}@{best[1]}")
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    save(ckpt_dir / "last.pt", epochs - 1, history[-1] if history else {})
    log.info("best epoch %d, validation mFscore %.4f", best[1], best[0])

    # best epoch: metrics, figures, masks
    model.load_state_dict(torch.load(ckpt_dir / "best.pt", map_location=device)["model"])
    preds = val_predictions()
    summary, per_class, conf = validate(preds)
    summary["best_epoch"] = best[1]
    (out / "val_metrics.json").write_text(json.dumps(summary, indent=1))
    per_class.to_csv(out / "val_per_class.csv")
    pd.DataFrame(conf, index=ann.CLASSES, columns=ann.CLASSES).to_csv(out / "val_confusion.csv")
    log.info("validation (best epoch): %s", {k_: round(v, 4) for k_, v in summary.items()})
    log.info("per class:\n%s", per_class.round(4).to_string())

    mlflow.log_metric("best_epoch", best[1])
    mlflow.log_metrics({f"best_model/val/{k_}": v for k_, v in summary.items()
                        if k_ != "best_epoch"})
    mlflow.log_metrics({f"best_model/val/{m}/{c}": float(v) for m in per_class.columns
                        for c, v in per_class[m].items()})
    hist = pd.DataFrame(history)
    _log_figure(gp.learning_curves(hist, best[1]), out, "learning_curves.png")
    _log_figure(gp.per_class_curves(hist, "Fscore", best[1]), out, "val_fscore_per_class.png")
    _log_figure(gp.per_class_curves(hist, "IoU", best[1]), out, "val_iou_per_class.png")
    _log_figure(gp.confusion_figure(conf), out, "val_confusion.png")
    _log_figure(gp.metrics_table(per_class), out, "val_metrics_table.png")
    for s in val:
        _log_figure(gp.mask_comparison(data[s]["gt"], preds[s], data[s]["png"]), out,
                    f"val_masks/{Path(data[s]['png']).stem}.png")
        write_mask(preds[s], out / "val_masks" / data[s]["png"])

    test_paths = []
    for s in tqdm(test, desc="test masks", disable=not progress):
        lab = labels_to_size(predict_labels(model, X[s], device), data[s]["stride"],
                             data[s]["wh0"], data[s]["size"])
        test_paths.append(write_mask(lab, out / "test_masks" / data[s]["png"]))
    zip_path = out / "submission.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in test_paths:
            z.write(p, arcname=p.name)

    for f in ("history.csv", "val_metrics.json", "val_per_class.csv", "val_confusion.csv"):
        mlflow.log_artifact(str(out / f))
    mlflow.log_artifact(str(zip_path), artifact_path="submission")
    log.info("%d test masks -> %s (%.0f min in total)", len(test_paths), zip_path,
             (time.time() - t_start) / 60)
    return {"val": summary, "per_class": per_class, "confusion": conf, "history": hist,
            "split": {"train": train, "val": val, "test": test}, "submission": zip_path,
            "run_id": mlflow.active_run().info.run_id}
