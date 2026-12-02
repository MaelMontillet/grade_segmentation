"""
Patch-grid feature maps of one slide: 1 pixel = one 224 px / 0.25 MPP patch
(56 um), the grid of `extract_features` (cell (y, x) = level-0 origin
``(x, y) * stride_lv0``).

Channels (``CHANNELS``):
    ADI ... TUM           STARC-9 sigmoids (`tissue_type_maps`), raw
    tissue                tissue mask (0 / 1), raw
    epi_count, conn_count epithelial / connective nuclei whose centre is in
                          the patch                                   normalised
    epi_area, epi_eccentricity
                          mean over the patch's epithelial nuclei     normalised
    epi_degree, epi_clustering, epi_katz, epi_harmonic
                          mean over the patch's epithelial nuclei of the
                          node measures of the WHOLE-slide graph
                          (`cell_graph`, k-NN within d)               normalised

Cell-dependent channels (``CELL_CHANNELS``) are defined only where the patch
holds >= ``min_epi`` epithelial nuclei (NaN elsewhere in the raw map; NaN
nucleus values are skipped). Normalisation (`fit_normaliser`, training slides
only): counts over tissue patches, cell channels over the patches where they
are defined; then undefined -> 0 (= the mean) and background -> 0 in every
channel.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

import cell_graph as cg

log = logging.getLogger("patch_features")

STARC9 = ("ADI", "BLD", "FCT", "LYM", "MUC", "MUS", "NCS", "NOR", "TUM")
COUNT_CHANNELS = ("epi_count", "conn_count")
CELL_CHANNELS = ("epi_area", "epi_eccentricity", "epi_degree", "epi_clustering",
                 "epi_katz", "epi_harmonic")
CHANNELS = STARC9 + ("tissue",) + COUNT_CHANNELS + CELL_CHANNELS
NORMALISED = COUNT_CHANNELS + CELL_CHANNELS
CH = {c: i for i, c in enumerate(CHANNELS)}
MIN_EPI = 3
CONNECTIVE = "connective-tissue-cell"
_CELL_COLUMNS = ["x", "y", "x_um", "y_um", "class", "area_um2", "eccentricity"]
_GRAPH_MEASURES = ("degree", "clustering", "katz", "harmonic")


def load_grid(features_dir, stem):
    """``(H, W, stride_lv0, meta)`` of the slide's patch grid."""
    meta = json.loads((Path(features_dir) / stem / "meta.json").read_text())
    H, W = meta["grid_shape"]
    return int(H), int(W), float(meta["stride_lv0"]), meta


def _patch_index(x, y, stride, H, W):
    col = np.floor(np.asarray(x, np.float64) / stride).astype(np.int64)
    row = np.floor(np.asarray(y, np.float64) / stride).astype(np.int64)
    inside = (col >= 0) & (col < W) & (row >= 0) & (row < H)
    return row * W + col, inside


def _patch_mean(flat, values, n):
    values = np.asarray(values, np.float64)
    ok = np.isfinite(values)
    s = np.bincount(flat[ok], weights=values[ok], minlength=n)
    c = np.bincount(flat[ok], minlength=n)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(c > 0, s / c, np.nan)


def slide_feature_map(stem, features_dir, score_dir, cells_dir, k=cg.K, d_um=cg.D_UM,
                      alpha=None, hops=cg.HARMONIC_HOPS, min_epi=MIN_EPI):
    """Raw ``(len(CHANNELS), H, W)`` float32 map of one slide (module docstring)."""
    H, W, stride, _ = load_grid(features_dir, stem)
    sdir = Path(score_dir) / stem
    names = json.loads((sdir / "meta.json").read_text())["label_names"]
    scores = torch.load(sdir / "scores.pt", map_location="cpu").float().numpy()
    tissue = torch.load(sdir / "mask.pt", map_location="cpu").numpy().astype(bool)
    if scores.shape[:2] != (H, W) or tissue.shape != (H, W):
        raise ValueError(f"{stem}: score map {scores.shape[:2]} / mask {tissue.shape} "
                         f"!= feature grid {(H, W)}")
    out = np.zeros((len(CHANNELS), H, W), np.float32)
    for c in STARC9:
        out[CH[c]] = scores[..., names.index(c)]
    out[CH["tissue"]] = tissue
    n = H * W
    tissue_flat = tissue.ravel()

    cells = pd.read_parquet(Path(cells_dir) / stem / "cells.parquet", columns=_CELL_COLUMNS)
    cls = cells["class"].astype(str).to_numpy()
    flat, inside = _patch_index(cells["x"], cells["y"], stride, H, W)
    inside[inside] &= tissue_flat[flat[inside]]
    epi = inside & (cls == cg.EPITHELIAL)
    conn = inside & (cls == CONNECTIVE)
    epi_count = np.bincount(flat[epi], minlength=n)
    out[CH["epi_count"]] = epi_count.reshape(H, W)
    out[CH["conn_count"]] = np.bincount(flat[conn], minlength=n).reshape(H, W)
    defined = (epi_count >= min_epi) & tissue_flat

    def put(name, values):
        v = np.where(defined, values, np.nan)
        out[CH[name]] = v.reshape(H, W)

    put("epi_area", _patch_mean(flat[epi], cells["area_um2"].to_numpy()[epi], n))
    put("epi_eccentricity", _patch_mean(flat[epi], cells["eccentricity"].to_numpy()[epi], n))

    # graph on every epithelial nucleus of the slide; node rows follow the
    # epithelial rows of `cells` in order (load_nodes filters + resets index)
    nodes, _ = cg.cell_graph(cells, k, d_um, alpha=alpha, hops=hops, measures=_GRAPH_MEASURES)
    nflat, ninside = _patch_index(nodes["x"], nodes["y"], stride, H, W)
    ninside[ninside] &= tissue_flat[nflat[ninside]]
    for m in _GRAPH_MEASURES:
        put(f"epi_{m}", _patch_mean(nflat[ninside], nodes[m].to_numpy()[ninside], n))
    return out


def feature_maps(stems, features_dir, score_dir, cells_dir, cache_dir, k=cg.K, d_um=cg.D_UM,
                 alpha=None, hops=cg.HARMONIC_HOPS, min_epi=MIN_EPI, progress=True):
    """``{stem: raw map}``, cached as ``cache_dir/<stem>.npz`` (recomputed when
    the parameters change)."""
    params = json.dumps(dict(k=k, d_um=d_um, alpha=alpha, hops=hops, min_epi=min_epi,
                             channels=CHANNELS), sort_keys=True)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    maps = {}
    for stem in tqdm(stems, desc="feature maps", disable=not progress):
        path = cache_dir / f"{stem}.npz"
        if path.exists():
            with np.load(path) as z:
                if str(z["params"]) == params:
                    maps[stem] = z["x"]
                    continue
        x = slide_feature_map(stem, features_dir, score_dir, cells_dir, k, d_um, alpha,
                              hops, min_epi)
        tmp = path.with_name(path.stem + ".part.npz")
        np.savez_compressed(tmp, x=x, params=np.array(params))
        tmp.replace(path)
        maps[stem] = x
    return maps


def fit_normaliser(maps):
    """``{channel: (mean, std)}`` of the normalised channels over ``maps``
    (training slides): counts on tissue patches, cell channels where defined."""
    stats = {}
    for c in NORMALISED:
        s = s2 = cnt = 0.0
        for x in maps:
            v = x[CH[c]][(x[CH["tissue"]] > 0) & np.isfinite(x[CH[c]])].astype(np.float64)
            s, s2, cnt = s + v.sum(), s2 + (v ** 2).sum(), cnt + v.size
        mean = s / max(cnt, 1)
        std = np.sqrt(max(s2 / max(cnt, 1) - mean ** 2, 0.0))
        stats[c] = (float(mean), float(max(std, 1e-6)))
    return stats


def normalise(x, stats):
    """Raw map -> network input: z-score, undefined -> 0, background -> 0."""
    y = x.astype(np.float32).copy()
    for c, (mean, std) in stats.items():
        y[CH[c]] = (y[CH[c]] - mean) / std
    y[~np.isfinite(y)] = 0.0
    y[:, x[CH["tissue"]] <= 0] = 0.0
    return y
