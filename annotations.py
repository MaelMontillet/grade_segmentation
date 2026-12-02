"""
METU-CCTGS annotations (QuPath GeoJSON, level-0 pixels) -> label maps on the
patch grid, the challenge's classes, and the training targets.

Classes, in the challenge's order (``CLASSES``): 0 Others, 1 T-G1, 2 T-G2,
3 T-G3, 4 Normal mucosa. As in the authors' `s3_wsi_patchify.py`, an
annotation named anything else (AT, LP, MP, ...) is Others; unannotated
pixels are ``UNANNOTATED`` (255, ignored by the metrics, mmseg's ignore
index). Later annotations are drawn over earlier ones, as there; unlike
there, polygon holes are respected.

Training targets (`training_targets`), per patch:
    background, or within ``band`` patches of an annotation boundary  ignored
    T-Gk annotation, TUM score >= 0.5                     tumour, grade {Gk}
    T-Gk annotation, TUM score < 0.5                      ignored
    Normal mucosa                                         normal
    other annotation (AT / LP / MP ...)                   other
    unannotated, >= min_epi epithelial nuclei, TUM > 0.85 tumour, grade in the
                                                          set annotated on the
                                                          slide (all 3 if none)
    unannotated, otherwise                                other
    covered by annotations of different classes, or by an
    unclassified annotation                               ignored
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from affine import Affine
from rasterio.features import rasterize
from scipy.ndimage import maximum_filter, minimum_filter
from shapely.geometry import shape

CLASSES = ("Others", "T-G1", "T-G2", "T-G3", "Normal mucosa")
CODES = {"T-G1": 1, "T-G2": 2, "T-G3": 3, "Normal mucosa": 4}   # other names -> 0
UNANNOTATED = 255
UNCLASSIFIED = 254   # annotation without a class name: never a training target
# BGR, as the submission asks (cv2.imwrite writes it as the palette's colours)
PALETTE_BGR = np.array([[0, 0, 0], [0, 192, 0], [32, 224, 255], [0, 0, 255], [255, 32, 0]],
                       np.uint8)
# training targets
OTHER, NORMAL, TUMOUR, IGNORE = 0, 1, 2, -1


def _features(data):
    if isinstance(data, list):
        return data
    if data.get("type") == "FeatureCollection":
        return data["features"]
    return [data]


def _polygonal(geom):
    """Polygonal part of a geometry (made valid), or None."""
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    if geom.geom_type == "GeometryCollection":
        polys = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
        return shapely.union_all(polys) if polys else None
    return None


def read_annotations(path, unclassified_as=None):
    """``[{"name", "code", "geometry"}, ...]`` in file order (polygonal only).
    unclassified_as: class name given to the annotations without one (None:
    they stay ``UNCLASSIFIED``, ignored for training)."""
    out = []
    for f in _features(json.loads(Path(path).read_text())):
        cls = (f.get("properties") or {}).get("classification") or {}
        name = cls.get("name") if isinstance(cls, dict) else cls
        geom = _polygonal(shape(f["geometry"])) if f.get("geometry") else None
        if geom is None or geom.is_empty:
            continue
        if name is None and unclassified_as is not None:
            name = unclassified_as
        code = UNCLASSIFIED if name is None else CODES.get(name, 0)
        out.append({"name": name, "code": code, "geometry": geom})
    return out


def check_annotations(geojson_paths):
    """One row per GeoJSON: annotations per class name, non-polygonal /
    invalid / unclassified features, and overlaps (pairs of annotations whose
    intersection has a positive area, and that area in level-0 px^2)."""
    rows = []
    for path in geojson_paths:
        path = Path(path)
        feats = _features(json.loads(path.read_text()))
        names, geoms = Counter(), []
        n_poly = n_invalid = n_unclassified = 0
        for f in feats:
            cls = (f.get("properties") or {}).get("classification") or {}
            name = cls.get("name") if isinstance(cls, dict) else cls
            if not f.get("geometry"):
                continue
            g = shape(f["geometry"])
            if g.geom_type not in ("Polygon", "MultiPolygon"):
                n_poly += 1
                continue
            n_invalid += not g.is_valid
            n_unclassified += name is None
            names[str(name)] += 1
            geoms.append(_polygonal(g))
        geoms = [g for g in geoms if g is not None and not g.is_empty]
        pairs, area = 0, 0.0
        if len(geoms) > 1:
            tree = shapely.STRtree(geoms)
            i, j = tree.query(geoms, predicate="intersects")
            for a, b in zip(i[i < j], j[i < j]):
                inter = geoms[a].intersection(geoms[b]).area
                if inter > 0:
                    pairs, area = pairs + 1, area + inter
        rows.append({"file": path.name, "n_annotations": len(geoms), **dict(names),
                     "non_polygonal": n_poly, "invalid": n_invalid,
                     "unclassified": n_unclassified, "overlapping_pairs": pairs,
                     "overlap_area_px2": round(area, 1)})
    return pd.DataFrame(rows).fillna(0)


def class_summary(check):
    """Every class name of `check_annotations`' table: annotations, files, and
    what it becomes (challenge class; any other name is Others, a certain
    training target, not the partial "unannotated" rule)."""
    fixed = {"file", "n_annotations", "non_polygonal", "invalid", "unclassified",
             "overlapping_pairs", "overlap_area_px2"}
    rows = []
    for name in (c for c in check.columns if c not in fixed):
        n = check[name].astype(int)
        if name == "None":
            role = "unclassified: ignored (unless unclassified_as)"
        elif name in CODES:
            role = name
        else:
            role = "Others (certain)"
        rows.append({"class name": name, "annotations": int(n.sum()),
                     "files": int((n > 0).sum()), "used as": role})
    return pd.DataFrame(rows).sort_values("annotations", ascending=False)


def rasterise(annotations, H, W, stride, subdiv=1):
    """(H * subdiv, W * subdiv) uint8 class map, the class of each sub-cell's
    centre (patch-centre rule for subdiv=1)."""
    shapes = [(a["geometry"], a["code"]) for a in annotations]
    if not shapes:
        return np.full((H * subdiv, W * subdiv), UNANNOTATED, np.uint8)
    step = stride / subdiv
    return rasterize(shapes, out_shape=(H * subdiv, W * subdiv),
                     transform=Affine(step, 0, 0, 0, step, 0), fill=UNANNOTATED,
                     all_touched=False, dtype=np.uint8)


def rasterise_to_size(annotations, level0_wh, size_wh):
    """(h, w) uint8 class map on an image of ``size_wh`` covering the whole
    level-0 slide ``level0_wh`` (the downsampled PNGs of the dataset): the
    class of each pixel's centre."""
    (W0, H0), (w, h) = level0_wh, size_wh
    shapes = [(a["geometry"], a["code"]) for a in annotations]
    if not shapes:
        return np.full((h, w), UNANNOTATED, np.uint8)
    return rasterize(shapes, out_shape=(h, w), transform=Affine(W0 / w, 0, 0, 0, H0 / h, 0),
                     fill=UNANNOTATED, all_touched=False, dtype=np.uint8)


PALETTE_RGB = PALETTE_BGR[:, ::-1]
WHITE = (255, 255, 255)          # unannotated in the authors' masks


def decode_mask(path, max_dist=40.0):
    """Official annotation PNG (RGB colour codes) -> ``(labels, stats)``.

    Exact palette colours -> their class; white -> ``UNANNOTATED``; other
    colours (e.g. blended by a resize) -> the nearest palette colour if within
    ``max_dist`` (RGB Euclidean), else ``UNANNOTATED``. ``stats`` counts the
    pixels of each case (to check the decoding: "nearest" and "unknown" should
    be ~0)."""
    from PIL import Image
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB")).astype(np.int16)
    flat = rgb.reshape(-1, 3)
    pal = np.vstack([PALETTE_RGB.astype(np.int16), np.array(WHITE, np.int16)])
    d2 = ((flat[:, None, :] - pal[None]).astype(np.int32) ** 2).sum(-1)   # (N, 6)
    nearest, dist = d2.argmin(1), np.sqrt(d2.min(1))
    labels = np.where(nearest == len(CLASSES), UNANNOTATED, nearest).astype(np.uint8)
    labels[dist > max_dist] = UNANNOTATED
    exact = dist == 0
    stats = {"pixels": int(flat.shape[0]),
             "exact": int((exact & (nearest < len(CLASSES))).sum()),
             "white": int((exact & (nearest == len(CLASSES))).sum()),
             "nearest": int((~exact & (dist <= max_dist)).sum()),
             "unknown": int((dist > max_dist).sum())}
    return labels.reshape(rgb.shape[:2]), stats


_BIT = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, UNCLASSIFIED: 5}
_BIT_NAMES = list(CLASSES) + ["unclassified"]
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def class_bits(annotations, H, W, stride):
    """(H, W) uint8: bit c set if an annotation of class c covers the patch
    centre (bits 0-4: ``CLASSES``, bit 5: unclassified)."""
    bits = np.zeros((H, W), np.uint8)
    for a in annotations:
        m = rasterize([(a["geometry"], 1)], out_shape=(H, W),
                      transform=Affine(stride, 0, 0, 0, stride, 0), fill=0, dtype=np.uint8)
        bits[m > 0] |= np.uint8(1 << _BIT[a["code"]])
    return bits


def overlap_conflicts(bits):
    """Patches covered by annotations of more than one class."""
    return _POPCOUNT[bits] > 1


def conflict_pairs(bits, mask):
    """``{"T-G2 + T-G3": n patches, ...}`` over the conflicting patches in ``mask``."""
    vals, counts = np.unique(bits[mask & overlap_conflicts(bits)], return_counts=True)
    return {" + ".join(n for i, n in enumerate(_BIT_NAMES) if v >> i & 1): int(c)
            for v, c in zip(vals, counts)}


def boundary_band(labels, band=2):
    """Patches within ``band`` patches (Euclidean, both sides) of a change of
    annotation label (unannotated counts as a label)."""
    if band <= 0:
        return np.zeros(labels.shape, bool)
    yy, xx = np.mgrid[-band:band + 1, -band:band + 1]
    fp = yy ** 2 + xx ** 2 <= band ** 2
    return maximum_filter(labels, footprint=fp, mode="nearest") != \
        minimum_filter(labels, footprint=fp, mode="nearest")


def training_targets(labels, tum, epi_count, tissue, annotated_grades, band=2,
                     tum_in_grade=0.5, tum_pseudo=0.85, min_epi=3, conflict=None):
    """``(target, grade_set)``: target in {OTHER, NORMAL, TUMOUR, IGNORE} (int8)
    and the allowed grades as bits (1: G1, 2: G2, 4: G3) for TUMOUR patches.

    labels: patch-centre label map (`rasterise`, subdiv=1); tum, epi_count,
    tissue: the slide's TUM score, epithelial count and tissue mask on the same
    grid; annotated_grades: grade codes (1-3) annotated on the slide;
    conflict: patches covered by annotations of different classes -> ignored
    (unclassified annotations, ``UNCLASSIFIED`` in labels, are ignored too)."""
    target = np.full(labels.shape, IGNORE, np.int8)
    gset = np.zeros(labels.shape, np.uint8)
    ok = (tissue > 0) & ~boundary_band(labels, band)
    for k in (1, 2, 3):
        sel = ok & (labels == k) & (tum >= tum_in_grade)
        target[sel], gset[sel] = TUMOUR, 1 << (k - 1)
    target[ok & (labels == 4)] = NORMAL
    target[ok & (labels == 0)] = OTHER
    un = ok & (labels == UNANNOTATED)
    pseudo = un & (epi_count >= min_epi) & (tum > tum_pseudo)
    bits = sum(1 << (k - 1) for k in set(annotated_grades) if k in (1, 2, 3)) or 7
    target[pseudo], gset[pseudo] = TUMOUR, bits
    target[un & ~pseudo] = OTHER
    if conflict is not None:
        target[conflict] = IGNORE
    return target, gset
