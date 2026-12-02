"""
Virchow2 ("all") features of METU-CCTGS slides, over the tissue, as 224 px /
0.25 MPP tiles built from 0.5 MPP information - identically for every slide,
whether it was scanned at ~0.25 or ~0.5 MPP. Used for tissue-type predictions
(a model trained on 224 px / 0.25 MPP STARC-9 patches), so the grid is
non-overlapping (stride = patch size).

Per tile (56 um x 56 um):
    1. primacode reads it at level 0: ``round(224 * 0.25 / mpp0)`` px
       (~222 px on a 0.2527 MPP slide, 112 px on a 0.5 MPP one);
    2. `DegradedExtractor` brings it to 112 px = 0.5 MPP (bicubic,
       antialiased) - a no-op on 0.5 MPP slides, which are already there;
    3. Virchow2's own transform upscales it to 224 px = 0.25 MPP (bicubic,
       antialiased).
So from step 2 on, a ~0.25 MPP slide and a ~0.5 MPP slide go through exactly
the same operations on the same 0.5 MPP information: the 0.25 MPP slides lose
their extra detail on purpose, so the scanner resolution is not visible in the
features.

A thin wrapper around `primacode.tissue_masking.patch_extraction` (unchanged):
it calls `extract_all_features_from_NCT_tissues`, so we get primacode's mask
(grayscale threshold + NCT-CRC-100K BACK removal + small-object removal), its
resumability, and its OOM / per-slide error handling. The 0.5 MPP step is
added by wrapping the extractor, not by changing primacode.

Accepted slides: level-0 MPP within 0.02 of 0.25 or of 0.5 (``mpp0`` is kept
in each ``meta.json``; ``extractor`` there reads "virchow2_from_0.5mpp").

Usage (primacode environment):

    from extract_features import extract_features
    result = extract_features(slide_paths, "/path/to/features/virchow2_0.25mpp")

Output, one folder per slide (keyed by the .svs file stem):

    out_dir/<slide_stem>/features.pt   (N, 2560) float16  [cls | mean patch]
                         coords.pt     (N, 2) int64, (x, y) in patch units
                         tissue.pt     (N, 9) NCT tissue-type probabilities
                         mask.png      patch-grid mask (1 px = 1 patch)
                         meta.json     mpp0, stride_lv0, grid_shape, ...
    out_dir/extraction.log             MPP rejections and extraction failures

Patch i covers level-0 pixels [coords[i] * stride_lv0, + read_size_lv0)
(both in meta.json; stride_lv0 is a float, 224 * 0.25 / mpp0).
"""

import logging
from pathlib import Path
from types import SimpleNamespace

import openslide
import torch
import torchvision.transforms.functional as TF

from primacode.tissue_masking.patch_extraction import (
    extract_all_features_from_NCT_tissues,
)

TARGET_MPP = 0.25                 # grid / tile resolution fed to Virchow2
SOURCE_MPP = 0.5                  # information every tile is reduced to
ACCEPTED_MPP0 = (0.25, 0.5)       # level-0 resolutions we accept
MPP_TOLERANCE = 0.02
MIN_AREA_MM2 = 0.5   # both the rough mask and the final tissue mask

log = logging.getLogger("extract_features")
log.setLevel(logging.INFO)
if not log.handlers:
    _console = logging.StreamHandler()
    _console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(_console)


class DegradedExtractor(torch.nn.Module):
    """Extractor that first reduces every tile to ``size`` px (0.5 MPP).

    primacode hands the extractor ``(B, 3, H, W)`` floats in [0, 1], at
    TARGET_MPP-equivalent field of view but at whatever pixel size the slide
    gave. Resizing to ``size`` puts every slide at SOURCE_MPP; the wrapped
    extractor's transform then brings it back to its 224 px input. Tiles
    already at ``size`` px (0.5 MPP slides) are passed through untouched.

    Exposes the attributes primacode reads (``chosen_token``, ``out_dim``,
    ``name``).
    """

    def __init__(self, extractor, size):
        super().__init__()
        self.extractor = extractor
        self.size = int(size)
        self.chosen_token = getattr(extractor, "chosen_token", None)
        self.out_dim = extractor.out_dim
        self.name = f"{extractor.name}_from_{SOURCE_MPP}mpp"

    def forward(self, images):
        if images.shape[-2:] != (self.size, self.size):
            images = TF.resize(images, [self.size, self.size],
                               interpolation=TF.InterpolationMode.BICUBIC,
                               antialias=True).clamp_(0.0, 1.0)
        return self.extractor(images)


def check_mpp(slide, accepted=ACCEPTED_MPP0, tol=MPP_TOLERANCE):
    """Raise if the level-0 MPP is missing or not within tol of an accepted one."""
    for key in ("openslide.mpp-x", "openslide.mpp-y"):
        value = slide.properties.get(key)
        if value is None:
            raise ValueError(f"{key} is missing")
        try:
            mpp = float(value)
        except ValueError:
            raise ValueError(f"{key}={value!r} is not a number")
        if not any(abs(mpp - a) <= tol for a in accepted):
            raise ValueError(f"{key}={mpp:.4f} is not within {tol} of any of "
                             f"{list(accepted)}")


def extract_features(slide_paths, out_dir, patch_size=224,
                     min_area_mm2=MIN_AREA_MM2, batch_size=512, num_workers=8,
                     device="cuda", autocast=True, overwrite=False):
    """Extract Virchow2 features (224 px / 0.25 MPP tiles from 0.5 MPP
    information) of every slide into ``out_dir/<stem>/``.

    Args:
        slide_paths: iterable of .svs paths (unique file stems).
        out_dir: output directory.
        patch_size: patch size in pixels at 0.25 MPP, also the stride. 224 is
            Virchow2's input size and the tissue model's training size.
        min_area_mm2: minimum connected tissue area, for both masks.
        autocast: fp16 autocast for the backbone (features are stored in fp16
            either way).
        overwrite: re-extract slides that are already complete.

    Slides whose MPP is missing or not within 0.02 of 0.25 or 0.5 are skipped. Every
    rejection and failure is logged to ``out_dir/extraction.log``.

    Returns:
        dict with ``done`` (stems extracted in this run), ``failed``
        (``(stem, message)``, extraction errors) and ``rejected``
        (``(path, message)``, unreadable slide or bad MPP).
    """
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(out / "extraction.log")
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(file_handler)

    try:
        paths = [Path(p) for p in slide_paths]
        stems = [p.stem for p in paths]
        dupes = sorted({s for s in stems if stems.count(s) > 1})
        if dupes:
            raise ValueError(f"slide stems must be unique (output key): {dupes}")

        # primacode writes save_dir/<patient_id>/<crb_number>/. Using out's
        # parent as save_dir and its name as patient_id gives out/<stem>/.
        individuals, rejected = [], []
        for path in paths:
            try:
                slide = openslide.OpenSlide(str(path))
                check_mpp(slide)
            except Exception as e:
                log.error("SKIPPED %s: %s", path, e)
                rejected.append((str(path), str(e)))
                continue
            individuals.append(SimpleNamespace(
                patient_id=out.name, images=[slide], crb_numbers=[path.stem]))
        log.info("%d slide(s) pass the MPP check, %d rejected",
                 len(individuals), len(rejected))

        from primacode.extractors.virchow2 import Virchow2
        extractor = DegradedExtractor(
            Virchow2("all"), size=round(patch_size * TARGET_MPP / SOURCE_MPP))

        # mpp=TARGET_MPP: the grid and field of view are 224 px at 0.25 MPP
        # (stride = patch size); the extractor reduces each tile to 0.5 MPP
        # before Virchow2 sees it (see module docstring).
        done, failed = extract_all_features_from_NCT_tissues(
            individuals, out.parent, mpp=TARGET_MPP, patch_size=patch_size,
            extractor=extractor,
            min_area_mm2=min_area_mm2, basic_min_area_mm2=min_area_mm2,
            batch_size=batch_size, num_workers=num_workers, device=device,
            dtype=torch.float16, autocast=autocast, overwrite=overwrite)

        failed = [(stem, msg) for _, stem, msg in failed]
        for stem, msg in failed:
            log.error("FAILED %s: %s", stem, msg)
        log.info("%d extracted, %d failed, %d rejected (MPP)",
                 len(done), len(failed), len(rejected))
        return {"done": [stem for _, stem in done], "failed": failed,
                "rejected": rejected}
    finally:
        log.removeHandler(file_handler)
        file_handler.close()
