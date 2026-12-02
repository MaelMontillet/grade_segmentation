"""
HoVerNeXt nucleus segmentation + classification (Lizard classes) of METU-CCTGS
slides, restricted to the tissue mask computed by `extract_features`.

A thin wrapper around `primacode.biomarkers.cells.hovernext_run.process_slide`,
so the run (our HoVerNeXt fork, its own env, a subprocess), its parameters
(``HN_PARAMS``: lizard_convnextv2_base, 8 seeded TTA views, tiles read at
exactly 0.5 MPP) and its outputs are primacode's. HoVerNeXt reads every slide
at 0.5 MPP, so ~0.25 and ~0.5 MPP slides are processed the same way.

Usage (primacode environment):

    from segment_cells import segment_cells
    result = segment_cells(slide_paths, "/path/to/features/virchow2_0.25mpp",
                           "/path/to/cells/hovernext", gpu=0)

Output:

    out_dir/<slide_stem>/cells.parquet  one row per nucleus: id, level-0 x/y (px
                                        and um), class, 7 scores, 7 votes,
                                        morphology
                         pinst_pp.zip   HoVerNeXt instance map (0.5 MPP), outlines
                         meta.json      frame, parameters, counts, ``complete``
                         hovernext.log  HoVerNeXt's stdout / stderr
    geojson_dir/<out_dir name>_<slide_stem>_points.geojson
                                        QuPath points, one annotation per class,
                                        nuclei inside the tissue mask only
    out_dir/segmentation.log            MPP rejections and failures

Resumable: slides whose ``meta.json`` says ``complete`` are skipped, and an
interrupted slide restarts from what HoVerNeXt already wrote.
"""

import logging
from pathlib import Path

import openslide
from tqdm.auto import tqdm

from primacode.biomarkers.cells import hovernext_run as hnr
from primacode.tissue_masking.patch_extraction import is_extracted

from extract_features import check_mpp

log = logging.getLogger("segment_cells")
log.setLevel(logging.INFO)
if not log.handlers:
    _console = logging.StreamHandler()
    _console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(_console)


def segment_cells(slide_paths, features_dir, out_dir, geojson_dir=None, gpu=0,
                  geojson=("points",), overwrite=False, skip_errors=True,
                  hn_params=None, progress=True):
    """Run HoVerNeXt on every slide, on the tissue mask of its feature extraction.

    Args:
        slide_paths: iterable of .svs paths (unique file stems).
        features_dir: the ``out_dir`` given to `extract_features`; the mask is
            ``features_dir/<slide_stem>/mask.png`` (+ ``meta.json``). Slides
            without a complete extraction are reported as pending.
        out_dir: cell outputs, ``out_dir/<slide_stem>/``.
        geojson_dir: where the GeoJSON goes (default ``out_dir/geojson``).
        gpu: GPU index (run two processes on two halves of the list to use
            two GPUs).
        geojson: formats among "points", "class-polygons" (one outline
            annotation per class), "polygons" (one detection per nucleus,
            heavy); () for none.
        overwrite: recompute slides that are already complete.
        skip_errors: log a failed slide and continue.
        hn_params: overrides of primacode's ``HN_PARAMS`` (e.g. ``pp_workers``
            after an out-of-memory kill).
        progress: a bar over the slides; primacode adds a transient one over
            the steps of the current slide, with HoVerNeXt's inference /
            post-processing nested under it.

    Returns:
        dict with ``computed`` and ``done`` (stems computed now / already
        complete), ``pending`` (stems without extracted features),
        ``failed`` (``(stem, message)``) and ``rejected`` (``(path, message)``,
        unreadable slide or bad MPP).
    """
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    features_dir = Path(features_dir).resolve()
    geojson_dir = Path(geojson_dir) if geojson_dir is not None else out / "geojson"
    file_handler = logging.FileHandler(out / "segmentation.log")
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(file_handler)

    result = {"computed": [], "done": [], "pending": [], "failed": [], "rejected": []}
    try:
        paths = [Path(p) for p in slide_paths]
        stems = [p.stem for p in paths]
        dupes = sorted({s for s in stems if stems.count(s) > 1})
        if dupes:
            raise ValueError(f"slide stems must be unique (output key): {dupes}")

        bar = tqdm(paths, desc="HoVerNeXt slides", disable=not progress)
        for path in bar:
            stem = path.stem
            bar.set_postfix_str(f"{stem} | " + " ".join(
                f"{k} {len(v)}" for k, v in result.items()))
            feat_dir = features_dir / stem
            if not is_extracted(feat_dir) or not (feat_dir / "mask.png").exists():
                log.warning("PENDING %s: no complete extraction in %s", stem, feat_dir)
                result["pending"].append(stem)
                continue
            try:
                slide = openslide.OpenSlide(str(path))
                check_mpp(slide)
                properties = dict(slide.properties)
                slide.close()
            except Exception as e:
                log.error("SKIPPED %s: %s", path, e)
                result["rejected"].append((str(path), str(e)))
                continue

            # primacode writes out_root/<patient_id>/<crb_number>/: out's parent
            # and name give out/<stem>/, as in extract_features.
            try:
                status = hnr.process_slide(
                    path, properties, out.name, stem, out_root=out.parent, gpu=gpu,
                    tissue_mask=feat_dir / "mask.png", geojson=tuple(geojson),
                    geojson_dir=geojson_dir, overwrite=overwrite,
                    hn_params=hn_params, progress=progress)
            except Exception as e:
                if not skip_errors:
                    raise
                msg = f"{type(e).__name__}: {e}"
                log.error("FAILED %s: %s (see %s)", stem, msg,
                          out / stem / hnr.LOG_FILE)
                result["failed"].append((stem, msg))
                continue
            result[status].append(stem)
        bar.set_postfix_str(" ".join(f"{k} {len(v)}" for k, v in result.items()))
        bar.close()

        log.info("%d computed, %d already done, %d pending (no features), "
                 "%d failed, %d rejected (MPP)",
                 *(len(result[k]) for k in ("computed", "done", "pending",
                                            "failed", "rejected")))
        return result
    finally:
        log.removeHandler(file_handler)
        file_handler.close()
