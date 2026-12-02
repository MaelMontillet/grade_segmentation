"""
STARC-9 tissue-type score maps of every METU-CCTGS slide whose Virchow2
features were extracted by `extract_features.extract_features`.

A thin wrapper around `primacode.tissue_type.score_maps.save_all_score_maps`
(model "starc9": the STARC-9 grid head, 224 px / 0.25 MPP, 9 independent
sigmoids). It finds the complete extractions in ``features_dir`` and maps
them to primacode's ``<patient_id>/<crb_number>`` layout the same way
`extract_features` does (patient_id = name of ``features_dir``, crb_number =
slide stem).

Usage (primacode environment):

    from tissue_type_maps import extract_score_maps
    head_dir, done, pending, failed = extract_score_maps(
        "/path/to/features/virchow2_0.25mpp", "/path/to/score_maps")

Output:

    cache_dir/<head name>/manifest.json
    cache_dir/<head name>/<features_dir name>/<slide_stem>/
        scores.pt   (H, W, 9) float16, channels in meta["label_names"] order
                    (ADI BLD FCT LYM MUC MUS NCS NOR TUM), 0 off tissue
        mask.pt     (H, W) bool, the tiles that were extracted
        meta.json   the features' meta.json + the head description

The (H, W) grid is the features' patch grid: cell (y, x) is the tile at
level-0 origin ``(x, y) * stride_lv0`` (stride_lv0 in meta.json).
"""

from pathlib import Path
from types import SimpleNamespace

from primacode.tissue_masking.patch_extraction import is_extracted
from primacode.tissue_type.score_maps import save_all_score_maps


def extract_score_maps(features_dir, cache_dir, device="cuda", batch_size=16384,
                       overwrite=False, skip_errors=True):
    """Score maps of every slide extracted in ``features_dir``.

    Args:
        features_dir: the ``out_dir`` given to `extract_features`
            (``features_dir/<slide_stem>/``).
        cache_dir: where the maps go; use a directory dedicated to this
            dataset (primacode refuses to mix feature sets in one head dir).
        overwrite: recompute maps that already exist.
        skip_errors: report and continue past a slide that fails.

    Resumable: existing maps are skipped, and slides whose extraction is not
    complete yet are reported as pending, so it can be re-run.

    Returns:
        ``(head_dir, done, pending, failed)`` as `save_all_score_maps`; slides
        are ``(patient_id, slide_stem)``.
    """
    features_dir = Path(features_dir).resolve()
    stems = sorted(d.name for d in features_dir.iterdir()
                   if d.is_dir() and is_extracted(d))
    if not stems:
        raise FileNotFoundError(f"no extracted slide in {features_dir}")
    print(f"{len(stems)} extracted slide(s) in {features_dir}", flush=True)

    # Same mapping as extract_features: <parent>/<patient_id>/<crb_number>
    # with patient_id = features_dir.name and crb_number = slide stem.
    individual = SimpleNamespace(patient_id=features_dir.name, crb_numbers=stems)
    return save_all_score_maps(
        [individual], features_dir.parent, cache_dir, device=device,
        batch_size=batch_size, overwrite=overwrite, skip_errors=skip_errors,
        model="starc9")
