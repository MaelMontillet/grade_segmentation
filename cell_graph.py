"""
Whole-slide epithelial cell graph ("Cells are actors", Zamanitajeddin et al.,
MICCAI 2021) on the HoVerNeXt ``cells.parquet`` of `segment_cells`, its node
measures, and a QuPath GeoJSON export to look at it.

Graph: nodes are the epithelial nuclei; i -- j is an edge if ``D(i, j) < d`` and
j is among the k nearest neighbours of i (the paper's rule, which is directed),
made undirected by the union (``symmetrize="union"``: kept if either end chose
the other, what building the paper's edges into an undirected graph gives) or
the intersection (``"mutual"``: both must choose each other, degree <= k).
Distances in um (level-0 ``x_um``/``y_um``), so 0.25 and 0.5 MPP slides get the
same graph.

Node measures (all on the WHOLE-slide graph, cost ~linear in the nodes):
    degree          number of neighbours
    clustering      local clustering coefficient, 2 T(i) / (deg (deg - 1)),
                    NaN (undefined) for degree < 2
    katz            unnormalised Katz centrality, x = 1 + alpha A x (beta = 1);
                    alpha = 1 / (2k) by default: a walk's weight at least halves
                    at each hop, so x ~ the degree smoothed over ~3 hops
    harmonic        harmonic centrality truncated at ``hops``:
                    sum over j at hop distance 1..hops of 1 / hop(i, j)
    component_size  nodes in i's connected component

Usage (primacode environment):

    from cell_graph import cell_graph, export_graph_geojson, nn_distance_table
    nn_distance_table(cells_dir)               # to choose d (see docstring)
    export_graph_geojson(cells_dir, "graph.geojson", k=8, d_um=20,
                         region=(x0, y0, x1, y1))   # level-0 px, QuPath frame
"""

import logging
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from primacode.biomarkers.cells.hovernext import _AtomicGeoJSON, load_cell_table

log = logging.getLogger("cell_graph")
log.setLevel(logging.INFO)
if not log.handlers:
    _console = logging.StreamHandler()
    _console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(_console)

EPITHELIAL = "epithelial-cell"
K = 8                 # neighbours per node (cap)
D_UM = 20.0           # edge radius, um
HARMONIC_HOPS = 5     # truncation of the harmonic centrality, hops
MEASURES = ("degree", "clustering", "katz", "harmonic", "component_size")


# --------------------------------------------------------------------------- #
# nodes
# --------------------------------------------------------------------------- #
def load_nodes(cells, classes=(EPITHELIAL,), min_score=None):
    """Cell table (``cells.parquet``, its directory, or a DataFrame) restricted
    to ``classes``; ``min_score``: also drop nuclei whose score for their class
    is below it (None: keep every nucleus HoVerNeXt labelled so)."""
    if not isinstance(cells, pd.DataFrame):
        cells = load_cell_table(cells)
    sel = cells["class"].isin(classes).to_numpy()
    if min_score is not None:
        score = np.zeros(len(cells))
        for c in classes:
            col = "score_" + c.replace("-", "_")
            is_c = (cells["class"] == c).to_numpy()
            score[is_c] = cells.loc[is_c, col].to_numpy()
        sel &= score >= min_score
    return cells.loc[sel].reset_index(drop=True)


def nn_distance_table(cells, ks=(1, 2, 4, 6, 8, 10, 12), quantiles=(.1, .25, .5, .75, .9),
                      classes=(EPITHELIAL,), min_score=None):
    """Quantiles (rows: k-th neighbour, columns: quantile) of the distance in um
    from each node to its k-th nearest node -- to choose ``d``: it should sit
    above the k-th neighbour distance inside epithelium (so k, not d, limits the
    degree in dense tumour) and below the gaps one does not want to bridge
    (lumen, stroma between glands). Prints nothing that identifies the slide."""
    nodes = load_nodes(cells, classes, min_score)
    xy = nodes[["x_um", "y_um"]].to_numpy(np.float64)
    dist, _ = cKDTree(xy).query(xy, k=max(ks) + 1, workers=-1)
    table = pd.DataFrame({q: [np.quantile(dist[:, k], q) for k in ks] for q in quantiles},
                         index=pd.Index(ks, name="k-th NN"))
    table.columns.name = f"quantile (um, {len(xy)} nodes)"
    return table.round(1)


# --------------------------------------------------------------------------- #
# graph
# --------------------------------------------------------------------------- #
def build_graph(xy_um, k=K, d_um=D_UM, symmetrize="union"):
    """Symmetric 0/1 CSR adjacency (float32) of the k-NN-within-d graph."""
    xy_um = np.asarray(xy_um, np.float64)
    n = len(xy_um)
    if n < 2:
        return sp.csr_matrix((n, n), dtype=np.float32)
    kq = min(k + 1, n)
    dist, idx = cKDTree(xy_um).query(xy_um, k=kq, distance_upper_bound=d_um, workers=-1)
    rows = np.repeat(np.arange(n), kq).reshape(n, kq)
    ok = (idx < n) & (idx != rows) & (dist < d_um)
    ok &= np.cumsum(ok, axis=1) <= k          # self not returned first (duplicates)
    C = sp.csr_matrix((np.ones(ok.sum(), np.float32), (rows[ok], idx[ok])), shape=(n, n))
    if symmetrize == "union":
        A = C.maximum(C.T)
    elif symmetrize == "mutual":
        A = C.multiply(C.T)
    else:
        raise ValueError(f"symmetrize must be 'union' or 'mutual', not {symmetrize!r}")
    A = sp.csr_matrix(A, dtype=np.float32)
    A.eliminate_zeros()
    A.sort_indices()
    return A


def clustering_coefficient(A):
    deg = np.diff(A.indptr).astype(np.float64)
    tri2 = np.asarray((A @ A).multiply(A).sum(axis=1)).ravel()   # 2 x triangles
    with np.errstate(divide="ignore", invalid="ignore"):
        cc = np.where(deg > 1, tri2 / (deg * (deg - 1)), np.nan)   # undefined below 2
    return cc


def katz_centrality(A, alpha, tol=1e-6, max_iter=1000):
    """x = 1 + alpha A x by fixed-point iteration (unnormalised, beta = 1, so a
    value does not depend on the size of the slide). Raises if alpha >= 1 / lambda_max."""
    x = np.ones(A.shape[0])
    dx_prev = None
    for it in range(max_iter):
        x_new = 1.0 + alpha * (A @ x)
        dx = np.abs(x_new - x).max()
        x = x_new
        if dx < tol:
            return x
        if dx_prev and it > 50 and dx / dx_prev >= 1.0:
            break
        dx_prev = dx
    raise RuntimeError(f"Katz did not converge (alpha={alpha:g}): alpha x lambda_max "
                       f">= 1 on this graph; lower alpha")


def truncated_harmonic(A, hops=HARMONIC_HOPS, chunk=8192):
    """sum_{j: 1 <= hop(i, j) <= hops} 1 / hop(i, j): a breadth-first search to
    depth ``hops`` from every node, ``chunk`` sources at a time (sparse)."""
    n = A.shape[0]
    H = np.zeros(n)
    for s in range(0, n, chunk):
        src = np.arange(s, min(n, s + chunk))
        m = len(src)
        visited = sp.csr_matrix((np.ones(m, np.float32), (np.arange(m), src)), shape=(m, n))
        frontier = visited
        for h in range(1, hops + 1):
            nxt = frontier @ A
            nxt.data[:] = 1.0
            nxt = nxt - nxt.multiply(visited)
            nxt.eliminate_zeros()
            if nxt.nnz == 0:
                break
            H[src] += np.diff(nxt.indptr) / h
            visited = visited + nxt
            frontier = nxt
    return H


def node_measures(A, k=K, alpha=None, hops=HARMONIC_HOPS, measures=MEASURES):
    """DataFrame, one row per node, of the requested measures."""
    out, t = {}, time.time()
    if "degree" in measures:
        out["degree"] = np.diff(A.indptr)
    if "clustering" in measures:
        out["clustering"] = clustering_coefficient(A)
    if "katz" in measures:
        out["katz"] = katz_centrality(A, alpha if alpha is not None else 1.0 / (2 * k))
    if "harmonic" in measures:
        out["harmonic"] = truncated_harmonic(A, hops)
    if "component_size" in measures:
        _, lab = connected_components(A, directed=False)
        out["component_size"] = np.bincount(lab)[lab]
    log.info("measures %s on %d nodes in %.1f s", list(out), A.shape[0], time.time() - t)
    return pd.DataFrame(out)


def cell_graph(cells, k=K, d_um=D_UM, symmetrize="union", alpha=None,
               hops=HARMONIC_HOPS, measures=MEASURES, classes=(EPITHELIAL,),
               min_score=None):
    """Nodes (cell-table rows + node measures) and the adjacency of one slide."""
    nodes = load_nodes(cells, classes, min_score)
    t = time.time()
    A = build_graph(nodes[["x_um", "y_um"]].to_numpy(), k, d_um, symmetrize)
    deg = np.diff(A.indptr)
    log.info("graph k=%d d=%.1f um %s: %d nodes, %d edges, degree mean %.2f, "
             "isolated %.1f%% (%.1f s)", k, d_um, symmetrize, A.shape[0], A.nnz // 2,
             deg.mean() if len(deg) else 0, 100 * (deg == 0).mean() if len(deg) else 0,
             time.time() - t)
    nodes = pd.concat([nodes, node_measures(A, k, alpha, hops, measures)], axis=1)
    return nodes, A


# --------------------------------------------------------------------------- #
# QuPath export
# --------------------------------------------------------------------------- #
NODE_CLASS = {"name": "Epithelial graph node", "color": [255, 0, 0]}
EDGE_CLASS = {"name": "Epithelial graph edge", "color": [255, 200, 0]}
_MEASUREMENT_NAMES = {"degree": "Degree", "clustering": "Clustering coefficient",
                      "katz": "Katz centrality", "harmonic": "Harmonic centrality",
                      "component_size": "Component size"}


def _hexagon(x, y, r):
    a = np.linspace(0, 2 * np.pi, 7)
    ring = np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1).round(1)
    ring[-1] = ring[0]
    return ring.tolist()


def export_graph_geojson(cells, save_path, k=K, d_um=D_UM, symmetrize="union",
                         region=None, region_unit="px", alpha=None, hops=HARMONIC_HOPS,
                         measures=MEASURES, classes=(EPITHELIAL,), min_score=None,
                         node_radius_um=2.5, edges_per_feature=50_000):
    """Graph of one slide -> QuPath GeoJSON (File > Import objects, or drag & drop).

    The graph and its measures are computed on the whole slide; only what lies
    in ``region`` is written (an edge if one of its ends is inside).

    Written:
      * one small hexagon DETECTION per node (class "Epithelial graph node"),
        carrying the measures as QuPath measurements: Measure > Show measurement
        maps colours the nodes by degree / clustering / Katz / harmonic;
      * the edges as locked ``MultiLineString`` ANNOTATIONS (class "Epithelial
        graph edge"), ``edges_per_feature`` segments each.

    Args:
        cells: ``cells.parquet``, its directory, or a cell table.
        region: ``(x0, y0, x1, y1)`` in level-0 pixels (``region_unit="px"``,
            QuPath's frame) or um (``"um"``); None = whole slide (heavy: keep
            it for small slides).
        node_radius_um: drawn size of a node.
    Returns the nodes DataFrame of the whole slide (with the measures).
    """
    nodes, A = cell_graph(cells, k, d_um, symmetrize, alpha, hops, measures, classes,
                          min_score)
    x, y = nodes["x"].to_numpy(np.float64), nodes["y"].to_numpy(np.float64)
    if len(nodes):
        mpp0 = float(np.median(nodes["x_um"].to_numpy() / np.maximum(x, 1e-9)))
    else:
        mpp0 = 0.25
    inside = np.ones(len(nodes), bool)
    if region is not None:
        x0, y0, x1, y1 = (np.asarray(region, np.float64) /
                          (mpp0 if region_unit == "um" else 1.0))
        inside = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)

    A_up = sp.triu(A, k=1).tocoo()
    keep = inside[A_up.row] | inside[A_up.col]
    ei, ej = A_up.row[keep], A_up.col[keep]
    n_nodes = int(inside.sum())
    if region is None and len(ei) > 2_000_000:
        log.warning("%d edges: the whole-slide GeoJSON will be slow in QuPath; "
                    "pass a region", len(ei))

    writer = _AtomicGeoJSON(save_path)
    r = node_radius_um / mpp0
    cols = [m for m in measures if m in nodes.columns]
    for i in np.flatnonzero(inside):
        meas = {_MEASUREMENT_NAMES[c]: round(float(nodes.at[i, c]), 4) for c in cols
                if np.isfinite(nodes.at[i, c])}
        writer.write({"type": "Feature",
                      "geometry": {"type": "Polygon", "coordinates": [_hexagon(x[i], y[i], r)]},
                      "properties": {"objectType": "detection", "classification": NODE_CLASS,
                                     "measurements": meas}})
    seg = np.stack([np.stack([x[ei], y[ei]], 1), np.stack([x[ej], y[ej]], 1)], 1).round(1)
    for s in range(0, len(seg), edges_per_feature):
        part = seg[s:s + edges_per_feature]
        writer.write({"type": "Feature",
                      "geometry": {"type": "MultiLineString", "coordinates": part.tolist()},
                      "properties": {"objectType": "annotation", "isLocked": True,
                                     "name": f"edges k={k} d={d_um:g}um ({len(part)})",
                                     "classification": EDGE_CLASS}})
    path = writer.close()
    log.info("%d nodes, %d edges -> %s (%.1f MB)", n_nodes, len(ei), path,
             path.stat().st_size / 1e6)
    return nodes
