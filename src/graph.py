"""Helpers for building the HDB listing similarity graph."""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

MATURE_TOWNS = ["ANG MO KIO", "BEDOK", "BISHAN", "BUKIT MERAH", "BUKIT TIMAH", "CENTRAL AREA",
                "CLEMENTI", "GEYLANG", "KALLANG/WHAMPOA", "MARINE PARADE", "PASIR RIS",
                "QUEENSTOWN", "SERANGOON", "TAMPINES", "TOA PAYOH"]

# URA planning regions for each HDB town
REGION = {
    "BISHAN": "CENTRAL", "BUKIT MERAH": "CENTRAL", "BUKIT TIMAH": "CENTRAL", "CENTRAL AREA": "CENTRAL",
    "GEYLANG": "CENTRAL", "KALLANG/WHAMPOA": "CENTRAL", "MARINE PARADE": "CENTRAL",
    "QUEENSTOWN": "CENTRAL", "TOA PAYOH": "CENTRAL",
    "BEDOK": "EAST", "PASIR RIS": "EAST", "TAMPINES": "EAST",
    "SEMBAWANG": "NORTH", "WOODLANDS": "NORTH", "YISHUN": "NORTH",
    "ANG MO KIO": "NORTH-EAST", "HOUGANG": "NORTH-EAST", "PUNGGOL": "NORTH-EAST",
    "SENGKANG": "NORTH-EAST", "SERANGOON": "NORTH-EAST",
    "BUKIT BATOK": "WEST", "BUKIT PANJANG": "WEST", "CHOA CHU KANG": "WEST",
    "CLEMENTI": "WEST", "JURONG EAST": "WEST", "JURONG WEST": "WEST",
}

ROOMS = {"1 ROOM": 1, "2 ROOM": 2, "3 ROOM": 3, "4 ROOM": 4, "5 ROOM": 5,
         "EXECUTIVE": 6, "MULTI-GENERATION": 6}

NUM_COLS = ["floor_area_sqm", "remaining_lease_years", "storey_mid", "rooms"]
ONEHOT_COLS = ["town", "region", "flat_model_grp"]


def prepare_listings(df: pd.DataFrame, start: str = "2017-01-01",
                     min_model_share: float = 0.005) -> pd.DataFrame:
    """Keep listings from `start` onwards and add the columns used to build the graph."""
    d = df[(df["month"] >= start) & ~df["anomaly_flag"] & ~df["pre_lease_sale"]].copy()
    shares = d["flat_model"].value_counts(normalize=True)
    keep = shares[shares >= min_model_share].index
    d["flat_model_grp"] = d["flat_model"].where(d["flat_model"].isin(keep), "OTHER")
    d["rooms"] = d["flat_type"].map(ROOMS)
    d["region"] = d["town"].map(REGION)
    d["mature"] = d["town"].isin(MATURE_TOWNS).astype(int)
    unmapped = d.loc[d["rooms"].isna() | d["region"].isna(), ["town", "flat_type"]].drop_duplicates()
    if len(unmapped):
        raise ValueError(f"Unmapped town or flat type:\n{unmapped}")
    return d.reset_index(drop=True)


# def build_features(d: pd.DataFrame):
#     """Feature matrix in which every feature counts equally in the distance.

#     - Numbers are standardised: a one-standard-deviation difference adds 1 to the squared distance.
#     - One-hot columns are scaled by 1/sqrt(2): two listings in different categories differ in
#       two columns, so a mismatch also adds 1 to the squared distance.
#     - The mature flag (0/1) adds 1 when two listings differ.
#     """
#     num = StandardScaler().fit_transform(d[NUM_COLS])
#     dummies = pd.get_dummies(d[ONEHOT_COLS])
#     onehot = dummies.to_numpy(dtype=float) / np.sqrt(2)
#     mature = d[["mature"]].to_numpy(dtype=float)
#     X = np.hstack([num, onehot, mature])
#     names = NUM_COLS + list(dummies.columns) + ["mature"]
#     return X, names

def build_features(d: pd.DataFrame, location_weight: float = 1.0):
    """Feature matrix in which each feature counts equally in the distance, except location.

    - Numbers are standardised: a one-standard-deviation difference adds 1 to the squared distance.
    - One-hot columns are scaled by 1/sqrt(2): a category mismatch differs in two columns, so it
      also adds 1 to the squared distance.
    - Location (town, region, mature flag) is multiplied by sqrt(location_weight), so a location
      mismatch adds location_weight instead of 1. location_weight=0 removes location entirely.
    """
    num = StandardScaler().fit_transform(d[NUM_COLS])
    model = pd.get_dummies(d["flat_model_grp"], prefix="model")
    loc = pd.get_dummies(d[["town", "region"]])
    s = np.sqrt(location_weight)
    X = np.hstack([num,
                   model.to_numpy(dtype=float) / np.sqrt(2),
                   loc.to_numpy(dtype=float) / np.sqrt(2) * s,
                   d[["mature"]].to_numpy(dtype=float) * s])
    names = NUM_COLS + list(model.columns) + list(loc.columns) + ["mature"]
    return X, names


def knn_lists(X: np.ndarray, k_max: int):
    """Each listing's k_max nearest other listings (indices and distances), nearest first."""
    nn = NearestNeighbors(n_neighbors=k_max + 1).fit(X)
    dist, idx = nn.kneighbors(X)
    n = len(X)
    is_self = idx == np.arange(n)[:, None]
    # Identical listings tie at distance 0, so a listing may not be returned as its own
    # nearest neighbour. Where self is missing, drop the furthest neighbour instead.
    is_self[~is_self.any(axis=1), -1] = True
    return idx[~is_self].reshape(n, k_max), dist[~is_self].reshape(n, k_max)


def knn_adjacency(idx: np.ndarray, k: int, mutual: bool = False) -> sparse.csr_matrix:
    """Undirected kNN graph as a sparse matrix, using each listing's first k neighbours.

    plain: edge if either listing picks the other; mutual: edge only if both pick each other.
    """
    n = idx.shape[0]
    rows = np.repeat(np.arange(n), k)
    cols = idx[:, :k].ravel()
    A = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return A.minimum(A.T) if mutual else A.maximum(A.T)


def component_summary(A: sparse.csr_matrix) -> dict:
    """Number of components, share of listings in the largest, and isolated listings."""
    n_comp, labels = connected_components(A, directed=False)
    sizes = np.bincount(labels)
    return {"n_components": n_comp,
            "giant_share": sizes.max() / len(labels),
            "n_isolated": int((sizes == 1).sum()),
            "labels": labels}