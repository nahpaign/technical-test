"""Modelling helpers for HDB resale price prediction."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.model_selection import ParameterSampler

SEED = 42
CAT_COLS = ["town", "flat_type", "flat_model_grp"]
NUM_COLS = ["floor_area_sqm", "storey_mid", "remaining_lease_years", "months_since_start"]
FEATURES = CAT_COLS + NUM_COLS


def make_window(df: pd.DataFrame, start: str, end: str, min_model_share: float = 0.005) -> pd.DataFrame:
    """Select a time window, group rare flat models, and add the time feature and log target."""
    w = df[df["month"].between(start, end) & ~df["anomaly_flag"] & ~df["pre_lease_sale"]].copy()
    shares = w["flat_model"].value_counts(normalize=True)
    keep = shares[shares >= min_model_share].index
    w["flat_model_grp"] = w["flat_model"].where(w["flat_model"].isin(keep), "OTHER")
    s = pd.Timestamp(start)
    w["months_since_start"] = (w["month"].dt.year - s.year) * 12 + (w["month"].dt.month - s.month)
    w["log_price"] = np.log(w["resale_price"])
    return w


def time_split(w: pd.DataFrame, test_start: str):
    """Train on sales before test_start, test on sales from test_start."""
    return w[w["month"] < test_start], w[w["month"] >= test_start]


def build_models() -> dict:
    linear = Pipeline([
        ("prep", ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            ("num", StandardScaler(), NUM_COLS)])),
        ("model", Ridge(alpha=1.0))])
    forest = Pipeline([
        ("prep", ColumnTransformer(
            [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_COLS)],
            remainder="passthrough")),
        ("model", RandomForestRegressor(n_estimators=200, max_depth=20, min_samples_leaf=5,
                                        max_features=0.5, n_jobs=-1, random_state=SEED))])
    gbm = lgb.LGBMRegressor(n_estimators=800, learning_rate=0.05, num_leaves=63,
                            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                            random_state=SEED, verbose=-1)
    return {"Ridge": linear, "RandomForest": forest, "LightGBM": gbm}


def to_lgb(X: pd.DataFrame, categories: dict) -> pd.DataFrame:
    """Give categorical columns the same categories in train and test (LightGBM needs this)."""
    X = X.copy()
    for c in CAT_COLS:
        X[c] = pd.Categorical(X[c], categories=categories[c])
    return X


def evaluate(y_true_log, y_pred_log) -> dict:
    """Metrics in S$ (after converting back from log), plus R² on the log scale."""
    yt, yp = np.exp(y_true_log), np.exp(y_pred_log)
    return {"RMSE_S$": np.sqrt(mean_squared_error(yt, yp)),
            "MAE_S$": mean_absolute_error(yt, yp),
            "MAPE_%": mean_absolute_percentage_error(yt, yp) * 100,
            "R2_log": r2_score(y_true_log, y_pred_log)}


def fit_and_score(w: pd.DataFrame, test_start: str):
    """Fit a simple baseline and the three models on one window; return scores, models and predictions."""
    train, test = time_split(w, test_start)
    X_tr, X_te, y_tr, y_te = train[FEATURES], test[FEATURES], train["log_price"], test["log_price"]

    scores, fitted, preds = {}, {}, {}

    # Baseline: median log price for each town x flat type in training
    med = train.groupby(["town", "flat_type"])["log_price"].median()
    base = test.set_index(["town", "flat_type"]).index.map(med).to_numpy(dtype=float)
    base = np.where(np.isnan(base), y_tr.median(), base)
    scores["Baseline (town x type median)"] = evaluate(y_te, base)

    cats = {c: X_tr[c].astype("category").cat.categories for c in CAT_COLS}
    for name, model in build_models().items():
        if name == "LightGBM":
            model.fit(to_lgb(X_tr, cats), y_tr)
            p = model.predict(to_lgb(X_te, cats))
        else:
            model.fit(X_tr, y_tr)
            p = model.predict(X_te)
        scores[name], fitted[name], preds[name] = evaluate(y_te, p), model, p

    return pd.DataFrame(scores).T.round(3), fitted, preds, (train, test)

def month_folds(train: pd.DataFrame, n_folds: int = 3, val_months: int = 6):
    """Expanding-window folds: validate on successive 6-month blocks at the end of training."""
    months = np.sort(train["month"].unique())
    folds = []
    for i in range(n_folds, 0, -1):
        val_start = months[-i * val_months]
        val_end = months[-(i - 1) * val_months - 1] if i > 1 else months[-1]
        tr_idx = train.index[train["month"] < val_start]
        va_idx = train.index[train["month"].between(val_start, val_end)]
        folds.append((tr_idx, va_idx))
    return folds


def tune_lightgbm(train: pd.DataFrame, n_iter: int = 12, seed: int = SEED) -> pd.DataFrame:
    """Random search over a small LightGBM grid, scored by mean validation MAPE across time folds."""
    grid = {"num_leaves": [31, 63, 127],
            "learning_rate": [0.03, 0.05, 0.1],
            "n_estimators": [400, 800, 1200],
            "min_child_samples": [20, 50, 100],
            "colsample_bytree": [0.6, 0.8, 1.0]}
    folds = month_folds(train)
    rows = []
    for params in ParameterSampler(grid, n_iter=n_iter, random_state=seed):
        fold_mape = []
        for tr_idx, va_idx in folds:
            tr, va = train.loc[tr_idx], train.loc[va_idx]
            cats = {c: tr[c].astype("category").cat.categories for c in CAT_COLS}
            m = lgb.LGBMRegressor(subsample=0.8, subsample_freq=1, random_state=seed,
                                  verbose=-1, **params)
            m.fit(to_lgb(tr[FEATURES], cats), tr["log_price"])
            p = m.predict(to_lgb(va[FEATURES], cats))
            fold_mape.append(evaluate(va["log_price"], p)["MAPE_%"])
        rows.append({**params, "cv_MAPE_%": np.mean(fold_mape), "cv_MAPE_sd": np.std(fold_mape)})
    return pd.DataFrame(rows).sort_values("cv_MAPE_%").reset_index(drop=True)


def fit_lightgbm(train: pd.DataFrame, params: dict, seed: int = SEED):
    """Fit LightGBM on the full training period with the given parameters."""
    cats = {c: train[c].astype("category").cat.categories for c in CAT_COLS}
    m = lgb.LGBMRegressor(subsample=0.8, subsample_freq=1, random_state=seed, verbose=-1, **params)
    m.fit(to_lgb(train[FEATURES], cats), train["log_price"])
    return m, cats