# experiment_runner.py
# ─────────────────────────────────────────────────────────────────────────────
# Changes vs notebook version:
#
#  [1]  __init__ now accepts feature_detail_df + feature_summary_df
#  [2]  _lock moved to __init__ (was recreated on every call — critical bug)
#  [3]  _exp_id_counter added — thread-safe unique ID per run
#  [4]  _run_single_param collects fold_data for per-fold SHAP/perm
#  [5]  feature_hook signature changed: hook(model, fold_data) -> 3 values
#  [6]  logging block also writes to feature_detail + feature_summary
#  [7]  run() returns all 3 dataframes
#  [8]  tqdm_joblib replaces tqdm-in-generator for accurate parallel bars
#  [9]  last_model variable removed (was unused)
#  [10] generate_date_folds included here so file is self-contained
# ─────────────────────────────────────────────────────────────────────────────

import inspect
import threading

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold, ParameterSampler
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# DataFrame schema initializers
# ─────────────────────────────────────────────────────────────────────────────

def make_experiments_df() -> pd.DataFrame:
    df = pd.DataFrame(columns=[
        "exp_id", "iteration", "model", "n_features",
        "acc_train", "acc_val", "acc_test", "acc_oob",
        "top_features", "worst_features", "notes",
    ])
    return df.astype({
        "exp_id": "Int64", "iteration": "Int64", "n_features": "Int64",
        "acc_train": "float64", "acc_val": "float64", "acc_test": "float64",
        "acc_oob": "float64",
        "model": "object", "top_features": "object",
        "worst_features": "object", "notes": "object",
    })


def make_feature_detail_df() -> pd.DataFrame:
    df = pd.DataFrame(columns=[
        "exp_id", "model", "feature",
        "acc_train", "acc_val", "acc_test",
        "shap_train", "shap_val", "shap_val_std", "shap_test",
        "perm_train", "perm_val", "perm_val_std", "perm_test",
        "default_imp",
        "shap_diff_test_val", "shap_diff_test_train",
        "perm_diff_test_val", "perm_diff_test_train",
        "shap_test_rank", "perm_test_rank", "default_imp_rank",
        "shap_diff_test_val_rank", "perm_diff_test_val_rank",
    ])
    return df.astype({
        "exp_id": "Int64", "model": "object", "feature": "object",
        "acc_train": "float64", "acc_val": "float64", "acc_test": "float64",
        "shap_train": "float64", "shap_val": "float64", "shap_val_std": "float64",
        "shap_test": "float64", "perm_train": "float64", "perm_val": "float64",
        "perm_val_std": "float64", "perm_test": "float64",
        "default_imp": "float64",
        "shap_diff_test_val": "float64", "shap_diff_test_train": "float64",
        "perm_diff_test_val": "float64", "perm_diff_test_train": "float64",
        "shap_test_rank": "Int64", "perm_test_rank": "Int64", "default_imp_rank": "Int64",
        "shap_diff_test_val_rank": "Int64", "perm_diff_test_val_rank": "Int64",
    })


def make_feature_summary_df() -> pd.DataFrame:
    df = pd.DataFrame(columns=[
        "exp_id", "model",
        "acc_train", "acc_val", "acc_test",
        "shap_test_top5", "shap_test_top5_scores",
        "shap_test_worst5", "shap_test_worst5_scores",
        "perm_test_top5", "perm_test_top5_scores",
        "perm_test_worst5", "perm_test_worst5_scores",
        "default_top5", "default_top5_scores",
        "default_worst5", "default_worst5_scores",
        "shap_diff_top5", "shap_diff_top5_scores",
        "perm_diff_top5", "perm_diff_top5_scores",
    ])
    return df.astype({
        "exp_id": "Int64", "model": "object",
        "acc_train": "float64", "acc_val": "float64", "acc_test": "float64",
        "shap_test_top5": "object", "shap_test_top5_scores": "object",
        "shap_test_worst5": "object", "shap_test_worst5_scores": "object",
        "perm_test_top5": "object", "perm_test_top5_scores": "object",
        "perm_test_worst5": "object", "perm_test_worst5_scores": "object",
        "default_top5": "object", "default_top5_scores": "object",
        "default_worst5": "object", "default_worst5_scores": "object",
        "shap_diff_top5": "object", "shap_diff_top5_scores": "object",
        "perm_diff_top5": "object", "perm_diff_top5_scores": "object",
    })


# ─────────────────────────────────────────────────────────────────────────────
# Feature hook factory
# ─────────────────────────────────────────────────────────────────────────────

def make_feature_hook(
    feature_names,
    X_train,
    y_train,
    X_test,
    y_test,
    n_perm_repeats: int = 3,
    features_shap=1,
    features_permutation=1,
    features_default=1,
    max_fold_sample: int = 2000,
):
    """
    Returns a feature_hook(model, fold_data) callable.

    fold_data       : list of (X_val_fold, y_val_fold) tuples from CV.
                      Each fold is capped to max_fold_sample rows before SHAP
                      and permutation importance run on it, preventing the hook
                      from accidentally running on full fold sizes.
    max_fold_sample : max rows per CV fold for shap_val / perm_val.
                      Set to None to disable capping.
    n_perm_repeats  : permutation repeats — 3 is enough for ranking stability.

    Returns
    -------
    top_features   : list
    worst_features : list
    feature_data   : dict
    """
    feat_arr = np.array(feature_names)
    n        = len(feat_arr)

    # ── resolve feature selectors once at factory time ────────────────────────
    def _resolve(param):
        if param is None or param == 0 or (isinstance(param, list) and len(param) == 0):
            return None
        if param == 1:
            return list(feat_arr)
        return param

    def _mask(feat_list):
        if feat_list is None:
            return None
        return [i for i, f in enumerate(feat_arr) if f in set(feat_list)]

    shap_idx = _mask(_resolve(features_shap))
    perm_idx = _mask(_resolve(features_permutation))
    def_idx  = _mask(_resolve(features_default))

    # pre-slice hook data to numpy arrays — built once, zero-copy on every call
    X_train_shap = X_train.values[:, shap_idx] if shap_idx is not None else None
    X_test_shap  = X_test.values[:,  shap_idx] if shap_idx is not None else None
    X_train_perm = X_train.iloc[:, perm_idx]   if perm_idx is not None else None
    X_test_perm  = X_test.iloc[:,  perm_idx]   if perm_idx is not None else None

    # ── cap SHAP arrays to max_fold_sample ────────────────────────────────────
    if X_train_shap is not None and max_fold_sample and len(X_train_shap) > max_fold_sample:
        rng = np.random.RandomState(42)
        idx_tr = rng.choice(len(X_train_shap), size=max_fold_sample, replace=False)
        idx_te = rng.choice(len(X_test_shap),  size=max_fold_sample, replace=False)
        X_train_shap = X_train_shap[idx_tr]
        X_test_shap  = X_test_shap[idx_te]

    # ── helpers defined once at factory scope ─────────────────────────────────
    def _full_arr(values, indices):
        arr = np.full(n, np.nan)
        arr[indices] = values
        return arr

    def _shap_mean(sv):
        """Handle old shap (list of arrays), new shap (3D array), and single-output (2D)."""
        if isinstance(sv, list):
            sv = sv[1]                    # binary classifier: positive-class array
        elif sv.ndim == 3:
            sv = sv[:, :, 1]              # 3D array: take positive-class slice
        return np.abs(sv).mean(axis=0)

    def _topk_idx(arr, k, ascending=False):
        valid = np.where(~np.isnan(arr))[0]
        if len(valid) == 0:
            return []
        sub_order = np.argsort(arr[valid])
        return list(valid[sub_order[:k]] if ascending else valid[sub_order[-k:][::-1]])

    def _lists_both(arr, k=5):
        """Return (top_names, top_scores, worst_names, worst_scores) in one pass."""
        valid = ~np.isnan(arr)
        if not valid.any():
            return [], [], [], []
        idx   = np.where(valid)[0]
        order = np.argsort(arr[idx])
        worst = idx[order[:k]]
        top   = idx[order[-k:][::-1]]
        return (list(feat_arr[top]),   list(np.round(arr[top],   4)),
                list(feat_arr[worst]), list(np.round(arr[worst], 4)))

    def _cap_fold(Xf, yf):
        if max_fold_sample and len(Xf) > max_fold_sample:
            idx = np.random.choice(len(Xf), size=max_fold_sample, replace=False)
            return Xf.iloc[idx], yf.iloc[idx]
        return Xf, yf

    # ── hook ─────────────────────────────────────────────────────────────────
    def hook(model, fold_data):

        # ── DEFAULT ───────────────────────────────────────────────────────
        if def_idx is not None:
            cls_name = type(model).__name__
            if 'LGBM' in cls_name or 'LightGBM' in cls_name:
                raw = model.booster_.feature_importance(importance_type='gain')
            elif 'XGB' in cls_name:
                score = model.get_booster().get_score(importance_type='gain')
                raw   = np.array([score.get(f, 0.0) for f in feat_arr])
            elif 'CatBoost' in cls_name:
                raw = np.array(model.get_feature_importance(type='PredictionValuesChange'))
            else:
                raw = model.feature_importances_
            default_imp = _full_arr(raw[def_idx], def_idx)
        else:
            default_imp = np.full(n, np.nan)

        # ── SHAP ─────────────────────────────────────────────────────────
        if shap_idx is not None:
            import shap as shap_lib
            explainer = shap_lib.TreeExplainer(model)

            shap_train = _full_arr(
                _shap_mean(explainer.shap_values(X_train_shap, check_additivity=False)),
                shap_idx,
            )
            shap_test = _full_arr(
                _shap_mean(explainer.shap_values(X_test_shap, check_additivity=False)),
                shap_idx,
            )

            if fold_data:
                fold_shap = []
                for Xf, _ in fold_data:
                    Xf_cap, _ = _cap_fold(Xf, _)
                    sv = explainer.shap_values(
                        Xf_cap.iloc[:, shap_idx].values, check_additivity=False
                    )
                    fold_shap.append(_shap_mean(sv))
                shap_val     = _full_arr(np.mean(fold_shap, axis=0), shap_idx)
                shap_val_std = _full_arr(np.std(fold_shap,  axis=0), shap_idx)
            else:
                shap_val = shap_val_std = np.full(n, np.nan)
        else:
            shap_train = shap_val = shap_val_std = shap_test = np.full(n, np.nan)

        # ── Permutation importance ────────────────────────────────────────
        if perm_idx is not None:
            from sklearn.inspection import permutation_importance as perm_imp

            def _perm(X_sub, y_sub):
                res = perm_imp(
                    model, X_sub, y_sub,
                    n_repeats=n_perm_repeats,
                    random_state=42,
                    n_jobs=1,   # parallelism handled at runner level
                )
                return _full_arr(res.importances_mean, perm_idx)

            perm_train = _perm(X_train_perm, y_train)
            perm_test  = _perm(X_test_perm,  y_test)

            if fold_data:
                fold_perm = []
                for Xf, yf in fold_data:
                    Xf_cap, yf_cap = _cap_fold(Xf, yf)
                    fold_perm.append(_perm(Xf_cap.iloc[:, perm_idx], yf_cap))
                perm_val     = np.nanmean(fold_perm, axis=0)
                perm_val_std = np.nanstd(fold_perm,  axis=0)
            else:
                perm_val = perm_val_std = np.full(n, np.nan)
        else:
            perm_train = perm_val = perm_val_std = perm_test = np.full(n, np.nan)

        # ── Diffs ─────────────────────────────────────────────────────────
        shap_diff_test_val   = shap_test - shap_val
        shap_diff_test_train = shap_test - shap_train
        perm_diff_test_val   = perm_test - perm_val
        perm_diff_test_train = perm_test - perm_train

        # ── top/worst — single sort pass per signal ───────────────────────
        shap_top5, shap_top5_sc, shap_worst5, shap_worst5_sc = _lists_both(shap_test)
        perm_top5, perm_top5_sc, perm_worst5, perm_worst5_sc = _lists_both(perm_test)
        def_top5,  def_top5_sc,  def_worst5,  def_worst5_sc  = _lists_both(default_imp)
        sdiff_top5, sdiff_top5_sc, _, _ = _lists_both(shap_diff_test_val)
        pdiff_top5, pdiff_top5_sc, _, _ = _lists_both(perm_diff_test_val)

        rank_arr = (shap_test if not np.all(np.isnan(shap_test)) else
                    default_imp if not np.all(np.isnan(default_imp)) else perm_test)

        top_idx_set   = set(_topk_idx(rank_arr, 5)) | set(_topk_idx(perm_test, 5))
        worst_idx_set = (set(_topk_idx(rank_arr, 5, ascending=True)) |
                         set(_topk_idx(perm_test, 5, ascending=True)))

        top_features   = list(feat_arr[sorted(top_idx_set)])   if top_idx_set   else []
        worst_features = list(feat_arr[sorted(worst_idx_set)]) if worst_idx_set else []

        feature_data = {
            "feature_names":              feat_arr,
            "default_imp":                default_imp,
            "shap_train":                 shap_train,
            "shap_val":                   shap_val,
            "shap_val_std":               shap_val_std,
            "shap_test":                  shap_test,
            "perm_train":                 perm_train,
            "perm_val":                   perm_val,
            "perm_val_std":               perm_val_std,
            "perm_test":                  perm_test,
            "shap_diff_test_val":         shap_diff_test_val,
            "shap_diff_test_train":       shap_diff_test_train,
            "perm_diff_test_val":         perm_diff_test_val,
            "perm_diff_test_train":       perm_diff_test_train,
            "shap_test_top5":             shap_top5,
            "shap_test_top5_scores":      shap_top5_sc,
            "shap_test_worst5":           shap_worst5,
            "shap_test_worst5_scores":    shap_worst5_sc,
            "perm_test_top5":             perm_top5,
            "perm_test_top5_scores":      perm_top5_sc,
            "perm_test_worst5":           perm_worst5,
            "perm_test_worst5_scores":    perm_worst5_sc,
            "default_top5":               def_top5,
            "default_top5_scores":        def_top5_sc,
            "default_worst5":             def_worst5,
            "default_worst5_scores":      def_worst5_sc,
            "shap_diff_top5":             sdiff_top5,
            "shap_diff_top5_scores":      sdiff_top5_sc,
            "perm_diff_top5":             pdiff_top5,
            "perm_diff_top5_scores":      pdiff_top5_sc,
        }

        return top_features, worst_features, feature_data

    return hook


# ─────────────────────────────────────────────────────────────────────────────
# Logging functions
# ─────────────────────────────────────────────────────────────────────────────

def log_experiment(
    df,
    exp_id,
    iteration,
    model,
    n_features,
    acc_train,
    acc_val,
    acc_test,
    acc_oob=None,
    acc_train_folds=None,
    fold_n_boosters=None,
    top_features=None,
    worst_features=None,
    notes="",
    output_to_console=True,
) -> pd.DataFrame:
    row = {
        "exp_id":     exp_id,
        "iteration":  iteration,
        "model":      model,
        "n_features": n_features,
        "acc_train":  round(acc_train, 4) if acc_train is not None else None,
        "acc_val":    round(acc_val,   4) if acc_val   is not None else None,
        "acc_test":   round(acc_test,  4) if acc_test  is not None else None,
        "acc_oob":    round(acc_oob,   4) if acc_oob   is not None else None,
        "notes":      notes,
    }

    if acc_train_folds:
        for i, val in enumerate(acc_train_folds, 1):
            row[f"acc_fold_{i}"] = round(val, 4)

    # union of shap_top5 + perm_top5 — may be more than 5, that is intentional
    if top_features:
        row["top_features"] = ", ".join(top_features)
    if worst_features:
        row["worst_features"] = ", ".join(worst_features)

    if output_to_console:
        folds_str = ""
        if acc_train_folds:
            folds_str = "  folds : " + "  ".join(f"{v:.4f}" for v in acc_train_folds)
        
        # ADD THIS BLOCK
        boosters_str = ""
        if fold_n_boosters:
            boosters_str = (
                f"  folds n_boosters : " + "  ".join(str(n) for n in fold_n_boosters)
                + f"\n  folds n_boosters avg : {np.mean(fold_n_boosters):.0f}"
            )
        
        gap = (acc_train - acc_val) if (acc_train and acc_val) else None
        gap_str = f"  gap   : {gap:+.4f}" if gap is not None else ""
        oob_str = f"  oob   : {acc_oob:.4f}" if acc_oob is not None else ""
        print(
            f"\n{'─' * 50}\n"
            f"  [exp={exp_id}] [{iteration}] {model}  ({n_features} features)\n"
            f"{'─' * 50}\n"
            f"  train : {acc_train:.4f}\n"
            f"  val   : {acc_val:.4f}\n"
            f"  test  : {acc_test:.4f}\n"
            f"{oob_str}\n"
            f"{gap_str}\n"
            f"{folds_str}\n"
            f"{boosters_str}\n"
            f"{'─' * 50}"
        )

    return pd.concat([df, pd.DataFrame([row])], ignore_index=True)


def log_feature_performance(
    feature_detail_df: pd.DataFrame,
    feature_summary_df: pd.DataFrame,
    exp_id: int,
    model: str,
    acc_train: float,
    acc_val: float,
    acc_test: float,
    feature_data: dict,
) -> tuple:
    """
    Appends N rows to feature_detail_df (one per feature)
    and 1 row to feature_summary_df.
    Returns (updated_detail_df, updated_summary_df).
    """
    feat_arr = feature_data["feature_names"]
    n = len(feat_arr)

    def _rank_desc(arr):
        """Rank descending. nan inputs → nan outputs (pd.NA-compatible float)."""
        ranks = np.full(n, np.nan)
        valid = ~np.isnan(arr)
        if valid.any():
            valid_idx = np.where(valid)[0]
            sub_order = np.argsort(arr[valid_idx])[::-1]
            ranks[valid_idx[sub_order]] = np.arange(1, valid.sum() + 1)
        return ranks

    def _int_or_na(v):
        """Convert rank float to int, or pd.NA if nan."""
        return pd.NA if np.isnan(v) else int(v)

    def _f(v):
        """Round float, preserving nan as nan."""
        fv = float(v)
        return round(fv, 4) if not np.isnan(fv) else np.nan

    shap_test_ranks   = _rank_desc(feature_data["shap_test"])
    perm_test_ranks   = _rank_desc(feature_data["perm_test"])
    default_imp_ranks = _rank_desc(feature_data["default_imp"])
    shap_diff_ranks   = _rank_desc(feature_data["shap_diff_test_val"])
    perm_diff_ranks   = _rank_desc(feature_data["perm_diff_test_val"])

    detail_rows = []
    for idx, feat in enumerate(feat_arr):
        detail_rows.append({
            "exp_id":                  exp_id,
            "model":                   model,
            "feature":                 feat,
            "acc_train":               round(acc_train, 4),
            "acc_val":                 round(acc_val,   4),
            "acc_test":                round(acc_test,  4),
            "shap_train":              _f(feature_data["shap_train"][idx]),
            "shap_val":                _f(feature_data["shap_val"][idx]),
            "shap_val_std":            _f(feature_data["shap_val_std"][idx]),
            "shap_test":               _f(feature_data["shap_test"][idx]),
            "perm_train":              _f(feature_data["perm_train"][idx]),
            "perm_val":                _f(feature_data["perm_val"][idx]),
            "perm_val_std":            _f(feature_data["perm_val_std"][idx]),
            "perm_test":               _f(feature_data["perm_test"][idx]),
            "default_imp":             _f(feature_data["default_imp"][idx]),
            "shap_diff_test_val":      _f(feature_data["shap_diff_test_val"][idx]),
            "shap_diff_test_train":    _f(feature_data["shap_diff_test_train"][idx]),
            "perm_diff_test_val":      _f(feature_data["perm_diff_test_val"][idx]),
            "perm_diff_test_train":    _f(feature_data["perm_diff_test_train"][idx]),
            "shap_test_rank":          _int_or_na(shap_test_ranks[idx]),
            "perm_test_rank":          _int_or_na(perm_test_ranks[idx]),
            "default_imp_rank":        _int_or_na(default_imp_ranks[idx]),
            "shap_diff_test_val_rank": _int_or_na(shap_diff_ranks[idx]),
            "perm_diff_test_val_rank": _int_or_na(perm_diff_ranks[idx]),
        })

    feature_detail_df = pd.concat(
        [feature_detail_df, pd.DataFrame(detail_rows)],
        ignore_index=True,
    )

    summary_row = {
        "exp_id":                  exp_id,
        "model":                   model,
        "acc_train":               round(acc_train, 4),
        "acc_val":                 round(acc_val,   4),
        "acc_test":                round(acc_test,  4),
        "shap_test_top5":          str(feature_data["shap_test_top5"]),
        "shap_test_top5_scores":   str(feature_data["shap_test_top5_scores"]),
        "shap_test_worst5":        str(feature_data["shap_test_worst5"]),
        "shap_test_worst5_scores": str(feature_data["shap_test_worst5_scores"]),
        "perm_test_top5":          str(feature_data["perm_test_top5"]),
        "perm_test_top5_scores":   str(feature_data["perm_test_top5_scores"]),
        "perm_test_worst5":        str(feature_data["perm_test_worst5"]),
        "perm_test_worst5_scores": str(feature_data["perm_test_worst5_scores"]),
        "default_top5":            str(feature_data["default_top5"]),
        "default_top5_scores":     str(feature_data["default_top5_scores"]),
        "default_worst5":          str(feature_data["default_worst5"]),
        "default_worst5_scores":   str(feature_data["default_worst5_scores"]),
        "shap_diff_top5":          str(feature_data["shap_diff_top5"]),
        "shap_diff_top5_scores":   str(feature_data["shap_diff_top5_scores"]),
        "perm_diff_top5":          str(feature_data["perm_diff_top5"]),
        "perm_diff_top5_scores":   str(feature_data["perm_diff_top5_scores"]),
    }

    feature_summary_df = pd.concat(
        [feature_summary_df, pd.DataFrame([summary_row])],
        ignore_index=True,
    )

    return feature_detail_df, feature_summary_df


# ─────────────────────────────────────────────────────────────────────────────
# generate_date_folds
# ─────────────────────────────────────────────────────────────────────────────

def generate_date_folds(dates, n_splits=5):
    unique_dates = np.array(pd.Series(dates).unique())
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    folds = []
    for train_idx, val_idx in kf.split(unique_dates):
        train_mask = pd.Series(dates).isin(unique_dates[train_idx])
        val_mask   = pd.Series(dates).isin(unique_dates[val_idx])
        folds.append((train_mask, val_mask))
    return folds


# ─────────────────────────────────────────────────────────────────────────────
# ExperimentRunner
# ─────────────────────────────────────────────────────────────────────────────

class ExperimentRunner:

    def __init__(
        self,
        experiments_df,
        feature_detail_df,       # NEW
        feature_summary_df,      # NEW
        log_fn,
        iteration=0,
        feature_hook=None,       # signature: hook(model, fold_data) -> (top, worst, data)
        threshold_fn=None,
    ):
        self.experiments     = experiments_df
        self.feature_detail  = feature_detail_df
        self.feature_summary = feature_summary_df
        self.log_fn          = log_fn
        self.feature_hook    = feature_hook
        self.threshold_fn    = threshold_fn or self._median_threshold
        self.iteration       = iteration
        self._lock           = threading.Lock()   # created ONCE here, not in the hot path
        self._exp_id_counter = 0
        self._fitted_models  = {}                # {model_name: fitted_model}

    def _median_threshold(self, preds):
        return (preds > np.median(preds)).astype(int)

    def _next_exp_id(self) -> int:
        """Thread-safe monotonic counter. Guarantees unique exp_id per run."""
        with self._lock:
            eid = self._exp_id_counter
            self._exp_id_counter += 1
        return eid

    # ─────────────────────────────────────────────────────────────────────
    def _run_single_param(
        self,
        spec, i, params,
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        dates,
        dates_test,
        early_stopping_rounds,
        cv,
        level3_threads=1,
    ):
        if "n_jobs" in inspect.signature(spec.model_class).parameters:
            params = {**params, "n_jobs": level3_threads}

        # auto-enable OOB for RandomForest models
        is_rf = 'RandomForest' in spec.model_class.__name__
        if is_rf and "oob_score" in inspect.signature(spec.model_class).parameters:
            params = {**params, "oob_score": True}

        model_name = f"{spec.name}_{i}" if spec.is_random() else spec.name

        # assign exp_id immediately — stable regardless of thread completion order
        exp_id = self._next_exp_id()

        fold_data = []   # list of (X_val_fold, y_val_fold) for feature hook

        # ── CV path ───────────────────────────────────────────────────────
        if cv and dates is not None:
            folds = generate_date_folds(dates, n_splits=cv)
            fold_scores = []
            X_val_fold = y_val_fold = None
            fold_n_boosters = []

            for train_mask, val_mask in folds:
                X_tr       = X_train.loc[train_mask]
                y_tr       = y_train.loc[train_mask]
                X_val_fold = X_train.loc[val_mask]
                y_val_fold = y_train.loc[val_mask]

                fold_data.append((X_val_fold, y_val_fold))

                model = spec.model_class(**params)
                self._fit_model(model, X_tr, y_tr, X_val_fold, y_val_fold, early_stopping_rounds)

                # Inside the CV loop, after fold_scores.append(...) on line 620, add:
                cls_name = type(model).__name__
                if 'XGB' in cls_name:
                    fold_n_boosters.append(model.best_iteration + 1 if hasattr(model, 'best_iteration') and model.best_iteration is not None else model.n_estimators)
                elif 'LGBM' in cls_name or 'LightGBM' in cls_name:
                    fold_n_boosters.append(model.best_iteration_ if hasattr(model, 'best_iteration_') and model.best_iteration_ is not None else model.n_estimators)
                elif 'CatBoost' in cls_name:
                    fold_n_boosters.append(model.best_iteration_ if hasattr(model, 'best_iteration_') and model.best_iteration_ is not None else model.tree_count_)




                preds = model.predict_proba(X_val_fold)[:, 1]
                fold_dates = pd.Series(dates.values, index=X_train.index).loc[val_mask]
                pred_s     = pd.Series(preds, index=X_val_fold.index)
                preds_bin  = pred_s.groupby(fold_dates.values).transform(
                    lambda x: (x > x.median()).astype(int)
                ).values
                fold_scores.append(accuracy_score(y_val_fold, preds_bin))

            

            
            acc_val = float(np.mean(fold_scores))

            # final model on full data
            final_model = spec.model_class(**params)
            self._fit_model(
                final_model, X_train, y_train,
                X_val_fold, y_val_fold,
                early_stopping_rounds,
            )

            # acc_train — date-grouped median, same method as val and test
            raw_train_preds = final_model.predict_proba(X_train)[:, 1]
            pred_s    = pd.Series(raw_train_preds, index=X_train.index)
            date_s    = pd.Series(dates.values,    index=X_train.index)
            train_bin = pred_s.groupby(date_s).transform(
                lambda x: (x > x.median()).astype(int)
            ).values
            acc_train = float(accuracy_score(y_train, train_bin))

            acc_test = None
            if X_test is not None:
                raw_preds = final_model.predict_proba(X_test)[:, 1]
                if dates_test is not None:
                    pred_s    = pd.Series(raw_preds, index=X_test.index)
                    date_s    = pd.Series(dates_test.values, index=X_test.index)
                    preds_bin = pred_s.groupby(date_s).transform(
                        lambda x: (x > x.median()).astype(int)
                    ).values
                else:
                    preds_bin = self.threshold_fn(raw_preds)
                acc_test = accuracy_score(y_test, preds_bin)
            model = final_model

        # ── no-CV path ────────────────────────────────────────────────────
        else:
            model = spec.model_class(**params)
            self._fit_model(model, X_train, y_train, X_val, y_val, early_stopping_rounds)

            def _acc_date(X, y, dates_t):
                if X is None:
                    return None
                raw = model.predict_proba(X)[:, 1]
                if dates_t is not None:
                    pred_s = pd.Series(raw, index=X.index)
                    date_s = pd.Series(dates_t.values, index=X.index)
                    preds_bin = pred_s.groupby(date_s).transform(
                        lambda x: (x > x.median()).astype(int)
                    ).values
                else:
                    preds_bin = self.threshold_fn(raw)
                return float(accuracy_score(y, preds_bin))

            acc_train = _acc_date(X_train, y_train, dates)
            acc_val   = _acc_date(X_val,   y_val,   dates)   # dates covers X_train rows only; if X_val is separate, falls back to threshold_fn
            acc_test  = _acc_date(X_test,  y_test,  dates_test)
            fold_scores = None
            fold_n_boosters = None 

            if X_val is not None:
                fold_data = [(X_val, y_val)]

        # ── OOB score (RandomForest only) ─────────────────────────────────
        acc_oob = getattr(model, 'oob_score_', None)

        # ── feature hook ──────────────────────────────────────────────────
        top_features = worst_features = feature_data = None
        if self.feature_hook:
            top_features, worst_features, feature_data = self.feature_hook(model, fold_data)

        # ── thread-safe logging + model storage ───────────────────────────
        with self._lock:
            self.experiments = self.log_fn(
                self.experiments,
                exp_id=exp_id,
                iteration=self.iteration,
                model=model_name,
                n_features=X_train.shape[1],
                acc_train=acc_train,
                acc_val=acc_val,
                acc_test=acc_test,
                acc_oob=acc_oob,
                acc_train_folds=fold_scores,
                fold_n_boosters=fold_n_boosters if fold_n_boosters else None,
                top_features=top_features,
                worst_features=worst_features,
                notes=str(params),
            )

            if self._return_models:
                self._fitted_models[model_name] = model

            if feature_data is not None:
                self.feature_detail, self.feature_summary = log_feature_performance(
                    self.feature_detail,
                    self.feature_summary,
                    exp_id=exp_id,
                    model=model_name,
                    acc_train=acc_train,
                    acc_val=acc_val,
                    acc_test=acc_test,
                    feature_data=feature_data,
                )

    # ─────────────────────────────────────────────────────────────────────
    def _run_spec(
        self,
        spec,
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        dates,
        dates_test,
        early_stopping_rounds,
        cv,
        level2_threads=1,
        level3_threads=1,
        spec_position=0,
    ):
        param_list = self._get_param_list(spec)

        Parallel(n_jobs=level2_threads, prefer="threads")(
            delayed(self._run_single_param)(
                spec, i, params,
                X_train, y_train,
                X_val, y_val,
                X_test, y_test,
                dates,
                dates_test,
                early_stopping_rounds,
                cv,
                level3_threads=level3_threads,
            )
            for i, params in tqdm(
                enumerate(param_list),
                desc=f"  {spec.name} configs",
                total=len(param_list),
                position=spec_position + 1,
                leave=False,
            )
        )

    # ─────────────────────────────────────────────────────────────────────
    def run(
        self,
        model_specs,
        X_train, y_train,
        X_val=None, y_val=None,
        X_test=None, y_test=None,
        dates=None,
        dates_test=None,
        early_stopping_rounds=None,
        cv=None,
        level1_threads=1,
        level2_threads=3,
        level3_threads=None,
        return_models=False,
    ):
        if level3_threads is None:
            level3_threads = max(1, 12 // (level1_threads * level2_threads))

        assert all(t >= 1 for t in [level1_threads, level2_threads, level3_threads]), \
            "All thread counts must be >= 1"
        assert level1_threads * level2_threads * level3_threads <= 12, (
            f"Product of thread levels "
            f"({level1_threads}x{level2_threads}x{level3_threads}) exceeds 12"
        )

        self._return_models = return_models
        self._fitted_models = {}

        Parallel(n_jobs=level1_threads, prefer="threads")(
            delayed(self._run_spec)(
                spec,
                X_train, y_train,
                X_val, y_val,
                X_test, y_test,
                dates,
                dates_test,
                early_stopping_rounds,
                cv,
                level2_threads=level2_threads,
                level3_threads=level3_threads,
                spec_position=i,
            )
            for i, spec in tqdm(
                enumerate(model_specs),
                desc="Iterating over model specs",
                total=len(model_specs),
                position=0,
                leave=True,
            )
        )



        self.iteration += 1
        if return_models:
            return self.experiments, self.feature_detail, self.feature_summary, self._fitted_models
        return self.experiments, self.feature_detail, self.feature_summary

    # ─────────────────────────────────────────────────────────────────────
    def _get_param_list(self, spec):
        if spec.is_random():
            sampled = list(ParameterSampler(
                spec.param_dist,
                n_iter=spec.n_iter,
                random_state=42,
            ))
            return [{**spec.fixed_params, **s} for s in sampled]
        return [spec.fixed_params]

    def _fit_model(self, model, X_train, y_train, X_val, y_val, early_stopping_rounds):
        cls_name = type(model).__name__
        supports_early_stopping = any(k in cls_name for k in ('XGB', 'LGBM', 'CatBoost'))
        
        if supports_early_stopping and early_stopping_rounds and X_val is not None:

            if 'XGB' in cls_name:
                model.set_params(early_stopping_rounds=early_stopping_rounds)
                model.fit(X_train, y_train,
                        eval_set=[(X_val, y_val)],
                        verbose=False)
            else:
                model.fit(X_train, y_train,
                        eval_set=[(X_val, y_val)],
                        early_stopping_rounds=early_stopping_rounds,
                        verbose=False)
        else:
            model.fit(X_train, y_train)


# ─────────────────────────────────────────────────────────────────────────────
# plot_default_importance
# ─────────────────────────────────────────────────────────────────────────────

def plot_default_importance(
    feature_detail: pd.DataFrame,
    exp_ids=None,
    top_n: int = 20,
    normalize: bool = True,
    figsize=None,
    title: str = "Default Feature Importance",
):
    """
    Bar chart of default (gain/MDI) importances from feature_detail_df.

    Parameters
    ----------
    feature_detail : pd.DataFrame
        The feature_detail df returned by runner.run().
    exp_ids : int | list[int] | None
        Which experiment(s) to plot. If None → all experiments.
        If multiple, importances are averaged across experiments (after
        per-experiment normalization when normalize=True).
    top_n : int
        How many features to show (ranked by mean importance, descending).
    normalize : bool
        If True, scale each experiment's importances to [0, 1] before
        averaging so that models with different magnitude scales are
        comparable.
    figsize : tuple | None
        Passed to plt.subplots. Auto-sized when None.
    title : str
        Plot title.
    """
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    df = feature_detail.copy()

    # ── filter experiments ────────────────────────────────────────────────────
    if exp_ids is not None:
        if isinstance(exp_ids, int):
            exp_ids = [exp_ids]
        df = df[df["exp_id"].isin(exp_ids)]

    if df["default_imp"].isna().all():
        raise ValueError(
            "All default_imp values are NaN. "
            "Make sure features_default != 0 in make_feature_hook()."
        )

    # ── per-experiment normalization + aggregate ──────────────────────────────
    records = []
    for exp_id, grp in df.groupby("exp_id"):
        vals = grp.set_index("feature")["default_imp"].dropna()
        if normalize:
            rng = vals.max() - vals.min()
            vals = (vals - vals.min()) / rng if rng > 0 else vals / vals.sum()
        model_label = grp["model"].iloc[0]
        records.append(vals.rename(f"{model_label} (exp {exp_id})"))

    combined = pd.concat(records, axis=1).fillna(0)
    mean_imp  = combined.mean(axis=1).sort_values(ascending=False)
    std_imp   = combined.std(axis=1).reindex(mean_imp.index).fillna(0)

    # ── select top_n ─────────────────────────────────────────────────────────
    mean_imp = mean_imp.head(top_n)
    std_imp  = std_imp.reindex(mean_imp.index)

    # plot in ascending order so the best feature ends up on top
    mean_imp = mean_imp[::-1]
    std_imp  = std_imp[::-1]

    # ── draw ─────────────────────────────────────────────────────────────────
    n_feats = len(mean_imp)
    if figsize is None:
        figsize = (10, max(4, n_feats * 0.38))

    fig, ax = plt.subplots(figsize=figsize)

    colors = plt.cm.RdYlGn(np.linspace(0.15, 0.85, n_feats))
    bars = ax.barh(
        mean_imp.index,
        mean_imp.values,
        xerr=std_imp.values if len(records) > 1 else None,
        color=colors,
        edgecolor="white",
        linewidth=0.5,
        capsize=3,
        error_kw={"elinewidth": 1, "alpha": 0.6},
    )

    # value labels
    for bar, val in zip(bars, mean_imp.values):
        ax.text(
            bar.get_width() + mean_imp.max() * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center", ha="left", fontsize=8,
        )

    ax.set_xlabel("Importance" + (" (normalized)" if normalize else ""), fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))
    ax.tick_params(axis="y", labelsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.15)

    n_exp = len(records)
    subtitle = (
        f"{n_exp} experiment(s) · top {n_feats} features"
        + (" · normalized & averaged" if n_exp > 1 and normalize else "")
    )
    ax.set_title(f"{title}\n{subtitle}", fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.show()
    return fig, ax