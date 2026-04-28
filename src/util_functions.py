# util_functions.py

import ast
import os
from datetime import datetime

import numpy as np
import pandas as pd
import lightgbm as lgb
from datetime import datetime
import json
from collections import Counter


# ─────────────────────────────────────────────────────────────────────────────
# Basic experiment utilities
# ─────────────────────────────────────────────────────────────────────────────

def utils_save_experiments(
    df: pd.DataFrame,
    directory: str = "./training_results",
    filename: str = None,
    add_timestamp: bool = False,
) -> str:
    os.makedirs(directory, exist_ok=True)
    if filename is None:
        filename = "experiments"
    if add_timestamp:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{filename}_{ts}"
    if not filename.endswith(".csv"):
        filename += ".csv"
    path = os.path.join(directory, filename)
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} rows -> {path}")
    return path


def utils_clear_experiments(df: pd.DataFrame) -> pd.DataFrame:
    cleared = pd.DataFrame(columns=df.columns)
    print(f"Cleared {len(df)} rows — columns preserved")
    return cleared


def utils_get_top_models(
    df: pd.DataFrame,
    k: int = 5,
    metric: str = "acc_val",
    iteration: int = None,
) -> pd.DataFrame:
    result = df.copy()
    if iteration is not None:
        result = result[result["iteration"] == iteration]
    if metric not in result.columns:
        raise ValueError(f"Metric '{metric}' not found. Available: {list(result.columns)}")
    result = (
        result
        .sort_values(metric, ascending=False)
        .head(k)
        .reset_index(drop=True)
    )
    display_cols = [
        c for c in ["exp_id", "iteration", "model", "n_features",
                    "acc_train", "acc_val", "acc_test", "acc_oob", "notes"]
        if c in result.columns
    ]
    print(f"\nTop {k} models by '{metric}'"
          + (f" (iteration {iteration})" if iteration is not None else "") + ":\n")
    print(result[display_cols].to_string(index=True))
    print()
    return result


def utils_load_experiments(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def utils_load_feature_summary(path: str) -> pd.DataFrame:
    """Load feature_summary CSV, converting list-string columns back to Python lists."""
    df = pd.read_csv(path)
    list_cols = [
        "shap_test_top5", "shap_test_top5_scores",
        "shap_test_worst5", "shap_test_worst5_scores",
        "perm_test_top5", "perm_test_top5_scores",
        "perm_test_worst5", "perm_test_worst5_scores",
        "default_top5", "default_top5_scores",
        "default_worst5", "default_worst5_scores",
        "shap_diff_top5", "shap_diff_top5_scores",
        "perm_diff_top5", "perm_diff_top5_scores",
    ]
    for col in list_cols:
        if col in df.columns:
            df[col] = df[col].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) else x
            )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Drop score analysis
# ─────────────────────────────────────────────────────────────────────────────

def utils_compute_drop_scores(
    experiments_df: pd.DataFrame,
    feature_detail_df: pd.DataFrame,
    top_k: int = 5,
    metric: str = "acc_val",
    bottom_k: int = 5,
) -> pd.DataFrame:
    """
    Aggregates feature_detail_df across the top-k models by metric.
    Returns a dataframe with drop_score and drop_candidate per feature,
    sorted by drop_score descending.
    """
    top_exp_ids = (
        experiments_df
        .sort_values(metric, ascending=False)
        .head(top_k)["exp_id"]
        .tolist()
    )

    subset   = feature_detail_df[feature_detail_df["exp_id"].isin(top_exp_ids)]
    features = subset["feature"].unique()

    agg = subset.groupby("feature").agg(
        mean_shap_test=("shap_test",          "mean"),
        std_shap_test= ("shap_test",          "std"),
        mean_perm_test=("perm_test",          "mean"),
        mean_shap_gap= ("shap_diff_test_val", "mean"),
        mean_perm_gap= ("perm_diff_test_val", "mean"),
        mean_shap_rank=("shap_test_rank",     "mean"),
        mean_perm_rank=("perm_test_rank",     "mean"),
    ).fillna(0).round(4)

    # frequency of appearing in bottom-k across top models
    bottom_freq_shap = pd.Series(0.0, index=features)
    bottom_freq_perm = pd.Series(0.0, index=features)
    in_top5_freq     = pd.Series(0.0, index=features)

    for exp_id in top_exp_ids:
        rows = subset[subset["exp_id"] == exp_id].set_index("feature")
        if len(rows) == 0:
            continue

        # pick best available importance signal for shap-role: shap > default > perm
        if not rows["shap_test"].isna().all():
            imp_col = "shap_test"
        elif not rows["default_imp"].isna().all():
            imp_col = "default_imp"
        else:
            imp_col = "perm_test"

        for f in rows[imp_col].nsmallest(bottom_k).index:
            if f in bottom_freq_shap.index:
                bottom_freq_shap[f] += 1
        for f in rows["perm_test"].nsmallest(bottom_k).index:
            if not rows["perm_test"].isna().all() and f in bottom_freq_perm.index:
                bottom_freq_perm[f] += 1
        for f in rows[imp_col].nlargest(5).index:
            if f in in_top5_freq.index:
                in_top5_freq[f] += 1

    n_models = len(top_exp_ids)
    bottom_freq_shap /= n_models
    bottom_freq_perm /= n_models
    in_top5_freq     /= n_models

    gap_norm = agg["mean_shap_gap"] / (agg["mean_shap_gap"].abs().max() + 1e-9)
    std_norm = agg["std_shap_test"] / (agg["std_shap_test"].max() + 1e-9)

    drop_score = (
        0.3 * bottom_freq_shap.reindex(agg.index).fillna(0) +
        0.3 * bottom_freq_perm.reindex(agg.index).fillna(0) +
        0.2 * gap_norm.clip(lower=0) +   # only positive gap (overfit direction)
        0.2 * std_norm
    )

    result = agg.copy()
    result["bottom_freq_shap"] = bottom_freq_shap.reindex(agg.index).fillna(0).round(4)
    result["bottom_freq_perm"] = bottom_freq_perm.reindex(agg.index).fillna(0).round(4)
    result["in_top5_freq"]     = in_top5_freq.reindex(agg.index).fillna(0).round(4)
    result["drop_score"]       = drop_score.round(4)
    result["drop_candidate"]   = (drop_score > 0.4) & (result["in_top5_freq"] < 0.2)

    return result.reset_index().sort_values("drop_score", ascending=False).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# Final evaluation summary  ->  PDF + CSVs
# ─────────────────────────────────────────────────────────────────────────────

def utils_final_experiments_evaluation_summary(
    experiments_df: pd.DataFrame,
    feature_detail_df: pd.DataFrame,
    feature_summary_df: pd.DataFrame,
    output_dir: str = "training_results",
    top_k_models: int = 5,
    metric: str = "acc_val",
    drop_threshold: float = 0.4,
):
    """
    Analyses all 3 dataframes and writes:
      {output_dir}/summary_report.pdf       - human-readable report
      {output_dir}/top_models.csv           - top-k model details
      {output_dir}/feature_drop_scores.csv  - drop score per feature
      {output_dir}/feature_stability.csv    - std / rank consistency
    """
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
    )

    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")

    # ── 1. top models ─────────────────────────────────────────────────────
    top_models = (
        experiments_df
        .sort_values(metric, ascending=False)
        .head(top_k_models)
        .reset_index(drop=True)
    )
    top_exp_ids = top_models["exp_id"].tolist()
    top_models.to_csv(os.path.join(output_dir, "top_models.csv"), index=False)

    # ── 2. drop scores ────────────────────────────────────────────────────
    drop_df = utils_compute_drop_scores(
        experiments_df, feature_detail_df,
        top_k=top_k_models, metric=metric,
    )
    drop_df.to_csv(os.path.join(output_dir, "feature_drop_scores.csv"), index=False)

    candidates   = drop_df[drop_df["drop_candidate"]]["feature"].tolist()
    core_features = drop_df[drop_df["in_top5_freq"] >= 0.6]["feature"].tolist()

    # ── 3. feature stability ──────────────────────────────────────────────
    subset = feature_detail_df[feature_detail_df["exp_id"].isin(top_exp_ids)]
    if len(subset) > 0:
        stability = (
            subset.groupby("feature")[
                ["shap_test", "perm_test", "default_imp",
                 "shap_test_rank", "perm_test_rank", "default_imp_rank"]
            ]
            .agg(["mean", "std"])
            .round(4)
        )
        stability.columns = ["_".join(c) for c in stability.columns]
        # sort by best available signal: shap → default → perm
        if not stability["shap_test_mean"].isna().all():
            sort_col = "shap_test_mean"
        elif not stability["default_imp_mean"].isna().all():
            sort_col = "default_imp_mean"
        else:
            sort_col = "perm_test_mean"
        stability = stability.reset_index().sort_values(sort_col, ascending=False)
    else:
        stability = pd.DataFrame(columns=["feature"])
    stability.to_csv(os.path.join(output_dir, "feature_stability.csv"), index=False)

    # ── 4. build PDF ──────────────────────────────────────────────────────
    pdf_path = os.path.join(output_dir, "summary_report.pdf")
    doc = SimpleDocTemplate(
        pdf_path, pagesize=letter,
        leftMargin=0.75*inch, rightMargin=0.75*inch,
        topMargin=0.75*inch,  bottomMargin=0.75*inch,
    )
    styles = getSampleStyleSheet()
    h1   = styles["Heading1"]
    h2   = styles["Heading2"]
    body = styles["Normal"]

    story = []

    def _table(df, max_rows=20):
        df = df.head(max_rows)
        data = [list(df.columns)] + df.astype(str).values.tolist()
        t = Table(data, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND",     (0, 0), (-1, 0),  colors.HexColor("#2E4057")),
            ("TEXTCOLOR",      (0, 0), (-1, 0),  colors.white),
            ("FONTNAME",       (0, 0), (-1, 0),  "Helvetica-Bold"),
            ("FONTSIZE",       (0, 0), (-1, -1), 7),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F0F4F8")]),
            ("GRID",           (0, 0), (-1, -1), 0.3, colors.grey),
            ("LEFTPADDING",    (0, 0), (-1, -1), 4),
            ("RIGHTPADDING",   (0, 0), (-1, -1), 4),
        ]))
        return t

    # Title
    story.append(Paragraph("Experiment Evaluation Summary", h1))
    story.append(Paragraph(f"Generated: {ts}", body))
    story.append(Spacer(1, 12))

    # Section 1 — overview
    story.append(Paragraph("1. Overview", h2))
    story.append(Paragraph(
        f"Total experiments: <b>{len(experiments_df)}</b>  |  "
        f"Ranking metric: <b>{metric}</b>  |  "
        f"Top-k analysed: <b>{top_k_models}</b>",
        body,
    ))
    story.append(Spacer(1, 8))
    best = top_models.iloc[0]
    story.append(Paragraph(
        f"Best model: <b>{best['model']}</b> (exp_id={int(best['exp_id'])})  "
        f"acc_val={best['acc_val']:.4f}  "
        f"acc_test={best['acc_test']:.4f}  "
        f"acc_train={best['acc_train']:.4f}",
        body,
    ))
    story.append(Spacer(1, 12))

    # Section 2 — top models table
    story.append(Paragraph("2. Top Performing Models", h2))
    display_cols = [c for c in
                    ["exp_id", "model", "n_features", "acc_train", "acc_val", "acc_test", "notes"]
                    if c in top_models.columns]
    story.append(_table(top_models[display_cols]))
    story.append(Spacer(1, 12))

    # Section 3 — core features
    story.append(Paragraph("3. Core Features (in shap_test top-5 for >=60% of top models)", h2))
    story.append(Paragraph(
        ", ".join(core_features) if core_features else "None met the threshold.", body
    ))
    story.append(Spacer(1, 12))

    # Section 4 — drop candidates
    story.append(Paragraph("4. Drop Candidates", h2))
    story.append(Paragraph(
        f"drop_score > {drop_threshold} AND in_top5_freq < 0.2:", body
    ))
    story.append(Paragraph(
        ", ".join(candidates) if candidates else "No clear drop candidates.", body
    ))
    story.append(Spacer(1, 8))
    drop_display_cols = [
        "feature", "mean_shap_test", "mean_perm_test", "mean_shap_gap",
        "bottom_freq_shap", "in_top5_freq", "drop_score", "drop_candidate",
    ]
    story.append(_table(drop_df[[c for c in drop_display_cols if c in drop_df.columns]].head(15)))
    story.append(Spacer(1, 12))

    # Section 5 — feature stability
    story.append(Paragraph("5. Feature Stability Across Top Models", h2))
    story.append(Paragraph(
        "High shap_test_std means importance varies across model configs — unreliable signal.", body
    ))
    story.append(Spacer(1, 6))
    if len(stability) > 0:
        story.append(_table(stability.head(15)))
    story.append(Spacer(1, 12))

    # Section 6 — recommendations
    story.append(PageBreak())
    story.append(Paragraph("6. Recommendations", h2))

    recs = []

    gap = float(best["acc_train"]) - float(best["acc_val"])
    if gap > 0.02:
        recs.append(
            f"Overfitting detected (train-val gap = {gap:+.4f}). "
            "Increase min_samples_leaf, reduce max_depth, or add L1/L2 regularization."
        )
    else:
        recs.append(f"Train-val gap is healthy ({gap:+.4f}).")

    if candidates:
        recs.append(
            f"Consider dropping in next iteration: {', '.join(candidates)}. "
            "These consistently appear at the bottom of importance rankings."
        )

    if core_features:
        recs.append(
            f"Stable core features: {', '.join(core_features)}. "
            "Prioritize feature engineering in this direction."
        )

    val_test = experiments_df[["acc_val", "acc_test"]].dropna()
    if len(val_test) > 1:
        corr = val_test.corr().iloc[0, 1]
        if corr < 0.7:
            recs.append(
                f"CV val is a weak proxy for test (correlation = {corr:.2f}). "
                "Review your date-fold strategy."
            )
        else:
            recs.append(
                f"CV val is a reliable proxy for test (correlation = {corr:.2f})."
            )

    for rec in recs:
        story.append(Paragraph(f"- {rec}", body))
        story.append(Spacer(1, 6))

    doc.build(story)

    print(f"\nSummary report -> {pdf_path}")
    print(f"top_models.csv          -> {os.path.join(output_dir, 'top_models.csv')}")
    print(f"feature_drop_scores.csv -> {os.path.join(output_dir, 'feature_drop_scores.csv')}")
    print(f"feature_stability.csv   -> {os.path.join(output_dir, 'feature_stability.csv')}")

    return pdf_path

def utils_train_and_submit(
    model_class,
    params: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    test: pd.DataFrame,
    features: list,
    target: str,
    output_path: str = './submissions/submission.csv',
    early_stopping_rounds: int | None = None,
    eval_set_fraction: float = 0.1,
    add_datetime: bool = True,
    n_jobs: int = 8
):
    """
    Train final model on full training set and produce submission file.

    Parameters
    ----------
    model_class        : e.g. LGBMClassifier, RandomForestClassifier
    params             : final model hyperparameters (without random_state)
    X_train / y_train  : full training data
    X_test             : test features (already subsetted to `features`)
    test               : raw test dataframe (for DATE-based median ranking)
    features           : feature list
    target             : target column name (for submission Series name)
    output_path        : where to save the csv
    early_stopping_rounds : if None, no early stopping; otherwise split off
                            eval_set_fraction of train as validation
    eval_set_fraction  : fraction of train used as eval set for early stopping
    """


    assert n_jobs > 0 and n_jobs <= 12
    params = {**params, 'random_state': 0, 'n_jobs': n_jobs}
    model = model_class(**params)

    X_tr = X_train[features].fillna(0)
    X_te = X_test[features].fillna(0)

    if early_stopping_rounds is not None:
        split_idx = int(len(X_tr) * (1 - eval_set_fraction))
        X_tr_main, X_val = X_tr.iloc[:split_idx], X_tr.iloc[split_idx:]
        y_tr_main, y_val = y_train.iloc[:split_idx], y_train.iloc[split_idx:]

        is_lgb = hasattr(model, 'booster_') or 'lgb' in model_class.__module__.lower()

        if is_lgb:
            model.fit(
                X_tr_main, y_tr_main,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(early_stopping_rounds), lgb.log_evaluation(50)]
            )
        else:
            # XGBoost, CatBoost, sklearn-compatible
            params['early_stopping_rounds'] = early_stopping_rounds
            model = model_class(**params)
            model.fit(
                X_tr_main, y_tr_main,
                eval_set=[(X_val, y_val)],
                verbose=50,
            )
    else:
        model.fit(X_tr, y_train)

    # Predict & rank within each DATE
    if hasattr(model, 'predict_proba'):
        y_pred_proba = model.predict_proba(X_te)[:, 1]
    else:
        y_pred_proba = model.predict(X_te)

    sub = test.copy()
    sub['pred'] = y_pred_proba
    y_pred_ranked = sub.groupby('DATE')['pred'].transform(
        lambda x: x > x.median()
    ).values

    if add_datetime:
        dt_str = datetime.now().strftime('%Y%m%d_%H%M')
        base, ext = output_path.rsplit('.', 1)
        output_path = f'{base}_{dt_str}.{ext}'

    submission = pd.Series(y_pred_ranked, index=test.index, name=target)
    submission.to_csv(output_path, index=True, header=True)
    print(f"Saved to {output_path} — shape: {submission.shape}, "
          f"positive rate: {submission.mean():.4f}")

    return model, submission


def utils_checkpoint_save(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    train_filled: pd.DataFrame,
    test_filled: pd.DataFrame,
    features: list,
    potential_features: list,
    trained_models_params_list: list[dict],
    extra_feature_lists: dict[str, list[str]] = None,
    base_dir: str = '/Users/dzmitry/proga/QRT_challenge/checkpoints',
) -> str:
    """
    Save all training state to a timestamped checkpoint folder.

    trained_models_params_list expected format:
        [
            {'model_class': 'LGBMClassifier', 'params': {...}},
            {'model_class': 'RandomForestClassifier', 'params': {...}},
        ]
    model_class should be passed as a string (the class name).

    extra_feature_lists: optional dict of named feature lists, e.g.
        {"dropped_features": ["feat_a", "feat_b"], ...}
    """

    dt_str = datetime.now().strftime('%Y%m%d_%H%M')
    checkpoint_dir = os.path.join(base_dir, f'checkpoint_{dt_str}')
    os.makedirs(checkpoint_dir, exist_ok=True)

    # DataFrames -> parquet (preserves dtypes, index, column names)
    X_train.to_parquet(os.path.join(checkpoint_dir, 'X_train.parquet'))
    X_test.to_parquet(os.path.join(checkpoint_dir, 'X_test.parquet'))
    train_filled.to_parquet(os.path.join(checkpoint_dir, 'train_filled.parquet'))
    test_filled.to_parquet(os.path.join(checkpoint_dir, 'test_filled.parquet'))

    # Series -> parquet via DataFrame wrapper (preserves name + index)
    y_train.to_frame().to_parquet(os.path.join(checkpoint_dir, 'y_train.parquet'))
    y_test.to_frame().to_parquet(os.path.join(checkpoint_dir, 'y_test.parquet'))

    # Feature lists + model params -> json
    meta = {
        'features': features,
        'potential_features': potential_features,
        'trained_models_params_list': trained_models_params_list,
    }
    if extra_feature_lists:
        meta['extra_feature_lists'] = extra_feature_lists

    with open(os.path.join(checkpoint_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"Checkpoint saved to: {checkpoint_dir}")
    return checkpoint_dir




def utils_checkpoint_load(checkpoint_name: str,
                    base_dir: str = '/Users/dzmitry/proga/QRT_challenge/checkpoints') -> dict:
    """
    Load checkpoint by folder name, e.g. 'checkpoint_20260416_1432'.
    Returns a dict with all saved objects restored to their original types.
    """

    checkpoint_dir = os.path.join(base_dir, checkpoint_name)

    X_train     = pd.read_parquet(os.path.join(checkpoint_dir, 'X_train.parquet'))
    X_test      = pd.read_parquet(os.path.join(checkpoint_dir, 'X_test.parquet'))
    train_filled = pd.read_parquet(os.path.join(checkpoint_dir, 'train_filled.parquet'))
    test_filled  = pd.read_parquet(os.path.join(checkpoint_dir, 'test_filled.parquet'))

    y_train_df  = pd.read_parquet(os.path.join(checkpoint_dir, 'y_train.parquet'))
    y_test_df   = pd.read_parquet(os.path.join(checkpoint_dir, 'y_test.parquet'))
    y_train     = y_train_df.iloc[:, 0]
    y_test      = y_test_df.iloc[:, 0]

    with open(os.path.join(checkpoint_dir, 'meta.json'), 'r') as f:
        meta = json.load(f)

    print(f"Checkpoint loaded from: {checkpoint_dir}")
    return {
        'X_train':                   X_train,
        'X_test':                    X_test,
        'y_train':                   y_train,
        'y_test':                    y_test,
        'train_filled':              train_filled,
        'test_filled':               test_filled,
        'features':                  meta['features'],
        'potential_features':        meta['potential_features'],
        'trained_models_params_list': meta['trained_models_params_list'],
        'extra_feature_lists':       meta.get('extra_feature_lists', {}),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Feature binning
# ─────────────────────────────────────────────────────────────────────────────
 
def utils_binning_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    n_bins: int = 64,
    min_unique: int = 30,
    clip_lo: float = 0.01,
    clip_hi: float = 0.99,
    custom_bins: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Clip extreme values then bin continuous features into equal-frequency
    (quantile) bins.
 
    Clip thresholds and bin edges are computed from X_train only and
    applied to both splits, so the test set is scored against the
    training distribution.
 
    Only columns with at least *min_unique* distinct values in X_train
    are clipped & binned; the rest are copied unchanged.
 
    Parameters
    ----------
    X_train    : pd.DataFrame — training features
    X_test     : pd.DataFrame — test features (same columns as X_train)
    n_bins     : int, default 64 — number of quantile bins
    min_unique : int, default 30 — skip columns with fewer unique values
    clip_lo    : float, default 0.01 — lower percentile for clipping
    clip_hi    : float, default 0.99 — upper percentile for clipping
 
    Returns
    -------
    X_train_binned, X_test_binned : pd.DataFrame copies with binned values
    """
    X_train_binned = X_train.copy()
    X_test_binned  = X_test.copy()

    binned_cols  = []
    skipped_cols = []
    custom_applied = []

    for col in X_train.columns:
        n_unique = X_train[col].nunique()
        if n_unique < min_unique:
            skipped_cols.append(col)
            continue

        # Determine bin count for this column
        col_bins = n_bins
        if custom_bins is not None and col in custom_bins:
            cb = custom_bins[col]
            if isinstance(cb, int) and 2 <= cb <= 256:
                col_bins = cb
                custom_applied.append(col)

        vals = X_train[col].dropna().values
        lo = np.nanquantile(vals, clip_lo)
        hi = np.nanquantile(vals, clip_hi)
        X_train_binned[col] = X_train_binned[col].clip(lo, hi)
        X_test_binned[col]  = X_test_binned[col].clip(lo, hi)

        bin_edges = np.unique(
            np.nanquantile(X_train_binned[col].dropna().values,
                           np.linspace(0, 1, col_bins + 1))
        )

        if len(bin_edges) <= 2:
            skipped_cols.append(col)
            continue

        X_train_binned[col] = pd.cut(
            X_train_binned[col], bins=bin_edges, labels=False,
            include_lowest=True, duplicates='drop',
        )
        X_test_binned[col] = pd.cut(
            X_test_binned[col], bins=bin_edges, labels=False,
            include_lowest=True, duplicates='drop',
        )

        binned_cols.append(col)

    print(f"Binned {len(binned_cols)} columns (default n_bins={n_bins}, "
          f"clip=[{clip_lo}, {clip_hi}]), "
          f"skipped {len(skipped_cols)} (< {min_unique} unique values)")
    if custom_applied:
        print(f"Custom bins applied to: {custom_applied}")

    return X_train_binned, X_test_binned





### inspecting the fitted random forest model
def utils_inspect_rf(model):
    all_impurity_decreases = []
    leaf_sample_counts = []
    feature_usage = Counter()
    
    for tree in model.estimators_:
        t = tree.tree_
        for node_id in range(t.node_count):
            is_leaf = (t.children_left[node_id] == t.children_right[node_id])
            if is_leaf:
                leaf_sample_counts.append(t.n_node_samples[node_id])
            else:
                n   = t.n_node_samples[node_id]
                n_l = t.n_node_samples[t.children_left[node_id]]
                n_r = t.n_node_samples[t.children_right[node_id]]
                decrease = (n * t.impurity[node_id]
                          - n_l * t.impurity[t.children_left[node_id]]
                          - n_r * t.impurity[t.children_right[node_id]])
                all_impurity_decreases.append(decrease)
                feature_usage[t.feature[node_id]] += 1
    
    decreases = np.array(all_impurity_decreases)
    samples   = np.array(leaf_sample_counts)
    pcts      = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    
    print(f"=== Impurity decreases ({len(decreases)} splits) ===")
    print(f"  Mean: {decreases.mean():.6f}  Std: {decreases.std():.6f}")
    print(f"  Min:  {decreases.min():.6f}  Max: {decreases.max():.6f}")
    for p in pcts:
        print(f"  P{p:2d}:  {np.percentile(decreases, p):.6f}")
    
    print(f"\n=== Leaf sample counts ({len(samples)} leaves) ===")
    print(f"  Mean: {samples.mean():.1f}  Std: {samples.std():.1f}")
    print(f"  Min:  {samples.min()}  Max: {samples.max()}")
    for p in pcts:
        print(f"  P{p:2d}:  {np.percentile(samples, p):.1f}")
    
    print(f"\n=== Feature usage (top 10) ===")
    feature_names = model.feature_names_in_
    for feat_idx, count in feature_usage.most_common(10):
        print(f"  {feature_names[feat_idx]:40s}  {count} splits")

    print(f"\n=== Feature usage (bottom 10) ===")
    feature_names = model.feature_names_in_
    for feat_idx, count in feature_usage.most_common()[-10:]:
        print(f"  {feature_names[feat_idx]:40s}  {count} splits")