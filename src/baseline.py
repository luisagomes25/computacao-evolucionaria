#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .comum import CorrelationFilter, compute_metrics, get_base_models


def build_preprocess_steps(mode, seed=42):
    if mode == "corr_pca":
        return [
            ("corr", CorrelationFilter(threshold=0.70)),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.95, random_state=seed)),
        ]
    if mode == "corr_nopca":
        return [
            ("corr", CorrelationFilter(threshold=0.70)),
            ("scaler", StandardScaler()),
        ]
    if mode == "all_features":
        return [("scaler", StandardScaler())]
    raise ValueError(f"Modo desconhecido: {mode}")


def run_classical_pipeline(X_train, X_test, y_train, y_test, mode="corr_pca", seed=42, fast=False):
    """Executa pipeline classico sem vazamento interno (preprocessamento dentro de cada fold do CV)."""
    X_tr_arr = np.asarray(X_train, dtype=float)
    X_te_arr = np.asarray(X_test, dtype=float)
    n_splits = 5 if fast else 10
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    models = get_base_models(seed=seed, fast=fast)

    oof_probs, test_probs, test_preds = {}, {}, {}
    base_rows = []

    for name, clf in models.items():
        pipe = Pipeline(build_preprocess_steps(mode, seed=seed) + [("clf", clf)])
        oof_p = cross_val_predict(pipe, X_tr_arr, y_train, cv=cv, method="predict_proba")[:, 1]
        pipe.fit(X_tr_arr, y_train)
        te_p = pipe.predict_proba(X_te_arr)[:, 1]
        pr = (te_p >= 0.5).astype(int)

        oof_probs[name] = oof_p
        test_probs[name] = te_p
        test_preds[name] = pr

        m = compute_metrics(y_test, pr, te_p)
        m["Model"] = name
        base_rows.append(m)

    selected_idx = np.arange(X_tr_arr.shape[1])
    n_pca = X_tr_arr.shape[1]
    if mode in ("corr_pca", "corr_nopca"):
        cf = CorrelationFilter(threshold=0.70).fit(X_tr_arr, y_train)
        selected_idx = cf.selected_idx_
        X_tmp = StandardScaler().fit_transform(cf.transform(X_tr_arr))
        if mode == "corr_pca":
            n_pca = PCA(n_components=0.95, random_state=seed).fit_transform(X_tmp).shape[1]
        else:
            n_pca = len(selected_idx)

    mv_pred = (np.mean(list(test_preds.values()), axis=0) >= 0.5).astype(int)
    mv_prob = np.mean(list(test_probs.values()), axis=0)
    m_mv = compute_metrics(y_test, mv_pred, mv_prob)

    meta_tr = np.column_stack([oof_probs[k] for k in models])
    meta_te = np.column_stack([test_probs[k] for k in models])
    slr = LogisticRegression(random_state=seed, max_iter=500).fit(meta_tr, y_train)
    slr_prob = slr.predict_proba(meta_te)[:, 1]
    slr_pred = (slr_prob >= 0.5).astype(int)
    m_slr = compute_metrics(y_test, slr_pred, slr_prob)

    return {
        "base_rows": base_rows,
        "m_mv": m_mv,
        "m_slr": m_slr,
        "selected_idx": selected_idx,
        "n_feats": int(len(selected_idx)),
        "n_pca": int(n_pca),
        "slr_prob": slr_prob,
        "slr_pred": slr_pred,
        "mv_prob": mv_prob,
        "mv_pred": mv_pred,
        "test_probs": test_probs,
    }


def run_baseline(X_train, X_test, y_train, y_test, seed=42, fast=False):
    """Reproducao do baseline de Laghmati et al. (2024): Corr>0.7 + PCA + 7 modelos + MV/S-LR."""
    feature_names = (
        list(X_train.columns)
        if hasattr(X_train, "columns")
        else [f"f{i}" for i in range(np.asarray(X_train).shape[1])]
    )
    res = run_classical_pipeline(X_train, X_test, y_train, y_test, mode="corr_pca", seed=seed, fast=fast)
    rows = list(res["base_rows"])
    rows.append(dict(res["m_mv"], Model="MV (Baseline)"))
    rows.append(dict(res["m_slr"], Model="S-LR (Baseline)"))
    return {
        "df": pd.DataFrame(rows),
        "selected_feats": [feature_names[i] for i in res["selected_idx"]],
        "n_pca": res["n_pca"],
        "slr_prob": res["slr_prob"],
        "slr_pred": res["slr_pred"],
        "mv_prob": res["mv_prob"],
        "mv_pred": res["mv_pred"],
        "test_probs": res["test_probs"],
    }
