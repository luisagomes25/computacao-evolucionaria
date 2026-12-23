#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from comum import HAS_XGB, compute_metrics, dividir_treino_teste, get_base_models, load_wbcd


class CorrelationFilter(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=0.70):
        self.threshold = threshold

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        corrs = np.array([
            abs(np.corrcoef(X_arr[:, j], y_arr)[0, 1]) if np.std(X_arr[:, j]) > 0 else 0.0
            for j in range(X_arr.shape[1])
        ])
        corrs = np.nan_to_num(corrs, nan=0.0)
        idx = np.where(corrs > self.threshold)[0]
        if len(idx) == 0:
            idx = np.array([int(np.argmax(corrs))])
        self.selected_idx_ = idx
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.selected_idx_]


def run_baseline(X_train, X_test, y_train, y_test, seed=42, fast=False):
    X_tr_arr = np.asarray(X_train, dtype=float)
    X_te_arr = np.asarray(X_test, dtype=float)
    feature_names = list(X_train.columns) if hasattr(X_train, "columns") else [f"f{i}" for i in range(X_tr_arr.shape[1])]

    cf_full = CorrelationFilter(threshold=0.70).fit(X_tr_arr, y_train)
    selected_feats = [feature_names[i] for i in cf_full.selected_idx_]
    n_pca = PCA(n_components=0.95, random_state=seed).fit_transform(
        StandardScaler().fit_transform(cf_full.transform(X_tr_arr))
    ).shape[1]

    n_splits = 5 if fast else 10
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    models = get_base_models(seed=seed, fast=fast)

    oof_probs, test_probs, test_preds = {}, {}, {}
    rows = []

    for name, clf in models.items():
        pipe = Pipeline([
            ("corr", CorrelationFilter(threshold=0.70)),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.95, random_state=seed)),
            ("clf", clf),
        ])
        oof_p = cross_val_predict(pipe, X_tr_arr, y_train, cv=cv, method="predict_proba")[:, 1]
        pipe.fit(X_tr_arr, y_train)
        te_p = pipe.predict_proba(X_te_arr)[:, 1]
        pr = (te_p >= 0.5).astype(int)

        oof_probs[name] = oof_p
        test_probs[name] = te_p
        test_preds[name] = pr

        m = compute_metrics(y_test, pr, te_p)
        m["Model"] = name
        rows.append(m)

    mv_pred = (np.mean(list(test_preds.values()), axis=0) >= 0.5).astype(int)
    mv_prob = np.mean(list(test_probs.values()), axis=0)
    m_mv = compute_metrics(y_test, mv_pred, mv_prob)
    m_mv["Model"] = "MV (Baseline)"
    rows.append(m_mv)

    meta_tr = np.column_stack([oof_probs[k] for k in models])
    meta_te = np.column_stack([test_probs[k] for k in models])
    slr = LogisticRegression(random_state=seed, max_iter=500).fit(meta_tr, y_train)
    slr_prob = slr.predict_proba(meta_te)[:, 1]
    slr_pred = (slr_prob >= 0.5).astype(int)
    m_slr = compute_metrics(y_test, slr_pred, slr_prob)
    m_slr["Model"] = "S-LR (Baseline)"
    rows.append(m_slr)

    return {
        "df": pd.DataFrame(rows),
        "selected_feats": selected_feats,
        "n_pca": int(n_pca),
        "slr_prob": slr_prob,
        "slr_pred": slr_pred,
        "mv_prob": mv_prob,
        "mv_pred": mv_pred,
        "test_probs": test_probs,
    }


def main():
    parser = argparse.ArgumentParser(description="Baseline de Laghmati et al. (2024): Corr>0.7 + PCA + MV/S-LR")
    parser.add_argument("--fast", action="store_true", help="Modo rápido (5-fold e menos estimadores)")
    args = parser.parse_args()

    t0 = time.time()
    print("=" * 72)
    print(f"Baseline Laghmati et al. (2024) | XGBoost disponível: {HAS_XGB}")
    print("=" * 72)

    X, y, _ = load_wbcd()
    X_train, X_test, y_train, y_test = dividir_treino_teste(X, y)
    print(f"Treino: {len(y_train)} amostras | Teste: {len(y_test)} amostras | Atributos: {X.shape[1]}")

    res = run_baseline(X_train, X_test, y_train, y_test, seed=42, fast=args.fast)

    print(f"\nAtributos com |Corr| > 0.70 ({len(res['selected_feats'])}):")
    for f in res["selected_feats"]:
        print(f"  - {f}")
    print(f"Componentes principais retidos pelo PCA (95% da variância): {res['n_pca']}")

    print("\nDesempenho no conjunto de teste (limiar fixo = 0.50):")
    cols = ["Model", "TP", "FP", "TN", "FN", "Recall", "Accuracy", "Precision", "F1", "AUC", "MCC"]
    print(res["df"][cols].to_string(index=False, float_format="%.4f"))
    print(f"\nConcluído em {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
