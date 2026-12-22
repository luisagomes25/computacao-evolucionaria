#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
src/01_baseline_laghmati.py - Reproducao do baseline de Laghmati et al. (2024).

Executa filtro de correlacao (|r| > 0.70), padronizacao, PCA (95% da variancia),
7 classificadores base e ensembles MV e S-LR com limiar fixo 0.50.

Uso:
    python src/01_baseline_laghmati.py
    python src/01_baseline_laghmati.py --fast
"""

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from comum import HAS_XGB, compute_metrics, dividir_treino_teste, get_base_models, load_wbcd


def run_baseline(X_train, X_test, y_train, y_test, seed=42, fast=False):
    # Filtro de correlacao de Pearson |r| > 0.70 no treino
    corr = X_train.apply(lambda col: abs(np.corrcoef(col, y_train)[0, 1]))
    selected_feats = corr[corr > 0.70].index.tolist()

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train[selected_feats])
    X_te_s = scaler.transform(X_test[selected_feats])

    # PCA retendo 95% da variancia
    pca = PCA(n_components=0.95, random_state=seed)
    X_tr_pca = pca.fit_transform(X_tr_s)
    X_te_pca = pca.transform(X_te_s)

    # 7 classificadores base e probabilidades OOF
    n_splits = 5 if fast else 10
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    models = get_base_models(seed=seed, fast=fast)

    oof_probs, test_probs, test_preds = {}, {}, {}
    rows = []

    for name, clf in models.items():
        oof_p = cross_val_predict(clf, X_tr_pca, y_train, cv=cv, method="predict_proba")[:, 1]
        clf.fit(X_tr_pca, y_train)
        te_p = clf.predict_proba(X_te_pca)[:, 1]
        pr = (te_p >= 0.5).astype(int)

        oof_probs[name] = oof_p
        test_probs[name] = te_p
        test_preds[name] = pr

        m = compute_metrics(y_test, pr, te_p)
        m["Model"] = name
        rows.append(m)

    # Voto majoritario (limiar 0.50)
    mv_pred = (np.mean(list(test_preds.values()), axis=0) >= 0.5).astype(int)
    mv_prob = np.mean(list(test_probs.values()), axis=0)
    m_mv = compute_metrics(y_test, mv_pred, mv_prob)
    m_mv["Model"] = "MV (Baseline)"
    rows.append(m_mv)

    # Stacking com regressao logistica (limiar 0.50)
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
        "n_pca": X_tr_pca.shape[1],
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
