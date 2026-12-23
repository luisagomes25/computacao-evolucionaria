#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.baseline import run_baseline
from src.comum import HAS_XGB, dividir_treino_teste, load_wbcd


def main():
    parser = argparse.ArgumentParser(description="Baseline de Laghmati et al. (2024): Corr>0.7 + PCA + MV/S-LR")
    parser.add_argument("--seed", type=int, default=42, help="Semente do split e dos modelos")
    parser.add_argument("--fast", action="store_true", help="Modo rapido (5-fold e menos estimadores)")
    args = parser.parse_args()

    t0 = time.time()
    print("=" * 72)
    print(f"Baseline Laghmati et al. (2024) | XGBoost disponível: {HAS_XGB}")
    print("=" * 72)

    X, y, _ = load_wbcd()
    X_train, X_test, y_train, y_test = dividir_treino_teste(X, y, seed=args.seed)
    print(f"Treino: {len(y_train)} amostras | Teste: {len(y_test)} amostras | Atributos: {X.shape[1]}")

    res = run_baseline(X_train, X_test, y_train, y_test, seed=args.seed, fast=args.fast)

    print(f"\nAtributos com |Corr| > 0.70 ({len(res['selected_feats'])}):")
    for f in res["selected_feats"]:
        print(f"  - {f}")
    print(f"Componentes principais retidos pelo PCA (95% da variância): {res['n_pca']}")

    print("\nDesempenho no conjunto de teste (limiar fixo = 0.50):")
    cols = ["Model", "TP", "FP", "TN", "FN", "Recall", "Accuracy", "Precision", "F1", "AUC", "Jaccard", "MCC"]
    print(res["df"][cols].to_string(index=False, float_format="%.4f"))
    print(f"\nConcluído em {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
