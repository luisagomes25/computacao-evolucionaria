#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import time

from src.baseline import run_baseline
from src.comum import dividir_treino_teste, load_wbcd


def main():
    parser = argparse.ArgumentParser(description="Pipeline classico de Laghmati et al. (2024) sem CE")
    parser.add_argument("--seed", type=int, default=1000, help="Semente do split estratificado 80/20 (padrao: 1000)")
    args = parser.parse_args()

    split_seed = args.seed
    algo_seed = split_seed + 1000

    t0 = time.time()
    print("=" * 78)
    print(" CODIGO SEM EVOLUCIONARIO - Pipeline classico de Laghmati et al. (2024)")
    print(" Corr |r| > 0.70  ->  PCA 95%  ->  7 classificadores  ->  MV / S-LR (theta = 0.50)")
    print(f" split_seed = {split_seed} | algo_seed = {algo_seed}")
    print("=" * 78)

    X, y, _ = load_wbcd()
    X_tr, X_te, y_tr, y_te = dividir_treino_teste(X, y, seed=split_seed)
    print(f"Treino: {len(y_tr)} amostras | Teste: {len(y_te)} amostras "
          f"({int(y_te.sum())} malignos) | Atributos: {X.shape[1]}")

    res = run_baseline(X_tr, X_te, y_tr, y_te, seed=algo_seed)
    print(f"\n[Filtro de correlação] {len(res['selected_feats'])} atributos com |r| > 0.70:")
    for a in res["selected_feats"]:
        print(f"  - {a}")
    print(f"[PCA] {res['n_pca']} componentes principais retêm >= 95% da variância")

    cols = ["Model", "Recall", "Accuracy", "Precision", "F1", "AUC", "Jaccard", "MCC", "TP", "FP", "TN", "FN"]
    print("\nMétricas no conjunto de TESTE (limiar fixo theta = 0.50):")
    print(res["df"][cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    s = res["df"].iloc[-1]
    print("\n" + "-" * 78)
    print(f" RESUMO S-LR (baseline): Recall={s['Recall']:.2f}% | Acurácia={s['Accuracy']:.2f}% | "
          f"F1={s['F1']:.4f} | Jaccard={s['Jaccard']:.2f}% | MCC={s['MCC']:.4f} | "
          f"FN={int(s['FN'])} | FP={int(s['FP'])}")
    print("-" * 78)
    print(f"Concluído em {time.time() - t0:.1f}s. Compare com: python codigo_com_evolucionario.py --seed {split_seed}")


if __name__ == "__main__":
    main()
