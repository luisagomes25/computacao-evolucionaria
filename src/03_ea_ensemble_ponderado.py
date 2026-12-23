#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.comum import compute_metrics, dividir_treino_teste, gerar_oof_e_teste, imprimir_metricas, load_wbcd
from src.ea_we import run_ea_we
from src.ga_fs import run_ga_fs


def main():
    parser = argparse.ArgumentParser(description="Estagio 2 - EA-WE: ensemble ponderado auto-adaptativo")
    parser.add_argument("--seed", type=int, default=1000, help="Semente do split (algo_seed = seed + 1000)")
    parser.add_argument("--fast", action="store_true", help="Modo rapido (GA 20x20, EA (15,60) 30 geracoes, 5-fold)")
    args = parser.parse_args()

    pop_ga, gen_ga = (20, 20) if args.fast else (30, 40)
    mu_ea, lam_ea, gen_ea = (15, 60, 30) if args.fast else (20, 100, 60)
    algo_seed = args.seed + 1000

    t0 = time.time()
    print("=" * 72)
    print(f"Estagio 2 - EA-WE | (mu, lambda) = ({mu_ea}, {lam_ea}) pura + HoF | n passos sigma | "
          f"geracoes={gen_ea} | BLX-alpha=0.5 | split_seed={args.seed} | algo_seed={algo_seed}")
    print("=" * 72)

    X, y, feature_names = load_wbcd()
    X_train, X_test, y_tr, y_te = dividir_treino_teste(X, y, seed=args.seed)
    X_tr, X_te = X_train.to_numpy(dtype=float), X_test.to_numpy(dtype=float)

    ga = run_ga_fs(X_tr, y_tr, pop_size=pop_ga, n_gen=gen_ga, seed=algo_seed)
    cols = np.where(ga["best_mask"] == 1)[0]
    print(f"\n[Estágio 1] GA-FS selecionou {len(cols)} atributos: {', '.join(feature_names[i] for i in cols)}")

    oof_mat, test_mat, model_names = gerar_oof_e_teste(
        X_tr[:, cols], y_tr, X_te[:, cols], seed=algo_seed, fast=args.fast
    )

    ea = run_ea_we(oof_mat, y_tr, mu=mu_ea, lam_off=lam_ea, n_gen=gen_ea, seed=algo_seed)
    w, theta = ea["weights"], ea["theta"]

    print("\n[Estágio 2] Convergência do EA-WE (a cada 10 gerações):")
    for g in range(0, len(ea["best_hist"]), 10):
        print(f"  Geração {g:2d}: melhor={ea['best_hist'][g]:.4f} | média={ea['mean_hist'][g]:.4f} | "
              f"sigma_w={ea['sigma_w_hist'][g]:.4f} | sigma_theta={ea['sigma_th_hist'][g]:.4f}")
    print(f"Melhor fitness regularizada (treino, OOF): {ea['best_fitness']:.4f}")

    print("\nPesos aprendidos (simplex canonico, soma = 1):")
    for name, wi in zip(model_names, w):
        print(f"  {name:<9s} w = {wi:.4f}  {'#' * int(round(wi * 50))}")
    print(f"Limiar de decisão aprendido: theta = {theta:.4f}   (artigo original: 0.50 fixo)")

    ens_prob = test_mat @ w
    ens_pred = (ens_prob >= theta).astype(int)
    imprimir_metricas("Metricas no conjunto de TESTE (GA-FS + EA-WE):", compute_metrics(y_te, ens_pred, ens_prob))

    uni_prob = test_mat.mean(axis=1)
    uni_pred = (np.mean((test_mat >= 0.5).astype(int), axis=1) >= 0.5).astype(int)
    imprimir_metricas(
        "Referencia (mesmos 7 modelos, voto majoritario duro 1/7 e limiar 0.50):",
        compute_metrics(y_te, uni_pred, uni_prob),
    )
    print(f"\nConcluído em {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
