#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import time

import numpy as np
import pandas as pd

from src.comum import compute_metrics, dividir_treino_teste, gerar_oof_e_teste, load_wbcd
from src.ea_we import run_ea_we
from src.ga_fs import run_ga_fs


def main():
    parser = argparse.ArgumentParser(description="Proposta com Computacao Evolucionaria: GA-FS + EA-WE (WBCD)")
    parser.add_argument("--seed", type=int, default=1000,
                        help="Semente do split estratificado 80/20 (padrao 1000 = Split 1; Split r = 999 + r)")
    args = parser.parse_args()

    split_seed = args.seed
    algo_seed = split_seed + 1000

    t0 = time.time()
    print("=" * 78)
    print(" CODIGO COM EVOLUCIONARIO - GA-FS (selecao de atributos) + EA-WE (ensemble ponderado)")
    print(f" split_seed = {split_seed} | algo_seed = {algo_seed} (Split {split_seed - 999} do experimento pareado)")
    print("=" * 78)

    X, y, nomes = load_wbcd()
    X_train, X_test, y_tr, y_te = dividir_treino_teste(X, y, seed=split_seed)
    X_tr = X_train.to_numpy(dtype=float)
    X_te = X_test.to_numpy(dtype=float)
    print(f"Treino: {len(y_tr)} amostras | Teste: {len(y_te)} amostras "
          f"({int(y_te.sum())} malignos) | Atributos: {X.shape[1]}")

    print("\n>>> [AE 1] GA-FS: GA binário 30 bits | pop=30 | 40 ger. | torneio k=3 | "
          "uniforme pc=0.80 | bit-flip pm=1/30 | elitismo 2 (sem leakage na CV 5-fold)")
    ga = run_ga_fs(X_tr, y_tr, pop_size=30, n_gen=40, seed=algo_seed)
    cols = np.where(ga["best_mask"] == 1)[0]
    print(f"    Fitness: ger. 0 = {ga['best_hist'][0]:.4f}  ->  ger. 40 = {ga['best_fitness']:.4f}  "
          f"({ga['evals']} avaliações distintas)")
    print(f"    Atributos clínicos selecionados ({len(cols)} de 30, sem PCA):")
    for i in cols:
        print(f"      [{i:2d}] {nomes[i]}")

    oof_mat, te_mat, model_names = gerar_oof_e_teste(X_tr[:, cols], y_tr, X_te[:, cols], seed=algo_seed)

    print("\n>>> [AE 2] EA-WE: ES (mu, lambda) = (20, 100) pura + HoF | simplex canonico | "
          "n passos sigma | 60 ger. | BLX-0.5")
    ea = run_ea_we(oof_mat, y_tr, mu=20, lam_off=100, n_gen=60, seed=algo_seed)
    w, theta = ea["weights"], ea["theta"]
    print(f"    Fitness (OOF): ger. 0 = {ea['best_hist'][0]:.4f}  ->  ger. 60 = {ea['best_fitness']:.4f} | "
          f"sigma_w: {ea['sigma_w_hist'][0]:.4f} -> {ea['sigma_w_hist'][-1]:.4f} | "
          f"sigma_theta: {ea['sigma_th_hist'][0]:.4f} -> {ea['sigma_th_hist'][-1]:.4f}")
    print("    Pesos aprendidos (simplex canonico, soma = 1; uniforme = 1/7 = 0.1429):")
    for nome, wi in zip(model_names, w):
        print(f"      {nome:<9s} w = {wi:.4f}  {'#' * int(round(wi * 50))}")
    print(f"    Limiar aprendido: theta = {theta:.4f}   (pipeline clássico: 0.50 fixo)")

    prob = te_mat @ w
    pred = (prob >= theta).astype(int)
    m = compute_metrics(y_te, pred, prob)
    df = pd.DataFrame([{"Modelo": f"GA-FS + EA-WE (θ={theta:.3f})", **m}])
    cols_show = ["Modelo", "Recall", "Accuracy", "Precision", "F1", "AUC", "Jaccard", "MCC", "TP", "FP", "TN", "FN"]
    print("\nMétricas no conjunto de TESTE:")
    print(df[cols_show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n" + "-" * 78)
    print(f" RESUMO GA-FS + EA-WE: Recall={m['Recall']:.2f}% | Acurácia={m['Accuracy']:.2f}% | "
          f"F1={m['F1']:.4f} | Jaccard={m['Jaccard']:.2f}% | MCC={m['MCC']:.4f} | "
          f"FN={m['FN']} | FP={m['FP']}")
    print("-" * 78)
    print(f"Concluído em {time.time() - t0:.1f}s. Compare com: python codigo_sem_evolucionario.py --seed {split_seed}")


if __name__ == "__main__":
    main()
