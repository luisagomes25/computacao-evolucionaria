#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import importlib
import time

import numpy as np
from sklearn.metrics import f1_score, matthews_corrcoef, recall_score

from comum import compute_metrics, gerar_oof_e_teste, imprimir_metricas

_ga = importlib.import_module("02_ga_selecao_atributos")
run_ga_fs = _ga.run_ga_fs
preparar_dados = _ga.preparar_dados


# EA-WE
def run_ea_we(oof_mat, y_tr, mu=20, lam_off=100, n_gen=60, alpha_blx=0.5, seed=42):
    rng = np.random.default_rng(seed)
    k = oof_mat.shape[1]
    dim = k + 1
    tau = 1.0 / np.sqrt(dim)
    sigma_min = 0.005

    def clip_ind(x):
        x[:k] = np.clip(x[:k], 0.0, 1.0)
        if x[:k].sum() < 1e-6:
            x[:k] = 1.0 / k
        x[k] = np.clip(x[k], 0.25, 0.75)
        return x

    def evaluate(x):
        w = x[:k] / x[:k].sum()
        pred = (oof_mat @ w >= x[k]).astype(int)
        rec = recall_score(y_tr, pred, zero_division=0)
        f1 = f1_score(y_tr, pred, zero_division=0)
        mcc = matthews_corrcoef(y_tr, pred)
        return 0.40 * rec + 0.40 * f1 + 0.20 * mcc

    pop_x = np.column_stack([rng.random((mu, k)), rng.uniform(0.35, 0.65, size=(mu, 1))])
    pop_s = rng.uniform(0.08, 0.25, size=mu)
    fits = np.array([evaluate(x) for x in pop_x])

    best_hist = [float(fits.max())]
    mean_hist = [float(fits.mean())]
    sigma_hist = [float(pop_s.mean())]

    for _ in range(n_gen):
        off_x = np.empty((lam_off, dim))
        off_s = np.empty(lam_off)

        for j in range(lam_off):
            i1 = rng.choice(mu, 2, replace=False)
            p1 = i1[np.argmax(fits[i1])]
            i2 = rng.choice(mu, 2, replace=False)
            p2 = i2[np.argmax(fits[i2])]

            u = rng.random(dim)
            gamma = (1.0 + 2.0 * alpha_blx) * u - alpha_blx
            cx = (1.0 - gamma) * pop_x[p1] + gamma * pop_x[p2]
            cs = 0.5 * (pop_s[p1] + pop_s[p2])

            # sigma mutado antes de x
            cs = max(sigma_min, cs * np.exp(tau * rng.normal(0.0, 1.0)))
            cx = clip_ind(cx + cs * rng.normal(0.0, 1.0, size=dim))

            off_x[j] = cx
            off_s[j] = cs

        off_fits = np.array([evaluate(x) for x in off_x])

        best_old = int(np.argmax(fits))
        top_idx = np.argsort(off_fits)[-(mu - 1):]
        pop_x = np.vstack([pop_x[best_old], off_x[top_idx]])
        pop_s = np.concatenate([[pop_s[best_old]], off_s[top_idx]])
        fits = np.concatenate([[fits[best_old]], off_fits[top_idx]])

        best_hist.append(float(fits.max()))
        mean_hist.append(float(fits.mean()))
        sigma_hist.append(float(pop_s.mean()))

    best_idx = int(np.argmax(fits))
    best_x = pop_x[best_idx]
    w_norm = best_x[:k] / best_x[:k].sum()
    return {
        "weights": w_norm,
        "theta": float(best_x[k]),
        "best_fitness": float(fits[best_idx]),
        "best_hist": best_hist,
        "mean_hist": mean_hist,
        "sigma_hist": sigma_hist,
    }


def main():
    parser = argparse.ArgumentParser(description="Estagio 2 - EA-WE: ensemble ponderado auto-adaptativo")
    parser.add_argument("--seed", type=int, default=1000, help="Semente (1000 + r, r = 0..29)")
    parser.add_argument("--fast", action="store_true", help="Modo rapido (GA 20x20, EA (15,60) 30 geracoes, 5-fold)")
    args = parser.parse_args()

    pop_ga, gen_ga = (20, 20) if args.fast else (30, 40)
    mu_ea, lam_ea, gen_ea = (15, 60, 30) if args.fast else (20, 100, 60)

    t0 = time.time()
    print("=" * 72)
    print(f"Estagio 2 - EA-WE | (mu, lambda) = ({mu_ea}, {lam_ea}) + 1 elitista | geracoes={gen_ea} | "
          f"BLX-alpha=0.5 | seed={args.seed}")
    print("=" * 72)

    X_tr, X_te, y_tr, y_te, feature_names = preparar_dados()
    ga = run_ga_fs(X_tr, y_tr, pop_size=pop_ga, n_gen=gen_ga, seed=args.seed)
    cols = np.where(ga["best_mask"] == 1)[0]
    print(f"\n[Estágio 1] GA-FS selecionou {len(cols)} atributos: {', '.join(feature_names[i] for i in cols)}")

    oof_mat, test_mat, model_names = gerar_oof_e_teste(X_tr[:, cols], y_tr, X_te[:, cols], seed=args.seed, fast=args.fast)

    ea = run_ea_we(oof_mat, y_tr, mu=mu_ea, lam_off=lam_ea, n_gen=gen_ea, seed=args.seed)
    w, theta = ea["weights"], ea["theta"]

    print("\n[Estágio 2] Convergência do EA-WE (a cada 10 gerações):")
    for g in range(0, len(ea["best_hist"]), 10):
        print(f"  Geração {g:2d}: melhor={ea['best_hist'][g]:.4f} | média={ea['mean_hist'][g]:.4f} | "
              f"sigma médio={ea['sigma_hist'][g]:.4f}")
    print(f"Melhor fitness (treino, OOF): {ea['best_fitness']:.4f}")

    print("\nPesos aprendidos (normalizados, soma = 1):")
    for name, wi in zip(model_names, w):
        print(f"  {name:<9s} w = {wi:.4f}  {'#' * int(round(wi * 50))}")
    print(f"Limiar de decisão aprendido: theta = {theta:.4f}   (artigo original: 0.50 fixo)")

    ens_prob = test_mat @ w
    ens_pred = (ens_prob >= theta).astype(int)
    imprimir_metricas("Metricas no conjunto de TESTE (GA-FS + EA-WE):", compute_metrics(y_te, ens_pred, ens_prob))

    uni_prob = test_mat.mean(axis=1)
    uni_pred = (np.mean((test_mat >= 0.5).astype(int), axis=1) >= 0.5).astype(int)
    imprimir_metricas("Referencia (mesmos 7 modelos, voto majoritario duro 1/7 e limiar 0.50):",
                      compute_metrics(y_te, uni_pred, uni_prob))
    print(f"\nConcluído em {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
