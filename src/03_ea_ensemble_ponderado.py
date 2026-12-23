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


# EA-WE: ES com projecao canonica no simplex, n passos auto-adaptativos e desempate suave
def run_ea_we(
    oof_mat, y_tr, mu=20, lam_off=100, n_gen=60, alpha_blx=0.5,
    alpha_brier=0.25, beta_w=0.05, beta_th=0.05, seed=42
):
    rng = np.random.default_rng(seed)
    k = oof_mat.shape[1]
    dim = k + 1
    tau_prime = 1.0 / np.sqrt(2.0 * dim)
    tau = 1.0 / np.sqrt(2.0 * np.sqrt(dim))
    sigma_min, sigma_max = 0.002, 0.50

    y_pos = np.asarray(y_tr, dtype=np.float64)
    y_neg = 1.0 - y_pos
    oof_T = np.asarray(oof_mat, dtype=np.float64).T
    w_unif = 1.0 / k

    def repair_ind(x):
        w = np.clip(x[:k], 0.0, None)
        s = w.sum()
        x[:k] = (w / s) if s > 1e-8 else w_unif
        x[k] = np.clip(x[k], 0.25, 0.60)
        return x

    def evaluate_batch(X_pop):
        probs = X_pop[:, :k] @ oof_T
        preds = (probs >= X_pop[:, k:k + 1]).astype(np.float64)
        tp = preds @ y_pos
        fp = preds @ y_neg
        fn = (1.0 - preds) @ y_pos
        tn = (1.0 - preds) @ y_neg

        rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
        denom_f1 = 2.0 * tp + fp + fn
        f1 = np.divide(2.0 * tp, denom_f1, out=np.zeros_like(tp), where=denom_f1 > 0)
        denom_mcc = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = np.divide(tp * tn - fp * fn, denom_mcc, out=np.zeros_like(tp), where=denom_mcc > 0)

        brier = np.mean((probs - y_pos[None, :]) ** 2, axis=1)
        reg_w = np.sum((X_pop[:, :k] - w_unif) ** 2, axis=1)
        reg_th = (X_pop[:, k] - 0.50) ** 2
        return 0.40 * rec + 0.40 * f1 + 0.20 * mcc - alpha_brier * brier - beta_w * reg_w - beta_th * reg_th

    pop_x = np.column_stack([
        rng.dirichlet(np.ones(k), size=mu),
        rng.uniform(0.35, 0.65, size=(mu, 1)),
    ])
    pop_s = np.column_stack([
        rng.uniform(0.04, 0.15, size=(mu, k)),
        rng.uniform(0.02, 0.08, size=(mu, 1)),
    ])
    fits = evaluate_batch(pop_x)

    best_idx0 = int(np.argmax(fits))
    hof_x = pop_x[best_idx0].copy()
    hof_fit = float(fits[best_idx0])

    best_hist = [hof_fit]
    mean_hist = [float(fits.mean())]
    sigma_hist = [float(pop_s.mean())]
    sigma_w_hist = [float(pop_s[:, :k].mean())]
    sigma_th_hist = [float(pop_s[:, k].mean())]

    for _ in range(n_gen):
        off_x = np.empty((lam_off, dim))
        off_s = np.empty((lam_off, dim))

        for j in range(lam_off):
            p1, p2 = rng.choice(mu, 2, replace=False)

            u = rng.random(dim)
            gamma = (1.0 + 2.0 * alpha_blx) * u - alpha_blx
            cx = (1.0 - gamma) * pop_x[p1] + gamma * pop_x[p2]
            cs = 0.5 * (pop_s[p1] + pop_s[p2])

            z_global = rng.normal(0.0, 1.0)
            cs = np.clip(
                cs * np.exp(tau_prime * z_global + tau * rng.normal(0.0, 1.0, size=dim)),
                sigma_min, sigma_max,
            )
            cx = repair_ind(cx + cs * rng.normal(0.0, 1.0, size=dim))

            off_x[j] = cx
            off_s[j] = cs

        off_fits = evaluate_batch(off_x)

        gen_best_idx = int(np.argmax(off_fits))
        if float(off_fits[gen_best_idx]) > hof_fit:
            hof_fit = float(off_fits[gen_best_idx])
            hof_x = off_x[gen_best_idx].copy()

        top_idx = np.argsort(off_fits)[-mu:]
        pop_x = off_x[top_idx]
        pop_s = off_s[top_idx]
        fits = off_fits[top_idx]

        best_hist.append(hof_fit)
        mean_hist.append(float(fits.mean()))
        sigma_hist.append(float(pop_s.mean()))
        sigma_w_hist.append(float(pop_s[:, :k].mean()))
        sigma_th_hist.append(float(pop_s[:, k].mean()))

    return {
        "weights": hof_x[:k].copy(),
        "theta": float(hof_x[k]),
        "best_fitness": hof_fit,
        "best_hist": best_hist,
        "mean_hist": mean_hist,
        "sigma_hist": sigma_hist,
        "sigma_w_hist": sigma_w_hist,
        "sigma_th_hist": sigma_th_hist,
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
    print(f"Estagio 2 - EA-WE | (mu, lambda) = ({mu_ea}, {lam_ea}) pura + HoF | n passos sigma | geracoes={gen_ea} | "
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
              f"sigma_w={ea['sigma_w_hist'][g]:.4f} | sigma_theta={ea['sigma_th_hist'][g]:.4f}")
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
