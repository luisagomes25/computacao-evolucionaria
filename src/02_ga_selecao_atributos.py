#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import time

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from comum import dividir_treino_teste, load_wbcd


# GA-FS (padronizacao estritamente dentro de cada fold da CV interna)
def run_ga_fs(X_tr, y_tr, pop_size=30, n_gen=40, pc=0.80, lam=0.03, seed=42):
    rng = np.random.default_rng(seed)
    X_arr = np.asarray(X_tr, dtype=float)
    n_features = X_arr.shape[1]
    pm = 1.0 / n_features

    cv_inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds_scaled = []
    for tr_i, va_i in cv_inner.split(X_arr, y_tr):
        sc = StandardScaler()
        folds_scaled.append((sc.fit_transform(X_arr[tr_i]), sc.transform(X_arr[va_i]), y_tr[tr_i], va_i))
    cache = {}

    def evaluate(ind):
        if ind.sum() == 0:  # reparo: ||b||_1 >= 1
            ind[rng.integers(0, n_features)] = 1
        key = ind.tobytes()
        if key in cache:
            return cache[key]
        cols = np.where(ind == 1)[0]
        preds = np.zeros_like(y_tr)
        for X_f_tr, X_f_va, y_f_tr, va_i in folds_scaled:
            clf = LinearDiscriminantAnalysis()
            clf.fit(X_f_tr[:, cols], y_f_tr)
            preds[va_i] = clf.predict(X_f_va[:, cols])
        rec = recall_score(y_tr, preds, zero_division=0)
        f1 = f1_score(y_tr, preds, zero_division=0)
        fit = 0.50 * rec + 0.50 * f1 - lam * (len(cols) / n_features)
        cache[key] = fit
        return fit

    def genotypic_diversity(pop_arr):
        unique_cnt = len({row.tobytes() for row in pop_arr})
        p1 = pop_arr.mean(axis=0)
        p1 = np.clip(p1, 1e-12, 1.0 - 1e-12)
        entropy = float(np.mean(-(p1 * np.log2(p1) + (1 - p1) * np.log2(1 - p1))))
        return unique_cnt, entropy

    pop = (rng.random((pop_size, n_features)) < 0.5).astype(int)
    fits = np.array([evaluate(ind) for ind in pop])

    best_hist = [float(fits.max())]
    mean_hist = [float(fits.mean())]
    u0, e0 = genotypic_diversity(pop)
    unique_hist = [u0]
    entropy_hist = [e0]

    for _ in range(n_gen):
        elite_idx = np.argsort(fits)[-2:]
        new_pop = [pop[i].copy() for i in elite_idx]

        while len(new_pop) < pop_size:
            t1 = rng.choice(pop_size, size=3, replace=False)
            p1 = pop[t1[np.argmax(fits[t1])]]
            t2 = rng.choice(pop_size, size=3, replace=False)
            p2 = pop[t2[np.argmax(fits[t2])]]

            if rng.random() < pc:
                mask = rng.random(n_features) < 0.5
                c1 = np.where(mask, p1, p2)
                c2 = np.where(mask, p2, p1)
            else:
                c1, c2 = p1.copy(), p2.copy()

            c1 = np.where(rng.random(n_features) < pm, 1 - c1, c1)
            c2 = np.where(rng.random(n_features) < pm, 1 - c2, c2)

            new_pop.append(c1)
            if len(new_pop) < pop_size:
                new_pop.append(c2)

        pop = np.array(new_pop)
        fits = np.array([evaluate(ind) for ind in pop])

        best_hist.append(float(fits.max()))
        mean_hist.append(float(fits.mean()))
        u_g, e_g = genotypic_diversity(pop)
        unique_hist.append(u_g)
        entropy_hist.append(e_g)

    best_idx = int(np.argmax(fits))
    return {
        "best_mask": pop[best_idx],
        "best_fitness": float(fits[best_idx]),
        "best_hist": best_hist,
        "mean_hist": mean_hist,
        "unique_hist": unique_hist,
        "entropy_hist": entropy_hist,
        "evals": len(cache),
    }


def preparar_dados():
    X, y, feature_names = load_wbcd()
    X_train, X_test, y_train, y_test = dividir_treino_teste(X, y)
    return X_train.to_numpy(dtype=float), X_test.to_numpy(dtype=float), y_train, y_test, feature_names


def main():
    parser = argparse.ArgumentParser(description="Estagio 1 - GA-FS: selecao de atributos binaria")
    parser.add_argument("--seed", type=int, default=1000, help="Semente (1000 + r, r = 0..29)")
    parser.add_argument("--fast", action="store_true", help="Modo rapido (pop=20, 20 geracoes)")
    args = parser.parse_args()

    pop_ga = 20 if args.fast else 30
    gen_ga = 20 if args.fast else 40

    t0 = time.time()
    print("=" * 72)
    print(f"Estagio 1 - GA-FS | pop={pop_ga} | geracoes={gen_ga} | torneio k=3 | "
          f"pc=0.80 | pm=1/30 | elitismo=2 | seed={args.seed}")
    print("=" * 72)

    X_tr, _, y_tr, _, feature_names = preparar_dados()
    res = run_ga_fs(X_tr, y_tr, pop_size=pop_ga, n_gen=gen_ga, seed=args.seed)

    print("\nEvolução da melhor fitness (a cada 5 gerações):")
    for g in range(0, len(res["best_hist"]), 5):
        print(f"  Geração {g:2d}: melhor={res['best_hist'][g]:.4f} | média={res['mean_hist'][g]:.4f} | "
              f"entropia={res['entropy_hist'][g]:.3f} bits")

    mask = res["best_mask"]
    cols = np.where(mask == 1)[0]
    print(f"\nMelhor fitness: {res['best_fitness']:.4f}")
    print(f"Cromossomo    : {''.join(map(str, mask))}")
    print(f"Avaliações distintas de fitness (cache): {res['evals']}")
    print(f"\nAtributos clínicos selecionados ({len(cols)} de {len(feature_names)}):")
    for i in cols:
        print(f"  [{i:2d}] {feature_names[i]}")
    print(f"\nConcluído em {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
