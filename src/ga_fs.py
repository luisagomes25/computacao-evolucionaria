#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


def _make_wrapper(wrapper_name, seed):
    if wrapper_name == "lda":
        return LinearDiscriminantAnalysis()
    if wrapper_name == "logreg":
        return LogisticRegression(max_iter=300, random_state=seed)
    raise ValueError(f"Wrapper desconhecido para GA-FS: {wrapper_name}")


def run_ga_fs(X_tr_raw, y_tr, pop_size=30, n_gen=40, pc=0.80, lam=0.03, wrapper="lda", seed=42):
    """Estagio 1 (GA-FS): GA binario com padronizacao estritamente dentro de cada fold da CV interna."""
    rng = np.random.default_rng(seed)
    X_arr = np.asarray(X_tr_raw, dtype=float)
    y_arr = np.asarray(y_tr, dtype=int)
    n_features = X_arr.shape[1]
    pm = 1.0 / n_features

    cv_inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    # StandardScaler opera independentemente por coluna; pre-escalar por fold equivale a ajustar dentro do fold
    folds_scaled = []
    for tr_i, va_i in cv_inner.split(X_arr, y_arr):
        sc = StandardScaler()
        folds_scaled.append((sc.fit_transform(X_arr[tr_i]), sc.transform(X_arr[va_i]), y_arr[tr_i], va_i))

    cache = {}

    def evaluate(ind):
        if ind.sum() == 0:  # reparo: ||b||_1 >= 1
            ind[rng.integers(0, n_features)] = 1
        key = ind.tobytes()
        if key in cache:
            return cache[key]
        cols = np.where(ind == 1)[0]
        preds = np.zeros_like(y_arr)
        for X_f_tr, X_f_va, y_f_tr, va_i in folds_scaled:
            clf = _make_wrapper(wrapper, seed)
            clf.fit(X_f_tr[:, cols], y_f_tr)
            preds[va_i] = clf.predict(X_f_va[:, cols])
        rec = recall_score(y_arr, preds, zero_division=0)
        f1 = f1_score(y_arr, preds, zero_division=0)
        fit = 0.50 * rec + 0.50 * f1 - lam * (len(cols) / n_features)
        cache[key] = float(fit)
        return float(fit)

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
            idx1 = int(t1[np.argmax(fits[t1])])
            # Garante pais distintos (idx2 != idx1) evitando clones triviais no crossover
            others = np.delete(np.arange(pop_size), idx1)
            t2 = rng.choice(others, size=min(3, len(others)), replace=False)
            idx2 = int(t2[np.argmax(fits[t2])])
            p1, p2 = pop[idx1], pop[idx2]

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
        "best_mask": pop[best_idx].copy(),
        "best_fitness": float(fits[best_idx]),
        "best_hist": best_hist,
        "mean_hist": mean_hist,
        "unique_hist": unique_hist,
        "entropy_hist": entropy_hist,
        "evals": len(cache),
    }
