#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, matthews_corrcoef,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

N_FOLDS_OOF = 10


def metricas(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "Recall (%)": recall_score(y_true, y_pred, zero_division=0) * 100.0,
        "Acurácia (%)": accuracy_score(y_true, y_pred) * 100.0,
        "Precisão (%)": precision_score(y_true, y_pred, zero_division=0) * 100.0,
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "AUC": roc_auc_score(y_true, y_prob),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


def classificadores_base(seed):
    if HAS_XGB:
        xgb = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
            eval_metric="logloss", random_state=seed, n_jobs=1, verbosity=0,
        )
        xgb_nome = "XGBoost"
    else:
        xgb = GradientBoostingClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed,
        )
        xgb_nome = "GradBoost"
    return {
        "RF": RandomForestClassifier(
            n_estimators=150, max_depth=11, min_samples_split=5, min_samples_leaf=2,
            random_state=seed, n_jobs=1,
        ),
        xgb_nome: xgb,
        "AdaBoost": AdaBoostClassifier(n_estimators=150, learning_rate=0.1, random_state=seed),
        "DT": DecisionTreeClassifier(max_depth=11, min_samples_split=2, min_samples_leaf=4, random_state=seed),
        "SVM": SVC(C=1.0, kernel="rbf", gamma="scale", probability=True, random_state=seed),
        "k-NN": KNeighborsClassifier(n_neighbors=5, weights="distance", p=2),
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=seed),
    }


# GA-FS
def ga_selecao_atributos(X_tr, y_tr, pop_size=30, n_gen=40, pc=0.80, lam=0.03, seed=42):
    rng = np.random.default_rng(seed)
    n_features = X_tr.shape[1]
    pm = 1.0 / n_features

    cv_inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    splits = list(cv_inner.split(X_tr, y_tr))
    cache = {}

    def fitness(ind):
        if ind.sum() == 0:  # reparo: ||b||_1 >= 1
            ind[rng.integers(0, n_features)] = 1
        key = ind.tobytes()
        if key in cache:
            return cache[key]
        cols = np.where(ind == 1)[0]
        X_sub = X_tr[:, cols]
        preds = np.zeros_like(y_tr)
        for tr_i, va_i in splits:
            clf = LinearDiscriminantAnalysis()
            clf.fit(X_sub[tr_i], y_tr[tr_i])
            preds[va_i] = clf.predict(X_sub[va_i])
        rec = recall_score(y_tr, preds, zero_division=0)
        f1 = f1_score(y_tr, preds, zero_division=0)
        fit = 0.50 * rec + 0.50 * f1 - lam * (len(cols) / n_features)
        cache[key] = fit
        return fit

    pop = (rng.random((pop_size, n_features)) < 0.5).astype(int)
    fits = np.array([fitness(ind) for ind in pop])
    best_hist = [float(fits.max())]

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
        fits = np.array([fitness(ind) for ind in pop])
        best_hist.append(float(fits.max()))

    best_idx = int(np.argmax(fits))
    return {
        "best_mask": pop[best_idx],
        "best_fitness": float(fits[best_idx]),
        "best_hist": best_hist,
        "evals": len(cache),
    }


# EA-WE
def ea_ensemble_ponderado(oof_mat, y_tr, mu=20, lam_off=100, n_gen=60, alpha_blx=0.5, seed=42):
    rng = np.random.default_rng(seed)
    k = oof_mat.shape[1]
    dim = k + 1
    tau = 1.0 / np.sqrt(dim)
    sigma_min = 0.005

    def reparar(x):
        x[:k] = np.clip(x[:k], 0.0, 1.0)
        if x[:k].sum() < 1e-6:
            x[:k] = 1.0 / k
        x[k] = np.clip(x[k], 0.25, 0.75)
        return x

    def fitness(x):
        w = x[:k] / x[:k].sum()
        pred = (oof_mat @ w >= x[k]).astype(int)
        rec = recall_score(y_tr, pred, zero_division=0)
        f1 = f1_score(y_tr, pred, zero_division=0)
        mcc = matthews_corrcoef(y_tr, pred)
        return 0.40 * rec + 0.40 * f1 + 0.20 * mcc

    pop_x = np.column_stack([rng.random((mu, k)), rng.uniform(0.35, 0.65, size=(mu, 1))])
    pop_s = rng.uniform(0.08, 0.25, size=mu)
    fits = np.array([fitness(x) for x in pop_x])
    best_hist = [float(fits.max())]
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
            cx = reparar(cx + cs * rng.normal(0.0, 1.0, size=dim))

            off_x[j] = cx
            off_s[j] = cs

        off_fits = np.array([fitness(x) for x in off_x])

        best_old = int(np.argmax(fits))
        top_idx = np.argsort(off_fits)[-(mu - 1):]
        pop_x = np.vstack([pop_x[best_old], off_x[top_idx]])
        pop_s = np.concatenate([[pop_s[best_old]], off_s[top_idx]])
        fits = np.concatenate([[fits[best_old]], off_fits[top_idx]])
        best_hist.append(float(fits.max()))
        sigma_hist.append(float(pop_s.mean()))

    best_idx = int(np.argmax(fits))
    best_x = pop_x[best_idx]
    return {
        "weights": best_x[:k] / best_x[:k].sum(),
        "theta": float(best_x[k]),
        "best_fitness": float(fits[best_idx]),
        "best_hist": best_hist,
        "sigma_hist": sigma_hist,
    }


def main():
    parser = argparse.ArgumentParser(description="Proposta com Computacao Evolucionaria: GA-FS + EA-WE (WBCD)")
    parser.add_argument("--seed", type=int, default=1016,
                        help="Semente dos AEs e dos modelos (padrao 1016 = Run 17; Run r = 999 + r)")
    args = parser.parse_args()
    seed = args.seed

    t0 = time.time()
    print("=" * 78)
    print(" CODIGO COM EVOLUCIONARIO - GA-FS (selecao de atributos) + EA-WE (ensemble ponderado)")
    print(f" seed = {seed}  (equivale a Run {seed - 999} de resultados_artigo/gafs_eawe_runs.csv)")
    print("=" * 78)

    raw = load_breast_cancer()
    nomes = list(raw.feature_names)
    X = pd.DataFrame(raw.data, columns=nomes)
    y = (1 - raw.target).astype(int)  # 1 = Maligno, 0 = Benigno
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    print(f"Treino: {len(y_tr)} amostras | Teste: {len(y_te)} amostras "
          f"({int(y_te.sum())} malignos) | Atributos: {X.shape[1]}")

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    print("\n>>> [AE 1] GA-FS: GA binário 30 bits | pop=30 | 40 ger. | torneio k=3 | "
          "uniforme pc=0.80 | bit-flip pm=1/30 | elitismo 2")
    ga = ga_selecao_atributos(X_tr_s, y_tr, pop_size=30, n_gen=40, seed=seed)
    cols = np.where(ga["best_mask"] == 1)[0]
    print(f"    Fitness: ger. 0 = {ga['best_hist'][0]:.4f}  ->  ger. 40 = {ga['best_fitness']:.4f}  "
          f"({ga['evals']} avaliações distintas)")
    print(f"    Atributos clínicos selecionados ({len(cols)} de 30, sem PCA):")
    for i in cols:
        print(f"      [{i:2d}] {nomes[i]}")

    modelos = classificadores_base(seed)
    cv = StratifiedKFold(n_splits=N_FOLDS_OOF, shuffle=True, random_state=seed)
    oof_list, te_list = [], []
    for clf in modelos.values():
        oof_list.append(cross_val_predict(clf, X_tr_s[:, cols], y_tr, cv=cv, method="predict_proba")[:, 1])
        clf.fit(X_tr_s[:, cols], y_tr)
        te_list.append(clf.predict_proba(X_te_s[:, cols])[:, 1])
    oof_mat, te_mat = np.column_stack(oof_list), np.column_stack(te_list)

    print("\n>>> [AE 2] EA-WE: AE real auto-adaptativo <w1..w7, theta, sigma> | (mu, lambda) = (20, 100) + 1 "
          "elitista | 60 ger. | BLX-0.5")
    ea = ea_ensemble_ponderado(oof_mat, y_tr, mu=20, lam_off=100, n_gen=60, seed=seed)
    w, theta = ea["weights"], ea["theta"]
    print(f"    Fitness (OOF): ger. 0 = {ea['best_hist'][0]:.4f}  ->  ger. 60 = {ea['best_fitness']:.4f} | "
          f"sigma médio: {ea['sigma_hist'][0]:.4f} -> {ea['sigma_hist'][-1]:.4f}")
    print("    Pesos aprendidos (normalizados, soma = 1; no pipeline clássico seriam 1/7 = 0.1429):")
    for nome, wi in zip(modelos.keys(), w):
        print(f"      {nome:<9s} w = {wi:.4f}  {'#' * int(round(wi * 50))}")
    print(f"    Limiar aprendido: theta = {theta:.4f}   (pipeline clássico: 0.50 fixo)")

    prob = te_mat @ w
    pred = (prob >= theta).astype(int)
    m = metricas(y_te, pred, prob)
    df = pd.DataFrame([{"Modelo": f"GA-FS + EA-WE (θ={theta:.3f})", **m}])
    print("\nMétricas no conjunto de TESTE:")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n" + "-" * 78)
    print(f" RESUMO GA-FS + EA-WE: Recall={m['Recall (%)']:.2f}% | Acurácia={m['Acurácia (%)']:.2f}% | "
          f"F1={m['F1']:.4f} | MCC={m['MCC']:.4f} | FN={m['FN']} | FP={m['FP']}")
    print("-" * 78)
    print(f"Concluído em {time.time() - t0:.1f}s. Compare com: python codigo_sem_evolucionario.py")


if __name__ == "__main__":
    main()
