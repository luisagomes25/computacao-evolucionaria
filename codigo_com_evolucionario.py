#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
codigo_com_evolucionario.py — Proposta COM Computação Evolucionária (GA-FS + EA-WE)
==================================================================================

>>> ESTE SCRIPT CONTÉM DOIS ALGORITMOS EVOLUCIONÁRIOS (marcados com ##### no código). <<<

Usado como "DEPOIS" na comparação com codigo_sem_evolucionario.py. Mesma base
WBCD, mesma divisão 80/20 estratificada (random_state=42) e mesmos 7
classificadores base (RF, XGBoost, AdaBoost, DT, SVM, k-NN, MLP). O que muda:

  ALGORITMO EVOLUCIONÁRIO 1 — GA-FS  (função ga_selecao_atributos)
    Substitui o "filtro |r| > 0.70 + PCA 95%" do artigo original.
    GA binário de 30 bits | pop = 30 | 40 gerações | torneio k = 3 |
    cruzamento uniforme pc = 0.80 | mutação bit-flip pm = 1/30 | elitismo 2 |
    fitness = 0.5*Recall + 0.5*F1 - 0.03*(n_atributos/30), LDA em CV 5-fold.
    Sem PCA: o modelo usa os atributos clínicos originais.

  ALGORITMO EVOLUCIONÁRIO 2 — EA-WE  (função ea_ensemble_ponderado)
    Substitui o "Voto Majoritário 1/7 / Stacking S-LR com theta = 0.50 fixo".
    AE real auto-adaptativo | cromossomo <w1..w7, theta, sigma> | mu = 20 |
    lambda = 100 | 60 gerações | torneio k = 2 | BLX-alpha = 0.5 |
    mutação log-normal em sigma (tau = 1/sqrt(8)) + gaussiana em x |
    seleção (mu, lambda) + 1 elitista |
    fitness = 0.4*Recall + 0.4*F1 + 0.2*MCC sobre probabilidades OOF (10-fold).

Script AUTOCONTIDO: não depende de src/ nem de experimento_ce_cancer_mama.py.
O código é idêntico ao do experimento completo; a semente S reproduz a execução
"Run (S - 999)" de resultados_artigo/gafs_eawe_runs.csv.

USO
---
    python codigo_com_evolucionario.py               # seed 1016 = Run 17 do experimento
    python codigo_com_evolucionario.py --seed 1000   # seed 1000 = Run 1
"""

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
except ImportError:  # fallback caso o xgboost não esteja instalado
    HAS_XGB = False

N_FOLDS_OOF = 10            # CV estratificada para as probabilidades OOF usadas pelo EA-WE


# ---------------------------------------------------------------------------
# Utilitários (parte NÃO evolucionária, igual ao pipeline clássico)
# ---------------------------------------------------------------------------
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
    """Os mesmos 7 classificadores base de Laghmati et al. (2024)."""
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


# ###########################################################################
# ###########################################################################
# ##                                                                       ##
# ##   ALGORITMO EVOLUCIONÁRIO 1 — GA-FS: Algoritmo Genético Binário       ##
# ##   para Seleção de Atributos (substitui "Corr > 0.7 + PCA 95%")        ##
# ##                                                                       ##
# ###########################################################################
# ###########################################################################
def ga_selecao_atributos(X_tr, y_tr, pop_size=30, n_gen=40, pc=0.80, lam=0.03, seed=42):
    rng = np.random.default_rng(seed)
    n_features = X_tr.shape[1]                # 30 bits (um por atributo clínico)
    pm = 1.0 / n_features                     # mutação bit-flip: pm = 1/30

    cv_inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    splits = list(cv_inner.split(X_tr, y_tr))
    cache = {}

    # --- FUNÇÃO DE FITNESS: 0.5*Recall + 0.5*F1 - 0.03*(n/30), LDA em CV 5-fold ---
    def fitness(ind):
        if ind.sum() == 0:                    # reparo: pelo menos 1 atributo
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

    # --- INICIALIZAÇÃO: população aleatória uniforme, P(bit = 1) = 0.5 ---
    pop = (rng.random((pop_size, n_features)) < 0.5).astype(int)
    fits = np.array([fitness(ind) for ind in pop])
    best_hist = [float(fits.max())]

    # --- LAÇO EVOLUTIVO (critério de parada: n_gen = 40 gerações) ---
    for _ in range(n_gen):
        # SOBREVIVENTES: elitismo — os 2 melhores passam direto
        elite_idx = np.argsort(fits)[-2:]
        new_pop = [pop[i].copy() for i in elite_idx]

        while len(new_pop) < pop_size:
            # SELEÇÃO DE PAIS: torneio k = 3
            t1 = rng.choice(pop_size, size=3, replace=False)
            p1 = pop[t1[np.argmax(fits[t1])]]
            t2 = rng.choice(pop_size, size=3, replace=False)
            p2 = pop[t2[np.argmax(fits[t2])]]

            # CRUZAMENTO: uniforme com pc = 0.80
            if rng.random() < pc:
                mask = rng.random(n_features) < 0.5
                c1 = np.where(mask, p1, p2)
                c2 = np.where(mask, p2, p1)
            else:
                c1, c2 = p1.copy(), p2.copy()

            # MUTAÇÃO: bit-flip com pm = 1/30 por gene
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
# ######################## FIM DO ALGORITMO EVOLUCIONÁRIO 1 ##################


# ###########################################################################
# ###########################################################################
# ##                                                                       ##
# ##   ALGORITMO EVOLUCIONÁRIO 2 — EA-WE: Algoritmo Evolucionário Real     ##
# ##   Auto-adaptativo para Ensemble Ponderado + Limiar theta              ##
# ##   (substitui "MV 1/7 / S-LR com theta = 0.50 fixo")                   ##
# ##                                                                       ##
# ###########################################################################
# ###########################################################################
def ea_ensemble_ponderado(oof_mat, y_tr, mu=20, lam_off=100, n_gen=60, alpha_blx=0.5, seed=42):
    rng = np.random.default_rng(seed)
    k = oof_mat.shape[1]                      # 7 pesos (um por classificador)
    dim = k + 1                               # + 1 gene para o limiar theta
    tau = 1.0 / np.sqrt(dim)                  # tau = 1/sqrt(8)
    sigma_min = 0.005

    def reparar(x):                           # w em [0, 1] e theta em [0.25, 0.75]
        x[:k] = np.clip(x[:k], 0.0, 1.0)
        if x[:k].sum() < 1e-6:
            x[:k] = 1.0 / k
        x[k] = np.clip(x[k], 0.25, 0.75)
        return x

    # --- FUNÇÃO DE FITNESS: 0.4*Recall + 0.4*F1 + 0.2*MCC sobre probabilidades OOF ---
    def fitness(x):
        w = x[:k] / x[:k].sum()
        pred = (oof_mat @ w >= x[k]).astype(int)
        rec = recall_score(y_tr, pred, zero_division=0)
        f1 = f1_score(y_tr, pred, zero_division=0)
        mcc = matthews_corrcoef(y_tr, pred)
        return 0.40 * rec + 0.40 * f1 + 0.20 * mcc

    # --- INICIALIZAÇÃO: cromossomo <w1..w7, theta> + sigma auto-adaptativo ---
    pop_x = np.column_stack([rng.random((mu, k)), rng.uniform(0.35, 0.65, size=(mu, 1))])
    pop_s = rng.uniform(0.08, 0.25, size=mu)
    fits = np.array([fitness(x) for x in pop_x])
    best_hist = [float(fits.max())]
    sigma_hist = [float(pop_s.mean())]

    # --- LAÇO EVOLUTIVO (critério de parada: n_gen = 60 gerações) ---
    for _ in range(n_gen):
        off_x = np.empty((lam_off, dim))
        off_s = np.empty(lam_off)

        for j in range(lam_off):              # gera lambda = 100 filhos
            # SELEÇÃO DE PAIS: torneio k = 2
            i1 = rng.choice(mu, 2, replace=False)
            p1 = i1[np.argmax(fits[i1])]
            i2 = rng.choice(mu, 2, replace=False)
            p2 = i2[np.argmax(fits[i2])]

            # CRUZAMENTO: BLX-alpha (alpha = 0.5) em <w, theta>; média em sigma
            u = rng.random(dim)
            gamma = (1.0 + 2.0 * alpha_blx) * u - alpha_blx
            cx = (1.0 - gamma) * pop_x[p1] + gamma * pop_x[p2]
            cs = 0.5 * (pop_s[p1] + pop_s[p2])

            # MUTAÇÃO AUTO-ADAPTATIVA: log-normal em sigma, depois gaussiana em x
            cs = max(sigma_min, cs * np.exp(tau * rng.normal(0.0, 1.0)))
            cx = reparar(cx + cs * rng.normal(0.0, 1.0, size=dim))

            off_x[j] = cx
            off_s[j] = cs

        off_fits = np.array([fitness(x) for x in off_x])

        # SOBREVIVENTES: (mu, lambda) + 1 elitista -> melhor pai + 19 melhores filhos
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
# ######################## FIM DO ALGORITMO EVOLUCIONÁRIO 2 ##################


# ---------------------------------------------------------------------------
# Pipeline COM Computação Evolucionária
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Proposta COM Computação Evolucionária: GA-FS + EA-WE (WBCD)")
    parser.add_argument("--seed", type=int, default=1016,
                        help="Semente dos AEs e dos modelos (padrão 1016 = Run 17 do experimento; Run r = 999 + r)")
    args = parser.parse_args()
    seed = args.seed

    t0 = time.time()
    print("=" * 78)
    print(" CÓDIGO COM EVOLUCIONÁRIO — GA-FS (seleção de atributos) + EA-WE (ensemble ponderado)")
    print(f" seed = {seed}  (equivale à Run {seed - 999} de resultados_artigo/gafs_eawe_runs.csv)")
    print("=" * 78)

    # Dados e divisão 80/20 estratificada (idêntica ao pipeline clássico)
    raw = load_breast_cancer()
    nomes = list(raw.feature_names)
    X = pd.DataFrame(raw.data, columns=nomes)
    y = (1 - raw.target).astype(int)  # 1 = Maligno, 0 = Benigno
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    print(f"Treino: {len(y_tr)} amostras | Teste: {len(y_te)} amostras "
          f"({int(y_te.sum())} malignos) | Atributos: {X.shape[1]}")

    # Padronização dos 30 atributos (SEM filtro de correlação e SEM PCA)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    # ===== ALGORITMO EVOLUCIONÁRIO 1 — GA-FS =====
    print("\n>>> [AE 1] GA-FS: GA binário 30 bits | pop=30 | 40 ger. | torneio k=3 | "
          "uniforme pc=0.80 | bit-flip pm=1/30 | elitismo 2")
    ga = ga_selecao_atributos(X_tr_s, y_tr, pop_size=30, n_gen=40, seed=seed)
    cols = np.where(ga["best_mask"] == 1)[0]
    print(f"    Fitness: ger. 0 = {ga['best_hist'][0]:.4f}  ->  ger. 40 = {ga['best_fitness']:.4f}  "
          f"({ga['evals']} avaliações distintas)")
    print(f"    Atributos clínicos selecionados ({len(cols)} de 30, sem PCA):")
    for i in cols:
        print(f"      [{i:2d}] {nomes[i]}")

    # 7 classificadores base sobre os atributos escolhidos pelo GA-FS
    modelos = classificadores_base(seed)
    cv = StratifiedKFold(n_splits=N_FOLDS_OOF, shuffle=True, random_state=seed)
    oof_list, te_list = [], []
    for clf in modelos.values():
        oof_list.append(cross_val_predict(clf, X_tr_s[:, cols], y_tr, cv=cv, method="predict_proba")[:, 1])
        clf.fit(X_tr_s[:, cols], y_tr)
        te_list.append(clf.predict_proba(X_te_s[:, cols])[:, 1])
    oof_mat, te_mat = np.column_stack(oof_list), np.column_stack(te_list)

    # ===== ALGORITMO EVOLUCIONÁRIO 2 — EA-WE =====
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

    # Avaliação final no conjunto de teste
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
