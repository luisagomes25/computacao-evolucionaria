#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
codigo_sem_evolucionario.py — Pipeline CLÁSSICO de Laghmati et al. (2024)
=========================================================================

>>> ESTE SCRIPT NÃO CONTÉM NENHUM ALGORITMO EVOLUCIONÁRIO. <<<

Reproduz o sistema CAD de referência na base WBCD (Wisconsin Breast Cancer
Diagnostic), usado como "ANTES" na comparação com codigo_com_evolucionario.py:

  1. Divisão treino/teste 80/20 estratificada (random_state=42);
  2. Filtro de correlação de Pearson: mantém atributos com |r| > 0.70 (só no treino);
  3. Padronização (StandardScaler) + PCA retendo 95% da variância;
  4. 7 classificadores base: RF, XGBoost, AdaBoost, DT, SVM, k-NN e MLP;
  5. Dois ensembles, ambos com LIMIAR FIXO theta = 0.50:
       - MV   : Voto Majoritário, peso fixo 1/7 para cada classificador;
       - S-LR : Stacking com Regressão Logística sobre probabilidades
                out-of-fold (validação cruzada estratificada 10-fold).

Todas as decisões (quais atributos, quantos componentes, como combinar os
modelos e onde fica o limiar) são FIXAS / definidas manualmente — não há
população, fitness, seleção, cruzamento nem mutação.

Script AUTOCONTIDO: não depende de src/ nem de experimento_ce_cancer_mama.py.

USO
---
    python codigo_sem_evolucionario.py
"""

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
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

SEED = 42
LIMIAR_FIXO = 0.50          # theta fixo do artigo original
CORR_MIN = 0.70             # filtro |r| > 0.70
PCA_VARIANCIA = 0.95        # PCA retendo 95% da variância
N_FOLDS = 10                # CV estratificada para as probabilidades OOF do stacking


# ---------------------------------------------------------------------------
# Utilitários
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


def classificadores_base(seed=SEED):
    """Os 7 classificadores base de Laghmati et al. (2024)."""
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


# ---------------------------------------------------------------------------
# Pipeline clássico (SEM Computação Evolucionária)
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    print("=" * 78)
    print(" CÓDIGO SEM EVOLUCIONÁRIO — Pipeline clássico de Laghmati et al. (2024)")
    print(" Corr |r| > 0.70  ->  PCA 95%  ->  7 classificadores  ->  MV / S-LR (theta = 0.50)")
    print("=" * 78)

    # 1) Dados e divisão 80/20 estratificada
    raw = load_breast_cancer()
    X = pd.DataFrame(raw.data, columns=raw.feature_names)
    y = (1 - raw.target).astype(int)  # 1 = Maligno, 0 = Benigno
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    print(f"Treino: {len(y_tr)} amostras | Teste: {len(y_te)} amostras "
          f"({int(y_te.sum())} malignos) | Atributos: {X.shape[1]}")

    # 2) Filtro de correlação |r| > 0.70 (decisão FIXA, univariada)
    corr = X_tr.apply(lambda col: abs(np.corrcoef(col, y_tr)[0, 1]))
    atributos = corr[corr > CORR_MIN].index.tolist()
    print(f"\n[Filtro de correlação] {len(atributos)} atributos com |r| > {CORR_MIN}:")
    for a in atributos:
        print(f"  - {a:<22s} |r| = {corr[a]:.3f}")

    # 3) Padronização + PCA 95%
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr[atributos])
    X_te_s = scaler.transform(X_te[atributos])
    pca = PCA(n_components=PCA_VARIANCIA, random_state=SEED)
    X_tr_p = pca.fit_transform(X_tr_s)
    X_te_p = pca.transform(X_te_s)
    print(f"[PCA] {X_tr_p.shape[1]} componentes principais retêm "
          f"{pca.explained_variance_ratio_.sum() * 100:.2f}% da variância")

    # 4) 7 classificadores base (probabilidades OOF para o stacking)
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    modelos = classificadores_base()
    oof, prob_te, pred_te, linhas = {}, {}, {}, []
    for nome, clf in modelos.items():
        oof[nome] = cross_val_predict(clf, X_tr_p, y_tr, cv=cv, method="predict_proba")[:, 1]
        clf.fit(X_tr_p, y_tr)
        prob_te[nome] = clf.predict_proba(X_te_p)[:, 1]
        pred_te[nome] = (prob_te[nome] >= LIMIAR_FIXO).astype(int)
        linhas.append({"Modelo": nome, **metricas(y_te, pred_te[nome], prob_te[nome])})

    # 5a) Voto Majoritário: peso fixo 1/7 por classificador, limiar 0.50
    mv_pred = (np.mean(list(pred_te.values()), axis=0) >= LIMIAR_FIXO).astype(int)
    mv_prob = np.mean(list(prob_te.values()), axis=0)
    linhas.append({"Modelo": "MV (1/7, θ=0.50)", **metricas(y_te, mv_pred, mv_prob)})

    # 5b) Stacking com Regressão Logística, limiar 0.50
    meta_tr = np.column_stack([oof[k] for k in modelos])
    meta_te = np.column_stack([prob_te[k] for k in modelos])
    slr = LogisticRegression(random_state=SEED, max_iter=500).fit(meta_tr, y_tr)
    slr_prob = slr.predict_proba(meta_te)[:, 1]
    slr_pred = (slr_prob >= LIMIAR_FIXO).astype(int)
    linhas.append({"Modelo": "S-LR (θ=0.50)", **metricas(y_te, slr_pred, slr_prob)})

    df = pd.DataFrame(linhas)
    print("\nMétricas no conjunto de TESTE (limiar fixo theta = 0.50):")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    s = df.iloc[-1]
    print("\n" + "-" * 78)
    print(f" RESUMO S-LR (ensemble de referência do artigo): Recall={s['Recall (%)']:.2f}% | "
          f"Acurácia={s['Acurácia (%)']:.2f}% | F1={s['F1']:.4f} | MCC={s['MCC']:.4f} | "
          f"FN={s['FN']} | FP={s['FP']}")
    print("-" * 78)
    print(f"Concluído em {time.time() - t0:.1f}s. Compare com: python codigo_com_evolucionario.py")


if __name__ == "__main__":
    main()
