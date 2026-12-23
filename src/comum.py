#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    jaccard_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Filtro univariado |r(X_j, y)| > threshold ajustado estritamente no treino."""

    def __init__(self, threshold=0.70):
        self.threshold = threshold

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        corrs = np.array([
            abs(np.corrcoef(X_arr[:, j], y_arr)[0, 1]) if np.std(X_arr[:, j]) > 0 else 0.0
            for j in range(X_arr.shape[1])
        ])
        corrs = np.nan_to_num(corrs, nan=0.0)
        idx = np.where(corrs > self.threshold)[0]
        if len(idx) == 0:
            idx = np.array([int(np.argmax(corrs))])
        self.selected_idx_ = idx
        self.corrs_ = corrs
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.selected_idx_]


def compute_metrics(y_true, y_pred, y_prob=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    auc = roc_auc_score(y_true, y_prob) if y_prob is not None else roc_auc_score(y_true, y_pred)
    return {
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
        "Recall": recall_score(y_true, y_pred, zero_division=0) * 100.0,
        "Accuracy": accuracy_score(y_true, y_pred) * 100.0,
        "Precision": precision_score(y_true, y_pred, zero_division=0) * 100.0,
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "AUC": float(auc),
        "Jaccard": jaccard_score(y_true, y_pred, zero_division=0) * 100.0,
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
    }


def clinical_objective(y_true, y_pred):
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    return float(0.40 * rec + 0.40 * f1 + 0.20 * mcc)


def tune_threshold_oof(oof_prob, y_true, lo=0.25, hi=0.60):
    """Busca exata 1D em [lo, hi] sobre probabilidades OOF maximizando o objetivo clinico."""
    oof_arr = np.asarray(oof_prob, dtype=float)
    grid = np.linspace(lo, hi, 201)
    in_bounds = oof_arr[(oof_arr >= lo) & (oof_arr <= hi)]
    candidates = np.unique(np.concatenate([grid, in_bounds]))
    best_th = 0.50
    best_score = -np.inf
    for th in candidates:
        pred = (oof_arr >= th).astype(int)
        score = clinical_objective(y_true, pred)
        if score > best_score or (np.isclose(score, best_score) and abs(th - 0.50) < abs(best_th - 0.50)):
            best_score = score
            best_th = float(th)
    return best_th, float(best_score)


def holm_bonferroni(p_values):
    """Ajuste de Holm-Bonferroni para multiplas comparacoes."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        if np.isnan(p[idx]):
            adjusted[idx] = np.nan
            continue
        val = min(1.0, p[idx] * (m - rank))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted


def load_wbcd():
    raw = load_breast_cancer()
    X = pd.DataFrame(raw.data, columns=raw.feature_names)
    y = (1 - raw.target).astype(int)  # 1 = Maligno (212), 0 = Benigno (357)
    return X, y, list(raw.feature_names)


def dividir_treino_teste(X, y, seed=42):
    return train_test_split(X, y, test_size=0.20, stratify=y, random_state=seed)


def get_base_models(seed=42, fast=False):
    n_est = 60 if fast else 150
    mlp_iter = 400 if fast else 1000
    if HAS_XGB:
        xgb_clf = XGBClassifier(
            n_estimators=100 if fast else 300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        )
        xgb_name = "XGBoost"
    else:
        warnings.warn(
            "Pacote 'xgboost' nao encontrado; usando GradientBoostingClassifier como fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        xgb_clf = GradientBoostingClassifier(
            n_estimators=n_est,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            random_state=seed,
        )
        xgb_name = "GradBoost"

    svm_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    svm_clf = CalibratedClassifierCV(
        SVC(C=1.0, kernel="rbf", gamma="scale", random_state=seed),
        method="sigmoid",
        cv=svm_cv,
        ensemble=False,
    )

    return {
        "RF": RandomForestClassifier(
            n_estimators=n_est, max_depth=11, min_samples_split=5,
            min_samples_leaf=2, random_state=seed, n_jobs=1,
        ),
        xgb_name: xgb_clf,
        "AdaBoost": AdaBoostClassifier(
            n_estimators=n_est, learning_rate=0.1, random_state=seed,
        ),
        "DT": DecisionTreeClassifier(
            max_depth=11, min_samples_split=2, min_samples_leaf=4, random_state=seed,
        ),
        "SVM": svm_clf,
        "k-NN": KNeighborsClassifier(n_neighbors=5, weights="distance", p=2),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=mlp_iter, random_state=seed,
        ),
    }


def gerar_oof_e_teste(X_tr, y_tr, X_te, seed=42, fast=False):
    models = get_base_models(seed=seed, fast=fast)
    cv = StratifiedKFold(n_splits=5 if fast else 10, shuffle=True, random_state=seed)
    oof_list, test_list = [], []
    for clf in models.values():
        pipe = make_pipeline(StandardScaler(), clf)
        oof_list.append(cross_val_predict(pipe, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1])
        pipe.fit(X_tr, y_tr)
        test_list.append(pipe.predict_proba(X_te)[:, 1])
    return np.column_stack(oof_list), np.column_stack(test_list), list(models.keys())


def imprimir_metricas(titulo, m):
    print(f"\n{titulo}")
    print(f"  Matriz de confusão: TP={m['TP']}  FP={m['FP']}  TN={m['TN']}  FN={m['FN']}")
    print(
        f"  Recall={m['Recall']:.2f}% | Acurácia={m['Accuracy']:.2f}% | "
        f"Precisão={m['Precision']:.2f}% | F1={m['F1']:.4f} | AUC={m['AUC']:.4f} | "
        f"Jaccard={m['Jaccard']:.2f}% | MCC={m['MCC']:.4f}"
    )
