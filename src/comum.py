#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import warnings

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, jaccard_score,
    matthews_corrcoef, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


def compute_metrics(y_true, y_pred, y_prob=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    auc = roc_auc_score(y_true, y_prob) if y_prob is not None else roc_auc_score(y_true, y_pred)
    return {
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
        "Recall": recall_score(y_true, y_pred, zero_division=0) * 100.0,
        "Accuracy": accuracy_score(y_true, y_pred) * 100.0,
        "Precision": precision_score(y_true, y_pred, zero_division=0) * 100.0,
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "AUC": auc,
        "Jaccard": jaccard_score(y_true, y_pred, zero_division=0) * 100.0,
        "MCC": matthews_corrcoef(y_true, y_pred),
    }


def load_wbcd():
    raw = load_breast_cancer()
    X = pd.DataFrame(raw.data, columns=raw.feature_names)
    y = (1 - raw.target).astype(int)  # 1 = Maligno, 0 = Benigno
    return X, y, list(raw.feature_names)


def dividir_treino_teste(X, y):
    return train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)


def get_base_models(seed=42, fast=False):
    n_est = 60 if fast else 150
    mlp_iter = 200 if fast else 500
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
        xgb_clf = GradientBoostingClassifier(
            n_estimators=n_est,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            random_state=seed,
        )
        xgb_name = "GradBoost"

    return {
        "RF": RandomForestClassifier(
            n_estimators=n_est, max_depth=11, min_samples_split=5,
            min_samples_leaf=2, random_state=seed, n_jobs=1
        ),
        xgb_name: xgb_clf,
        "AdaBoost": AdaBoostClassifier(
            n_estimators=n_est, learning_rate=0.1, random_state=seed
        ),
        "DT": DecisionTreeClassifier(
            max_depth=11, min_samples_split=2, min_samples_leaf=4, random_state=seed
        ),
        "SVM": SVC(
            C=1.0, kernel="rbf", gamma="scale", probability=True, random_state=seed
        ),
        "k-NN": KNeighborsClassifier(n_neighbors=5, weights="distance", p=2),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=mlp_iter, random_state=seed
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
