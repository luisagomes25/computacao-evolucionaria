#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experimento Completo: Sistema CAD Evolucionário para Predição de Câncer de Mama
Reescrita evolucionária baseada em Laghmati et al. (2024) usando:
  - Estágio 1 (GA-FS): Algoritmo Genético Binário para Seleção de Atributos (sem PCA)
  - Estágio 2 (EA-WE): Algoritmo Evolucionário Real Auto-adaptativo para Ensemble Ponderado + Limiar
"""

import argparse
import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import wilcoxon
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, matthews_corrcoef, jaccard_score, confusion_matrix, roc_curve
)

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
    y = (1 - raw.target).astype(int)  # 1 = Maligno (212), 0 = Benigno (357)
    return X, y, list(raw.feature_names)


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


def run_baseline(X_train, X_test, y_train, y_test, seed=42, fast=False):
    corr = X_train.apply(lambda col: abs(np.corrcoef(col, y_train)[0, 1]))
    selected_feats = corr[corr > 0.70].index.tolist()

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train[selected_feats])
    X_te_s = scaler.transform(X_test[selected_feats])

    pca = PCA(n_components=0.95, random_state=seed)
    X_tr_pca = pca.fit_transform(X_tr_s)
    X_te_pca = pca.transform(X_te_s)

    n_splits = 5 if fast else 10
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    models = get_base_models(seed=seed, fast=fast)

    oof_probs, test_probs, test_preds = {}, {}, {}
    rows = []

    for name, clf in models.items():
        oof_p = cross_val_predict(clf, X_tr_pca, y_train, cv=cv, method="predict_proba")[:, 1]
        clf.fit(X_tr_pca, y_train)
        te_p = clf.predict_proba(X_te_pca)[:, 1]
        pr = (te_p >= 0.5).astype(int)

        oof_probs[name] = oof_p
        test_probs[name] = te_p
        test_preds[name] = pr

        m = compute_metrics(y_test, pr, te_p)
        m["Model"] = name
        rows.append(m)

    mv_pred = (np.mean(list(test_preds.values()), axis=0) >= 0.5).astype(int)
    mv_prob = np.mean(list(test_probs.values()), axis=0)
    m_mv = compute_metrics(y_test, mv_pred, mv_prob)
    m_mv["Model"] = "MV (Baseline)"
    rows.append(m_mv)

    meta_tr = np.column_stack([oof_probs[k] for k in models])
    meta_te = np.column_stack([test_probs[k] for k in models])
    slr = LogisticRegression(random_state=seed, max_iter=500).fit(meta_tr, y_train)
    slr_prob = slr.predict_proba(meta_te)[:, 1]
    slr_pred = (slr_prob >= 0.5).astype(int)
    m_slr = compute_metrics(y_test, slr_pred, slr_prob)
    m_slr["Model"] = "S-LR (Baseline)"
    rows.append(m_slr)

    return {
        "df": pd.DataFrame(rows),
        "selected_feats": selected_feats,
        "n_pca": X_tr_pca.shape[1],
        "slr_prob": slr_prob,
        "slr_pred": slr_pred,
        "mv_prob": mv_prob,
        "mv_pred": mv_pred,
        "test_probs": test_probs,
    }


def run_ga_fs(X_tr, y_tr, pop_size=30, n_gen=40, pc=0.80, lam=0.03, seed=42):
    rng = np.random.default_rng(seed)
    n_features = X_tr.shape[1]
    pm = 1.0 / n_features

    cv_inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    splits = list(cv_inner.split(X_tr, y_tr))
    cache = {}

    def evaluate(ind):
        if ind.sum() == 0:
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


def save_fig(fig, out_dir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, f"{name}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_plots_and_latex(
    out_dir, baseline_res, df_gafs_mv, df_gafs_slr, df_proposed,
    ga_best_curves, ga_mean_curves, ga_ent_curves,
    ea_best_curves, ea_sigma_curves,
    feat_freq, feature_names, base_feats,
    all_weights, model_names,
    best_run_data, y_test
):
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 150,
    })

    # Gráfico 1: Convergência GA-FS + Entropia
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    gens_ga = np.arange(len(ga_best_curves[0]))
    mb = np.mean(ga_best_curves, axis=0)
    sb = np.std(ga_best_curves, axis=0)
    mm = np.mean(ga_mean_curves, axis=0)
    ax1.plot(gens_ga, mb, color="#1b5e20", lw=2, label="Melhor Fitness (média)")
    ax1.fill_between(gens_ga, mb - sb, mb + sb, color="#1b5e20", alpha=0.18)
    ax1.plot(gens_ga, mm, color="#546e7a", lw=1.6, ls="--", label="Fitness Médio da População")
    ax1.set_title("Convergência do GA-FS (Estágio 1)")
    ax1.set_xlabel("Geração")
    ax1.set_ylabel("Fitness")
    ax1.grid(alpha=0.25)
    ax1.legend()

    me = np.mean(ga_ent_curves, axis=0)
    se = np.std(ga_ent_curves, axis=0)
    ax2.plot(gens_ga, me, color="#0d47a1", lw=2, label="Entropia Genotípica Média")
    ax2.fill_between(gens_ga, me - se, me + se, color="#0d47a1", alpha=0.18)
    ax2.set_title("Diversidade Genotípica no GA-FS")
    ax2.set_xlabel("Geração")
    ax2.set_ylabel("Entropia de Shannon (bits)")
    ax2.grid(alpha=0.25)
    ax2.legend()
    save_fig(fig, out_dir, "fig_convergencia_gafs")

    # Gráfico 2: Convergência EA-WE + Auto-adaptação de sigma
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    gens_ea = np.arange(len(ea_best_curves[0]))
    eb = np.mean(ea_best_curves, axis=0)
    es = np.std(ea_best_curves, axis=0)
    ax1.plot(gens_ea, eb, color="#1b5e20", lw=2, label="Melhor Fitness (média)")
    ax1.fill_between(gens_ea, eb - es, eb + es, color="#1b5e20", alpha=0.18)
    ax1.set_title("Convergência do EA-WE (Estágio 2)")
    ax1.set_xlabel("Geração")
    ax1.set_ylabel("Fitness (0.4 Recall + 0.4 F1 + 0.2 MCC)")
    ax1.grid(alpha=0.25)
    ax1.legend()

    ms = np.mean(ea_sigma_curves, axis=0)
    ss = np.std(ea_sigma_curves, axis=0)
    ax2.plot(gens_ea, ms, color="#b71c1c", lw=2, label=r"Passo $\sigma$ médio")
    ax2.fill_between(gens_ea, np.maximum(0, ms - ss), ms + ss, color="#b71c1c", alpha=0.18)
    ax2.set_title(r"Auto-adaptação do Tamanho do Passo ($\sigma$)")
    ax2.set_xlabel("Geração")
    ax2.set_ylabel(r"Valor de $\sigma$")
    ax2.grid(alpha=0.25)
    ax2.legend()
    save_fig(fig, out_dir, "fig_convergencia_eawe_sigma")

    # Gráfico 3: Frequência de Seleção de Atributos Clínicos
    n_runs = len(df_proposed)
    pct_freq = (feat_freq / n_runs) * 100.0
    top_idx = np.argsort(-pct_freq)[:12]
    names_top = [feature_names[i] for i in top_idx][::-1]
    vals_top = [pct_freq[i] for i in top_idx][::-1]
    colors_top = ["#1b5e20" if n in base_feats else "#1565c0" for n in names_top]

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.barh(names_top, vals_top, color=colors_top, alpha=0.85)
    ax.set_xlabel("Frequência de Seleção nas Execuções (%)")
    ax.set_title("Top 12 Atributos Clínicos Selecionados pelo GA-FS")
    ax.set_xlim(0, 108)
    for i, v in enumerate(vals_top):
        ax.text(v + 1.5, i, f"{v:.1f}%", va="center", fontsize=8.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color="#1b5e20", label="Também selecionado por Corr > 0.7"),
        Patch(color="#1565c0", label="Descoberto apenas pelo GA-FS"),
    ], loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    save_fig(fig, out_dir, "fig_atributos_frequencia")

    # Gráfico 4: Pesos Aprendidos pelo EA-WE
    w_mean = np.mean(all_weights, axis=0)
    w_std = np.std(all_weights, axis=0)
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    x_pos = np.arange(len(model_names))
    ax.bar(x_pos, w_mean, yerr=w_std, capsize=4, color="#2e7d32", alpha=0.85)
    ax.axhline(1.0 / len(model_names), color="#c62828", ls="--", lw=1.4, label="Peso Uniforme (1/7)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(model_names)
    ax.set_ylabel("Peso Normalizado no Ensemble")
    ax.set_title("Pesos Médios Aprendidos pelo EA-WE (± Desvio-Padrão)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    save_fig(fig, out_dir, "fig_pesos_ensemble")

    # Gráfico 5: Matrizes de Confusão
    cm_base = confusion_matrix(y_test, baseline_res["slr_pred"])
    cm_prop = confusion_matrix(y_test, best_run_data["ens_pred"])
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    for ax, cm, title in [
        (axes[0], cm_base, "Baseline S-LR (Corr>0.7 + PCA)"),
        (axes[1], cm_prop, "Proposta GA-FS + EA-WE (Melhor)"),
    ]:
        ax.imshow(cm, cmap="Blues")
        ax.set_title(title)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Benigno (0)", "Maligno (1)"])
        ax.set_yticklabels(["Benigno (0)", "Maligno (1)"])
        ax.set_xlabel("Predito"); ax.set_ylabel("Real")
        labels = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, f"{labels[i][j]}\n{cm[i, j]}", ha="center", va="center", color=color, fontweight="bold")
    save_fig(fig, out_dir, "fig_matriz_confusao_comparacao")

    # Gráfico 6: Curvas ROC
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    fpr_b, tpr_b, _ = roc_curve(y_test, baseline_res["slr_prob"])
    auc_b = roc_auc_score(y_test, baseline_res["slr_prob"])
    ax.plot(fpr_b, tpr_b, lw=2, ls="--", color="#546e7a", label=f"Baseline S-LR (AUC = {auc_b:.4f})")

    fpr_p, tpr_p, _ = roc_curve(y_test, best_run_data["ens_prob"])
    auc_p = roc_auc_score(y_test, best_run_data["ens_prob"])
    ax.plot(fpr_p, tpr_p, lw=2.3, color="#1b5e20", label=f"Proposta GA-FS + EA-WE (AUC = {auc_p:.4f})")

    for mname in ["RF", "SVM", "MLP"]:
        if mname in best_run_data["base_probs"]:
            f_m, t_m, _ = roc_curve(y_test, best_run_data["base_probs"][mname])
            a_m = roc_auc_score(y_test, best_run_data["base_probs"][mname])
            ax.plot(f_m, t_m, lw=1.2, alpha=0.75, label=f"GA-FS + {mname} (AUC = {a_m:.4f})")

    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set_xlabel("Taxa de Falsos Positivos (1 - Especificidade)")
    ax.set_ylabel("Taxa de Verdadeiros Positivos (Recall)")
    ax.set_title("Curvas ROC no Conjunto de Teste (WBCD)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    save_fig(fig, out_dir, "fig_curvas_roc")

    # Gráfico 7: Boxplot Comparativo
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8))
    for ax, metric, ylabel in [
        (axes[0], "Recall", "Recall (%)"),
        (axes[1], "Accuracy", "Acurácia (%)"),
        (axes[2], "MCC", "MCC"),
    ]:
        b_val = float(baseline_res["df"].loc[baseline_res["df"]["Model"] == "S-LR (Baseline)", metric].values[0])
        ax.boxplot(
            [df_gafs_mv[metric], df_gafs_slr[metric], df_proposed[metric]],
            tick_labels=["GA-FS\n+ MV", "GA-FS\n+ S-LR", "GA-FS\n+ EA-WE"],
            patch_artist=True,
            boxprops=dict(facecolor="#c8e6c9", color="#1b5e20"),
            medianprops=dict(color="#b71c1c", lw=2),
        )
        ax.axhline(b_val, color="#0d47a1", ls="--", lw=1.4, label=f"Baseline S-LR ({b_val:.2f})")
        ax.set_ylabel(ylabel)
        ax.set_title(metric)
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    save_fig(fig, out_dir, "fig_boxplot_metricas")

    # Tabelas em LaTeX
    def fmt_row(label, df_m, is_single=False):
        if is_single:
            return (
                f"{label} & {df_m['Recall']:.2f} & {df_m['Accuracy']:.2f} & "
                f"{df_m['Precision']:.2f} & {df_m['F1']:.4f} & {df_m['AUC']:.4f} & "
                f"{df_m['Jaccard']:.2f} & {df_m['MCC']:.4f} \\\\"
            )
        return (
            f"{label} & "
            f"{df_m['Recall'].mean():.2f} $\\pm$ {df_m['Recall'].std():.2f} & "
            f"{df_m['Accuracy'].mean():.2f} $\\pm$ {df_m['Accuracy'].std():.2f} & "
            f"{df_m['Precision'].mean():.2f} $\\pm$ {df_m['Precision'].std():.2f} & "
            f"{df_m['F1'].mean():.4f} $\\pm$ {df_m['F1'].std():.4f} & "
            f"{df_m['AUC'].mean():.4f} $\\pm$ {df_m['AUC'].std():.4f} & "
            f"{df_m['Jaccard'].mean():.2f} $\\pm$ {df_m['Jaccard'].std():.2f} & "
            f"{df_m['MCC'].mean():.4f} $\\pm$ {df_m['MCC'].std():.4f} \\\\"
        )

    row_mv_b = baseline_res["df"].loc[baseline_res["df"]["Model"] == "MV (Baseline)"].iloc[0]
    row_slr_b = baseline_res["df"].loc[baseline_res["df"]["Model"] == "S-LR (Baseline)"].iloc[0]

    tex_comp = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Comparação de desempenho no conjunto de teste da base WBCD (média $\pm$ desvio-padrão nas execuções independentes).}",
        r"\label{tab:comparacao_resultados}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Abordagem} & \textbf{Recall (\%)} & \textbf{Acurácia (\%)} & \textbf{Precisão (\%)} & \textbf{F1-Score} & \textbf{AUC} & \textbf{Jaccard (\%)} & \textbf{MCC} \\",
        r"\midrule",
        fmt_row("Baseline MV (Corr>0.7 + PCA)", row_mv_b, is_single=True),
        fmt_row("Baseline S-LR (Corr>0.7 + PCA)", row_slr_b, is_single=True),
        r"\midrule",
        fmt_row("GA-FS + MV", df_gafs_mv),
        fmt_row("GA-FS + S-LR", df_gafs_slr),
        fmt_row(r"\textbf{GA-FS + EA-WE (Proposta)}", df_proposed),
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]
    with open(os.path.join(out_dir, "tabela_comparativa.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex_comp))

    tex_w = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Pesos normalizados aprendidos pelo algoritmo evolucionário auto-adaptativo (EA-WE).}",
        r"\label{tab:pesos_ensemble}",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"\textbf{Classificador Base} & \textbf{Peso Médio} & \textbf{Desvio-Padrão} \\",
        r"\midrule",
    ]
    for mn, wm, ws in zip(model_names, w_mean, w_std):
        tex_w.append(f"{mn} & {wm:.4f} & {ws:.4f} \\\\")
    tex_w += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(out_dir, "tabela_pesos_ensemble.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex_w))


def main():
    parser = argparse.ArgumentParser(description="Experimento CE - Câncer de Mama (WBCD)")
    parser.add_argument("--runs", type=int, default=30, help="Número de execuções independentes (padrão: 30)")
    parser.add_argument("--fast", action="store_true", help="Modo rápido para teste de validação")
    parser.add_argument("--out", type=str, default="resultados_artigo", help="Pasta de saída")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    print("=" * 72)
    print(f"Experimento CAD Evolucionário | Execuções: {args.runs} | XGBoost: {HAS_XGB}")
    print("=" * 72)

    X, y, feature_names = load_wbcd()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    print("\n[1/3] Executando Baseline (Laghmati et al., 2024: Corr>0.7 + PCA)...")
    baseline_res = run_baseline(X_train, X_test, y_train, y_test, seed=42, fast=args.fast)
    baseline_res["df"].to_csv(os.path.join(args.out, "baseline_resultados.csv"), index=False)
    print(f"  Atributos Corr>0.7: {len(baseline_res['selected_feats'])} | Componentes PCA (95%): {baseline_res['n_pca']}")
    print(baseline_res["df"][["Model", "Recall", "Accuracy", "Precision", "F1", "AUC", "MCC"]].to_string(index=False, float_format="%.4f"))

    print(f"\n[2/3] Executando Proposta GA-FS + EA-WE ({args.runs} execuções independentes)...")
    scaler_full = StandardScaler()
    X_tr_scaled = scaler_full.fit_transform(X_train)
    X_te_scaled = scaler_full.transform(X_test)
    n_features = X_tr_scaled.shape[1]

    pop_ga = 20 if args.fast else 30
    gen_ga = 20 if args.fast else 40
    mu_ea = 15 if args.fast else 20
    lam_ea = 60 if args.fast else 100
    gen_ea = 30 if args.fast else 60
    n_splits_oof = 5 if args.fast else 10

    rows_mv, rows_slr, rows_prop = [], [], []
    ga_best_curves, ga_mean_curves, ga_ent_curves = [], [], []
    ea_best_curves, ea_sigma_curves = [], []
    feat_freq = np.zeros(n_features, dtype=int)
    all_weights, all_thetas = [], []
    model_names = None
    best_overall_mcc = -1.0
    best_run_data = None

    for r in range(args.runs):
        seed = 1000 + r
        t_r = time.time()

        ga_res = run_ga_fs(X_tr_scaled, y_train, pop_size=pop_ga, n_gen=gen_ga, seed=seed)
        mask = ga_res["best_mask"]
        cols = np.where(mask == 1)[0]
        feat_freq += mask

        ga_best_curves.append(ga_res["best_hist"])
        ga_mean_curves.append(ga_res["mean_hist"])
        ga_ent_curves.append(ga_res["entropy_hist"])

        models = get_base_models(seed=seed, fast=args.fast)
        model_names = list(models.keys())
        cv = StratifiedKFold(n_splits=n_splits_oof, shuffle=True, random_state=seed)

        oof_list, test_list, pred_list = [], [], []
        base_probs_dict = {}
        for mname, clf in models.items():
            oof_p = cross_val_predict(clf, X_tr_scaled[:, cols], y_train, cv=cv, method="predict_proba")[:, 1]
            clf.fit(X_tr_scaled[:, cols], y_train)
            te_p = clf.predict_proba(X_te_scaled[:, cols])[:, 1]
            oof_list.append(oof_p)
            test_list.append(te_p)
            pred_list.append((te_p >= 0.5).astype(int))
            base_probs_dict[mname] = te_p

        oof_mat = np.column_stack(oof_list)
        test_mat = np.column_stack(test_list)

        mv_prob = test_mat.mean(axis=1)
        mv_pred = (np.mean(pred_list, axis=0) >= 0.5).astype(int)
        m_mv = compute_metrics(y_test, mv_pred, mv_prob)
        m_mv.update({"Run": r + 1, "n_feats": len(cols)})
        rows_mv.append(m_mv)

        slr = LogisticRegression(random_state=seed, max_iter=500).fit(oof_mat, y_train)
        slr_prob = slr.predict_proba(test_mat)[:, 1]
        slr_pred = (slr_prob >= 0.5).astype(int)
        m_slr = compute_metrics(y_test, slr_pred, slr_prob)
        m_slr.update({"Run": r + 1, "n_feats": len(cols)})
        rows_slr.append(m_slr)

        ea_res = run_ea_we(oof_mat, y_train, mu=mu_ea, lam_off=lam_ea, n_gen=gen_ea, seed=seed)
        w, theta = ea_res["weights"], ea_res["theta"]
        all_weights.append(w)
        all_thetas.append(theta)
        ea_best_curves.append(ea_res["best_hist"])
        ea_sigma_curves.append(ea_res["sigma_hist"])

        ens_prob = test_mat @ w
        ens_pred = (ens_prob >= theta).astype(int)
        m_prop = compute_metrics(y_test, ens_pred, ens_prob)
        m_prop.update({"Run": r + 1, "n_feats": len(cols), "Theta": theta, "GA_evals": ga_res["evals"]})
        rows_prop.append(m_prop)

        if m_prop["MCC"] > best_overall_mcc:
            best_overall_mcc = m_prop["MCC"]
            best_run_data = {
                "ens_prob": ens_prob,
                "ens_pred": ens_pred,
                "base_probs": base_probs_dict,
                "cols": cols,
                "weights": w,
                "theta": theta,
            }

        print(
            f"  Run {r+1:02d}/{args.runs} ({time.time()-t_r:4.1f}s) | "
            f"Feats={len(cols):2d} | Recall={m_prop['Recall']:6.2f}% | "
            f"Acc={m_prop['Accuracy']:6.2f}% | F1={m_prop['F1']:.4f} | "
            f"MCC={m_prop['MCC']:.4f} | Theta={theta:.3f}"
        )

    df_mv = pd.DataFrame(rows_mv)
    df_slr = pd.DataFrame(rows_slr)
    df_prop = pd.DataFrame(rows_prop)

    df_mv.to_csv(os.path.join(args.out, "gafs_mv_runs.csv"), index=False)
    df_slr.to_csv(os.path.join(args.out, "gafs_slr_runs.csv"), index=False)
    df_prop.to_csv(os.path.join(args.out, "gafs_eawe_runs.csv"), index=False)

    print("\n[3/3] Resumo Estatístico e Geração de Gráficos/LaTeX...")
    slr_b_row = baseline_res["df"].loc[baseline_res["df"]["Model"] == "S-LR (Baseline)"].iloc[0]
    stat_rows = []
    for metric in ["Recall", "Accuracy", "Precision", "F1", "AUC", "Jaccard", "MCC"]:
        diff = df_prop[metric].values - float(slr_b_row[metric])
        if np.allclose(diff, 0):
            p_val = 1.0
        else:
            try:
                _, p_val = wilcoxon(diff, alternative="greater")
            except ValueError:
                p_val = np.nan
        stat_rows.append({
            "Metric": metric,
            "Baseline_SLR": float(slr_b_row[metric]),
            "GAFS_EAWE_Mean": float(df_prop[metric].mean()),
            "GAFS_EAWE_Std": float(df_prop[metric].std()),
            "Wilcoxon_p_greater": float(p_val),
        })
    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(os.path.join(args.out, "resumo_estatistico.csv"), index=False)
    print(df_stats.to_string(index=False, float_format="%.4f"))
    print(f"\nNúmero médio de atributos selecionados pelo GA-FS: {df_prop['n_feats'].mean():.2f} +- {df_prop['n_feats'].std():.2f} (de {n_features})")
    print(f"Limiar médio aprendido pelo EA-WE: {np.mean(all_thetas):.4f} +- {np.std(all_thetas):.4f}")

    generate_plots_and_latex(
        args.out, baseline_res, df_mv, df_slr, df_prop,
        ga_best_curves, ga_mean_curves, ga_ent_curves,
        ea_best_curves, ea_sigma_curves,
        feat_freq, feature_names, baseline_res["selected_feats"],
        all_weights, model_names,
        best_run_data, y_test
    )

    print(f"\nConcluído em {time.time()-t0:.1f}s! Todos os arquivos salvos em: ./{args.out}/")


if __name__ == "__main__":
    main()
