#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.baseline import run_classical_pipeline
from src.comum import (
    HAS_XGB,
    compute_metrics,
    get_base_models,
    holm_bonferroni,
    load_wbcd,
    tune_threshold_oof,
)
from src.ea_we import run_ea_we
from src.ga_fs import run_ga_fs


def paired_wilcoxon_table(df_a, df_b, name_a, name_b, metrics):
    rows = []
    p_two_list, p_gr_list = [], []
    ddof = 1 if len(df_a) > 1 else 0
    for metric in metrics:
        diff = df_a[metric].values - df_b[metric].values
        if np.allclose(diff, 0):
            p_two, p_gr = 1.0, 1.0
        else:
            try:
                _, p_two = wilcoxon(diff, alternative="two-sided")
                _, p_gr = wilcoxon(diff, alternative="greater")
            except ValueError:
                p_two, p_gr = np.nan, np.nan
        p_two_list.append(float(p_two))
        p_gr_list.append(float(p_gr))
        rows.append({
            "Comparacao": f"{name_a} vs {name_b}",
            "Metric": metric,
            "Mean_A": float(df_a[metric].mean()),
            "Std_A": float(df_a[metric].std(ddof=ddof)),
            "Mean_B": float(df_b[metric].mean()),
            "Std_B": float(df_b[metric].std(ddof=ddof)),
            "Diff_Mean": float(np.mean(diff)),
            "Wilcoxon_p_greater": float(p_gr),
            "Wilcoxon_p_two_sided": float(p_two),
        })
    holm_gr = holm_bonferroni(p_gr_list)
    holm_two = holm_bonferroni(p_two_list)
    for row, hg, ht in zip(rows, holm_gr, holm_two):
        row["Holm_p_greater"] = float(hg)
        row["Holm_p_two_sided"] = float(ht)
    return pd.DataFrame(rows)


def save_fig(fig, out_dir, name, use_tight=True):
    if use_tight:
        fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, f"{name}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_plots_and_latex(
    out_dir, variants_dict,
    ga_best_curves, ga_mean_curves, ga_ent_curves,
    ea_best_curves, ea_mean_curves, ea_sigma_w_curves, ea_sigma_th_curves,
    feat_freq, feature_names, corr_freq,
    all_weights, model_names,
    roc_data, cm_base_list, cm_prop_list,
):
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 150,
    })

    ddof = 1 if len(ga_best_curves) > 1 else 0

    # 1. Convergencia e diversidade do GA-FS
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    gens_ga = np.arange(len(ga_best_curves[0]))
    mb = np.mean(ga_best_curves, axis=0)
    sb = np.std(ga_best_curves, axis=0, ddof=ddof)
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
    se = np.std(ga_ent_curves, axis=0, ddof=ddof)
    ax2.plot(gens_ga, me, color="#0d47a1", lw=2, label="Entropia Genotípica Média")
    ax2.fill_between(gens_ga, np.maximum(0, me - se), me + se, color="#0d47a1", alpha=0.18)
    ax2.set_title("Diversidade Genotípica no GA-FS")
    ax2.set_xlabel("Geração")
    ax2.set_ylabel("Entropia de Shannon (bits)")
    ax2.grid(alpha=0.25)
    ax2.legend()
    save_fig(fig, out_dir, "fig_convergencia_gafs")

    # 2. Convergencia (melhor + media) e auto-adaptacao sigma_w / sigma_theta do EA-WE
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    gens_ea = np.arange(len(ea_best_curves[0]))
    eb = np.mean(ea_best_curves, axis=0)
    es = np.std(ea_best_curves, axis=0, ddof=ddof)
    em = np.mean(ea_mean_curves, axis=0)
    ax1.plot(gens_ea, eb, color="#1b5e20", lw=2, label="Melhor Fitness (média)")
    ax1.fill_between(gens_ea, eb - es, eb + es, color="#1b5e20", alpha=0.18)
    ax1.plot(gens_ea, em, color="#546e7a", lw=1.6, ls="--", label="Fitness Médio da População")
    ax1.set_title("Convergência do EA-WE (Estágio 2)")
    ax1.set_xlabel("Geração")
    ax1.set_ylabel("Fitness Regularizada (OOF)")
    ax1.grid(alpha=0.25)
    ax1.legend()

    msw = np.mean(ea_sigma_w_curves, axis=0)
    ssw = np.std(ea_sigma_w_curves, axis=0, ddof=ddof)
    mst = np.mean(ea_sigma_th_curves, axis=0)
    sst = np.std(ea_sigma_th_curves, axis=0, ddof=ddof)
    ax2.plot(gens_ea, msw, color="#b71c1c", lw=2, label=r"Passo $\sigma_w$ médio (pesos)")
    ax2.fill_between(gens_ea, np.maximum(0, msw - ssw), msw + ssw, color="#b71c1c", alpha=0.16)
    ax2.plot(gens_ea, mst, color="#0d47a1", lw=1.8, ls="--", label=r"Passo $\sigma_\theta$ médio (limiar)")
    ax2.fill_between(gens_ea, np.maximum(0, mst - sst), mst + sst, color="#0d47a1", alpha=0.14)
    ax2.set_title(r"Auto-adaptação dos Passos ($\sigma_w$ e $\sigma_\theta$)")
    ax2.set_xlabel("Geração")
    ax2.set_ylabel(r"Valor médio de $\sigma$")
    ax2.grid(alpha=0.25)
    ax2.legend()
    save_fig(fig, out_dir, "fig_convergencia_eawe_sigma")

    # 3. Frequencia de selecao de atributos
    n_runs = len(variants_dict["GA-FS + EA-WE (Proposta)"])
    pct_freq = (feat_freq / n_runs) * 100.0
    corr_majority = {feature_names[i] for i in range(len(feature_names)) if corr_freq[i] >= n_runs / 2.0}
    top_idx = np.argsort(-pct_freq)[:12]
    names_top = [feature_names[i] for i in top_idx][::-1]
    vals_top = [pct_freq[i] for i in top_idx][::-1]
    colors_top = ["#1b5e20" if n in corr_majority else "#1565c0" for n in names_top]

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.barh(names_top, vals_top, color=colors_top, alpha=0.85)
    ax.set_xlabel("Frequência de Seleção nos Splits (%)")
    ax.set_title("Top 12 Atributos Clínicos Selecionados pelo GA-FS")
    ax.set_xlim(0, 110)
    for i, v in enumerate(vals_top):
        ax.text(v + 1.5, i, f"{v:.1f}%", va="center", fontsize=8.5)
    ax.legend(handles=[
        Patch(color="#1b5e20", label="Frequente em |r| > 0.70 (>=50% dos splits)"),
        Patch(color="#1565c0", label="Descoberto apenas pelo GA-FS"),
    ], loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    save_fig(fig, out_dir, "fig_atributos_frequencia")

    # 4. Distribuicao dos pesos aprendidos (boxplot + media)
    w_arr = np.asarray(all_weights)
    w_mean = np.mean(w_arr, axis=0)
    w_std = np.std(w_arr, axis=0, ddof=ddof)
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    x_pos = np.arange(1, len(model_names) + 1)
    ax.boxplot(
        [w_arr[:, j] for j in range(len(model_names))],
        positions=x_pos,
        tick_labels=model_names,
        patch_artist=True,
        boxprops=dict(facecolor="#c8e6c9", color="#1b5e20"),
        medianprops=dict(color="#b71c1c", lw=2),
    )
    ax.scatter(x_pos, w_mean, color="#0d47a1", marker="D", s=36, zorder=4, label="Média")
    ax.axhline(1.0 / len(model_names), color="#c62828", ls="--", lw=1.4, label="Peso Uniforme (1/7)")
    ax.set_ylim(-0.02, min(1.02, float(w_arr.max()) + 0.08))
    ax.set_ylabel("Peso Normalizado no Ensemble")
    ax.set_title("Distribuição dos Pesos Aprendidos pelo EA-WE")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    save_fig(fig, out_dir, "fig_pesos_ensemble")

    # 5. Matrizes de confusao medias (sem cherry-picking)
    cm_base_mean = np.mean(cm_base_list, axis=0)
    cm_base_std = np.std(cm_base_list, axis=0, ddof=ddof)
    cm_prop_mean = np.mean(cm_prop_list, axis=0)
    cm_prop_std = np.std(cm_prop_list, axis=0, ddof=ddof)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0))
    for ax, cm_m, cm_s, title in [
        (axes[0], cm_base_mean, cm_base_std, f"Baseline S-LR (média ± DP, n={n_runs})"),
        (axes[1], cm_prop_mean, cm_prop_std, f"GA-FS + EA-WE (média ± DP, n={n_runs})"),
    ]:
        ax.imshow(cm_m, cmap="Blues")
        ax.set_title(title)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Benigno (0)", "Maligno (1)"])
        ax.set_yticklabels(["Benigno (0)", "Maligno (1)"])
        ax.set_xlabel("Predito"); ax.set_ylabel("Real")
        labels = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                color = "white" if cm_m[i, j] > cm_m.max() / 2 else "black"
                ax.text(
                    j, i, f"{labels[i][j]}\n{cm_m[i, j]:.2f} ± {cm_s[i, j]:.2f}",
                    ha="center", va="center", color=color, fontweight="bold", fontsize=9.5,
                )
    save_fig(fig, out_dir, "fig_matriz_confusao_comparacao")

    # 6. Curvas ROC medias +- DP entre os splits + zoom
    fpr_grid = np.linspace(0.0, 1.0, 200)
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    axins = inset_axes(ax, width="46%", height="46%", loc="center right", borderpad=1.6)

    roc_styles = [
        ("Baseline S-LR", "#546e7a", "--", 1.8),
        ("Corr>0.7 sem PCA + S-LR", "#8e24aa", "-.", 1.6),
        ("GA-FS + S-LR (θ=0.50)", "#0d47a1", ":", 2.0),
        ("GA-FS + EA-WE (Proposta)", "#1b5e20", "-", 2.2),
    ]
    for label, color, ls, lw in roc_styles:
        tprs, aucs = [], []
        for y_te_r, prob_r in roc_data[label]:
            fpr_r, tpr_r, _ = roc_curve(y_te_r, prob_r)
            interp_tpr = np.interp(fpr_grid, fpr_r, tpr_r)
            interp_tpr[0] = 0.0
            tprs.append(interp_tpr)
            aucs.append(roc_auc_score(y_te_r, prob_r))
        mean_tpr = np.mean(tprs, axis=0)
        std_tpr = np.std(tprs, axis=0, ddof=ddof)
        mean_tpr[-1] = 1.0
        auc_m, auc_s = float(np.mean(aucs)), float(np.std(aucs, ddof=ddof))
        lbl = f"{label} (AUC = {auc_m:.4f} ± {auc_s:.4f})"
        ax.plot(fpr_grid, mean_tpr, color=color, ls=ls, lw=lw, label=lbl)
        ax.fill_between(
            fpr_grid, np.maximum(0, mean_tpr - std_tpr), np.minimum(1, mean_tpr + std_tpr),
            color=color, alpha=0.08,
        )
        axins.plot(fpr_grid, mean_tpr, color=color, ls=ls, lw=lw)

    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set_xlabel("Taxa de Falsos Positivos (1 - Especificidade)")
    ax.set_ylabel("Taxa de Verdadeiros Positivos (Recall)")
    ax.set_title(f"Curvas ROC Médias nos {n_runs} Splits Estratificados (WBCD)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)

    axins.set_xlim(-0.005, 0.15)
    axins.set_ylim(0.85, 1.01)
    axins.set_title("Zoom (FPR <= 0.15)", fontsize=8, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    axins.grid(alpha=0.25)
    axins.tick_params(labelsize=7.5)
    save_fig(fig, out_dir, "fig_curvas_roc", use_tight=False)

    # 7. Boxplots da ablacao completa
    box_keys = [
        ("Baseline S-LR (Corr>0.7 + PCA)", "Base\nS-LR"),
        ("Corr>0.7 sem PCA + S-LR", "Corr\ns/PCA"),
        ("Todos (30 atr.) + S-LR", "Todos\n30 atr."),
        ("GA-FS + MV", "GA-FS\nMV"),
        ("GA-FS + S-LR (θ=0.50)", "GA-FS\nS-LR"),
        ("GA-FS + S-LR (θ ajustado)", "GA-FS\nS-LR(θ)"),
        ("GA-FS + EA-WE (Proposta)", "GA-FS\nEA-WE"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4))
    for ax, metric, title_pt, ylabel in [
        (axes[0], "Recall", "Recall", "Recall (%)"),
        (axes[1], "Accuracy", "Acurácia", "Acurácia (%)"),
        (axes[2], "MCC", "MCC", "MCC"),
    ]:
        data = [variants_dict[k][metric].values for k, _ in box_keys]
        labels = [short for _, short in box_keys]
        bp = ax.boxplot(
            data,
            tick_labels=labels,
            patch_artist=True,
            medianprops=dict(color="#b71c1c", lw=2),
        )
        for idx_b, patch in enumerate(bp["boxes"]):
            patch.set_facecolor("#bbdefb" if idx_b < 3 else "#c8e6c9")
            patch.set_edgecolor("#0d47a1" if idx_b < 3 else "#1b5e20")
        ax.set_ylabel(ylabel)
        ax.set_title(title_pt)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=0.25)
    save_fig(fig, out_dir, "fig_boxplot_metricas")

    # 8. Tabelas LaTeX prontas para \input{} no artigo (formato pt-BR com virgula decimal)
    def pt_num(val, dec=2):
        return f"{val:.{dec}f}".replace(".", "{,}")

    def fmt_row(label, df_m):
        return (
            f"{label} & "
            f"{pt_num(df_m['Recall'].mean(), 2)} $\\pm$ {pt_num(df_m['Recall'].std(ddof=ddof), 2)} & "
            f"{pt_num(df_m['Accuracy'].mean(), 2)} $\\pm$ {pt_num(df_m['Accuracy'].std(ddof=ddof), 2)} & "
            f"{pt_num(df_m['Precision'].mean(), 2)} $\\pm$ {pt_num(df_m['Precision'].std(ddof=ddof), 2)} & "
            f"{pt_num(df_m['F1'].mean(), 4)} $\\pm$ {pt_num(df_m['F1'].std(ddof=ddof), 4)} & "
            f"{pt_num(df_m['AUC'].mean(), 4)} $\\pm$ {pt_num(df_m['AUC'].std(ddof=ddof), 4)} & "
            f"{pt_num(df_m['Jaccard'].mean(), 2)} $\\pm$ {pt_num(df_m['Jaccard'].std(ddof=ddof), 2)} & "
            f"{pt_num(df_m['MCC'].mean(), 4)} $\\pm$ {pt_num(df_m['MCC'].std(ddof=ddof), 4)} \\\\"
        )

    tex_comp = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{Estudo de ablação no conjunto de teste da base WBCD (média $\\pm$ desvio-padrão amostral em {n_runs} splits estratificados 80/20 pareados).}}",
        r"\label{tab:comparacao_resultados}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Abordagem} & \textbf{Recall (\%)} & \textbf{Acurácia (\%)} & \textbf{Precisão (\%)} & \textbf{F1-Score} & \textbf{AUC} & \textbf{Jaccard (\%)} & \textbf{MCC} \\",
        r"\midrule",
        fmt_row(r"Baseline MV (Corr$>0{,}7$ + PCA)", variants_dict["Baseline MV (Corr>0.7 + PCA)"]),
        fmt_row(r"Baseline S-LR (Corr$>0{,}7$ + PCA)", variants_dict["Baseline S-LR (Corr>0.7 + PCA)"]),
        fmt_row(r"Corr$>0{,}7$ sem PCA + S-LR", variants_dict["Corr>0.7 sem PCA + S-LR"]),
        fmt_row("Todos (30 atr.) + S-LR", variants_dict["Todos (30 atr.) + S-LR"]),
        r"\midrule",
        fmt_row("GA-FS + MV", variants_dict["GA-FS + MV"]),
        fmt_row(r"GA-FS + S-LR ($\theta = 0{,}50$)", variants_dict["GA-FS + S-LR (θ=0.50)"]),
        fmt_row(r"GA-FS + S-LR ($\theta$ ajustado)", variants_dict["GA-FS + S-LR (θ ajustado)"]),
        fmt_row(r"\textbf{GA-FS + EA-WE (Proposta)}", variants_dict["GA-FS + EA-WE (Proposta)"]),
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]
    with open(os.path.join(out_dir, "tabela_comparativa.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex_comp) + "\n")

    order_w = np.argsort(-w_mean)
    cols_header = " & ".join(f"\\textbf{{{model_names[i]}}}" for i in order_w)
    row_mean = " & ".join(pt_num(w_mean[i], 4) for i in order_w)
    row_std = " & ".join(pt_num(w_std[i], 4) for i in order_w)
    tex_w = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{Pesos normalizados aprendidos pelo EA-WE nos {n_runs} splits estratificados (média e desvio-padrão amostral).}}",
        r"\label{tab:pesos_ensemble}",
        r"\begin{tabular}{l" + "c" * len(model_names) + "}",
        r"\toprule",
        f"\\textbf{{Classificador}} & {cols_header} \\\\",
        r"\midrule",
        f"\\textbf{{Peso Médio}} & {row_mean} \\\\",
        f"\\textbf{{Desvio-Padrão}} & {row_std} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    with open(os.path.join(out_dir, "tabela_pesos_ensemble.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex_w) + "\n")


def run_single_split(r, X, y, pop_ga, gen_ga, mu_ea, lam_ea, gen_ea, n_splits_oof, fast):
    split_seed = 1000 + r
    algo_seed = 2000 + r
    t_r = time.time()
    n_features = X.shape[1]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=split_seed
    )
    X_tr_arr = X_train.to_numpy(dtype=float)
    X_te_arr = X_test.to_numpy(dtype=float)

    res_base = run_classical_pipeline(X_tr_arr, X_te_arr, y_train, y_test, mode="corr_pca", seed=algo_seed, fast=fast)
    base_rows = [dict(brow, Run=r + 1) for brow in res_base["base_rows"]]
    m_bmv = dict(res_base["m_mv"], Run=r + 1, n_feats=res_base["n_feats"], n_pca=res_base["n_pca"])
    m_bslr = dict(res_base["m_slr"], Run=r + 1, n_feats=res_base["n_feats"], n_pca=res_base["n_pca"])
    cm_base = confusion_matrix(y_test, res_base["slr_pred"], labels=[0, 1])

    res_nopca = run_classical_pipeline(X_tr_arr, X_te_arr, y_train, y_test, mode="corr_nopca", seed=algo_seed, fast=fast)
    m_nopca = dict(res_nopca["m_slr"], Run=r + 1, n_feats=res_nopca["n_feats"])

    res_all30 = run_classical_pipeline(X_tr_arr, X_te_arr, y_train, y_test, mode="all_features", seed=algo_seed, fast=fast)
    m_all30 = dict(res_all30["m_slr"], Run=r + 1, n_feats=n_features)

    ga_res = run_ga_fs(X_tr_arr, y_train, pop_size=pop_ga, n_gen=gen_ga, seed=algo_seed)
    mask = ga_res["best_mask"]
    cols = np.where(mask == 1)[0]

    models = get_base_models(seed=algo_seed, fast=fast)
    model_names = list(models.keys())
    cv = StratifiedKFold(n_splits=n_splits_oof, shuffle=True, random_state=algo_seed)

    X_tr_sub = X_tr_arr[:, cols]
    X_te_sub = X_te_arr[:, cols]
    oof_list, test_list, pred_list = [], [], []
    for clf in models.values():
        pipe = make_pipeline(StandardScaler(), clf)
        oof_p = cross_val_predict(pipe, X_tr_sub, y_train, cv=cv, method="predict_proba")[:, 1]
        pipe.fit(X_tr_sub, y_train)
        te_p = pipe.predict_proba(X_te_sub)[:, 1]
        oof_list.append(oof_p)
        test_list.append(te_p)
        pred_list.append((te_p >= 0.5).astype(int))

    oof_mat = np.column_stack(oof_list)
    test_mat = np.column_stack(test_list)

    mv_prob = test_mat.mean(axis=1)
    mv_pred = (np.mean(pred_list, axis=0) >= 0.5).astype(int)
    m_mv = compute_metrics(y_test, mv_pred, mv_prob)
    m_mv.update({"Run": r + 1, "n_feats": len(cols)})

    slr = LogisticRegression(random_state=algo_seed, max_iter=500).fit(oof_mat, y_train)
    slr_oof_prob = cross_val_predict(
        LogisticRegression(random_state=algo_seed, max_iter=500),
        oof_mat, y_train, cv=cv, method="predict_proba",
    )[:, 1]
    slr_prob = slr.predict_proba(test_mat)[:, 1]

    slr_pred = (slr_prob >= 0.5).astype(int)
    m_slr = compute_metrics(y_test, slr_pred, slr_prob)
    m_slr.update({"Run": r + 1, "n_feats": len(cols), "Theta": 0.50})

    slr_th, _ = tune_threshold_oof(slr_oof_prob, y_train, lo=0.25, hi=0.60)
    slr_tuned_pred = (slr_prob >= slr_th).astype(int)
    m_slr_tuned = compute_metrics(y_test, slr_tuned_pred, slr_prob)
    m_slr_tuned.update({"Run": r + 1, "n_feats": len(cols), "Theta": slr_th})

    ea_res = run_ea_we(oof_mat, y_train, mu=mu_ea, lam_off=lam_ea, n_gen=gen_ea, seed=algo_seed)
    w, theta = ea_res["weights"], ea_res["theta"]

    ens_prob = test_mat @ w
    ens_pred = (ens_prob >= theta).astype(int)
    m_prop = compute_metrics(y_test, ens_pred, ens_prob)
    m_prop.update({"Run": r + 1, "n_feats": len(cols), "Theta": theta, "GA_evals": ga_res["evals"]})
    cm_prop = confusion_matrix(y_test, ens_pred, labels=[0, 1])

    elapsed = time.time() - t_r
    print(
        f"  [OK] Split {r+1:02d} ({elapsed:4.1f}s) | "
        f"BaseSLR MCC={m_bslr['MCC']:.4f} | NoPCA MCC={m_nopca['MCC']:.4f} | "
        f"GA+SLR MCC={m_slr['MCC']:.4f} | GA+EAWE MCC={m_prop['MCC']:.4f} "
        f"(Rec={m_prop['Recall']:5.2f}%, Feats={len(cols):2d}, θ={theta:.3f})",
        flush=True,
    )
    return {
        "r": r,
        "elapsed": elapsed,
        "base_rows": base_rows,
        "selected_idx": res_base["selected_idx"],
        "m_bmv": m_bmv,
        "m_bslr": m_bslr,
        "m_nopca": m_nopca,
        "m_all30": m_all30,
        "m_mv": m_mv,
        "m_slr": m_slr,
        "m_slr_tuned": m_slr_tuned,
        "m_prop": m_prop,
        "mask": mask,
        "n_cols": len(cols),
        "ga_best": ga_res["best_hist"],
        "ga_mean": ga_res["mean_hist"],
        "ga_ent": ga_res["entropy_hist"],
        "ea_best": ea_res["best_hist"],
        "ea_mean": ea_res["mean_hist"],
        "ea_sigma_w": ea_res["sigma_w_hist"],
        "ea_sigma_th": ea_res["sigma_th_hist"],
        "weights": w,
        "theta": theta,
        "slr_th": slr_th,
        "model_names": model_names,
        "cm_base": cm_base,
        "cm_prop": cm_prop,
        "roc_base": (y_test, res_base["slr_prob"]),
        "roc_nopca": (y_test, res_nopca["slr_prob"]),
        "roc_slr": (y_test, slr_prob),
        "roc_prop": (y_test, ens_prob),
    }


def main():
    parser = argparse.ArgumentParser(description="Experimento CE - Câncer de Mama (WBCD) com Ablação Pareada")
    parser.add_argument("--runs", type=int, default=30, help="Número de splits estratificados pareados (padrão: 30)")
    parser.add_argument("--fast", action="store_true", help="Modo rápido para teste de validação")
    parser.add_argument("--jobs", type=int, default=8, help="Processos paralelos entre splits (padrão: 8)")
    parser.add_argument("--out", type=str, default="resultados_artigo", help="Pasta de saída")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    print("=" * 78)
    print(f"Experimento CAD Evolucionário (Protocolo Pareado sem Leakage) | Splits: {args.runs} | Jobs: {args.jobs} | XGBoost: {HAS_XGB}")
    print("=" * 78)

    X, y, feature_names = load_wbcd()
    n_features = X.shape[1]

    pop_ga = 20 if args.fast else 30
    gen_ga = 20 if args.fast else 40
    mu_ea = 15 if args.fast else 20
    lam_ea = 60 if args.fast else 100
    gen_ea = 30 if args.fast else 60
    n_splits_oof = 5 if args.fast else 10

    if args.jobs == 1:
        split_results = [
            run_single_split(r, X, y, pop_ga, gen_ga, mu_ea, lam_ea, gen_ea, n_splits_oof, args.fast)
            for r in range(args.runs)
        ]
    else:
        split_results = Parallel(n_jobs=args.jobs)(
            delayed(run_single_split)(r, X, y, pop_ga, gen_ga, mu_ea, lam_ea, gen_ea, n_splits_oof, args.fast)
            for r in range(args.runs)
        )

    rows_base_models = []
    rows_base_mv, rows_base_slr = [], []
    rows_corr_nopca, rows_all30 = [], []
    rows_gafs_mv, rows_gafs_slr, rows_gafs_slr_tuned, rows_prop = [], [], [], []

    ga_best_curves, ga_mean_curves, ga_ent_curves = [], [], []
    ea_best_curves, ea_mean_curves, ea_sigma_w_curves, ea_sigma_th_curves = [], [], [], []
    feat_freq = np.zeros(n_features, dtype=int)
    corr_freq = np.zeros(n_features, dtype=int)
    all_weights, all_thetas, all_slr_thetas = [], [], []
    cm_base_list, cm_prop_list = [], []
    roc_data = {
        "Baseline S-LR": [],
        "Corr>0.7 sem PCA + S-LR": [],
        "GA-FS + S-LR (θ=0.50)": [],
        "GA-FS + EA-WE (Proposta)": [],
    }
    model_names = None

    for res in split_results:
        rows_base_models.extend(res["base_rows"])
        corr_freq[res["selected_idx"]] += 1
        rows_base_mv.append(res["m_bmv"])
        rows_base_slr.append(res["m_bslr"])
        rows_corr_nopca.append(res["m_nopca"])
        rows_all30.append(res["m_all30"])
        rows_gafs_mv.append(res["m_mv"])
        rows_gafs_slr.append(res["m_slr"])
        rows_gafs_slr_tuned.append(res["m_slr_tuned"])
        rows_prop.append(res["m_prop"])

        feat_freq += res["mask"]
        ga_best_curves.append(res["ga_best"])
        ga_mean_curves.append(res["ga_mean"])
        ga_ent_curves.append(res["ga_ent"])
        ea_best_curves.append(res["ea_best"])
        ea_mean_curves.append(res["ea_mean"])
        ea_sigma_w_curves.append(res["ea_sigma_w"])
        ea_sigma_th_curves.append(res["ea_sigma_th"])
        all_weights.append(res["weights"])
        all_thetas.append(res["theta"])
        all_slr_thetas.append(res["slr_th"])
        model_names = res["model_names"]
        cm_base_list.append(res["cm_base"])
        cm_prop_list.append(res["cm_prop"])
        roc_data["Baseline S-LR"].append(res["roc_base"])
        roc_data["Corr>0.7 sem PCA + S-LR"].append(res["roc_nopca"])
        roc_data["GA-FS + S-LR (θ=0.50)"].append(res["roc_slr"])
        roc_data["GA-FS + EA-WE (Proposta)"].append(res["roc_prop"])

    df_base_models = pd.DataFrame(rows_base_models)
    df_base_mv = pd.DataFrame(rows_base_mv)
    df_base_slr = pd.DataFrame(rows_base_slr)
    df_corr_nopca = pd.DataFrame(rows_corr_nopca)
    df_all30 = pd.DataFrame(rows_all30)
    df_gafs_mv = pd.DataFrame(rows_gafs_mv)
    df_gafs_slr = pd.DataFrame(rows_gafs_slr)
    df_gafs_slr_tuned = pd.DataFrame(rows_gafs_slr_tuned)
    df_prop = pd.DataFrame(rows_prop)

    df_base_models.groupby("Model", sort=False).mean(numeric_only=True).reset_index().to_csv(
        os.path.join(args.out, "baseline_resultados.csv"), index=False
    )
    df_base_mv.to_csv(os.path.join(args.out, "baseline_mv_runs.csv"), index=False)
    df_base_slr.to_csv(os.path.join(args.out, "baseline_slr_runs.csv"), index=False)
    df_corr_nopca.to_csv(os.path.join(args.out, "corr_nopca_slr_runs.csv"), index=False)
    df_all30.to_csv(os.path.join(args.out, "all30_slr_runs.csv"), index=False)
    df_gafs_mv.to_csv(os.path.join(args.out, "gafs_mv_runs.csv"), index=False)
    df_gafs_slr.to_csv(os.path.join(args.out, "gafs_slr_runs.csv"), index=False)
    df_gafs_slr_tuned.to_csv(os.path.join(args.out, "gafs_slr_tuned_runs.csv"), index=False)
    df_prop.to_csv(os.path.join(args.out, "gafs_eawe_runs.csv"), index=False)

    variants_dict = {
        "Baseline MV (Corr>0.7 + PCA)": df_base_mv,
        "Baseline S-LR (Corr>0.7 + PCA)": df_base_slr,
        "Corr>0.7 sem PCA + S-LR": df_corr_nopca,
        "Todos (30 atr.) + S-LR": df_all30,
        "GA-FS + MV": df_gafs_mv,
        "GA-FS + S-LR (θ=0.50)": df_gafs_slr,
        "GA-FS + S-LR (θ ajustado)": df_gafs_slr_tuned,
        "GA-FS + EA-WE (Proposta)": df_prop,
    }

    metrics = ["Recall", "Accuracy", "Precision", "F1", "AUC", "Jaccard", "MCC"]
    ddof = 1 if args.runs > 1 else 0

    print("\n" + "=" * 78)
    print("RESUMO DA ABLAÇÃO (Média ± DP amostral nos splits pareados):")
    print("=" * 78)
    for vname, df_v in variants_dict.items():
        print(
            f"  {vname:<31s} | Rec={df_v['Recall'].mean():5.2f}±{df_v['Recall'].std(ddof=ddof):4.2f} | "
            f"Acc={df_v['Accuracy'].mean():5.2f}±{df_v['Accuracy'].std(ddof=ddof):4.2f} | "
            f"Prec={df_v['Precision'].mean():5.2f}±{df_v['Precision'].std(ddof=ddof):4.2f} | "
            f"F1={df_v['F1'].mean():.4f} | MCC={df_v['MCC'].mean():.4f}±{df_v['MCC'].std(ddof=ddof):.4f}"
        )

    df_stats_main = paired_wilcoxon_table(df_prop, df_base_slr, "GA-FS + EA-WE", "Baseline S-LR", metrics)
    df_stats_main.to_csv(os.path.join(args.out, "resumo_estatistico.csv"), index=False)

    ablation_pairs = [
        (df_prop, df_base_slr, "GA-FS + EA-WE", "Baseline S-LR"),
        (df_prop, df_gafs_slr, "GA-FS + EA-WE", "GA-FS + S-LR (θ=0.50)"),
        (df_prop, df_gafs_slr_tuned, "GA-FS + EA-WE", "GA-FS + S-LR (θ ajustado)"),
        (df_gafs_slr, df_base_slr, "GA-FS + S-LR (θ=0.50)", "Baseline S-LR"),
        (df_gafs_slr, df_corr_nopca, "GA-FS + S-LR (θ=0.50)", "Corr>0.7 sem PCA + S-LR"),
        (df_gafs_slr, df_all30, "GA-FS + S-LR (θ=0.50)", "Todos (30 atr.) + S-LR"),
        (df_corr_nopca, df_base_slr, "Corr>0.7 sem PCA + S-LR", "Baseline S-LR"),
    ]
    df_ablation_stats = pd.concat(
        [paired_wilcoxon_table(a, b, na, nb, metrics) for a, b, na, nb in ablation_pairs],
        ignore_index=True,
    )
    df_ablation_stats.to_csv(os.path.join(args.out, "comparacoes_pareadas_ablacao.csv"), index=False)

    print("\nWilcoxon Pareado + Holm-Bonferroni (GA-FS + EA-WE vs Baseline S-LR):")
    print(df_stats_main[["Metric", "Mean_A", "Mean_B", "Diff_Mean", "Wilcoxon_p_greater", "Holm_p_greater"]].to_string(index=False, float_format="%.4f"))

    print(f"\nNúmero médio de atributos selecionados pelo GA-FS: {df_prop['n_feats'].mean():.2f} ± {df_prop['n_feats'].std(ddof=ddof):.2f} (de {n_features})")
    print(f"Limiar médio aprendido pelo EA-WE: {np.mean(all_thetas):.4f} ± {np.std(all_thetas, ddof=ddof):.4f}")
    print(f"Limiar médio ajustado para GA-FS + S-LR: {np.mean(all_slr_thetas):.4f} ± {np.std(all_slr_thetas, ddof=ddof):.4f}")

    generate_plots_and_latex(
        args.out, variants_dict,
        ga_best_curves, ga_mean_curves, ga_ent_curves,
        ea_best_curves, ea_mean_curves, ea_sigma_w_curves, ea_sigma_th_curves,
        feat_freq, feature_names, corr_freq,
        all_weights, model_names,
        roc_data, cm_base_list, cm_prop_list,
    )

    print(f"\nConcluído em {time.time()-t0:.1f}s! Todos os arquivos salvos em: ./{args.out}/")


if __name__ == "__main__":
    main()
