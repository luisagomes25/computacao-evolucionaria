#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Estudos complementares de aprofundamento cientifico:
  (A) Analise de sensibilidade de lambda_reg e comparacao de wrappers (LDA vs. LogReg)
      no GA-FS -> fronteira de Pareto (cardinalidade vs. MCC/Recall).
  (B) Ablacao interna do EA-WE (v1 legado vs. v2 simplex + n passos + Brier/L2) e
      perfil de custo computacional por etapa.
"""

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

from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score, matthews_corrcoef, recall_score
from sklearn.model_selection import train_test_split

from src.baseline import run_classical_pipeline
from src.comum import compute_metrics, gerar_oof_e_teste, load_wbcd
from src.ea_we import run_ea_we
from src.ga_fs import run_ga_fs


def run_ea_we_v1_legado(oof_mat, y_tr, mu=20, lam_off=100, n_gen=60, alpha_blx=0.5, seed=42):
    """Versao original (v1) do EA-WE para ablacao interna controlada:
    pesos nao normalizados no genotipo, 1 sigma isotropico, torneio k=2 + elitismo, sem Brier/L2.
    """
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

    best_idx = int(np.argmax(fits))
    best_x = pop_x[best_idx]
    return {
        "weights": best_x[:k] / best_x[:k].sum(),
        "theta": float(best_x[k]),
        "best_fitness": float(fits[best_idx]),
    }


def run_split_study(r, X, y, lambdas, wrappers, fast=False):
    split_seed = 1000 + r
    algo_seed = 2000 + r
    pop_ga, gen_ga = (20, 20) if fast else (30, 40)
    mu_ea, lam_ea, gen_ea = (15, 60, 30) if fast else (20, 100, 60)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=split_seed
    )
    X_tr = X_train.to_numpy(dtype=float)
    X_te = X_test.to_numpy(dtype=float)

    # Referencia de tempo do Baseline S-LR neste split
    t0 = time.perf_counter()
    res_base = run_classical_pipeline(X_tr, X_te, y_train, y_test, mode="corr_pca", seed=algo_seed, fast=fast)
    t_base = time.perf_counter() - t0

    res_all30 = run_classical_pipeline(X_tr, X_te, y_train, y_test, mode="all_features", seed=algo_seed, fast=fast)

    sens_rows = []
    eawe_ablation = None

    for wname in wrappers:
        for lam in lambdas:
            t_ga0 = time.perf_counter()
            ga = run_ga_fs(X_tr, y_train, pop_size=pop_ga, n_gen=gen_ga, lam=lam, wrapper=wname, seed=algo_seed)
            t_ga = time.perf_counter() - t_ga0
            cols = np.where(ga["best_mask"] == 1)[0]

            t_oof0 = time.perf_counter()
            oof_mat, test_mat, _ = gerar_oof_e_teste(X_tr[:, cols], y_train, X_te[:, cols], seed=algo_seed, fast=fast)
            t_oof = time.perf_counter() - t_oof0

            t_ea20 = time.perf_counter()
            ea2 = run_ea_we(oof_mat, y_train, mu=mu_ea, lam_off=lam_ea, n_gen=gen_ea, seed=algo_seed)
            t_ea2 = time.perf_counter() - t_ea20

            prob2 = test_mat @ ea2["weights"]
            pred2 = (prob2 >= ea2["theta"]).astype(int)
            m2 = compute_metrics(y_test, pred2, prob2)
            sens_rows.append({
                "Split": r + 1,
                "Wrapper": wname,
                "Lambda": lam,
                "n_feats": int(len(cols)),
                "GA_evals": int(ga["evals"]),
                "Theta": float(ea2["theta"]),
                "Time_GA": t_ga,
                "Time_OOF": t_oof,
                "Time_EA": t_ea2,
                **m2,
            })

            # Ablacao interna EA-WE v1 vs v2 na configuracao canonica (LDA, lam=0.03)
            if wname == "lda" and np.isclose(lam, 0.03):
                t_ea10 = time.perf_counter()
                ea1 = run_ea_we_v1_legado(oof_mat, y_train, mu=mu_ea, lam_off=lam_ea, n_gen=gen_ea, seed=algo_seed)
                t_ea1 = time.perf_counter() - t_ea10
                prob1 = test_mat @ ea1["weights"]
                pred1 = (prob1 >= ea1["theta"]).astype(int)
                m1 = compute_metrics(y_test, pred1, prob1)
                eawe_ablation = {
                    "Split": r + 1,
                    "t_base": t_base,
                    "t_ga_lda": t_ga,
                    "t_oof": t_oof,
                    "t_ea1": t_ea1,
                    "t_ea2": t_ea2,
                    "v1_metrics": m1,
                    "v2_metrics": m2,
                    "v1_weights": ea1["weights"],
                    "v2_weights": ea2["weights"],
                    "v1_theta": ea1["theta"],
                    "v2_theta": ea2["theta"],
                }

    print(f"  [OK] Split {r+1:02d} concluido (Base={t_base:.1f}s)", flush=True)
    return {
        "sens_rows": sens_rows,
        "eawe_ablation": eawe_ablation,
        "base_slr": res_base["m_slr"],
        "all30_slr": res_all30["m_slr"],
    }


def pt_num(val, dec=2):
    return f"{val:.{dec}f}".replace(".", "{,}")


def plot_pareto_from_summary(df_sum, n_runs, ref_all_mcc, ref_base_mcc, ref_all_rec, ref_base_rec, out_dir):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 8.5})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6))

    styles = {
        "LDA": ("#1b5e20", "o", "-"),
        "LogReg": ("#0d47a1", "s", "--"),
    }
    offsets_mcc = {
        ("LDA", 0.050): (-14, -14),
        ("LDA", 0.030): (-14, 10),
        ("LDA", 0.005): (20, -12),
        ("LDA", 0.015): (16, -13),
        ("LDA", 0.000): (0, -14),
        ("LogReg", 0.050): (-12, 10),
        ("LogReg", 0.030): (-4, -16),
        ("LogReg", 0.015): (0, 11),
        ("LogReg", 0.005): (0, 11),
        ("LogReg", 0.000): (0, 10),
    }
    offsets_rec = {
        ("LDA", 0.050): (-14, -14),
        ("LDA", 0.030): (-14, 10),
        ("LDA", 0.005): (20, -13),
        ("LDA", 0.015): (18, -12),
        ("LDA", 0.000): (0, -14),
        ("LogReg", 0.050): (-10, 10),
        ("LogReg", 0.030): (-10, -16),
        ("LogReg", 0.015): (0, 11),
        ("LogReg", 0.005): (0, 10),
        ("LogReg", 0.000): (0, 10),
    }
    for ax, col_m, col_s, ref_all, ref_base, ylabel, title, off_map in [
        (ax1, "MCC_mean", "MCC_std", ref_all_mcc, ref_base_mcc, "MCC (Teste)", "Fronteira Cardinalidade × MCC", offsets_mcc),
        (ax2, "Recall_mean", "Recall_std", ref_all_rec, ref_base_rec, "Recall (%)", "Fronteira Cardinalidade × Recall", offsets_rec),
    ]:
        for wlabel, (color, marker, ls) in styles.items():
            sub_s = df_sum[df_sum["Wrapper"] == wlabel].sort_values("n_feats_mean")
            ax.errorbar(
                sub_s["n_feats_mean"], sub_s[col_m],
                xerr=sub_s["n_feats_std"] / np.sqrt(n_runs),
                yerr=sub_s[col_s] / np.sqrt(n_runs),
                color=color, marker=marker, ls=ls, lw=2.0, capsize=3, elinewidth=1.1, alpha=0.88,
                label=f"GA-FS ({wlabel}) + EA-WE",
            )
            for _, row in sub_s.iterrows():
                dx, dy = off_map.get((wlabel, round(float(row["Lambda"]), 3)), (0, 9))
                lbl_lam = f"λ={row['Lambda']:.3f}".rstrip("0").rstrip(".")
                ax.annotate(
                    lbl_lam,
                    (row["n_feats_mean"], row[col_m]),
                    textcoords="offset points", xytext=(dx, dy),
                    ha="center", fontsize=7.5, color=color,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=0.8),
                )
        ax.axhline(ref_all, color="#6a1b9a", ls=":", lw=1.6, label=f"Todos 30 atr. + S-LR ({ref_all:.4f})" if col_m == "MCC_mean" else f"Todos 30 atr. + S-LR ({ref_all:.2f}%)")
        ax.axhline(ref_base, color="#c62828", ls="-.", lw=1.4, label=f"Baseline S-LR ({ref_base:.4f})" if col_m == "MCC_mean" else f"Baseline S-LR ({ref_base:.2f}%)")
        ax.set_xlabel("Número Médio de Atributos Selecionados")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_pareto_gafs_lambda.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig_pareto_gafs_lambda.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Sensibilidade de lambda_reg/wrapper (GA-FS) e ablacao interna EA-WE")
    parser.add_argument("--runs", type=int, default=15, help="Numero de splits pareados (padrao: 15)")
    parser.add_argument("--jobs", type=int, default=8, help="Processos paralelos (padrao: 8)")
    parser.add_argument("--fast", action="store_true", help="Modo rapido para validacao")
    parser.add_argument("--plot-only", action="store_true", help="Apenas regenera fig_pareto_gafs_lambda a partir dos CSVs salvos")
    parser.add_argument("--out", type=str, default="resultados_artigo", help="Pasta de saida")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    lambdas = [0.000, 0.005, 0.015, 0.030, 0.050]
    wrappers = ["lda", "logreg"]

    if args.plot_only:
        df_sens = pd.read_csv(os.path.join(args.out, "sensibilidade_gafs_lambda.csv"))
        n_runs = int(df_sens["Split"].nunique())
        ddof = 1 if n_runs > 1 else 0
        summary_rows = []
        for wname in wrappers:
            for lam in lambdas:
                sub = df_sens[(df_sens["Wrapper"] == wname) & (np.isclose(df_sens["Lambda"], lam))]
                summary_rows.append({
                    "Wrapper": "LDA" if wname == "lda" else "LogReg",
                    "Lambda": lam,
                    "n_feats_mean": sub["n_feats"].mean(),
                    "n_feats_std": sub["n_feats"].std(ddof=ddof),
                    "Recall_mean": sub["Recall"].mean(),
                    "Recall_std": sub["Recall"].std(ddof=ddof),
                    "MCC_mean": sub["MCC"].mean(),
                    "MCC_std": sub["MCC"].std(ddof=ddof),
                })
        df_base_r = pd.read_csv(os.path.join(args.out, "baseline_slr_runs.csv")).iloc[:n_runs]
        df_all30_r = pd.read_csv(os.path.join(args.out, "all30_slr_runs.csv")).iloc[:n_runs]
        plot_pareto_from_summary(
            pd.DataFrame(summary_rows), n_runs,
            df_all30_r["MCC"].mean(), df_base_r["MCC"].mean(),
            df_all30_r["Recall"].mean(), df_base_r["Recall"].mean(),
            args.out,
        )
        print("Figura fig_pareto_gafs_lambda regenerada com sucesso.")
        return

    t0 = time.time()

    print("=" * 78)
    print(f"Estudo de Sensibilidade GA-FS (Pareto) + Ablacao Interna EA-WE | Splits: {args.runs} | Jobs: {args.jobs}")
    print("=" * 78)

    X, y, _ = load_wbcd()
    results = Parallel(n_jobs=args.jobs)(
        delayed(run_split_study)(r, X, y, lambdas, wrappers, fast=args.fast)
        for r in range(args.runs)
    )

    sens_rows = []
    base_list, all30_list = [], []
    ea_rows = []
    v1_w_list, v2_w_list = [], []
    times = {"base": [], "ga_lda": [], "ga_lr": [], "oof": [], "ea1": [], "ea2": []}

    for res in results:
        sens_rows.extend(res["sens_rows"])
        base_list.append(res["base_slr"])
        all30_list.append(res["all30_slr"])
        for sr in res["sens_rows"]:
            if sr["Wrapper"] == "logreg" and np.isclose(sr["Lambda"], 0.03):
                times["ga_lr"].append(sr["Time_GA"])
        ab = res["eawe_ablation"]
        if ab is not None:
            times["base"].append(ab["t_base"])
            times["ga_lda"].append(ab["t_ga_lda"])
            times["oof"].append(ab["t_oof"])
            times["ea1"].append(ab["t_ea1"])
            times["ea2"].append(ab["t_ea2"])
            v1_w_list.append(ab["v1_weights"])
            v2_w_list.append(ab["v2_weights"])
            ea_rows.append({
                "Split": ab["Split"],
                "V1_Recall": ab["v1_metrics"]["Recall"],
                "V1_Accuracy": ab["v1_metrics"]["Accuracy"],
                "V1_F1": ab["v1_metrics"]["F1"],
                "V1_MCC": ab["v1_metrics"]["MCC"],
                "V1_Theta": ab["v1_theta"],
                "V1_Time": ab["t_ea1"],
                "V2_Recall": ab["v2_metrics"]["Recall"],
                "V2_Accuracy": ab["v2_metrics"]["Accuracy"],
                "V2_F1": ab["v2_metrics"]["F1"],
                "V2_MCC": ab["v2_metrics"]["MCC"],
                "V2_Theta": ab["v2_theta"],
                "V2_Time": ab["t_ea2"],
            })

    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(os.path.join(args.out, "sensibilidade_gafs_lambda.csv"), index=False)

    df_ea = pd.DataFrame(ea_rows)
    df_ea.to_csv(os.path.join(args.out, "ablacao_eawe_interna.csv"), index=False)

    df_base = pd.DataFrame(base_list)
    df_all30 = pd.DataFrame(all30_list)
    ddof = 1 if args.runs > 1 else 0

    # Resumo da sensibilidade por (Wrapper, Lambda)
    summary_rows = []
    for wname in wrappers:
        for lam in lambdas:
            sub = df_sens[(df_sens["Wrapper"] == wname) & (np.isclose(df_sens["Lambda"], lam))]
            summary_rows.append({
                "Wrapper": "LDA" if wname == "lda" else "LogReg",
                "Lambda": lam,
                "n_feats_mean": sub["n_feats"].mean(),
                "n_feats_std": sub["n_feats"].std(ddof=ddof),
                "Recall_mean": sub["Recall"].mean(),
                "Recall_std": sub["Recall"].std(ddof=ddof),
                "Accuracy_mean": sub["Accuracy"].mean(),
                "Accuracy_std": sub["Accuracy"].std(ddof=ddof),
                "F1_mean": sub["F1"].mean(),
                "MCC_mean": sub["MCC"].mean(),
                "MCC_std": sub["MCC"].std(ddof=ddof),
                "Time_GA_mean": sub["Time_GA"].mean(),
            })
    df_sum = pd.DataFrame(summary_rows)
    print("\n" + "=" * 78)
    print(f"FRONTEIRA DE PARETO GA-FS (n={args.runs} splits pareados):")
    print("=" * 78)
    print(df_sum.to_string(index=False, float_format="%.4f"))
    print(f"\nReferencias nos mesmos {args.runs} splits:")
    print(f"  Baseline S-LR (Corr>0.7+PCA): Rec={df_base['Recall'].mean():.2f}% | MCC={df_base['MCC'].mean():.4f}")
    print(f"  Todos (30 atr.) + S-LR      : Rec={df_all30['Recall'].mean():.2f}% | MCC={df_all30['MCC'].mean():.4f}")

    plot_pareto_from_summary(
        df_sum, args.runs,
        df_all30["MCC"].mean(), df_base["MCC"].mean(),
        df_all30["Recall"].mean(), df_base["Recall"].mean(),
        args.out,
    )

    # Tabela LaTeX: sensibilidade lambda_reg e wrapper
    tex_sens = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{Análise de sensibilidade de $\\lambda_{{\\text{{reg}}}}$ e comparação de \\textit{{wrappers}} (LDA vs. Regressão Logística) no GA-FS + EA-WE ({args.runs} splits pareados).}}",
        r"\label{tab:sensibilidade_gafs}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Wrapper} & \textbf{$\lambda_{\text{reg}}$} & \textbf{Atributos} & \textbf{Recall (\%)} & \textbf{Acurácia (\%)} & \textbf{F1-Score} & \textbf{MCC} \\",
        r"\midrule",
    ]
    for idx_r, row in df_sum.iterrows():
        if idx_r == len(lambdas):
            tex_sens.append(r"\midrule")
        tex_sens.append(
            f"{row['Wrapper']} & {pt_num(row['Lambda'], 3)} & "
            f"{pt_num(row['n_feats_mean'], 2)} $\\pm$ {pt_num(row['n_feats_std'], 2)} & "
            f"{pt_num(row['Recall_mean'], 2)} $\\pm$ {pt_num(row['Recall_std'], 2)} & "
            f"{pt_num(row['Accuracy_mean'], 2)} $\\pm$ {pt_num(row['Accuracy_std'], 2)} & "
            f"{pt_num(row['F1_mean'], 4)} & "
            f"{pt_num(row['MCC_mean'], 4)} $\\pm$ {pt_num(row['MCC_std'], 4)} \\\\"
        )
    tex_sens += [
        r"\midrule",
        f"Todos (30 atr.) + S-LR & --- & 30{{,}}00 & "
        f"{pt_num(df_all30['Recall'].mean(), 2)} $\\pm$ {pt_num(df_all30['Recall'].std(ddof=ddof), 2)} & "
        f"{pt_num(df_all30['Accuracy'].mean(), 2)} $\\pm$ {pt_num(df_all30['Accuracy'].std(ddof=ddof), 2)} & "
        f"{pt_num(df_all30['F1'].mean(), 4)} & "
        f"{pt_num(df_all30['MCC'].mean(), 4)} $\\pm$ {pt_num(df_all30['MCC'].std(ddof=ddof), 4)} \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]
    with open(os.path.join(args.out, "tabela_sensibilidade_gafs.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex_sens) + "\n")

    # Resumo Ablacao Interna EA-WE v1 vs v2 + Custo Computacional
    v1_w_arr = np.asarray(v1_w_list)
    v2_w_arr = np.asarray(v2_w_list)
    mean_std_w_v1 = float(np.mean(np.std(v1_w_arr, axis=0, ddof=ddof)))
    mean_std_w_v2 = float(np.mean(np.std(v2_w_arr, axis=0, ddof=ddof)))
    std_th_v1 = float(df_ea["V1_Theta"].std(ddof=ddof))
    std_th_v2 = float(df_ea["V2_Theta"].std(ddof=ddof))

    speedup = float(np.mean(times["ea1"]) / max(1e-6, np.mean(times["ea2"])))

    print("\n" + "=" * 78)
    print(f"ABLAÇÃO INTERNA EA-WE (v1 legado vs. v2 simplex + n passos + Brier/L2, n={args.runs}):")
    print("=" * 78)
    print(f"  EA-WE v1 (legado)  : Rec={df_ea['V1_Recall'].mean():.2f}% | MCC={df_ea['V1_MCC'].mean():.4f} | DP médio(w)={mean_std_w_v1:.4f} | DP(θ)={std_th_v1:.4f} | Tempo={np.mean(times['ea1']):.2f}s")
    print(f"  EA-WE v2 (simplex) : Rec={df_ea['V2_Recall'].mean():.2f}% | MCC={df_ea['V2_MCC'].mean():.4f} | DP médio(w)={mean_std_w_v2:.4f} | DP(θ)={std_th_v2:.4f} | Tempo={np.mean(times['ea2']):.2f}s ({speedup:.1f}x mais rápido)")
    print("\nTempo médio por etapa (por split):")
    print(f"  Baseline S-LR (Corr+PCA) : {np.mean(times['base']):.2f}s")
    print(f"  GA-FS (wrapper LDA)      : {np.mean(times['ga_lda']):.2f}s")
    print(f"  GA-FS (wrapper LogReg)   : {np.mean(times['ga_lr']):.2f}s")
    print(f"  7 modelos OOF (10-fold)  : {np.mean(times['oof']):.2f}s")
    print(f"  EA-WE v1 (escalar)       : {np.mean(times['ea1']):.2f}s")
    print(f"  EA-WE v2 (vetorizado)    : {np.mean(times['ea2']):.2f}s")

    # Teste Wilcoxon pareado entre LogReg(lam=0.005) vs LDA(lam=0.03)
    sub_lda03 = df_sens[(df_sens["Wrapper"] == "lda") & (np.isclose(df_sens["Lambda"], 0.03))].sort_values("Split")
    sub_lr005 = df_sens[(df_sens["Wrapper"] == "logreg") & (np.isclose(df_sens["Lambda"], 0.005))].sort_values("Split")
    diff_mcc = sub_lr005["MCC"].values - sub_lda03["MCC"].values
    p_lr_vs_lda = 1.0 if np.allclose(diff_mcc, 0) else float(wilcoxon(diff_mcc, alternative="greater")[1])
    print(f"\nWilcoxon pareado MCC: GA-FS(LogReg, λ=0.005) > GA-FS(LDA, λ=0.030): diff={diff_mcc.mean():+.4f}, p={p_lr_vs_lda:.4f}")

    tex_ea = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{Ablação interna do EA-WE (versão inicial vs. reformulação no simplex com $n$ passos e regularização Brier/$L_2$) e custo computacional médio por partição ($n = {args.runs}$ splits pareados).}}",
        r"\label{tab:ablacao_eawe}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Versão do EA-WE} & \textbf{Recall (\%)} & \textbf{Acurácia (\%)} & \textbf{MCC} & \textbf{DP médio ($w_k$)} & \textbf{DP ($\theta$)} & \textbf{Tempo EA (s)} \\",
        r"\midrule",
        (
            f"EA-WE v1 (1 passo $\\sigma$, sem simplex/Brier) & "
            f"{pt_num(df_ea['V1_Recall'].mean(), 2)} & {pt_num(df_ea['V1_Accuracy'].mean(), 2)} & "
            f"{pt_num(df_ea['V1_MCC'].mean(), 4)} & {pt_num(mean_std_w_v1, 4)} & "
            f"{pt_num(std_th_v1, 4)} & {pt_num(np.mean(times['ea1']), 2)} \\\\"
        ),
        (
            f"\\textbf{{EA-WE v2 (simplex, $n$ passos, Brier/$L_2$)}} & "
            f"\\textbf{{{pt_num(df_ea['V2_Recall'].mean(), 2)}}} & \\textbf{{{pt_num(df_ea['V2_Accuracy'].mean(), 2)}}} & "
            f"\\textbf{{{pt_num(df_ea['V2_MCC'].mean(), 4)}}} & \\textbf{{{pt_num(mean_std_w_v2, 4)}}} & "
            f"\\textbf{{{pt_num(std_th_v2, 4)}}} & \\textbf{{{pt_num(np.mean(times['ea2']), 2)}}} \\\\"
        ),
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\vspace{0.15cm}",
        f"\\footnotesize{{Tempo médio por partição das demais etapas: Baseline S-LR = {pt_num(np.mean(times['base']), 2)}\\,s; "
        f"GA-FS (LDA) = {pt_num(np.mean(times['ga_lda']), 2)}\\,s; GA-FS (LogReg) = {pt_num(np.mean(times['ga_lr']), 2)}\\,s; "
        f"7 classificadores base (OOF 10-fold) = {pt_num(np.mean(times['oof']), 2)}\\,s.}}",
        r"\end{table}",
    ]
    with open(os.path.join(args.out, "tabela_ablacao_eawe_tempo.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex_ea) + "\n")

    print(f"\nConcluído em {time.time() - t0:.1f}s! Arquivos salvos em ./{args.out}/")


if __name__ == "__main__":
    main()
