import warnings

import numpy as np
import pytest
from sklearn.metrics import f1_score, matthews_corrcoef, recall_score

from src.baseline import run_baseline, run_classical_pipeline
from src.comum import (
    CorrelationFilter,
    clinical_objective,
    compute_metrics,
    dividir_treino_teste,
    gerar_oof_e_teste,
    holm_bonferroni,
    load_wbcd,
    tune_threshold_oof,
)
from src.ea_we import run_ea_we
from src.ga_fs import run_ga_fs


@pytest.fixture(scope="module")
def wbcd_split():
    X, y, feature_names = load_wbcd()
    X_tr, X_te, y_tr, y_te = dividir_treino_teste(X, y, seed=1000)
    return X_tr, X_te, y_tr, y_te, feature_names


def test_load_wbcd_shape_and_balance():
    X, y, names = load_wbcd()
    assert X.shape == (569, 30)
    assert len(names) == 30
    assert int(y.sum()) == 212
    assert int((y == 0).sum()) == 357


def test_correlation_filter_no_empty_fallback():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 5))
    y = rng.integers(0, 2, size=100)
    cf = CorrelationFilter(threshold=0.99).fit(X, y)
    assert len(cf.selected_idx_) == 1
    assert cf.transform(X).shape == (100, 1)


def test_correlation_filter_selects_high_corr(wbcd_split):
    X_tr, X_te, y_tr, _, _ = wbcd_split
    cf = CorrelationFilter(threshold=0.70).fit(X_tr, y_tr)
    assert len(cf.selected_idx_) >= 5
    assert cf.transform(X_te).shape == (len(X_te), len(cf.selected_idx_))


def test_holm_bonferroni_properties():
    raw = [0.001, 0.04, 0.03, 0.20]
    adj = holm_bonferroni(raw)
    assert np.all((adj >= raw) & (adj <= 1.0))
    assert np.isclose(adj[0], 0.004)
    assert np.isclose(adj[2], 0.09)
    assert np.isclose(adj[1], 0.09)
    assert np.isclose(adj[3], 0.20)


def test_ga_fs_invariants_and_determinism(wbcd_split):
    X_tr, _, y_tr, _, _ = wbcd_split
    X_arr = X_tr.to_numpy(dtype=float)
    r1 = run_ga_fs(X_arr, y_tr, pop_size=12, n_gen=6, wrapper="lda", seed=123)
    r2 = run_ga_fs(X_arr, y_tr, pop_size=12, n_gen=6, wrapper="lda", seed=123)

    assert np.array_equal(r1["best_mask"], r2["best_mask"])
    assert r1["best_fitness"] == pytest.approx(r2["best_fitness"])
    assert r1["best_mask"].sum() >= 1
    assert len(r1["best_hist"]) == 7
    assert all(r1["best_hist"][i] <= r1["best_hist"][i + 1] + 1e-12 for i in range(6))

    r_lr = run_ga_fs(X_arr, y_tr, pop_size=10, n_gen=4, wrapper="logreg", lam=0.01, seed=123)
    assert r_lr["best_mask"].sum() >= 1
    assert 0.0 <= r_lr["best_fitness"] <= 1.0


def test_ea_we_simplex_bounds_determinism_and_hof_monotonicity():
    rng = np.random.default_rng(7)
    y_tr = np.array([0] * 120 + [1] * 80, dtype=int)
    oof_mat = np.clip(y_tr[:, None] * 0.75 + 0.12 + rng.normal(0, 0.18, size=(200, 7)), 0.0, 1.0)

    e1 = run_ea_we(oof_mat, y_tr, mu=12, lam_off=40, n_gen=15, seed=77)
    e2 = run_ea_we(oof_mat, y_tr, mu=12, lam_off=40, n_gen=15, seed=77)

    assert np.allclose(e1["weights"], e2["weights"])
    assert e1["theta"] == pytest.approx(e2["theta"])
    assert np.all(e1["weights"] >= 0.0)
    assert float(e1["weights"].sum()) == pytest.approx(1.0, abs=1e-9)
    assert 0.25 <= e1["theta"] <= 0.60
    assert all(e1["best_hist"][i] <= e1["best_hist"][i + 1] + 1e-12 for i in range(15))
    assert all(0.002 <= s <= 0.50 for s in e1["sigma_w_hist"])
    assert all(0.002 <= s <= 0.50 for s in e1["sigma_th_hist"])

    # Verificar equivalencia exata da metrica vetorizada vs scikit-learn
    prob = oof_mat @ e1["weights"]
    pred = (prob >= e1["theta"]).astype(int)
    rec = recall_score(y_tr, pred, zero_division=0)
    f1 = f1_score(y_tr, pred, zero_division=0)
    mcc = matthews_corrcoef(y_tr, pred)
    brier = float(np.mean((prob - y_tr) ** 2))
    reg_w = float(np.sum((e1["weights"] - 1.0 / 7.0) ** 2))
    reg_th = float((e1["theta"] - 0.50) ** 2)
    expected_fit = 0.40 * rec + 0.40 * f1 + 0.20 * mcc - 0.25 * brier - 0.05 * reg_w - 0.05 * reg_th
    assert e1["best_fitness"] == pytest.approx(expected_fit, abs=1e-10)


def test_tune_threshold_oof_bounds():
    y = np.array([0] * 50 + [1] * 50)
    p = np.concatenate([np.linspace(0.05, 0.45, 50), np.linspace(0.35, 0.95, 50)])
    th, score = tune_threshold_oof(p, y, lo=0.25, hi=0.60)
    assert 0.25 <= th <= 0.60
    assert score >= clinical_objective(y, (p >= 0.50).astype(int)) - 1e-12


def test_end_to_end_no_future_warnings(wbcd_split):
    X_tr, X_te, y_tr, y_te, _ = wbcd_split
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        res_base = run_baseline(X_tr, X_te, y_tr, y_te, seed=2000, fast=True)
        assert len(res_base["df"]) == 9
        res_nopca = run_classical_pipeline(X_tr, X_te, y_tr, y_te, mode="corr_nopca", seed=2000, fast=True)
        assert 0.0 <= res_nopca["m_slr"]["MCC"] <= 1.0

        oof, te, names = gerar_oof_e_teste(X_tr.to_numpy()[:, :10], y_tr, X_te.to_numpy()[:, :10], seed=2000, fast=True)
        assert oof.shape == (len(y_tr), 7)
        assert te.shape == (len(y_te), 7)
        assert len(names) == 7
        m = compute_metrics(y_te, (te.mean(axis=1) >= 0.5).astype(int), te.mean(axis=1))
        assert set(m.keys()) == {"TP", "FP", "TN", "FN", "Recall", "Accuracy", "Precision", "F1", "AUC", "Jaccard", "MCC"}
