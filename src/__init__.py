"""Pacote modular do sistema CAD evolucionario (GA-FS + EA-WE) na base WBCD."""

from .baseline import build_preprocess_steps, run_baseline, run_classical_pipeline
from .comum import (
    HAS_XGB,
    CorrelationFilter,
    clinical_objective,
    compute_metrics,
    dividir_treino_teste,
    gerar_oof_e_teste,
    get_base_models,
    holm_bonferroni,
    imprimir_metricas,
    load_wbcd,
    tune_threshold_oof,
)
from .ea_we import run_ea_we
from .ga_fs import run_ga_fs

__all__ = [
    "HAS_XGB",
    "CorrelationFilter",
    "build_preprocess_steps",
    "clinical_objective",
    "compute_metrics",
    "dividir_treino_teste",
    "gerar_oof_e_teste",
    "get_base_models",
    "holm_bonferroni",
    "imprimir_metricas",
    "load_wbcd",
    "run_baseline",
    "run_classical_pipeline",
    "run_ea_we",
    "run_ga_fs",
    "tune_threshold_oof",
]
