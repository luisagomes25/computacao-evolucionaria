#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.comum import dividir_treino_teste, load_wbcd
from src.ga_fs import run_ga_fs


def preparar_dados(split_seed=1000):
    X, y, feature_names = load_wbcd()
    X_train, X_test, y_train, y_test = dividir_treino_teste(X, y, seed=split_seed)
    return X_train.to_numpy(dtype=float), X_test.to_numpy(dtype=float), y_train, y_test, feature_names


def main():
    parser = argparse.ArgumentParser(description="Estagio 1 - GA-FS: selecao de atributos binaria")
    parser.add_argument("--seed", type=int, default=1000, help="Semente do split (algo_seed = seed + 1000)")
    parser.add_argument("--fast", action="store_true", help="Modo rapido (pop=20, 20 geracoes)")
    args = parser.parse_args()

    pop_ga = 20 if args.fast else 30
    gen_ga = 20 if args.fast else 40
    algo_seed = args.seed + 1000

    t0 = time.time()
    print("=" * 72)
    print(f"Estagio 1 - GA-FS | pop={pop_ga} | geracoes={gen_ga} | torneio k=3 | "
          f"pc=0.80 | pm=1/30 | elitismo=2 | split_seed={args.seed} | algo_seed={algo_seed}")
    print("=" * 72)

    X_tr, _, y_tr, _, feature_names = preparar_dados(split_seed=args.seed)
    res = run_ga_fs(X_tr, y_tr, pop_size=pop_ga, n_gen=gen_ga, seed=algo_seed)

    print("\nEvolução da melhor fitness (a cada 5 gerações):")
    for g in range(0, len(res["best_hist"]), 5):
        print(f"  Geração {g:2d}: melhor={res['best_hist'][g]:.4f} | média={res['mean_hist'][g]:.4f} | "
              f"entropia={res['entropy_hist'][g]:.3f} bits")

    mask = res["best_mask"]
    cols = np.where(mask == 1)[0]
    print(f"\nMelhor fitness: {res['best_fitness']:.4f}")
    print(f"Cromossomo    : {''.join(map(str, mask))}")
    print(f"Avaliações distintas de fitness (cache): {res['evals']}")
    print(f"\nAtributos clínicos selecionados ({len(cols)} de {len(feature_names)}):")
    for i in cols:
        print(f"  [{i:2d}] {feature_names[i]}")
    print(f"\nConcluído em {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
