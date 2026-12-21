# Sistema CAD Evolucionário para Predição de Câncer de Mama (WBCD)

**Reescrita evolucionária do pipeline de Laghmati et al. (2024) com GA-FS + EA-WE**

| | |
|---|---|
| **Autor** | Luís Felipe de Arruda Gomes |
| **Disciplina** | Computação Evolucionária |
| **Instituição** | UABJ/UFRPE |
| **Professor** | Prof. Ygor Amaral B. L. de Sena |
| **Base de dados** | Wisconsin Breast Cancer Diagnostic (WBCD): 569 amostras, 30 atributos, 212 malignos / 357 benignos |

---

## ⚡ Comparação rápida: SEM vs. COM Computação Evolucionária

Dois scripts **100% independentes** (autocontidos, não dependem de `src/` nem de `experimento_ce_cancer_mama.py`) deixam explícito **onde estão** e **onde NÃO estão** os algoritmos evolucionários. Ambos usam a mesma base WBCD, a mesma divisão 80/20 estratificada (`random_state=42`) e os mesmos 7 classificadores base.

| Script | Algoritmos evolucionários? | O que faz |
|---|---|---|
| [`codigo_sem_evolucionario.py`](codigo_sem_evolucionario.py) | ❌ **Nenhum** | Pipeline clássico de Laghmati et al. (2024): filtro \|r\| > 0,70 → PCA 95% → 7 classificadores → Voto Majoritário (peso 1/7) e Stacking S-LR, ambos com limiar fixo θ = 0,50 |
| [`codigo_com_evolucionario.py`](codigo_com_evolucionario.py) | ✅ **Dois** (blocos marcados com `#####`) | **AE 1 — GA-FS** (`ga_selecao_atributos`): GA binário seleciona os atributos, sem PCA · **AE 2 — EA-WE** (`ea_ensemble_ponderado`): AE real auto-adaptativo aprende os pesos w1..w7 e o limiar θ |

```bash
source .venv/bin/activate

# ANTES — sem Computação Evolucionária (~5 s)
python codigo_sem_evolucionario.py

# DEPOIS — com GA-FS + EA-WE (~30 s); padrão --seed 1016 = Run 17 do experimento
python codigo_com_evolucionario.py
python codigo_com_evolucionario.py --seed 1000   # qualquer outra execução: Run r = seed - 999
```

Resultado esperado no conjunto de teste (42 malignos, 72 benignos):

| Script | Atributos usados | Combinação / limiar | Recall (%) | Acurácia (%) | F1 | MCC | FN | FP |
|---|---|---|---|---|---|---|---|---|
| `codigo_sem_evolucionario.py` (S-LR) | 8 (\|r\| > 0,70) → 2 componentes PCA | Regressão Logística, θ = 0,50 | 90.48 | 95.61 | 0.9383 | 0.9058 | 4 | 1 |
| `codigo_com_evolucionario.py --seed 1016` | 10 atributos clínicos (GA-FS) | Pesos evoluídos, θ = 0,4694 | 97.62 | 99.12 | 0.9880 | 0.9812 | 1 | 0 |

> [!NOTE]
> A semente 1016 (Run 17) é a **melhor** das 30 execuções. A média das 30 execuções (Recall 94,29 ± 2,47%, MCC 0,9382 ± 0,0235) está na [Seção 5](#5-resultados-30-execuções-independentes-conjunto-de-teste-da-wbcd).

---

## 1. Visão geral

O artigo de referência (Laghmati et al., 2024) propõe um sistema de apoio ao diagnóstico (CAD) com:
**filtro de correlação (|Corr| > 0,7) → PCA (95% da variância) → 7 classificadores → ensemble MV / S-LR com limiar fixo 0,50**.

Este projeto substitui as duas etapas "manuais" desse pipeline por **dois algoritmos evolucionários**:

```mermaid
flowchart LR
    A["WBCD (30 atributos)"] --> B["Estágio 1: GA-FS<br/>GA binário seleciona atributos"]
    B --> C["7 classificadores base<br/>RF, XGBoost, AdaBoost, DT, SVM, k-NN, MLP"]
    C --> D["Estágio 2: EA-WE<br/>EA real auto-adaptativo aprende w1..w7 e theta"]
    D --> E["Diagnóstico: Maligno / Benigno"]
```

---

## 2. Estrutura do repositório

```text
.
├── README.md                          # este arquivo
├── requirements.txt                   # dependências Python
├── .gitignore
├── codigo_sem_evolucionario.py        # ANTES: pipeline clássico, SEM algoritmos evolucionários (autocontido)
├── codigo_com_evolucionario.py        # DEPOIS: GA-FS + EA-WE, COM algoritmos evolucionários (autocontido)
├── experimento_ce_cancer_mama.py      # experimento COMPLETO (30 execuções + gráficos + tabelas LaTeX)
├── src/                               # versão didática, separada por etapa
│   ├── comum.py                       # dados, split 80/20, 7 modelos e métricas (parte comum)
│   ├── 01_baseline_laghmati.py        # pipeline original: run_baseline()
│   ├── 02_ga_selecao_atributos.py     # Estágio 1 — GA-FS: run_ga_fs()
│   └── 03_ea_ensemble_ponderado.py    # Estágio 2 — EA-WE: run_ea_we()
├── latex/                             # fontes do artigo (main.tex, referencias.bib)
└── resultados_artigo/                 # CSVs, tabelas .tex e figuras (PDF/PNG) das 30 execuções
```

> O código dos algoritmos em `src/` é **idêntico** ao de `experimento_ce_cancer_mama.py`. Com a mesma semente, os scripts de `src/` reproduzem exatamente a execução correspondente do experimento completo (ex.: `--seed 1000` = execução 1 de `resultados_artigo/gafs_eawe_runs.csv`).

---

## 3. Artigo Original vs. Proposta Evolucionária

| Etapa | Artigo Original (Laghmati et al., 2024) | Proposta Evolucionária (GA-FS + EA-WE) | Onde está a diferença |
|---|---|---|---|
| **Seleção de atributos** | Filtro univariado: Pearson \|r\| > 0,70 com a classe (8 atributos na WBCD) | **GA binário (GA-FS)**: busca multivariada de subconjuntos, fitness = 0,5·Recall + 0,5·F1 − 0,03·(n/30) via LDA em 5-fold | Original: `run_baseline()` em `src/01_baseline_laghmati.py` · Proposta: `run_ga_fs()` em `src/02_ga_selecao_atributos.py` |
| **Redução de dimensionalidade** | PCA retendo 95% da variância (2 componentes na WBCD) | **Sem PCA**: o modelo usa os atributos clínicos originais (interpretáveis) | `run_baseline()` (PCA) vs. `preparar_dados()` em `src/02_ga_selecao_atributos.py` (só padronização) |
| **Classificadores base** | RF, XGBoost, AdaBoost, DT, SVM, k-NN, MLP | **Mesmos 7 modelos e hiperparâmetros** (comparação justa) | `get_base_models()` em `src/comum.py` |
| **Combinação do ensemble** | MV (pesos iguais) e S-LR (stacking com Regressão Logística) | **Ensemble ponderado evoluído (EA-WE)**: pesos w1..w7 aprendidos por EA real | Original: `run_baseline()` · Proposta: `run_ea_we()` em `src/03_ea_ensemble_ponderado.py` |
| **Limiar de decisão** | Fixo em 0,50 | **Evoluído** junto com os pesos: θ ∈ [0,25; 0,75] | Gene `x[k]` em `run_ea_we()` (`clip_ind()` e `evaluate()`) |
| **Critério de otimização** | Implícito (log-loss da Regressão Logística / voto) | Fitness clínica explícita: 0,4·Recall + 0,4·F1 + 0,2·MCC (prioriza detectar malignos) | `evaluate()` dentro de `run_ea_we()` |
| **Dados usados para otimizar** | Treino | Probabilidades **out-of-fold** do treino (o teste nunca é visto) | `gerar_oof_e_teste()` em `src/comum.py` |
| **Protocolo experimental** | Execução única e determinística do pipeline (seed 42) nesta reimplementação | **30 execuções independentes** (sementes 1000..1029) + teste de Wilcoxon unilateral | `main()` em `experimento_ce_cancer_mama.py` |

---

## 4. As 8 decisões de projeto dos algoritmos evolucionários

| # | Decisão de projeto | Estágio 1 — GA-FS (`run_ga_fs`) | Estágio 2 — EA-WE (`run_ea_we`) |
|---|---|---|---|
| 1 | **Representação** | Binária, 30 bits (bit *i* = 1 ⇒ atributo *i* selecionado) | Real: ⟨w1, …, w7, θ, σ⟩ (7 pesos, limiar e passo de mutação) |
| 2 | **Função de fitness** | 0,5·Recall + 0,5·F1 − 0,03·(n_atributos/30), com LDA em CV estratificada 5-fold no treino (cache de avaliações) | 0,4·Recall + 0,4·F1 + 0,2·MCC do ensemble 1[Σ wᵢ·pᵢ ≥ θ] sobre as probabilidades out-of-fold |
| 3 | **Inicialização** | Aleatória uniforme, P(bit = 1) = 0,5; população de 30 | wᵢ ~ U(0, 1), θ ~ U(0,35; 0,65), σ ~ U(0,08; 0,25); μ = 20 |
| 4 | **Seleção de pais** | Torneio com k = 3 | Torneio binário (k = 2) |
| 5 | **Recombinação** | Cruzamento uniforme, pc = 0,80 | BLX-α (α = 0,5) em w e θ; média aritmética em σ |
| 6 | **Mutação** | Bit-flip, pm = 1/30 (≈ 1 bit por indivíduo) | Auto-adaptativa: σ' = max(0,005; σ·e^(τ·N(0,1))), τ = 1/√8 (log-normal), depois x' = x + σ'·N(0, I) (gaussiana) |
| 7 | **Seleção de sobreviventes** | Geracional com elitismo dos 2 melhores | (μ, λ) = (20, 100) + 1 elitista (melhor pai + 19 melhores filhos) |
| 8 | **Critério de parada** | 40 gerações | 60 gerações |

**Justificativas resumidas**

1. **Representação** — o bit-string é a codificação natural de "usar ou não usar" cada atributo; já pesos e limiar são contínuos, por isso o EA-WE usa genes reais, e σ no cromossomo permite auto-adaptação.
2. **Fitness** — Recall é a métrica clínica crítica (falso negativo = câncer não detectado); F1 e MCC evitam a solução trivial "tudo maligno". A penalidade de 0,03 no GA-FS favorece subconjuntos menores; a LDA é rápida e determinística, viabilizando ~700 avaliações por execução.
3. **Inicialização** — uniforme para máxima diversidade inicial; θ começa perto de 0,5 (o valor do artigo) e o EA decide se deve deslocá-lo.
4. **Seleção de pais** — torneio é invariante à escala da fitness; k = 3 dá pressão moderada no GA e k = 2 mantém pressão baixa no EA, que já é elitista na sobrevivência.
5. **Recombinação** — o cruzamento uniforme não tem viés posicional (a ordem dos atributos é arbitrária); o BLX-0,5 explora além do segmento entre os pais.
6. **Mutação** — pm = 1/L é o valor clássico; a mutação log-normal ajusta σ sozinha: passos grandes no início (exploração) e pequenos no fim (refinamento) — ver `resultados_artigo/fig_convergencia_eawe_sigma.png`.
7. **Sobreviventes** — o elitismo garante que a melhor solução nunca se perca; a estratégia (μ, λ) com λ/μ = 5 descarta pais antigos e favorece a auto-adaptação de σ.
8. **Parada** — orçamento fixo de gerações, o que garante custo computacional igual entre as 30 execuções; as curvas de convergência (`fig_convergencia_gafs.png` e `fig_convergencia_eawe_sigma.png`) permitem verificar a estabilização da melhor fitness dentro desse orçamento.

---

## 5. Resultados (30 execuções independentes, conjunto de teste da WBCD)

### 5.1 Comparação geral — fonte: `resultados_artigo/tabela_comparativa.tex`

| Abordagem | Recall (%) | Acurácia (%) | Precisão (%) | F1-Score | AUC | Jaccard (%) | MCC |
|---|---|---|---|---|---|---|---|
| Baseline MV (Corr>0.7 + PCA) | 90.48 | 95.61 | 97.44 | 0.9383 | 0.9937 | 88.37 | 0.9058 |
| Baseline S-LR (Corr>0.7 + PCA) | 90.48 | 95.61 | 97.44 | 0.9383 | 0.9921 | 88.37 | 0.9058 |
| GA-FS + MV | 91.27 ± 2.75 | 96.61 ± 1.15 | 99.48 ± 1.05 | 0.9518 ± 0.0166 | 0.9945 ± 0.0034 | 90.85 ± 3.05 | 0.9280 ± 0.0244 |
| GA-FS + S-LR | 93.97 ± 2.78 | 97.46 ± 1.37 | 99.08 ± 1.53 | 0.9644 ± 0.0194 | 0.9943 ± 0.0033 | 93.19 ± 3.59 | 0.9456 ± 0.0294 |
| **GA-FS + EA-WE (Proposta)** | **94.29 ± 2.47** | 97.11 ± 1.11 | 97.85 ± 2.39 | 0.9600 ± 0.0152 | 0.9936 ± 0.0035 | 92.34 ± 2.81 | 0.9382 ± 0.0235 |

*Baselines: execução única (determinística). Linhas GA-FS: média ± desvio-padrão em 30 execuções.*

### 5.2 Proposta vs. Baseline S-LR com teste de Wilcoxon — fonte: `resultados_artigo/resumo_estatistico.csv`

Teste de postos sinalizados de Wilcoxon unilateral (H₁: GA-FS + EA-WE > Baseline S-LR), n = 30.

| Métrica | Baseline S-LR | GA-FS + EA-WE (média ± dp) | p-valor (Wilcoxon) |
|---|---|---|---|
| Recall (%) | 90.4762 | 94.2857 ± 2.4696 | 6.51 × 10⁻⁶ |
| Acurácia (%) | 95.6140 | 97.1053 ± 1.1084 | 1.72 × 10⁻⁵ |
| Precisão (%) | 97.4359 | 97.8534 ± 2.3922 | 2.84 × 10⁻³ |
| F1-Score | 0.9383 | 0.9600 ± 0.0152 | 4.05 × 10⁻⁶ |
| AUC | 0.9921 | 0.9936 ± 0.0035 | 1.03 × 10⁻² |
| Jaccard (%) | 88.3721 | 92.3447 ± 2.8066 | 2.99 × 10⁻⁶ |
| MCC | 0.9058 | 0.9382 ± 0.0235 | 1.85 × 10⁻⁶ |

Todas as 7 métricas apresentam melhora estatisticamente significativa ao nível de 5% (p < 0,05).

### 5.3 Outros números das 30 execuções — fonte: `resultados_artigo/gafs_eawe_runs.csv` e `tabela_pesos_ensemble.tex`

- **Atributos selecionados pelo GA-FS:** 9,83 ± 1,98 de 30 (mín. 6, máx. 14), sem PCA — contra 8 atributos → 2 componentes principais no baseline.
- **Limiar θ aprendido pelo EA-WE:** 0,4332 ± 0,0886 (amostral; mín. 0,25, máx. 0,5663) — em média abaixo de 0,50, o que favorece o Recall.
- **Falsos negativos no teste (de 42 malignos):** 2,40 ± 1,04 na proposta, contra 4 no baseline S-LR.
- **Pesos médios do EA-WE:** MLP 0,2178 · SVM 0,2014 · k-NN 0,1535 · AdaBoost 0,1430 · RF 0,1161 · DT 0,0902 · XGBoost 0,0781.

Figuras em `resultados_artigo/`: convergência do GA-FS e entropia genotípica, convergência do EA-WE e auto-adaptação de σ, frequência dos atributos, pesos do ensemble, matrizes de confusão, curvas ROC e boxplots.

---

## 6. Como executar

### 6.1 Criar o ambiente virtual e instalar as dependências

```bash
cd ~/"computacao evolucionaria"        # ou a pasta onde o repositório foi clonado
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

> No macOS, o XGBoost pode exigir o OpenMP: `brew install libomp`. Se o XGBoost não estiver disponível, o código usa `GradientBoostingClassifier` automaticamente.

### 6.2 Scripts didáticos (`src/`) — execute a partir da raiz do projeto

```bash
# Pipeline original de Laghmati et al. (2024): Corr>0.7 + PCA + 7 modelos + MV/S-LR (limiar 0.50)
python src/01_baseline_laghmati.py

# Estágio 1 — GA-FS: melhor fitness e atributos clínicos selecionados
python src/02_ga_selecao_atributos.py --seed 1000

# Estágio 2 — EA-WE (executa o GA-FS antes): pesos, limiar theta e métricas no teste
python src/03_ea_ensemble_ponderado.py --seed 1000
```

- `--seed N`: semente (o experimento completo usa `1000 + r`, r = 0..29; `1000` = execução 1).
- `--fast`: versão reduzida, para conferir rapidamente que tudo funciona.

### 6.3 Experimento completo (30 execuções + figuras + tabelas LaTeX)

```bash
# Reproduz o artigo (ATENÇÃO: sobrescreve os arquivos de resultados_artigo/)
python experimento_ce_cancer_mama.py --runs 30 --out resultados_artigo

# Teste rápido sem sobrescrever os resultados oficiais
python experimento_ce_cancer_mama.py --runs 3 --fast --out resultados_teste
```

### 6.4 Compilar o artigo

```bash
cd latex
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## 7. Referência

LAGHMATI, S.; HAMIDA, S.; HICHAM, K.; CHERRADI, B.; TMIRI, A. An improved breast cancer disease prediction system using ML and PCA. *Multimedia Tools and Applications*, v. 83, n. 11, p. 33785–33821, 2024. DOI: [10.1007/s11042-023-16874-w](https://doi.org/10.1007/s11042-023-16874-w).
