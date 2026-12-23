# Sistema CAD Evolucionário para Predição de Câncer de Mama (WBCD)

Reescrita evolucionária do pipeline de Laghmati et al. (2024) usando dois algoritmos evolucionários acoplados (**GA-FS** e **EA-WE**), validada em **30 splits estratificados 80/20 pareados**, sem *data leakage* interno e com estudo de ablação completo.

- **Autores:** Luís Felipe de Arruda Gomes, Vinícius Rodrigues Santana
- **Disciplina:** Computação Evolucionária (Prof. Ygor Amaral B. L. de Sena)
- **Instituição:** UABJ/UFRPE
- **Base:** Wisconsin Breast Cancer Diagnostic (WBCD), 569 amostras, 30 atributos numéricos, 212 malignos e 357 benignos

## Comparação direta: sem e com Computação Evolucionária

Os scripts [`codigo_sem_evolucionario.py`](codigo_sem_evolucionario.py) e [`codigo_com_evolucionario.py`](codigo_com_evolucionario.py) importam diretamente o pacote compartilhado [`src/`](src/) e executam sobre o mesmo split estratificado 80/20 (`--seed 1000` por padrão = Split 1 do experimento pareado; `algo_seed = seed + 1000`), com os mesmos sete classificadores base (RF, XGBoost, AdaBoost, DT, SVM calibrado, k-NN e MLP).

| Script | Algoritmos evolucionários | Pipeline executado |
|---|---|---|
| [`codigo_sem_evolucionario.py`](codigo_sem_evolucionario.py) | Nenhum | `Pipeline` sem vazamento: filtro `\|r\| > 0,70`, `StandardScaler`, PCA (95% da variância), 7 classificadores, Voto Majoritário (peso 1/7) e Stacking S-LR, ambos com limiar fixo `theta = 0,50` |
| [`codigo_com_evolucionario.py`](codigo_com_evolucionario.py) | Dois (GA-FS e EA-WE) | GA binário (`run_ga_fs`) seleciona atributos sem PCA (escalonamento interno por fold); ES real auto-adaptativa (`run_ea_we`) ajusta pesos no simplex canônico `w1..w7` e limiar `theta` |

```bash
# Ative o ambiente virtual (.venv\Scripts\activate no Windows)
source .venv/bin/activate

# Pipeline clássico, sem Computação Evolucionária (~6 s)
python codigo_sem_evolucionario.py --seed 1000

# Proposta com GA-FS + EA-WE (~15 s)
python codigo_com_evolucionario.py --seed 1000
```

Resultado no Split 1 (`--seed 1000`, conjunto de teste com 42 malignos e 72 benignos):

| Script | Atributos usados | Combinação e limiar | Recall (%) | Acurácia (%) | F1 | Jaccard (%) | MCC | FN | FP |
|---|---|---|---|---|---|---|---|---|---|
| `codigo_sem_evolucionario.py --seed 1000` (S-LR) | 8 (`\|r\| > 0,70`) reduzidos a 2 componentes PCA | Regressão Logística, `theta = 0,50` | 95,24 | 95,61 | 0,9412 | 88,89 | 0,9064 | 2 | 3 |
| `codigo_com_evolucionario.py --seed 1000` | 12 atributos clínicos originais (GA-FS) | Pesos evoluídos no simplex, `theta = 0,4917` | 97,62 | 99,12 | 0,9880 | 97,62 | 0,9812 | 1 | 0 |

As médias e desvios-padrão amostrais nos **30 splits estratificados pareados** (junto com toda a ablação e testes de Wilcoxon pareados com correção de Holm-Bonferroni) estão na Seção 5.

## 1. Visão geral

O sistema proposto por Laghmati et al. (2024) aplica um filtro univariado de correlação (`|r| > 0,70`), projeta os atributos selecionados via PCA (retendo 95% da variância), treina sete classificadores supervisionados e combina suas saídas por voto majoritário ou *stacking* com regressão logística, mantendo o limiar de classificação fixo em `0,50`.

Neste repositório, as duas etapas fixas do pipeline são substituídas por dois algoritmos evolucionários acoplados:

```mermaid
flowchart LR
    A["WBCD (30 atributos)"] --> B["Estágio 1: GA-FS<br/>GA binário seleciona atributos (CV 5-fold sem leakage)"]
    B --> C["7 classificadores base<br/>RF, XGBoost, AdaBoost, DT, SVM, k-NN, MLP"]
    C --> D["Estágio 2: EA-WE<br/>ES (mu, lambda) + simplex + n passos sigma"]
    D --> E["Diagnóstico: Maligno / Benigno"]
```

## 2. Estrutura do repositório

```text
.
├── README.md
├── requirements.txt                   # versões exatas fixadas para reprodutibilidade
├── .gitignore
├── artigo_computacao_evolucionaria.pdf
├── codigo_sem_evolucionario.py        # CLI comparativo do baseline clássico
├── codigo_com_evolucionario.py        # CLI comparativo da proposta GA-FS + EA-WE
├── experimento_ce_cancer_mama.py      # experimento completo (30 splits pareados, ablação, gráficos e .tex)
├── analise_sensibilidade_gafs.py      # fronteira de Pareto (lambda_reg x LDA/LogReg) e ablação interna EA-WE
├── .github/workflows/ci.yml           # CI no GitHub Actions executando pytest
├── src/                               # pacote único compartilhado (sem duplicação de código)
│   ├── __init__.py
│   ├── comum.py                       # dados, CorrelationFilter, métricas, Holm-Bonferroni, 7 modelos e OOF
│   ├── baseline.py                    # pipelines clássicos sem leakage (Corr+PCA, Corr sem PCA, Todos 30)
│   ├── ga_fs.py                       # Estágio 1 (GA-FS): run_ga_fs()
│   ├── ea_we.py                       # Estágio 2 (EA-WE): run_ea_we()
│   ├── 01_baseline_laghmati.py        # CLI modular do baseline
│   ├── 02_ga_selecao_atributos.py     # CLI modular do GA-FS
│   └── 03_ea_ensemble_ponderado.py    # CLI modular do EA-WE
├── tests/
│   └── test_pipeline.py               # suíte pytest (invariantes, simplex, determinismo e zero FutureWarnings)
├── latex/                             # fontes do artigo (main.tex, referencias.bib)
└── resultados_artigo/                 # CSVs, tabelas .tex e figuras (PDF/PNG) dos 30 splits pareados
```

## 3. Baseline original vs. proposta evolucionária

| Etapa | Laghmati et al. (2024) | Proposta (GA-FS + EA-WE) | Referência no código |
|---|---|---|---|
| Seleção de atributos | Filtro univariado `\|r\| > 0,70` (~8 atributos na WBCD) | GA binário (GA-FS), busca multivariada com LDA em CV 5-fold | `run_classical_pipeline()` em [`src/baseline.py`](src/baseline.py) vs. `run_ga_fs()` em [`src/ga_fs.py`](src/ga_fs.py) |
| Redução de dimensionalidade | PCA com 95% da variância (2 componentes na WBCD) | Sem PCA; mantém os atributos clínicos originais | `build_preprocess_steps()` em [`src/baseline.py`](src/baseline.py) |
| Prevenção de vazamento | Filtro/Scaler/PCA ajustados dentro de cada fold via `Pipeline` | `StandardScaler` ajustado estritamente dentro de cada fold da CV (5-fold GA e 10-fold OOF) | `run_ga_fs()` e `gerar_oof_e_teste()` |
| Classificadores base | RF, XGBoost, AdaBoost, DT, SVM (calibrado), k-NN, MLP | Mesmos 7 modelos e hiperparâmetros | `get_base_models()` em [`src/comum.py`](src/comum.py) |
| Combinação do ensemble | MV (voto duro 1/7) e S-LR (regressão logística) | Ensemble ponderado no simplex evoluído por ES real (EA-WE) | `run_ea_we()` em [`src/ea_we.py`](src/ea_we.py) |
| Limiar de decisão | Fixo em `0,50` | Evoluído junto com os pesos em `[0,25; 0,60]` | `repair_ind()` em [`src/ea_we.py`](src/ea_we.py) |
| Função objetivo | Implícita (log-loss da regressão logística ou voto) | `0,4*Recall + 0,4*F1 + 0,2*MCC - 0,25*Brier - 0,05*||w - 1/7||² - 0,05*(theta - 0,5)²` | `evaluate_batch()` em [`src/ea_we.py`](src/ea_we.py) |
| Protocolo de avaliação | 30 splits estratificados 80/20 pareados | Mesmos 30 splits pareados + Wilcoxon pareado com correção de Holm-Bonferroni | `main()` em [`experimento_ce_cancer_mama.py`](experimento_ce_cancer_mama.py) |

## 4. Componentes e parâmetros dos algoritmos evolucionários

Os dois estágios são formulados como problemas de otimização restrita (COP), seguindo Eiben e Smith (2015). O GA-FS resolve um problema combinatório discreto sobre `2^30 - 1` subconjuntos factíveis (`||b||_1 >= 1`), e o EA-WE resolve um problema contínuo restrito sobre o simplex canônico de pesos ($\sum w_k = 1$, $w_k \ge 0$) e o limiar clínico $\theta \in [0{,}25;\, 0{,}60]$.

| Componente | Estágio 1: GA-FS (`run_ga_fs`) | Estágio 2: EA-WE (`run_ea_we`) |
|---|---|---|
| Representação | Binária, `L = 30` bits | Real `<w1..w7, theta, sigma1..sigma8>`, simplex canônico + `n = 8` passos |
| Fitness | `0,5*Recall + 0,5*F1 - 0,03*(n_atributos/30)`, LDA em CV 5-fold (com cache) | `0,4*Recall + 0,4*F1 + 0,2*MCC - 0,25*Brier - 0,05*||w-1/7||² - 0,05*(theta-0,5)²` (OOF 10-fold, vetorizada) |
| Inicialização | Aleatória, `P(bit = 1) = 0,5` | `w ~ Dirichlet(1..1)`, `theta ~ U(0,35; 0,60)`, `sigma_w ~ U(0,04; 0,15)`, `sigma_theta ~ U(0,02; 0,08)` |
| População e filhos | `N = 30`, 28 filhos por geração | `mu = 20` pais, `lambda_off = 100` filhos (razão 5:1) |
| Seleção de pais | Torneio (`k = 3`) | Uniforme aleatória entre os `mu` pais (ES canônica) |
| Recombinação | Uniforme (`p_c = 0,80`, limiar `0,5` por gene) | `BLX-alpha` (`alpha = 0,5`, `p_c = 1,00`) em `x`; média aritmética em `sigma` |
| Mutação | Bit-flip (`p_m = 1/30 ~= 0,0333`) | Log-normal não-correlacionada com `n` passos (`tau' = 1/sqrt(16)`, `tau = 1/sqrt(2*sqrt(8))`, `sigma in [0,002; 0,50]`), depois gaussiana em `x` + reparo no simplex |
| Sobreviventes | Geracional com elitismo dos 2 melhores | `(mu, lambda)` pura + *Hall-of-Fame* externo de tamanho 1 |
| Término e avaliações | 40 gerações (`<= 1.150` brutas; média de `757,6` distintas com cache) | 60 gerações (`6.020` avaliações vetorizadas) |

## 5. Resultados (30 splits estratificados 80/20 pareados na WBCD)

### 5.1 Estudo de ablação completo (`resultados_artigo/tabela_comparativa.tex`)

| Abordagem | Recall (%) | Acurácia (%) | Precisão (%) | F1-Score | AUC | Jaccard (%) | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline MV (`Corr>0,7 + PCA`) | 89,29 ± 5,30 | 94,15 ± 2,46 | 94,67 ± 3,90 | 0,9179 ± 0,0355 | 0,9825 ± 0,0114 | 85,02 ± 6,04 | 0,8746 ± 0,0532 |
| Baseline S-LR (`Corr>0,7 + PCA`) | 89,92 ± 4,36 | 94,42 ± 2,09 | 94,75 ± 3,34 | 0,9220 ± 0,0297 | 0,9828 ± 0,0109 | 85,66 ± 5,07 | 0,8801 ± 0,0450 |
| `Corr>0,7 sem PCA + S-LR` | 92,14 ± 4,06 | 95,96 ± 1,64 | 96,82 ± 2,46 | 0,9436 ± 0,0236 | 0,9868 ± 0,0079 | 89,41 ± 4,24 | 0,9136 ± 0,0352 |
| `Todos (30 atr.) + S-LR` | 97,30 ± 2,56 | 98,39 ± 1,26 | 98,36 ± 2,18 | 0,9780 ± 0,0173 | 0,9954 ± 0,0049 | 95,75 ± 3,28 | 0,9657 ± 0,0269 |
| `GA-FS + MV` | 94,92 ± 3,11 | 97,05 ± 1,62 | 97,05 ± 2,59 | 0,9594 ± 0,0225 | 0,9933 ± 0,0072 | 92,28 ± 4,13 | 0,9367 ± 0,0348 |
| `GA-FS + S-LR (θ = 0,50)` | 95,32 ± 2,96 | 97,34 ± 1,33 | 97,48 ± 2,56 | 0,9634 ± 0,0185 | 0,9936 ± 0,0072 | 93,00 ± 3,44 | 0,9432 ± 0,0285 |
| `GA-FS + S-LR (θ ajustado)` | 95,95 ± 3,20 | 97,43 ± 1,32 | 97,13 ± 2,75 | 0,9648 ± 0,0183 | 0,9936 ± 0,0072 | 93,26 ± 3,41 | 0,9453 ± 0,0281 |
| **GA-FS + EA-WE (Proposta)** | **95,48 ± 3,77** | **97,22 ± 1,61** | **97,05 ± 2,94** | **0,9619 ± 0,0227** | **0,9934 ± 0,0073** | **92,74 ± 4,18** | **0,9409 ± 0,0344** |

### 5.2 Testes de Wilcoxon pareados com correção de Holm-Bonferroni

Comparação principal (`resultados_artigo/resumo_estatistico.csv`, $H_1$: `GA-FS + EA-WE > Baseline S-LR`, $n = 30$ splits pareados): todas as sete métricas tiveram ganho estatisticamente significativo mesmo após ajuste de Holm-Bonferroni ($p_{\text{Holm}} < 0{,}01$):

| Métrica | Baseline S-LR | GA-FS + EA-WE | Ganho médio | $p$-valor bruto | $p$-valor Holm |
|---|---:|---:|---:|---:|---:|
| Recall (%) | 89,92 ± 4,36 | 95,48 ± 3,77 | +5,56 p.p. | `1,84e-6` | `1,10e-5` |
| Acurácia (%) | 94,42 ± 2,09 | 97,22 ± 1,61 | +2,81 p.p. | `4,66e-6` | `1,30e-5` |
| Precisão (%) | 94,75 ± 3,34 | 97,05 ± 2,94 | +2,30 p.p. | `5,52e-3` | `5,52e-3` |
| F1-Score | 0,9220 ± 0,0297 | 0,9619 ± 0,0227 | +0,0399 | `2,60e-6` | `1,30e-5` |
| AUC | 0,9828 ± 0,0109 | 0,9934 ± 0,0073 | +0,0106 | `1,06e-6` | `7,43e-6` |
| Jaccard (%) | 85,66 ± 5,07 | 92,74 ± 4,18 | +7,08 p.p. | `2,60e-6` | `1,30e-5` |
| MCC | 0,8801 ± 0,0450 | 0,9409 ± 0,0344 | +0,0608 | `2,60e-6` | `1,30e-5` |

Principais conclusões da ablação pareada (`resultados_artigo/comparacoes_pareadas_ablacao.csv`):
- **Remoção do PCA (`Corr>0,7 sem PCA` vs. `Baseline S-LR`)**: ganho significativo nas 7 métricas ($p_{\text{Holm}} < 0{,}001$, MCC `0,8801 -> 0,9136`).
- **Valor do GA-FS (`GA-FS + S-LR` vs. `Corr>0,7 sem PCA`)**: ganho significativo adicional em 6/7 métricas ($p_{\text{Holm}} \le 0{,}0012$, MCC `0,9136 -> 0,9432`), usando `10,23 ± 1,65` atributos clínicos (mínimo 7, máximo 14).
- **Trade-off de parcimônia (`GA-FS` vs. `Todos 30 atr.`)**: usar todos os 30 atributos atinge MCC `0,9657`, significativamente acima do GA-FS ($p_{\text{Holm}} = 0{,}0007$), quantificando o compromisso entre reduzir 66% dos atributos para interpretabilidade clínica e maximizar desempenho bruto.
- **Combinação do ensemble (`GA-FS + EA-WE` vs. `GA-FS + S-LR`)**: desempenho estatisticamente equivalente ($p_{\text{Holm}} \ge 0{,}42$ bilateral em todas as métricas), com o EA-WE oferecendo pesos não negativos no simplex diretamente interpretáveis (`MLP 0,2031 ± 0,0559`, `SVM 0,1917 ± 0,0528`, `k-NN 0,1416 ± 0,0554`, `RF 0,1363 ± 0,0334`, `XGBoost 0,1213 ± 0,0438`, `AdaBoost 0,1155 ± 0,0426`, `DT 0,0906 ± 0,0567`) e limiar clínico adaptado `theta = 0,4680 ± 0,0751`, reduzindo falsos negativos médios de `4,23 ± 1,83` para `1,90 ± 1,58` (3 splits com classificação perfeita: 0 FN e 0 FP).

### 5.3 Fronteira de Pareto ($\lambda_{\text{reg}}$ e *Wrapper*), Ablação Interna do EA-WE e Custo Computacional

Em 15 splits pareados (`analise_sensibilidade_gafs.py`), a varredura de $\lambda_{\text{reg}} \in \{0{,}000;\, 0{,}005;\, 0{,}015;\, 0{,}030;\, 0{,}050\}$ comparando *wrappers* `LDA` e `LogReg` mostrou que:
- **`GA-FS (LogReg, λ = 0,000) + EA-WE`**: seleciona `17,27 ± 2,02` atributos (-42,4%) e atinge **Recall `96,83% ± 2,65%`**, **Acurácia `97,78% ± 1,59%`** e **MCC `0,9526 ± 0,0339`** (muito próximo de `Todos 30 atr.`: Recall `97,14%`, MCC `0,9602`).
- **`GA-FS (LogReg, λ = 0,015) + EA-WE`**: seleciona `11,07 ± 2,63` atributos (-63,1%) com **MCC `0,9477`** e **Acurácia `97,54%`**, dominando todos os pontos da curva `LDA` (`resultados_artigo/fig_pareto_gafs_lambda.png`).
- **Ablação interna do EA-WE (`v1` legado vs. `v2` simplex + $n$ passos + Brier/$L_2$)**: o desvio-padrão médio dos pesos caiu **47,3%** (`0,1081 -> 0,0570`) e o tempo do Estágio 2 caiu de **`28,91 s` para `0,32 s`** (**89,1× mais rápido**), levando o pipeline completo a `~22,2 s/split` contra `9,33 s/split` do Baseline S-LR.

## 6. Como executar

### 6.1 Ambiente virtual e dependências

```bash
cd computacao-evolucionaria
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 6.2 Testes automatizados (`pytest`)

```bash
pip install pytest
pytest -v
```

### 6.3 Scripts modulares (`src/`)

Execute a partir da raiz do projeto:

```bash
# Baseline de Laghmati et al. (2024)
python src/01_baseline_laghmati.py

# Estágio 1 (GA-FS)
python src/02_ga_selecao_atributos.py --seed 1000

# Estágio 2 (EA-WE), rodando o GA-FS antes
python src/03_ea_ensemble_ponderado.py --seed 1000
```

A opção `--fast` reduz população, gerações e número de *folds* para testes rápidos.

### 6.4 Experimento completo

```bash
# Reproduz os 30 splits pareados (sobrescreve resultados_artigo/)
python experimento_ce_cancer_mama.py --runs 30 --jobs 8 --out resultados_artigo

# Estudo complementar de sensibilidade (Pareto) e ablação interna do EA-WE (15 splits)
python analise_sensibilidade_gafs.py --runs 15 --jobs 8 --out resultados_artigo

# Teste rápido em pasta separada
python experimento_ce_cancer_mama.py --runs 3 --fast --jobs 3 --out resultados_teste
```

### 6.5 Compilação do artigo em LaTeX

```bash
cd latex
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

O arquivo `latex/main.tex` configura `\graphicspath{{resultados_artigo/}{../resultados_artigo/}}` e importa diretamente `tabela_comparativa.tex` e `tabela_pesos_ensemble.tex` de `resultados_artigo/`.

## 7. Referências

- LAGHMATI, S.; HAMIDA, S.; HICHAM, K.; CHERRADI, B.; TMIRI, A. An improved breast cancer disease prediction system using ML and PCA. *Multimedia Tools and Applications*, v. 83, n. 11, p. 33785-33821, 2024. DOI: [10.1007/s11042-023-16874-w](https://doi.org/10.1007/s11042-023-16874-w).
- EIBEN, A. E.; SMITH, J. E. *Introduction to Evolutionary Computing*. 2. ed. Berlin, Heidelberg: Springer, 2015.
