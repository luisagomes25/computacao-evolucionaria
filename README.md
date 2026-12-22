# Sistema CAD Evolucionário para Predição de Câncer de Mama (WBCD)

Reescrita evolucionária do pipeline de Laghmati et al. (2024) usando dois algoritmos evolucionários (GA-FS e EA-WE).

- **Autores:** Luís Felipe de Arruda Gomes, Vinícius Rodrigues Santana
- **Disciplina:** Computação Evolucionária (Prof. Ygor Amaral B. L. de Sena)
- **Instituição:** UABJ/UFRPE
- **Base:** Wisconsin Breast Cancer Diagnostic (WBCD), 569 amostras, 30 atributos numéricos, 212 malignos e 357 benignos

## Comparação direta: sem e com Computação Evolucionária

Os scripts [`codigo_sem_evolucionario.py`](codigo_sem_evolucionario.py) e [`codigo_com_evolucionario.py`](codigo_com_evolucionario.py) são independentes (não importam `src/` nem `experimento_ce_cancer_mama.py`). Ambos usam a base WBCD, a mesma divisão estratificada 80/20 (`random_state=42`) e os mesmos sete classificadores base (RF, XGBoost, AdaBoost, DT, SVM, k-NN e MLP).

| Script | Algoritmos evolucionários | Pipeline executado |
|---|---|---|
| [`codigo_sem_evolucionario.py`](codigo_sem_evolucionario.py) | Nenhum | Filtro `\|r\| > 0,70`, PCA (95% da variância), 7 classificadores, Voto Majoritário (peso 1/7) e Stacking S-LR, ambos com limiar fixo `theta = 0,50` |
| [`codigo_com_evolucionario.py`](codigo_com_evolucionario.py) | Dois (GA-FS e EA-WE) | GA binário (`ga_selecao_atributos`) seleciona atributos sem PCA; AE real auto-adaptativo (`ea_ensemble_ponderado`) ajusta pesos `w1..w7` e limiar `theta` |

```bash
source .venv/bin/activate

# Pipeline clássico, sem Computação Evolucionária (~5 s)
python codigo_sem_evolucionario.py

# Proposta com GA-FS + EA-WE (~30 s); padrão --seed 1016 (Run 17 do experimento)
python codigo_com_evolucionario.py
python codigo_com_evolucionario.py --seed 1000   # outra execução: Run r = seed - 999
```

Resultado no conjunto de teste (42 malignos e 72 benignos):

| Script | Atributos usados | Combinação e limiar | Recall (%) | Acurácia (%) | F1 | MCC | FN | FP |
|---|---|---|---|---|---|---|---|---|
| `codigo_sem_evolucionario.py` (S-LR) | 8 (`\|r\| > 0,70`) reduzidos a 2 componentes PCA | Regressão Logística, `theta = 0,50` | 90,48 | 95,61 | 0,9383 | 0,9058 | 4 | 1 |
| `codigo_com_evolucionario.py --seed 1016` | 10 atributos clínicos originais (GA-FS) | Pesos evoluídos, `theta = 0,4694` | 97,62 | 99,12 | 0,9880 | 0,9812 | 1 | 0 |

A semente `1016` (Run 17) corresponde à melhor das 30 execuções. As médias e desvios-padrão das 30 execuções estão na Seção 5.

## 1. Visão geral

O sistema proposto por Laghmati et al. (2024) aplica um filtro univariado de correlação (`|r| > 0,70`), projeta os atributos selecionados via PCA (retendo 95% da variância), treina sete classificadores supervisionados e combina suas saídas por voto majoritário ou *stacking* com regressão logística, mantendo o limiar de classificação fixo em `0,50`.

Neste repositório, as duas etapas fixas do pipeline são substituídas por dois algoritmos evolucionários acoplados:

```mermaid
flowchart LR
    A["WBCD (30 atributos)"] --> B["Estágio 1: GA-FS<br/>GA binário seleciona atributos"]
    B --> C["7 classificadores base<br/>RF, XGBoost, AdaBoost, DT, SVM, k-NN, MLP"]
    C --> D["Estágio 2: EA-WE<br/>EA real auto-adaptativo ajusta w1..w7 e theta"]
    D --> E["Diagnóstico: Maligno / Benigno"]
```

## 2. Estrutura do repositório

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── artigo_computacao_evolucionaria.pdf
├── codigo_sem_evolucionario.py        # baseline clássico autocontido
├── codigo_com_evolucionario.py        # proposta GA-FS + EA-WE autocontida
├── experimento_ce_cancer_mama.py      # experimento completo (30 execuções, gráficos e tabelas)
├── src/                               # versão modular separada por etapa
│   ├── comum.py                       # dados, split 80/20, 7 modelos e métricas
│   ├── 01_baseline_laghmati.py        # reprodução do baseline: run_baseline()
│   ├── 02_ga_selecao_atributos.py     # Estágio 1 (GA-FS): run_ga_fs()
│   └── 03_ea_ensemble_ponderado.py    # Estágio 2 (EA-WE): run_ea_we()
├── latex/                             # fontes do artigo (main.tex, referencias.bib)
└── resultados_artigo/                 # CSVs, tabelas .tex e figuras (PDF/PNG) das 30 execuções
```

A implementação dos algoritmos em `src/` é idêntica à de `experimento_ce_cancer_mama.py`. Usando a mesma semente, os scripts de `src/` reproduzem exatamente a execução correspondente em `resultados_artigo/gafs_eawe_runs.csv` (por exemplo, `--seed 1000` reproduz a Run 1).

## 3. Baseline original vs. proposta evolucionária

| Etapa | Laghmati et al. (2024) | Proposta (GA-FS + EA-WE) | Referência no código |
|---|---|---|---|
| Seleção de atributos | Filtro univariado `\|r\| > 0,70` (8 atributos na WBCD) | GA binário (GA-FS), busca multivariada com LDA em 5-fold | `run_baseline()` em `src/01_baseline_laghmati.py` vs. `run_ga_fs()` em `src/02_ga_selecao_atributos.py` |
| Redução de dimensionalidade | PCA com 95% da variância (2 componentes na WBCD) | Sem PCA; mantém os atributos clínicos originais | `run_baseline()` vs. `preparar_dados()` em `src/02_ga_selecao_atributos.py` |
| Classificadores base | RF, XGBoost, AdaBoost, DT, SVM, k-NN, MLP | Mesmos 7 modelos e hiperparâmetros | `get_base_models()` em `src/comum.py` |
| Combinação do ensemble | MV (pesos iguais) e S-LR (regressão logística) | Ensemble ponderado evoluído por EA real (EA-WE) | `run_baseline()` vs. `run_ea_we()` em `src/03_ea_ensemble_ponderado.py` |
| Limiar de decisão | Fixo em `0,50` | Evoluído junto com os pesos em `[0,25; 0,75]` | `clip_ind()` e `evaluate()` em `run_ea_we()` |
| Função objetivo | Implícita (log-loss da regressão logística ou voto) | `0,4*Recall + 0,4*F1 + 0,2*MCC` | `evaluate()` em `run_ea_we()` |
| Dados de otimização | Treino | Probabilidades *out-of-fold* do treino (10-fold) | `gerar_oof_e_teste()` em `src/comum.py` |
| Avaliação | Execução única determinística (`seed=42`) | 30 execuções (`seed=1000..1029`) + Wilcoxon unilateral | `main()` em `experimento_ce_cancer_mama.py` |

## 4. Componentes e parâmetros dos algoritmos evolucionários

Os dois estágios são formulados como problemas de otimização restrita (COP), seguindo a terminologia de Eiben e Smith (2015). O GA-FS resolve um problema combinatório discreto sobre `2^30 - 1` subconjuntos factíveis (ao menos um atributo ativo), e o EA-WE resolve um problema numérico contínuo em `R^8` sujeito a `w_k` em `[0, 1]`, soma positiva dos pesos e `theta` em `[0,25; 0,75]`. Em ambos os estágios, soluções fora da região factível são corrigidas por reparo.

| Componente | Estágio 1: GA-FS (`run_ga_fs`) | Estágio 2: EA-WE (`run_ea_we`) |
|---|---|---|
| Representação | Binária, `L = 30` bits | Real `<w1..w7, theta, sigma>`, comprimento `n + 1 = 9` |
| Fitness | `0,5*Recall + 0,5*F1 - 0,03*(n_atributos/30)`, LDA em CV 5-fold (com cache) | `0,4*Recall + 0,4*F1 + 0,2*MCC` sobre probabilidades OOF (10-fold) |
| Inicialização | Aleatória, `P(bit = 1) = 0,5` | `w_k ~ U(0, 1)`, `theta ~ U(0,35; 0,65)`, `sigma_0 ~ U(0,08; 0,25)` |
| População e filhos | `N = 30`, 28 filhos por geração | `mu = 20` pais, `lambda_off = 100` filhos (razão 5:1) |
| Seleção de pais | Torneio (`k = 3`) | Torneio (`k = 2`) |
| Recombinação | Uniforme (`p_c = 0,80`, limiar `0,5` por gene) | `BLX-alpha` (`alpha = 0,5`, `p_c = 1,00`) em `x`; média em `sigma` |
| Mutação | Bit-flip (`p_m = 1/30 ~= 0,0333`, média de 1 bit/filho) | Log-normal em `sigma` (`tau = 1/sqrt(8) ~= 0,3536`, `sigma_min = 0,005`), depois gaussiana em `x` (`p_m = 1` por gene) |
| Sobreviventes | Geracional com elitismo dos 2 melhores | `(mu, lambda)` com 1 elitista (melhor pai + 19 melhores filhos) |
| Término e avaliações | 40 gerações (`<= 1.150` brutas; média de 736,8 distintas com cache) | 60 gerações (`6.020` avaliações) |

No GA-FS, a representação binária mapeia diretamente a inclusão ou exclusão de cada atributo, e o cruzamento uniforme evita viés posicional, já que a ordem das colunas na WBCD é arbitrária. A penalidade `lambda_reg = 0,03` favorece subconjuntos menores, e o uso de LDA como *wrapper* mantém o custo de ~737 avaliações viável por execução.

No EA-WE, o parâmetro de mutação deixa de ser uma taxa por gene (`p_m = 1/30`) e passa a ser o tamanho do passo `sigma` (mutado antes de `x`, com `p_m = 1` em todas as coordenadas). O cruzamento `BLX-0,5` evita o encolhimento progressivo dos valores entre os pais, e a seleção `(20, 100)` com razão 5:1 descarta pais com `sigma` desajustado, permitindo que o passo diminua sozinho ao longo das gerações (ver `resultados_artigo/fig_convergencia_eawe_sigma.png`).

## 5. Resultados (30 execuções no conjunto de teste da WBCD)

### 5.1 Comparação geral (`resultados_artigo/tabela_comparativa.tex`)

| Abordagem | Recall (%) | Acurácia (%) | Precisão (%) | F1-Score | AUC | Jaccard (%) | MCC |
|---|---|---|---|---|---|---|---|
| Baseline MV (Corr>0,7 + PCA) | 90,48 | 95,61 | 97,44 | 0,9383 | 0,9937 | 88,37 | 0,9058 |
| Baseline S-LR (Corr>0,7 + PCA) | 90,48 | 95,61 | 97,44 | 0,9383 | 0,9921 | 88,37 | 0,9058 |
| GA-FS + MV | 91,27 ± 2,75 | 96,61 ± 1,15 | 99,48 ± 1,05 | 0,9518 ± 0,0166 | 0,9945 ± 0,0034 | 90,85 ± 3,05 | 0,9280 ± 0,0244 |
| GA-FS + S-LR | 93,97 ± 2,78 | 97,46 ± 1,37 | 99,08 ± 1,53 | 0,9644 ± 0,0194 | 0,9943 ± 0,0033 | 93,19 ± 3,59 | 0,9456 ± 0,0294 |
| **GA-FS + EA-WE (Proposta)** | **94,29 ± 2,47** | 97,11 ± 1,11 | 97,85 ± 2,39 | 0,9600 ± 0,0152 | 0,9936 ± 0,0035 | 92,34 ± 2,81 | 0,9382 ± 0,0235 |

Os baselines são determinísticos (execução única); as linhas com GA-FS reportam média e desvio-padrão amostral nas 30 execuções.

### 5.2 Teste de Wilcoxon (`resultados_artigo/resumo_estatistico.csv`)

Teste de postos sinalizados de Wilcoxon unilateral (`H1: GA-FS + EA-WE > Baseline S-LR`, `n = 30`). Todas as sete métricas apresentaram ganho significativo ao nível de 5% (`p < 0,05`):

| Métrica | Baseline S-LR | GA-FS + EA-WE (média ± dp) | p-valor (Wilcoxon) |
|---|---|---|---|
| Recall (%) | 90,4762 | 94,2857 ± 2,4696 | `6,51e-6` |
| Acurácia (%) | 95,6140 | 97,1053 ± 1,1084 | `1,72e-5` |
| Precisão (%) | 97,4359 | 97,8534 ± 2,3922 | `2,84e-3` |
| F1-Score | 0,9383 | 0,9600 ± 0,0152 | `4,05e-6` |
| AUC | 0,9921 | 0,9936 ± 0,0035 | `1,03e-2` |
| Jaccard (%) | 88,3721 | 92,3447 ± 2,8066 | `2,99e-6` |
| MCC | 0,9058 | 0,9382 ± 0,0235 | `1,85e-6` |

### 5.3 Estatísticas complementares (`gafs_eawe_runs.csv` e `tabela_pesos_ensemble.tex`)

Nas 30 execuções, o GA-FS selecionou em média `9,83 ± 1,98` atributos de 30 (mínimo 6, máximo 14), contra 8 atributos projetados em 2 componentes principais no baseline. O limiar aprendido pelo EA-WE ficou em `0,4332 ± 0,0886` (mínimo `0,2500`, máximo `0,5663`), reduzindo os falsos negativos no conjunto de teste de 4 no baseline S-LR para `2,40 ± 1,04` na média (1 na melhor execução). Os pesos médios normalizados ficaram distribuídos em MLP (`0,2178`), SVM (`0,2014`), k-NN (`0,1535`), AdaBoost (`0,1430`), RF (`0,1161`), DT (`0,0902`) e XGBoost (`0,0781`).

As figuras geradas pelo experimento (convergência e entropia do GA-FS, convergência e `sigma` do EA-WE, frequência de atributos, pesos do ensemble, matrizes de confusão, curvas ROC e boxplots) estão em `resultados_artigo/`.

## 6. Como executar

### 6.1 Ambiente virtual e dependências

```bash
cd ~/"computacao evolucionaria"
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

No macOS, o XGBoost pode exigir o OpenMP (`brew install libomp`). Caso o pacote `xgboost` não esteja disponível, os scripts usam `GradientBoostingClassifier` automaticamente.

### 6.2 Scripts modulares (`src/`)

Execute a partir da raiz do projeto:

```bash
# Baseline de Laghmati et al. (2024)
python src/01_baseline_laghmati.py

# Estágio 1 (GA-FS)
python src/02_ga_selecao_atributos.py --seed 1000

# Estágio 2 (EA-WE), rodando o GA-FS antes
python src/03_ea_ensemble_ponderado.py --seed 1000
```

A opção `--seed N` define a semente (`1000 + r`, com `r = 0..29` no experimento completo) e `--fast` reduz população, gerações e número de *folds* para testes rápidos.

### 6.3 Experimento completo

```bash
# Reproduz as 30 execuções (sobrescreve resultados_artigo/)
python experimento_ce_cancer_mama.py --runs 30 --out resultados_artigo

# Teste rápido em pasta separada
python experimento_ce_cancer_mama.py --runs 3 --fast --out resultados_teste
```

### 6.4 Compilação do artigo em LaTeX

```bash
cd latex
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

O preâmbulo de `latex/main.tex` configura `\graphicspath{{resultados_artigo/}{../resultados_artigo/}}`, então a compilação funciona tanto dentro de `latex/` quanto a partir da raiz do repositório.

## 7. Referências

- LAGHMATI, S.; HAMIDA, S.; HICHAM, K.; CHERRADI, B.; TMIRI, A. An improved breast cancer disease prediction system using ML and PCA. *Multimedia Tools and Applications*, v. 83, n. 11, p. 33785-33821, 2024. DOI: [10.1007/s11042-023-16874-w](https://doi.org/10.1007/s11042-023-16874-w).
- EIBEN, A. E.; SMITH, J. E. *Introduction to Evolutionary Computing*. 2. ed. Berlin, Heidelberg: Springer, 2015.
