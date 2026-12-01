# CCO-XAI — Extração de métricas e Random Forest para árvores arteriais CCO

Este projeto transforma árvores arteriais 3D geradas pelo método **CCO (Constrained Constructive Optimization)** em uma base de dados tabular e treina modelos **Random Forest** sobre ela. O objetivo final do TCC é investigar, com **SHAP**, como os parâmetros do CCO influenciam as propriedades morfométricas e hemodinâmicas das árvores.

Este README cobre as duas etapas que já estão implementadas:

| Etapa | Script | O que faz |
|---|---|---|
| 1 | `compute_cco_metrics.py` | Lê os arquivos `.vtk`, calcula as propriedades de cada árvore, valida contra os arquivos de referência do CCO e gera o CSV. |
| 2 | `train_random_forest.py` | Lê o CSV e treina um Random Forest por propriedade de saída, avaliando e salvando os modelos. |
| 3 | `shap_analysis.py` | Calcula e plota os valores SHAP dos modelos: importância global, direção, dependência, interações e explicações locais. |

A etapa de **SHAP** (Seção 7.8 do Guia de Implementação) está em `shap_analysis.py` (ver a seção 6.9 e o `PASSO_A_PASSO_SHAP.md`).

---

## Sumário

1. [Visão geral do pipeline](#1-visão-geral-do-pipeline)
2. [Estrutura de pastas](#2-estrutura-de-pastas)
3. [Instalação (Windows)](#3-instalação-windows)
4. [Formato dos dados de entrada](#4-formato-dos-dados-de-entrada)
5. [Etapa 1 — `compute_cco_metrics.py`](#5-etapa-1--compute_cco_metricspy)
6. [Etapa 2 — `train_random_forest.py`](#6-etapa-2--train_random_forestpy)
7. [Receitas prontas (copiar e colar)](#7-receitas-prontas-copiar-e-colar)
8. [Hipóteses e convenções adotadas](#8-hipóteses-e-convenções-adotadas)
9. [Limitações atuais](#9-limitações-atuais)
10. [Solução de problemas](#10-solução-de-problemas)
11. [Próximos passos](#11-próximos-passos)
12. [Outros arquivos do projeto](#12-outros-arquivos-do-projeto)

---

## 1. Visão geral do pipeline

```
 Parâmetros do CCO (mu, Nterm, Vperf, Pperf, Pterm, Q, gamma, seed)
        │
        ▼
 Geração das árvores (CCO em C)  ──►  pastas M1_NtermXXX com .vtk + arquivos de referência
        │
        ▼
 [ETAPA 1]  compute_cco_metrics.py
        │     • lê o VTK (PyVista)
        │     • reconstrói a topologia (raiz → terminais)
        │     • calcula as propriedades
        │     • valida contra VolumeTreeXXX / Strahler / Metrica1
        ▼
 base_cco.csv  (uma linha por árvore)
        │
        ▼
 [ETAPA 2]  train_random_forest.py
        │     • um Random Forest por propriedade de saída
        │     • avaliação (MAE, RMSE, R²) e importância das variáveis
        ▼
 resultados_rf/  (modelos .joblib + relatorio_metricas.csv)
        │
        ▼
 [ETAPA 3]  shap_analysis.py  →  interpretação dos parâmetros (SHAP)
```

---

## 2. Estrutura de pastas

Estrutura sugerida no Guia de Implementação (Seção 2.5), com os nomes dos scripts como estão hoje:

```
Projeto_CCO_XAI/
├── data/
│   ├── vtk/
│   │   └── Dados_CCO3D_Teste/        ← pasta-mãe com as simulações
│   │       ├── M1_Nterm2/
│   │       ├── M1_Nterm4/
│   │       └── ...  até M1_Nterm512/
│   └── csv/                          ← CSVs gerados (crie a pasta antes!)
├── scripts/
│   ├── compute_cco_metrics.py        ← Etapa 1
│   ├── train_random_forest.py        ← Etapa 2
│   └── venv/                         ← ambiente virtual Python
├── results/                          ← saídas do Random Forest
├── figures/
├── tables/
└── paper/                            ← monografia (LaTeX/Overleaf)
```

> O Guia prevê os nomes `compute_metrics.py` e `build_dataset.py`. Na prática, a leitura do VTK, o cálculo das propriedades e a montagem do CSV ficaram **todos em `compute_cco_metrics.py`**.

---

## 3. Instalação (Windows)

**Requisitos:** Python 3.8 ou mais recente (`python --version` para conferir).

```powershell
cd "C:\Users\Ian(Modo Casual)\Documents\Projeto_CCO_XAI\scripts"

# 1) criar o ambiente virtual (só na primeira vez)
python -m venv venv

# 2) ativar (toda vez que abrir um terminal novo)
venv\Scripts\activate

# 3) instalar as bibliotecas
pip install pyvista numpy pandas scikit-learn joblib matplotlib shap
```

| Biblioteca | Para quê |
|---|---|
| `pyvista` | Ler os arquivos `.vtk` (pontos, segmentos, raios). |
| `numpy` | Cálculos vetorizados (comprimentos, volumes, vazões…). |
| `pandas` | Montar e exportar o CSV. |
| `scikit-learn` | `RandomForestRegressor`, validação cruzada e métricas. |
| `joblib` | Salvar os modelos treinados (`.joblib`). |
| `shap` | Valores SHAP para interpretar os modelos. |
| `matplotlib` | Gráficos observado × predito e de resíduos do Random Forest. |

Quando o prompt mostrar `(venv)` no início da linha, o ambiente está ativo.

---

## 4. Formato dos dados de entrada

O script reconhece **dois formatos de pasta**, automaticamente.

### 4.1 Formato `M1` (uma pasta por valor de `Nterm`)

Cada simulação fica em uma pasta `M1_NtermXXX` (o `M1` identifica o conjunto de parâmetros; `XXX` é o número de terminais). Os parâmetros (viscosidade, vazão, pressões…) são **os mesmos para todas as árvores** e vêm das opções `--mu`, `--qperf`, etc.:

```
M1_Nterm2/
├── TreeNterm2_S1.vtk               ← geometria 3D (OBRIGATÓRIO)
├── VolumeTree2.txt                 ← volume total de referência (opcional, validação)
├── Metrica1_Arvore2_3D.txt         ← raio e nível de bifurcação por segmento (opcional)
├── Arvore2_StrahlerOrders.txt      ← ordem de Strahler por segmento (opcional)
└── M1_Nterm2.png                   ← screenshot (não usado pelo código)
```

**Só o `.vtk` é obrigatório.** Os três `.txt` servem para o script conferir os próprios cálculos; se algum não existir, a validação correspondente é simplesmente pulada.

### 4.2 Formato `resultados` (as 500 simulações: `Tree1` a `Tree500`)

Uma pasta por árvore. Aqui **cada árvore tem os seus próprios parâmetros**, lidos do `metricas_TreeN.csv`:

```
resultados/
└── Tree17/
    ├── arquivos_VTK/Tree17.vtk     ← geometria 3D (OBRIGATÓRIO)
    ├── metricas_Tree17.csv         ← parâmetros de entrada desta árvore + métricas calculadas pelo gerador
    ├── execucao.log                ← comando usado: cco id_arvore id_configuracao seed Nterm gamma Q Pperf Pterm
    ├── Volume_Tree17.txt           ← volume total de referência
    ├── StrahlerOrders_Tree17.txt   ← ordem de Strahler por segmento (terminal = 0)
    └── NivelBifucation_Tree17.txt  ← raio e nível de bifurcação por segmento
```

Os parâmetros de cada árvore são lidos, nesta ordem de prioridade, de: (1) `metricas_TreeN.csv`; (2) o comando gravado em `execucao.log`; (3) os valores padrão de `--mu`, `--qperf`, `--gamma`… (com aviso, porque podem estar errados). O `banco_CCO_XAI_final.csv` é exatamente a concatenação dos 500 `metricas_TreeN.csv`.

**O `.vtk` (DATASET POLYDATA) contém:**
- `POINTS` — coordenadas 3D dos nós, em **mm**;
- `LINES` — pares de índices de nós; cada linha é um segmento (vaso);
- `CELL_DATA` com o array `raio` — raio de cada segmento, em **mm**, na mesma ordem das `LINES`.

O **nó 0 é a raiz** da árvore (convenção do gerador CCO).

---

## 5. Etapa 1 — `compute_cco_metrics.py`

### 5.1 Dois modos de uso

**a) Uma árvore só (`--vtk`)** — ideal para testar e conferir. Imprime tudo na tela e **não** gera CSV:

```powershell
python compute_cco_metrics.py --vtk "C:\...\M1_Nterm2\TreeNterm2_S1.vtk"
```

Mostra as propriedades, a profundidade máxima e, por segmento, a ordem de Strahler e o nível de bifurcação.

**b) Lote (`--data-dir`)** — varre a pasta indicada **recursivamente** atrás de `TreeNterm*_S1.vtk` (formato M1) e de `arquivos_VTK/Tree*.vtk` (formato resultados), processa todas as árvores e grava **um CSV com uma linha por árvore**:

```powershell
python compute_cco_metrics.py --data-dir "C:\...\Dados_CCO3D_Teste" --output base_cco.csv
```

Aponte para a **pasta-mãe**; não é preciso listar as subpastas uma a uma.

**Para as 500 simulações** (leva poucos segundos; `--resumo` evita imprimir 500 linhas):

```powershell
python compute_cco_metrics.py --data-dir "C:\Users\Ian(Modo Casual)\Documents\Projeto_CCO_XAI\data\resultados" --output "C:\Users\Ian(Modo Casual)\Documents\Projeto_CCO_XAI\data\csv\base_500.csv" --colunas completo --decimais -1 --resumo
```

> **Sempre coloque aspas nos caminhos.** Caminhos com espaço ou parênteses (como `Ian(Modo Casual)`) quebram o comando sem aspas.

### 5.2 Argumentos

| Argumento | Padrão | Descrição |
|---|---|---|
| `--vtk ARQUIVO` | — | Modo de arquivo único (só imprime). |
| `--data-dir PASTA` | — | Modo lote: pasta-mãe com as simulações. |
| `--output ARQUIVO` | `base_cco.csv` | Caminho do CSV de saída. **A pasta de destino precisa existir.** |
| `--colunas` | `completo` | `completo` ou `reduzido` (ver 5.5). |
| `--decimais N` | `6` | Casas decimais do CSV. `-1` = sem arredondar. |
| `--decimal-brasileiro` | desligado | CSV com vírgula decimal e `;` como separador (ver 5.6). |
| `--no-validate` | desligado | Não compara com os arquivos de referência. |
| `--resumo` | desligado | Não imprime uma linha por árvore: mostra só o progresso e o resumo final das validações. |
| `--mu` | `3.6e-3` | Viscosidade sanguínea (Pa·s). **Usada nos cálculos.** |
| `--qperf` | `8.3333e-6` | Fluxo de perfusão total (m³/s). **Usado nos cálculos.** |
| `--pperf` | `13332.24` | Pressão de perfusão (Pa). Só gravada no CSV. |
| `--pterm` | `9599.21` | Pressão terminal (Pa). Só gravada no CSV. |
| `--vperf` | `100000.0` | Volume de perfusão (mm³). Só gravado no CSV. |
| `--gamma` | `3.0` | Expoente de bifurcação (Lei de Murray). Só gravado no CSV. |
| `--seed` | `1` | Seed do gerador aleatório. Só gravada no CSV. |

**No formato `resultados`, `--mu`, `--qperf`, `--pperf`, `--pterm`, `--vperf`, `--gamma` e `--seed` são ignorados**, porque cada árvore traz os seus (só servem de reserva se faltarem `metricas_TreeN.csv` e `execucao.log`).

Os valores padrão seguem o README do modelo **M1**. A viscosidade **não consta** no README dos dados; `3.6e-3 Pa·s` é um valor típico da literatura — ajuste com `--mu` se o seu CCO usou outro.

### 5.3 O que é calculado

Cada segmento é tratado como um cilindro de raio `r` e comprimento `L` (distância euclidiana entre os dois nós). Cálculos morfométricos em **mm**; hemodinâmicos em **SI** (conversão automática de mm para m).

| Propriedade | Coluna no CSV | Fórmula | Unidade |
|---|---|---|---|
| Comprimento total | `total_tree_length` | `Σ Lᵢ` | mm |
| Volume intravascular total | `total_intravascular_volume` | `Σ π·rᵢ²·Lᵢ` | mm³ |
| Raio médio | `mean_radius` | `(1/Nₛ)·Σ rᵢ` | mm |
| Área de superfície total | `surface_area` | `Σ 2π·rᵢ·Lᵢ` | mm² |
| Razão área/volume | `area_volume_ratio` | `surface_area / volume` | mm⁻¹ |
| Vazão no segmento *(interna)* | — | `Qᵢ = (nᵢ / Nterm)·Qperf` | m³/s |
| Resistência do segmento *(interna)* | — | `Rᵢ = 8·µ·Lᵢ / (π·rᵢ⁴)` | Pa·s/m³ |
| Resistência equivalente | `equivalent_resistance` | combinação série/paralelo (abaixo) | Pa·s/m³ |
| Tensão média de cisalhamento (Eq. 20 do Guia) | `mean_wall_shear_stress` | média **simples** de `τᵢ = 4·µ·Qᵢ / (π·rᵢ³)` | Pa |
| Tensão média, ponderada por comprimento | `wss_length_weighted` | `Σ τᵢ·Lᵢ / Σ Lᵢ` (= `wss_media_Pa` do gerador) | Pa |
| Tensão média, ponderada por área | `wss_area_weighted` | `Σ τᵢ·Aᵢ / Σ Aᵢ`, `Aᵢ = 2π·rᵢ·Lᵢ` (= `wss_area_media_Pa` do gerador) | Pa |
| Queda de pressão média | `mean_pressure_drop` | média de `ΔPᵢ = Rᵢ·Qᵢ` | Pa |
| Queda de pressão máxima | `max_pressure_drop` | máximo de `ΔPᵢ` | Pa |
| Ordem de Strahler máxima | `strahler_max_order` | ver abaixo | — |
| Profundidade máxima | `max_depth` | maior nº de segmentos raiz→terminal | — |

**Três médias da tensão de cisalhamento.** O `τᵢ` de cada segmento é idêntico ao do gerador (o máximo e o mínimo batem), mas a **média** pode ser feita de três formas, e os resultados diferem bastante (por exemplo 20,9 × 20,0 × 19,1 Pa na `Tree1`; até 35 % de diferença em outras árvores), porque a média simples dá o mesmo peso aos muitos segmentos terminais, que têm `τ` alto:

- `mean_wall_shear_stress`: **média simples** (Eq. 20 do Guia). É o que o Guia define.
- `wss_length_weighted`: ponderada pelo comprimento. É o `wss_media_Pa` do gerador.
- `wss_area_weighted`: ponderada pela área. É o `wss_area_media_Pa` do gerador.

**Resistência equivalente:** de baixo para cima, em cada nó os ramos filhos entram em **paralelo** (`1/R = Σ 1/Rₖ`) e o resultado soma em **série** com o segmento que liga o nó ao pai. O valor na raiz é a resistência equivalente da árvore.

**Ordem de Strahler** (mesma convenção do arquivo de referência): segmento terminal = **0**; dois segmentos de mesma ordem que se encontram geram o segmento acima com ordem **+1**; ordens diferentes → herda a maior.

**Nível de bifurcação:** segmentos que saem da raiz têm nível **0**; o nível sobe 1 depois de cada nó que realmente bifurca.

**Como a vazão é distribuída:** cada terminal recebe a mesma fração `Qperf/Nterm`; a vazão de um segmento é a soma dos terminais a jusante dele.

### 5.4 Validações automáticas

Para cada árvore, se o arquivo de referência existir na mesma pasta, o script compara e imprime o resultado:

| Validação | Arquivo de referência | O que compara | Critério |
|---|---|---|---|
| Volume | `VolumeTreeXXX.txt` | volume total calculado × referência | diferença ≤ 1 % |
| Strahler | `ArvoreXXX_StrahlerOrders.txt` | ordem de cada segmento | 0 divergências |
| Metrica1 | `Metrica1_ArvoreXXX_3D.txt` | nível de bifurcação **e** raio de cada segmento | 0 divergências (raio com tolerância de 1 %) |
| Gerador (só formato `resultados`) | `metricas_TreeN.csv` | volume, comprimento, raio médio, as duas tensões ponderadas, nº de segmentos, nº de terminais, Strahler máximo, nível máximo, e a resistência equivalente × `ΔP/Q` | contínuos: diferença ≤ 0,1 %; contagens: iguais |

No formato `resultados` os nomes dos arquivos são `Volume_TreeN.txt`, `StrahlerOrders_TreeN.txt` e `NivelBifucation_TreeN.txt` (o conteúdo tem o mesmo formato). A tabela `metricas_TreeN.csv` conta o Strahler com **terminal = 1**, e o arquivo por segmento com **terminal = 0**; o script já compara na mesma convenção (+1).

**Resultado nas 500 simulações:** todas as validações deram `OK` em 500/500 árvores. Ou seja, o nosso cálculo, feito só a partir do VTK, reproduz as métricas do gerador. No fim da execução o script imprime esse resumo (quantas árvores `OK`/`DIVERGENTE` em cada item).


Exemplo de linha de log:

```
[Nterm= 512] Vtotal=670.3678 mm^3 | ... | validação Vtotal: OK (diff 0.000%) | validação Strahler: OK (0/1023 divergentes) | validação Metrica1 (nível/raio): OK (nível: 0/1023 div., raio: 0/1023 div.)
```

Possíveis status: `OK`, `DIVERGENTE`, `ERRO_LEITURA`. Se o arquivo de referência não existe, nada é impresso para aquela validação. Use `--no-validate` para desligar tudo.

### 5.5 Colunas do CSV (`--colunas`)

**`completo`** (padrão) — todas as colunas:

```
sim_id, [id_arvore, id_configuracao]*, viscosity, n_terminals, perfusion_volume, perfusion_pressure,
terminal_pressure, blood_flow, bifurcation_exponent, seed,
total_intravascular_volume, total_tree_length, mean_radius, equivalent_resistance,
mean_wall_shear_stress, wss_length_weighted, wss_area_weighted, surface_area, area_volume_ratio,
mean_pressure_drop, max_pressure_drop, n_segments, strahler_max_order, max_depth, vtk_file

* só no formato `resultados`
```

**`reduzido`** — subconjunto enxuto, sem o caminho do VTK:

```
sim_id, n_terminals, bifurcation_exponent, mean_pressure_drop, area_volume_ratio,
surface_area, total_intravascular_volume, total_tree_length, mean_radius,
equivalent_resistance, mean_wall_shear_stress
```

Na prática: `reduzido` para **olhar/compartilhar** os resultados; `completo` para **treinar o Random Forest** (que precisa dos parâmetros de entrada).

**Unidades do CSV:** pressões em Pa, vazão em m³/s, volume de perfusão em mm³, viscosidade em Pa·s (no formato `resultados` os valores originais, em mmHg e mL/min, são convertidos). `strahler_max_order` usa terminal = 0.

> O `sim_id` segue a ordem alfabética dos caminhos, então `M1_Nterm128` vem antes de `M1_Nterm16`. Ordene por `n_terminals` na planilha se quiser a ordem numérica.

### 5.6 Formato dos números (Google Planilhas / Excel em português)

O Python grava números com **ponto** decimal (`0.7479`). O Google Planilhas e o Excel em **Português (Brasil)** leem o ponto como separador de milhar e distorcem os valores (`0.7479641383` aparece como `747.964.138.3…`).

Para abrir o CSV direto numa planilha em pt-BR, use:

```powershell
python compute_cco_metrics.py --data-dir "..." --output "..." --colunas reduzido --decimal-brasileiro
```

Isso grava com **vírgula decimal** e **ponto e vírgula** entre colunas.

> **Atenção:** o CSV em formato brasileiro é só para **abrir em planilha**. O `train_random_forest.py` espera o formato padrão (ponto decimal, vírgula como separador). Para treinar, gere o CSV **sem** `--decimal-brasileiro`.

### 5.7 Tolerância a falhas

- Um arquivo de referência com conteúdo extra (por exemplo, uma anotação colada junto com o número no `VolumeTreeXXX.txt`) **não derruba o lote**: o script extrai o primeiro número, mostra um `[AVISO]` e segue.
- Se uma árvore inteira falhar (VTK corrompido, por exemplo), ela é **pulada** com uma mensagem `[ERRO]` e as demais continuam. No fim, o script lista as árvores ignoradas.

---

## 6. Etapa 2 — `train_random_forest.py`

### 6.1 O que faz

Treina **um Random Forest independente para cada uma das 5 propriedades de saída** (Seção 6.9 do Guia):

| Saída (y) | Coluna |
|---|---|
| Volume intravascular total | `total_intravascular_volume` |
| Comprimento total | `total_tree_length` |
| Raio médio | `mean_radius` |
| Resistência equivalente | `equivalent_resistance` |
| Tensão média de cisalhamento | `mean_wall_shear_stress` |

A partir das variáveis de entrada (x): `viscosity`, `n_terminals`, `perfusion_volume`, `perfusion_pressure`, `terminal_pressure`, `blood_flow` e `bifurcation_exponent`. A `seed` **não é entrada** do modelo (só identifica o sorteio dos pontos terminais e não é um parâmetro físico; usá-la deixaria o modelo ajustar ruído), e os parâmetros constantes na base são retirados automaticamente.

O script reconhece **dois formatos de CSV** e escolhe sozinho (`--esquema auto`):

| Formato | Origem | Observação |
|---|---|---|
| `compute` | CSV `--colunas completo` do `compute_cco_metrics.py` | As 8 entradas e colunas acima. |
| `banco` | `banco_CCO_XAI_final.csv` (500 árvores) | Nomes de colunas diferentes; divisão e validação agrupadas por configuração. Ver [6.7](#67-usando-o-banco_cco_xai_finalcsv). |

### 6.2 Como roda

```powershell
# 1) gerar o CSV de treino: modo completo, sem arredondar, formato padrão
python compute_cco_metrics.py --data-dir "C:\...\Dados_CCO3D_Teste" --output base_completa.csv --colunas completo --decimais -1

# 2) treinar
python train_random_forest.py --input base_completa.csv --output-dir resultados_rf
```

> **Use `--decimais -1` no CSV de treino.** Com o padrão de 6 casas, valores pequenos como `blood_flow = 8.3333e-06` são arredondados para `0.000008` e perdem informação.

### 6.3 Argumentos

| Argumento | Padrão | Descrição |
|---|---|---|
| `--input ARQUIVO` | *obrigatório* | `banco_CCO_XAI_final.csv` ou o CSV `--colunas completo` da Etapa 1. |
| `--esquema` | `auto` | `auto`, `banco` ou `compute`. Em geral não precisa mudar. |
| `--output-dir PASTA` | `resultados_rf` | Onde salvar modelos, relatório, importâncias e predições (criada se não existir). |
| `--teste-fracao F` | `0.2` | Fração reservada para teste (80/20, como no Checklist e no Guia). |
| `--folds K` | `5` | Partições da validação cruzada feita **no treino** (usada para escolher os hiperparâmetros). |
| `--sem-otimizar` | desligado | Pula a busca de hiperparâmetros e usa `--max-features` fixo. Mais rápido; só para testes. |
| `--max-features M` | `1/3` | **Só com `--sem-otimizar`.** Variáveis sorteadas por divisão. Aceita `sqrt`, `log2`, inteiro ou fração em (0, 1]. |
| `--comparar-aleatorio` | desligado | Reporta também o R² de um teste 80/20 **aleatório**, para mostrar o vazamento entre seeds (esquema `banco`). |
| `--tensao` | `guia` | Só para o CSV do nosso script: qual tensão de cisalhamento modelar. `guia` = média simples (Eq. 20); `comprimento` = ponderada pelo comprimento (definição do gerador). |
| `--sem-graficos` | desligado | Não gera os PNGs (observado × predito e resíduos). |
| `--random-state N` | `42` | Atalho: define `--semente-teste` e `--semente-modelo` de uma vez. |
| `--semente-teste N` | `--random-state` | Semente da divisão treino/teste. Mantenha fixa para que o teste seja sempre o mesmo. |
| `--semente-modelo N` | `--random-state` | Semente dos modelos, da validação cruzada e das repetições de estabilidade. |
| `--perfil` | `tcc` | `tcc` ou `integrador` (Projeto Integrador, ver 6.7.2). |
| `--repeticoes K` | `0` (tcc) / `5` (integrador) | Treinamentos repetidos em divisões agrupadas **do desenvolvimento** (sem usar o teste) para medir a estabilidade da importância (MDI e permutação). |
| `--n-estimators N` | `300` | Número de árvores de cada Random Forest. |
| `--decimais N` | `4` | Casas decimais dos CSVs de saída. `-1` = sem arredondar. |
| `--decimal-brasileiro` | desligado | CSVs de saída com vírgula decimal e `;` (para abrir em planilha pt-BR). |

**Hiperparâmetros otimizados.** Por padrão o script faz uma busca em grade, **separadamente para cada propriedade**, usando validação cruzada **só no conjunto de treino**:

| Hiperparâmetro | Valores testados | O que controla |
|---|---|---|
| `max_features` (o `m` do algoritmo) | de 1 até o nº de entradas | Seleção aleatória de atributos: com `m` pequeno as árvores ficam menos correlacionadas, mas cada uma fica mais fraca. |
| `min_samples_leaf` | 1, 2, 5 | Tamanho mínimo das folhas (complexidade de cada árvore). |

`n_estimators` fica fixo (300): mais árvores não causam *overfitting*, só custo. O critério de escolha é o R² médio da validação cruzada. Atenção à diferença entre `max_features=1.0` (**todas** as variáveis; bagging puro) e `1` (**uma** variável por divisão). Os valores escolhidos vão no relatório.

### 6.4 Como o desempenho é avaliado

Segue a ordem do Checklist (Etapa 5) e do Guia (Seções 7.6 e 7.7):

1. **Divisão 80/20** (`--teste-fracao`). No `banco`, a divisão é **por configuração**: as 5 seeds de uma configuração vão todas para o treino ou todas para o teste.
2. **Otimização dos hiperparâmetros** por validação cruzada (`GroupKFold`, 5 partições) usando **só o treino**.
3. **Treino** do modelo final com os melhores hiperparâmetros (apenas no conjunto de treino).
4. **Avaliação no teste**: **MAE, MSE, RMSE e R²**. O teste só é usado aqui, uma vez.

| Situação | Método |
|---|---|
| CSV `banco` | Teste 80/20 agrupado + `GroupKFold` no treino |
| CSV `compute` com 30 ou mais simulações | Teste 80/20 + `KFold` no treino |
| CSV `compute` com menos de 30 (ex.: as 9 do M1) | **Leave-One-Out**, sem otimização (um teste de 2 amostras não diria nada) |

**Por que agrupar:** as 5 seeds de uma configuração compartilham as entradas e geram saídas muito parecidas. Se fossem separadas entre treino e teste, o R² ficaria inflado. `--comparar-aleatorio` mostra a diferença.

### 6.5 Saídas

```
resultados_rf/
├── rf_<propriedade>.joblib                    ← 5 modelos (treinados no conjunto de treino, já otimizados)
├── relatorio_metricas.csv                     ← MAE, MSE, RMSE, R² no teste + R² da validação cruzada + hiperparâmetros
├── predicoes_<propriedade>.csv                ← observado, predito e resíduo no conjunto de teste
├── divisao_treino_teste.csv                   ← qual árvore ficou no treino e qual no teste
├── importancias_mdi.csv                       ← importância por impureza de cada variável
├── observado_vs_predito_<propriedade>.png     ← um gráfico por propriedade
├── observado_vs_predito_todas.png             ← painel com as 5
├── residuos_<propriedade>.png                 ← análise de resíduos: resíduo × predito e histograma
└── residuos_todas.png                         ← painel de resíduos com as 5 propriedades
```

Com `--repeticoes` maior que 0 também são gravados `estabilidade_importancia_repeticoes.csv`, `estabilidade_importancia_resumo.csv` e `estabilidade_importancia.png`. Toda execução grava `protocolo_execucao.json` (sementes, divisão, hiperparâmetros, versões) e o relatório traz as colunas `unidade`, `MAE_dummy` e `RMSE_dummy`.

Nomes das propriedades no `banco`: `volume_mm3`, `comprimento_total_mm`, `raio_medio_mm`, `Req_derivada_Pa_s_m3` e `wss_media_Pa`. A importância por impureza **não substitui o SHAP** (ver `shap_analysis.py`, seção 6.9). O `divisao_treino_teste.csv` permite reutilizar a mesma divisão na análise SHAP.

### 6.6 Avisos que o script emite

- **Parâmetros constantes:** lista os parâmetros de entrada que não variam na base. O Random Forest não aprende nada sobre uma variável constante, então a importância dela será ~0.
- **Poucas simulações:** abaixo de 30, avisa que a base só serve para validar o pipeline e troca para Leave-One-Out.
- **Banco:** avisa se `deltaP_mmHg` deixar de ser `Pperf − Pterm` (a premissa usada para descartá-lo) e lista os parâmetros fixos.

### 6.7 Usando o `banco_CCO_XAI_final.csv`

**O que é o banco:** 500 árvores = **100 configurações × 5 seeds**. Variam `Pperf_mmHg`, `gamma`, `Q_ml_min`, `Nterm` (100 a 300) e `seed`. Ficam **fixos** `Pterm` (72 mmHg), a viscosidade (0,0036 Pa·s) e `Vperf` (10⁻⁴ m³): três dos oito parâmetros do Guia, que o modelo não consegue analisar. Como a `seed` também não entra no modelo, ele analisa apenas 4 dos 8 parâmetros. Informe isso na Metodologia.

```powershell
python train_random_forest.py --input "C:\Users\Ian(Modo Casual)\Documents\Projeto_CCO_XAI\data\csv\banco_CCO_XAI_final.csv" --output-dir "C:\Users\Ian(Modo Casual)\Documents\Projeto_CCO_XAI\results\resultados_rf" --comparar-aleatorio --decimal-brasileiro
```

**O que o script faz com esse banco:**

| Item | Tratamento |
|---|---|
| Entradas do modelo | `Pperf_mmHg`, `gamma`, `Q_ml_min`, `Nterm` |
| Descartadas por redundância | `deltaP_mmHg` (= `Pperf − Pterm`), `Qterm_m3_s` (= `Q/Nterm`), `Qperf_inferido_m3_s` (= `Q`) — se entrassem, o SHAP dividiria o crédito entre colunas equivalentes |
| Descartadas por serem identificadores/constantes | `id_arvore`, `id_configuracao` (só agrupa), `seed`, `versao_schema`, `Pterm`, `eta`, `Vperf`, `Rperf`, `dominio`, `fixa_volume_perf`, fatores |
| Saídas | `volume_mm3`, `comprimento_total_mm`, `raio_medio_mm`, `wss_media_Pa` (**média ponderada pelo comprimento**, definição do gerador; **não** é a média simples da Eq. 20 do Guia; `wss_area_media_Pa` não é usada) |
| Resistência equivalente | Não existe no banco: **derivada** como `ΔP / Q`, com 1 mmHg = 133,3224 Pa |
| Divisão e validação | **Agrupadas** por `id_configuracao` |

**Execução de referência** (`--random-state 42`, 300 árvores; treino = 80 configurações, teste = 20):

| Saída | R² teste (use este) | R² validação cruzada no treino | R² teste aleatório (inflado) | `max_features` | `min_samples_leaf` |
|---|---|---|---|---|---|
| Volume | 0,76 | 0,76 ± 0,09 | 0,95 | 3 | 1 |
| Comprimento total | 0,996 | 0,994 ± 0,004 | 0,998 | 4 | 5 |
| Raio médio | 0,83 | 0,81 ± 0,04 | 0,97 | 2 | 2 |
| Resistência (derivada) | 0,92 | 0,89 ± 0,06 | 0,998 | 3 | 2 |
| Tensão (ponderada por comprimento) | 0,90 | 0,90 ± 0,03 | 0,995 | 2 | 1 |

O teste tem só 20 configurações, então o R² de teste varia com a divisão (`--random-state`); por isso o relatório traz também o R² da validação cruzada. O volume é a propriedade mais difícil de prever.

**Cuidados na interpretação:**

- A **resistência equivalente é determinística** (`ΔP/Q`): o modelo a aprende com facilidade, mas ela não é uma medida da árvore. Trate-a à parte ou omita-a das conclusões físicas.
- A **`seed` não é entrada do modelo**, em nenhum perfil: ela só identifica o sorteio dos pontos terminais, e usá-la deixaria o modelo ajustar ruído. As 5 seeds de cada configuração ficam sempre juntas na divisão.
- Reporte o **R² no teste** junto com o **R² médio ± desvio da validação cruzada**, que também vão no relatório.

### 6.7.1 Usando o CSV gerado pelo nosso script (500 simulações)

Alternativa ao `banco_CCO_XAI_final.csv`: gerar o CSV com o `compute_cco_metrics.py` (seção 5) a partir dos VTK e treinar nele. O `train_random_forest.py` reconhece o formato e, como o CSV traz `id_configuracao`, **mantém a divisão e a validação agrupadas por configuração**. Ele também retira do modelo os parâmetros constantes (`viscosity`, `perfusion_volume`, `terminal_pressure`), que ficam registrados no cabeçalho da saída.

```powershell
python train_random_forest.py --input "C:\Users\Ian(Modo Casual)\Documents\Projeto_CCO_XAI\data\csv\base_500.csv" --output-dir "C:\Users\Ian(Modo Casual)\Documents\Projeto_CCO_XAI\results\resultados_rf_500" --comparar-aleatorio --decimal-brasileiro
```

Diferenças em relação ao `banco`:

- **Resistência equivalente:** vem do nosso cálculo por Poiseuille (coincide com `ΔP/Q` até a 6ª casa), e não da derivação direta.
- **Tensão de cisalhamento:** por padrão é a **média simples** (Eq. 20 do Guia). Com `--tensao comprimento` usa a ponderada pelo comprimento, que é a do banco.
- **Nomes das colunas:** em inglês, como no resto do projeto (`total_intravascular_volume`, `n_terminals`…).

Execução de referência (`--random-state 42`, 300 árvores, treino = 80 configurações, teste = 20):

| Saída | R² teste | R² validação cruzada | R² teste aleatório (inflado) | `max_features` | `min_samples_leaf` |
|---|---|---|---|---|---|
| Volume | 0,83 | 0,75 ± 0,08 | 0,95 | 2 | 1 |
| Comprimento total | 0,996 | 0,994 ± 0,004 | 0,998 | 4 | 5 |
| Raio médio | 0,85 | 0,81 ± 0,05 | 0,98 | 2 | 1 |
| Resistência equivalente | 0,93 | 0,88 ± 0,08 | 0,998 | 3 | 2 |
| Tensão (média simples, Eq. 20) | 0,79 | 0,87 ± 0,05 | 0,97 | 3 | 5 |

### 6.7.2 Perfil do Projeto Integrador (`--perfil integrador`)

O Projeto Integrador CCO-XAI (disciplina de Inteligência Artificial Explicável, UFOP) usa o mesmo banco, mas com **regras próprias**: apenas as 4 entradas obrigatórias (com `deltaP_mmHg` no lugar de `Pperf_mmHg`), outros alvos e uma análise de estabilidade. A `seed` não é entrada em nenhum dos dois perfis. O perfil `integrador` aplica essas regras sem alterar o comportamento do perfil `tcc` (o padrão).

```powershell
python scripts/train_random_forest.py --input dados/banco_CCO_XAI_final.csv --output-dir resultados/rf --perfil integrador --comparar-aleatorio
```

Exige o `banco_CCO_XAI_final.csv` (recusa o CSV gerado pelo nosso extrator). Os caminhos são relativos e configuráveis.

| Exigência do enunciado | O que o perfil faz |
|---|---|
| 4 entradas obrigatórias | `deltaP_mmHg`, `gamma`, `Q_ml_min`, `Nterm` |
| Controle de vazamento | `seed`, `id_arvore`, outros alvos e métricas derivadas **não** são entradas; `id_configuracao` só agrupa a divisão e a validação |
| Alvos obrigatórios | `volume_mm3` e `raio_root_mm` |
| ~20% das configurações no teste, 5 árvores juntas | 20 das 100 configurações (100 árvores), divisão agrupada |
| Ajuste só no desenvolvimento, de preferência com GroupKFold | Busca em grade com `GroupKFold(5)` apenas no treino; o teste é usado uma única vez |
| MAE, RMSE e R², com unidades | Relatório com a coluna `unidade` (também MSE) |
| Preditor ingênuo para contextualizar | `MAE_dummy` e `RMSE_dummy` (prediz a média do treino) |
| Observado × previsto e análise de resíduos | PNGs `observado_vs_predito_*` e `residuos_*` |
| Estabilidade em pelo menos 3 treinamentos ou divisões do desenvolvimento | `--repeticoes` (padrão **5** neste perfil): divisões agrupadas **só do desenvolvimento**, com importância MDI e por permutação, posição média e frequência entre as 2 mais importantes |
| Sementes e protocolo explícitos | `--semente-teste` (fixa o teste) e `--semente-modelo` (modelos, validação cruzada e repetições). `protocolo_execucao.json` registra sementes, ids das configurações de teste, grade, hiperparâmetros escolhidos e versões do Python e das bibliotecas |

**Sementes separadas:** mudar `--semente-modelo` **não altera** o conjunto de teste (conferido); só `--semente-teste` o altera. É isso que permite repetir treinamentos sem reutilizar o teste. `--random-state N` continua existindo como atalho que define as duas.

Arquivos extras: `estabilidade_importancia_repeticoes.csv` (cada repetição, com modelo, alvo, conjunto de avaliação e configuração da técnica), `estabilidade_importancia_resumo.csv`, `estabilidade_importancia.png` e `protocolo_execucao.json`.

Execução de referência (`--semente-teste 42 --semente-modelo 42`, 300 árvores):

| Alvo | R² teste | R² validação cruzada | MAE | RMSE | MAE / RMSE ingênuo | `max_features` |
|---|---|---|---|---|---|---|
| Volume (mm³) | 0,76 | 0,76 ± 0,09 | 46,1 | 58,4 | 98,2 / 121,3 | 3 |
| Raio proximal (mm) | 0,92 | 0,84 ± 0,05 | 0,067 | 0,088 | 0,266 / 0,311 | 2 |

Nas 5 divisões do desenvolvimento, os rankings ficaram estáveis: para o **volume**, `Q_ml_min` em 1º e `deltaP_mmHg` em 2º em todas as repetições, nos dois métodos; para o **raio proximal**, `gamma` em 1º (de longe) e `Q_ml_min` em 2º. Isso descreve o comportamento do **modelo**, não prova mecanismos do CCO.

**O que este script não cobre do projeto:** a comparação com regressão linear, árvore de decisão e XGBoost, a EDA, e toda a Parte II de explicabilidade (SHAP, LIME, PDP/ICE/ALE e a estabilidade dessas técnicas). Também faltam o relatório e o `README.md` da entrega.

### 6.8 Correspondência com o Checklist, o Guia e o Projeto

| Exigência | Onde está | Situação |
|---|---|---|
| Dividir treinamento e teste (Checklist; Guia 7.6; Projeto 15.5) | 80/20, agrupado | ✅ |
| Treinar modelo, um por propriedade (Checklist; Guia 7.4; Projeto 15.5) | 5 modelos independentes | ✅ |
| Validação cruzada (Projeto 15.5; Guia 7.6) | `GroupKFold` no treino | ✅ |
| MAE, RMSE e R² (Checklist; Projeto 15.6); MSE (Guia 7.7) | `relatorio_metricas.csv` | ✅ |
| Salvar modelo (Checklist) | `rf_<propriedade>.joblib` | ✅ |
| Otimização de hiperparâmetros (Guia, cronograma de outubro) | Busca em grade (6.3) | ✅ |
| Gráficos observado × predito (Guia, outubro) | PNGs em `resultados_rf/` | ✅ |
| Análise de resíduos (Projeto Integrador, Etapa 3) | `residuos_*.png` e `residuo_medio`/`residuo_desvio` no relatório | ✅ |
| Os 8 parâmetros de entrada (Guia 7.1) | O `banco` só varia 5, e a `seed` não é usada como entrada: o modelo analisa 4 (ver 6.7) | ⚠️ limitação dos dados |

### 6.9 Etapa 3 — `shap_analysis.py` (SHAP)

Interpreta os modelos salvos pelo treinamento com a técnica SHAP (`TreeExplainer`). O passo a passo detalhado, com a leitura de cada gráfico, está no `PASSO_A_PASSO_SHAP.md`.

```powershell
python shap_analysis.py --modelos-dir "<pasta de saída do treinamento>" --csv "<base_500.csv>" --output-dir "<pasta de saída>" --interacoes
```

| Argumento | Padrão | Descrição |
|---|---|---|
| `--modelos-dir` | *obrigatório* | Pasta com os `rf_<propriedade>.joblib` e o `divisao_treino_teste.csv` (a `--output-dir` do treinamento). |
| `--csv` | *obrigatório* | O CSV usado no treinamento (`base_500.csv`). |
| `--output-dir` | `resultados_shap` | Onde salvar tabelas e figuras. |
| `--conjunto` | `todas` | `todas`, `treino` ou `teste`: quais configurações explicar. |
| `--propriedades` | todas | Restringe a algumas propriedades. |
| `--interacoes` | desligado | Também calcula as interações entre variáveis. |
| `--sem-graficos` | desligado | Só as tabelas. |
| `--decimais` / `--decimal-brasileiro` | `6` / desligado | Formato dos CSVs de saída. |

Saídas por propriedade: importância global (barras), resumo (beeswarm), dependência, explicações locais (menor e maior valor previsto) e, com `--interacoes`, as interações. Também: `shap_mapa_importancia.png`, `shap_importancia_global.csv`, `shap_resumo_direcao.csv`, `shap_vs_mdi.csv` e `shap_protocolo.json`.

Pontos importantes:

- Explica **uma linha por configuração**: como a `seed` não é entrada, as 5 árvores de uma configuração têm os mesmos valores SHAP.
- A aditividade (valor base + soma dos SHAP = predição) é conferida e impressa para cada propriedade.
- Lê os CSVs do treinamento nos dois formatos (padrão ou `--decimal-brasileiro`).
- Os valores SHAP descrevem o comportamento do **modelo**, não provam relações causais do CCO. Requer `pip install shap`.

---

## 7. Receitas prontas (copiar e colar)

Todas partem da pasta `scripts` com o ambiente virtual ativo.

**Testar uma árvore:**
```powershell
python compute_cco_metrics.py --vtk "C:\Users\Ian(Modo Casual)\Documents\Projeto_CCO_XAI\data\vtk\Dados_CCO3D_Teste\M1_Nterm2\TreeNterm2_S1.vtk"
```

**CSV enxuto para abrir no Google Planilhas (pt-BR):**
```powershell
mkdir "C:\Users\Ian(Modo Casual)\Documents\Projeto_CCO_XAI\data\csv"
python compute_cco_metrics.py --data-dir "C:\Users\Ian(Modo Casual)\Documents\Projeto_CCO_XAI\data\vtk\Dados_CCO3D_Teste" --output "C:\Users\Ian(Modo Casual)\Documents\Projeto_CCO_XAI\data\csv\base_reduzida.csv" --colunas reduzido --decimal-brasileiro
```
(O `mkdir` só é necessário na primeira vez.)

**CSV completo para o treinamento:**
```powershell
python compute_cco_metrics.py --data-dir "C:\Users\Ian(Modo Casual)\Documents\Projeto_CCO_XAI\data\vtk\Dados_CCO3D_Teste" --output "C:\Users\Ian(Modo Casual)\Documents\Projeto_CCO_XAI\data\csv\base_completa.csv" --colunas completo --decimais -1
```

**Treinar os Random Forest:**
```powershell
python train_random_forest.py --input "C:\Users\Ian(Modo Casual)\Documents\Projeto_CCO_XAI\data\csv\base_completa.csv" --output-dir "C:\Users\Ian(Modo Casual)\Documents\Projeto_CCO_XAI\results\resultados_rf" --decimal-brasileiro
```

**Rodar sem validações (mais rápido):**
```powershell
python compute_cco_metrics.py --data-dir "..." --output base.csv --no-validate
```

**Ver todas as opções:**
```powershell
python compute_cco_metrics.py --help
python train_random_forest.py --help
```

---

## 8. Hipóteses e convenções adotadas

- **Raiz = nó 0** em todas as árvores.
- **Sangue newtoniano**, escoamento **laminar e permanente** (Lei de Poiseuille), como no método CCO.
- **Vazão igual em todos os terminais** (`Qperf/Nterm`).
- **Unidades:** coordenadas, raios e comprimentos em mm; volumes em mm³; hemodinâmica em SI (Pa, m³/s, Pa·s/m³).
- **Strahler:** terminais começam em **0** (convenção do arquivo de referência).
- **Cilindros:** cada segmento é um cilindro reto; bifurcações não têm geometria própria.
- **Parâmetros por execução:** `--mu`, `--qperf`, `--pperf`, `--pterm`, `--vperf`, `--gamma` e `--seed` valem para **todas** as árvores daquela execução.

---

## 9. Limitações atuais

1. **Só 9 simulações, e só o `Nterm` varia (conjunto M1).** O `banco_CCO_XAI_final.csv` (500 árvores, 5 entradas variando) não tem esse problema. No modelo M1 todos os demais parâmetros são fixos. O Random Forest só consegue aprender a relação com `n_terminals`; a importância dos outros é zero por construção, não por irrelevância física. Esta base serve para **validar o pipeline**, não para concluir nada sobre a influência dos parâmetros (o Guia recomenda 300–500 árvores).
2. **Resistência equivalente constante.** O CCO impõe `ΔP = Pperf − Pterm` na vazão `Q`, logo `Req ≈ (13332,24 − 9599,21) / 8,3333×10⁻⁶ ≈ 4,48×10⁸` em todas as árvores M1. O R² dessa propriedade não tem significado enquanto esses três parâmetros não variarem.
3. **Parâmetros únicos por execução.** Para a fase com parâmetros variando de árvore para árvore (LHS), será preciso rodar por lote de parâmetros ou estender o script para ler uma tabela de parâmetros por simulação.
4. **O SHAP descreve o modelo, não o CCO.** A importância por impureza (MDI) do Random Forest serve só de conferência; a interpretação do TCC é feita com o `shap_analysis.py` e vale tanto quanto o modelo for bom.
5. **Viscosidade assumida.** `3.6e-3 Pa·s` é uma suposição; confirme o valor usado no seu CCO.

---

## 10. Solução de problemas

| Sintoma | Causa | Solução |
|---|---|---|
| `error: unrecognized arguments: ...` | Caminho com espaço/parênteses sem aspas. | Coloque o caminho entre **aspas duplas**. |
| `OSError: Cannot save file into a non-existent directory` | A pasta do `--output` não existe. | Crie com `mkdir "<pasta>"` ou salve na pasta atual (`--output base.csv`). |
| `Este script requer o PyVista` | Biblioteca não instalada (ou venv inativo). | Ative o venv e rode `pip install pyvista`. |
| `ModuleNotFoundError: sklearn` | scikit-learn ausente. | `pip install scikit-learn joblib`. |
| `Nenhuma árvore encontrada em ...` | `--data-dir` aponta para o lugar errado. | Aponte para a pasta-mãe. Os arquivos devem ser `TreeNterm<N>_S1.vtk` (M1) ou `TreeN/arquivos_VTK/TreeN.vtk` (resultados). |
| Números gigantes no Google Planilhas (R² = 747.964.138…) | Ponto decimal lido como milhar numa planilha pt-BR. | Use `--decimal-brasileiro` ou importe o CSV escolhendo a localidade "Estados Unidos". |
| `validação Vtotal: ERRO_LEITURA` ou `[AVISO] conteúdo inesperado` | O `VolumeTreeXXX.txt` tem texto além do número. | Abra o arquivo e deixe só o número. |
| `validação ...: DIVERGENTE` | Cálculo difere da referência. | Confira o arquivo de referência e se o VTK é o da mesma árvore. |
| `O arquivo de entrada não tem todas as colunas necessárias` (treino) | O CSV foi gerado com `--colunas reduzido`. | Gere de novo com `--colunas completo`. |
| Erro de leitura/colunas estranhas no treino | CSV gerado com `--decimal-brasileiro` (separador `;`). | Gere o CSV de treino **sem** `--decimal-brasileiro`. |
| R² negativo ou muito baixo | Poucas amostras e/ou alvo praticamente constante (ex.: Req). | Esperado nesta fase; aumente o número de simulações variando os parâmetros. |

---

## 11. Próximos passos

1. **Planejamento experimental (LHS):** gerar 300–500 árvores variando µ, Nterm, Vperf, Pperf, Pterm, Q, γ e seed (Seção 2.2 do Guia).
2. **Parâmetros por simulação:** fazer a Etapa 1 ler os parâmetros de cada árvore (hoje são valores únicos por execução).
3. **Reexecutar Etapas 1 e 2** na base ampliada.
4. **SHAP:** o `shap_analysis.py` já gera ranking global, resumo (beeswarm), dependência, interações e explicações locais (Seção 7.9 do Guia); falta incorporar os resultados à monografia.
5. **Gráficos e tabelas** para a monografia (`figures/` e `tables/`).

---

## 12. Outros arquivos do projeto

| Arquivo | Descrição |
|---|---|
| `fluxograma_compute_cco_metrics.mermaid` | Fluxograma vertical do script da Etapa 1. |
| `fluxograma_compute_cco_metrics_horizontal.mermaid` | O mesmo fluxograma na horizontal. |
| `secao_implementacao_cco.tex` | Texto em LaTeX (Overleaf) descrevendo a implementação, com equações numeradas. Requer `amsmath` e `amssymb`. |
