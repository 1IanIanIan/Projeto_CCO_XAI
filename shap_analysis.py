#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
shap_analysis.py
==================
Projeto CCO-XAI — Interpretação dos modelos Random Forest com SHAP (Guia de Implementação,
Seções 7.8 e 7.9; Projeto de Pesquisa, Etapa 7; Checklist, Etapa 6).

Lê os modelos salvos por train_random_forest.py (rf_<propriedade>.joblib), calcula os
valores SHAP com shap.TreeExplainer e produz, para cada propriedade de saída:

  1. Importância global: média do |SHAP| de cada variável (gráfico de barras e mapa de calor);
  2. Resumo ("beeswarm"): magnitude, sinal e heterogeneidade das contribuições;
  3. Direção do efeito: se aumentar uma variável tende a aumentar ou reduzir a propriedade;
  4. Gráficos de dependência: valor SHAP em função do valor de cada variável;
  5. Interações entre variáveis (opcional, --interacoes);
  6. Explicações locais (waterfall) para as configurações de menor e de maior valor previsto;
  7. Comparação do ranking SHAP com a importância por impureza (MDI) do Random Forest.

Os valores SHAP descrevem o comportamento do MODELO preditivo. Eles não provam, sozinhos,
relações causais ou mecanismos físicos do CCO.

Dados explicados: uma linha por CONFIGURAÇÃO. Como a seed não é entrada do modelo, as 5
árvores de uma configuração têm as mesmas entradas e, portanto, os mesmos valores SHAP;
usar uma linha por configuração evita contar a mesma situação cinco vezes.

Uso:
    python shap_analysis.py --modelos-dir resultados/resultados_rf --csv dados/base_500.csv \
                            --output-dir resultados/shap

Requisitos: shap, numpy, pandas, scikit-learn, joblib, matplotlib
    pip install shap
"""

import argparse
import json
import os
import platform

import joblib
import numpy as np
import pandas as pd

try:
    import shap
except ImportError:
    raise SystemExit("Este script requer a biblioteca SHAP. Instale com: pip install shap")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

# Rótulo, unidade de exibição e fator de conversão (valor do CSV -> unidade de exibição).
# Só afeta os gráficos e a coluna de rótulos; os modelos usam as unidades originais do CSV.
NOMES_VARIAVEIS = {
    "n_terminals": ("Número de terminais", "", 1.0),
    "Nterm": ("Número de terminais", "", 1.0),
    "perfusion_pressure": ("Pressão de perfusão", "mmHg", 1.0 / 133.3224),
    "Pperf_mmHg": ("Pressão de perfusão", "mmHg", 1.0),
    "deltaP_mmHg": ("Queda de pressão (ΔP)", "mmHg", 1.0),
    "blood_flow": ("Fluxo de perfusão", "mL/min", 6e7),
    "Q_ml_min": ("Fluxo de perfusão", "mL/min", 1.0),
    "bifurcation_exponent": ("Expoente de bifurcação (γ)", "", 1.0),
    "gamma": ("Expoente de bifurcação (γ)", "", 1.0),
    "viscosity": ("Viscosidade", "Pa·s", 1.0),
}

NOMES_PROPRIEDADES = {
    "total_intravascular_volume": ("Volume intravascular total", "mm³"),
    "volume_mm3": ("Volume intravascular total", "mm³"),
    "total_tree_length": ("Comprimento total da árvore", "mm"),
    "comprimento_total_mm": ("Comprimento total da árvore", "mm"),
    "mean_radius": ("Raio médio", "mm"),
    "raio_medio_mm": ("Raio médio", "mm"),
    "equivalent_resistance": ("Resistência equivalente", "Pa·s/m³"),
    "Req_derivada_Pa_s_m3": ("Resistência equivalente (derivada de ΔP/Q)", "Pa·s/m³"),
    "mean_wall_shear_stress": ("Tensão média de cisalhamento (média simples)", "Pa"),
    "wss_length_weighted": ("Tensão média de cisalhamento (ponderada por comprimento)", "Pa"),
    "wss_media_Pa": ("Tensão média de cisalhamento (ponderada por comprimento)", "Pa"),
    "raio_root_mm": ("Raio do segmento proximal (raiz)", "mm"),
}

LIMIAR_MONOTONIA = 0.5   # |correlação de Spearman| mínima para falar em tendência de aumento/redução


# --------------------------------------------------------------------------
# Rótulos
# --------------------------------------------------------------------------
def rotulo_variavel(nome):
    base, unidade, _ = NOMES_VARIAVEIS.get(nome, (nome, "", 1.0))
    return f"{base} ({unidade})" if unidade else base


def fator_variavel(nome):
    return NOMES_VARIAVEIS.get(nome, (nome, "", 1.0))[2]


def info_propriedade(alvo, protocolo):
    nome, unidade = NOMES_PROPRIEDADES.get(alvo, (alvo, ""))
    unidade = protocolo.get("alvos", {}).get(alvo, unidade)
    return nome, unidade


# --------------------------------------------------------------------------
# Entrada de dados
# --------------------------------------------------------------------------
def ler_csv(caminho):
    """Lê um CSV no formato padrão (',' e '.') ou no brasileiro (';' e ',', gerado com
    --decimal-brasileiro), com ou sem BOM. Os CSVs do train_random_forest.py podem estar
    em qualquer um dos dois."""
    with open(caminho, "r", encoding="utf-8-sig") as f:
        cabecalho = f.readline()
    if cabecalho.count(";") > cabecalho.count(","):
        return pd.read_csv(caminho, sep=";", decimal=",", encoding="utf-8-sig")
    return pd.read_csv(caminho, encoding="utf-8-sig")


def carregar_protocolo(dir_modelos):
    caminho = os.path.join(dir_modelos, "protocolo_execucao.json")
    if os.path.isfile(caminho):
        with open(caminho, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def listar_alvos(dir_modelos, protocolo, filtro):
    alvos = list(protocolo.get("alvos", {}))
    if not alvos:
        alvos = sorted(f[3:-7] for f in os.listdir(dir_modelos)
                       if f.startswith("rf_") and f.endswith(".joblib"))
    alvos = [a for a in alvos if os.path.isfile(os.path.join(dir_modelos, f"rf_{a}.joblib"))]
    if filtro:
        alvos = [a for a in alvos if a in filtro]
    if not alvos:
        raise SystemExit(f"Nenhum modelo rf_<propriedade>.joblib encontrado em {dir_modelos}")
    return alvos


def selecionar_configuracoes(df, dir_modelos, conjunto, grupo_col):
    """Seleciona as linhas a explicar e reduz a UMA linha por configuração."""
    caminho = os.path.join(dir_modelos, "divisao_treino_teste.csv")
    rotulos = None
    if os.path.isfile(caminho):
        divisao = ler_csv(caminho)
        if len(divisao) != len(df):
            raise SystemExit("O divisao_treino_teste.csv não tem o mesmo número de linhas do CSV "
                             f"({len(divisao)} x {len(df)}). Use o CSV com que o modelo foi treinado.")
        if "conjunto" not in divisao.columns:
            raise SystemExit(f"O {os.path.basename(caminho)} não tem a coluna 'conjunto' "
                             f"(colunas lidas: {list(divisao.columns)}). Gere-o de novo com a versão "
                             "atual do train_random_forest.py.")
        rotulos = divisao["conjunto"].values
    elif conjunto != "todas":
        raise SystemExit(f"--conjunto {conjunto} exige o divisao_treino_teste.csv em {dir_modelos}")

    df = df.copy()
    df["conjunto"] = rotulos if rotulos is not None else "todas"
    if conjunto != "todas":
        df = df[df["conjunto"] == conjunto]
    if grupo_col and grupo_col in df.columns:
        df = df.drop_duplicates(subset=grupo_col, keep="first")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# Cálculo SHAP
# --------------------------------------------------------------------------
def calcular_shap(modelo, X):
    """Valores SHAP (TreeExplainer padrão), valor base e erro de aditividade."""
    explicador = shap.TreeExplainer(modelo)
    phi = np.asarray(explicador.shap_values(X, check_additivity=False), dtype=float)
    if phi.ndim == 3:                       # algumas versões devolvem (n, F, 1)
        phi = phi[..., 0]
    base = float(np.ravel(explicador.expected_value)[0])
    pred = modelo.predict(X)
    erro = float(np.abs(base + phi.sum(axis=1) - pred).max())
    return explicador, phi, base, pred, erro


def tabela_direcao(alvo, nome_prop, variaveis, phi, valores):
    linhas = []
    imp = np.abs(phi).mean(axis=0)
    posicao = pd.Series(imp).rank(ascending=False, method="min").astype(int).values
    for j, var in enumerate(variaveis):
        x, s = pd.Series(valores[:, j]), pd.Series(phi[:, j])
        rho = np.nan if x.nunique() < 2 or s.nunique() < 2 else x.rank().corr(s.rank())
        if np.isnan(rho):
            tendencia = "sem variação"
        elif rho >= LIMIAR_MONOTONIA:
            tendencia = "aumento da variável tende a AUMENTAR a propriedade"
        elif rho <= -LIMIAR_MONOTONIA:
            tendencia = "aumento da variável tende a REDUZIR a propriedade"
        else:
            tendencia = "efeito fraco ou não monotônico"
        linhas.append({
            "propriedade": alvo, "nome_propriedade": nome_prop, "variavel": var,
            "shap_medio_abs": float(imp[j]), "shap_pct": float(100 * imp[j] / imp.sum()) if imp.sum() else np.nan,
            "posicao": int(posicao[j]), "shap_desvio": float(phi[:, j].std(ddof=1)),
            "shap_min": float(phi[:, j].min()), "shap_max": float(phi[:, j].max()),
            "correlacao_spearman": rho, "tendencia": tendencia,
        })
    return linhas


# --------------------------------------------------------------------------
# Gráficos
# --------------------------------------------------------------------------
def _deslocamentos(valores, n_bins=30):
    """Deslocamento vertical para o 'beeswarm': espalha pontos de valores parecidos."""
    n = len(valores)
    desloc = np.zeros(n)
    if n < 2:
        return desloc
    lo, hi = valores.min(), valores.max()
    faixas = (np.zeros(n, dtype=int) if hi == lo
              else np.minimum(((valores - lo) / (hi - lo) * n_bins).astype(int), n_bins - 1))
    passo = 0.9 / max(np.bincount(faixas).max(), 1)
    for f in np.unique(faixas):
        idx = np.where(faixas == f)[0]
        desloc[idx] = (np.arange(len(idx)) - (len(idx) - 1) / 2.0) * passo
    return desloc


def _cores(valores):
    """Valores da variável normalizados (percentis 5-95) para a escala de cores."""
    lo, hi = np.percentile(valores, [5, 95])
    return np.full(len(valores), 0.5) if hi == lo else np.clip((valores - lo) / (hi - lo), 0, 1)


def _barra_de_cores(fig, ax, rotulo):
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap="coolwarm"), ax=ax,
                      ticks=[0, 1], pad=0.02)
    cb.ax.set_yticklabels(["baixo", "alto"])
    cb.set_label(rotulo)


def grafico_barras(caminho, phi, rotulos, titulo, unidade):
    imp = np.abs(phi).mean(axis=0)
    ordem = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(8.2, 0.8 * len(imp) + 2))
    ax.barh(range(len(imp)), imp[ordem], color="tab:blue")
    for pos, j in enumerate(ordem):
        ax.text(imp[j], pos, f" {imp[j]:.3g}", va="center", fontsize=9)
    ax.set_yticks(range(len(imp)))
    ax.set_yticklabels([rotulos[j] for j in ordem])
    ax.set_xlim(0, imp.max() * 1.18)
    ax.set_xlabel(f"Média do |valor SHAP| ({unidade})")
    ax.set_title(f"Importância global (SHAP): {titulo}", fontsize=11)
    ax.grid(alpha=0.25, axis="x")
    fig.tight_layout()
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


def grafico_beeswarm(caminho, phi, valores, rotulos, titulo, unidade):
    imp = np.abs(phi).mean(axis=0)
    ordem = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(9, 0.95 * len(imp) + 2.2))
    for pos, j in enumerate(ordem):
        ax.scatter(phi[:, j], pos + _deslocamentos(phi[:, j]), c=_cores(valores[:, j]), cmap="coolwarm",
                   vmin=0, vmax=1, s=20, alpha=0.85, edgecolor="none")
    ax.axvline(0, color="0.4", lw=0.8)
    ax.set_yticks(range(len(imp)))
    ax.set_yticklabels([rotulos[j] for j in ordem])
    ax.set_xlabel(f"Valor SHAP (impacto na predição, {unidade})")
    ax.set_title(f"Resumo SHAP (beeswarm): {titulo}", fontsize=11)
    ax.grid(alpha=0.25, axis="x")
    _barra_de_cores(fig, ax, "valor da variável")
    fig.tight_layout()
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


def grafico_dependencia(caminho, phi, valores, rotulos, titulo, unidade):
    F = phi.shape[1]
    imp = np.abs(phi).mean(axis=0)
    colunas = 2
    linhas = (F + colunas - 1) // colunas
    fig, axes = plt.subplots(linhas, colunas, figsize=(11, 4.3 * linhas), squeeze=False)
    for j in range(F):
        ax = axes.ravel()[j]
        outros = [k for k in range(F) if k != j]
        k = outros[int(np.argmax(imp[outros]))] if outros else j
        ax.scatter(valores[:, j], phi[:, j], c=_cores(valores[:, k]), cmap="coolwarm", vmin=0, vmax=1,
                   s=24, alpha=0.85, edgecolor="none")
        ax.axhline(0, color="0.4", lw=0.8, ls="--")
        ax.set_xlabel(rotulos[j])
        ax.set_ylabel(f"Valor SHAP ({unidade})")
        if outros:
            ax.set_title(f"cor: {rotulos[k]} (azul = baixo, vermelho = alto)", fontsize=9)
        ax.grid(alpha=0.25)
    for ax in axes.ravel()[F:]:
        ax.axis("off")
    fig.suptitle(f"Dependência SHAP: {titulo}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(caminho, dpi=170)
    plt.close(fig)


def grafico_waterfall(caminho, phi_i, base, pred_i, valores_i, rotulos, titulo, unidade, caso, id_cfg):
    F = len(phi_i)
    ordem = np.argsort(np.abs(phi_i))                       # menor contribuição embaixo
    acum = [base]
    for j in ordem:
        acum.append(acum[-1] + phi_i[j])
    fig, ax = plt.subplots(figsize=(9, 0.9 * F + 2.4))
    for pos, j in enumerate(ordem):
        ini, fim = acum[pos], acum[pos + 1]
        ax.barh(pos, fim - ini, left=ini, color="tab:red" if phi_i[j] >= 0 else "tab:blue")
        ax.text(max(ini, fim), pos, f"  {phi_i[j]:+.3g}", va="center", ha="left", fontsize=9)
    ax.axvline(base, color="0.5", ls="--", lw=1)
    ax.axvline(pred_i, color="k", ls="--", lw=1)
    ax.set_yticks(range(F))
    ax.set_yticklabels([f"{rotulos[j]} = {valores_i[j]:.4g}" for j in ordem])
    lo, hi = min(acum), max(acum)
    margem = 0.18 * (hi - lo if hi > lo else abs(hi) + 1)
    ax.set_xlim(lo - margem * 0.4, hi + margem)
    ax.set_xlabel(f"Predição ({unidade})")
    ax.set_title(f"{titulo}: configuração {id_cfg} ({caso})\n"
                 f"valor médio do modelo = {base:.4g} → predição = {pred_i:.4g} {unidade}", fontsize=10)
    ax.grid(alpha=0.25, axis="x")
    fig.tight_layout()
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


def grafico_interacoes(caminho, matriz, rotulos, titulo):
    F = len(rotulos)
    fig, ax = plt.subplots(figsize=(1.7 * F + 2, 1.5 * F + 1.6))
    im = ax.imshow(matriz, cmap="Blues")
    for i in range(F):
        for j in range(F):
            ax.text(j, i, f"{matriz[i, j]:.3g}", ha="center", va="center", fontsize=9,
                    color="white" if matriz[i, j] > matriz.max() * 0.6 else "black")
    ax.set_xticks(range(F))
    ax.set_yticks(range(F))
    ax.set_xticklabels(rotulos, rotation=30, ha="right", fontsize=8)
    ax.set_yticklabels(rotulos, fontsize=8)
    ax.set_title(f"Interações SHAP: {titulo}\n(diagonal: efeito principal; fora dela: efeito de interação do par)",
                 fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


def grafico_mapa(caminho, tabela_pct, rotulos_var, rotulos_prop):
    fig, ax = plt.subplots(figsize=(1.5 * len(rotulos_prop) + 3.5, 0.9 * len(rotulos_var) + 2.2))
    im = ax.imshow(tabela_pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(tabela_pct.shape[0]):
        for j in range(tabela_pct.shape[1]):
            v = tabela_pct[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=10,
                    color="white" if v > 55 else "black")
    ax.set_xticks(range(len(rotulos_prop)))
    ax.set_xticklabels(rotulos_prop, rotation=25, ha="right", fontsize=9)
    ax.set_yticks(range(len(rotulos_var)))
    ax.set_yticklabels(rotulos_var, fontsize=9)
    ax.set_title("Importância relativa das variáveis (média do |SHAP|, % por propriedade)", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.04, label="%")
    fig.tight_layout()
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------
# Saída
# --------------------------------------------------------------------------
def salvar_csv(df, caminho, args):
    df = df.copy()
    if args.decimais >= 0:
        cols = df.select_dtypes(include="number").columns
        df[cols] = df[cols].round(args.decimais)
    if args.decimal_brasileiro:
        df.to_csv(caminho, index=False, sep=";", decimal=",", encoding="utf-8-sig")
    else:
        df.to_csv(caminho, index=False)


def main():
    parser = argparse.ArgumentParser(description="Análise SHAP dos modelos Random Forest do CCO-XAI.")
    parser.add_argument("--modelos-dir", required=True,
                        help="Pasta com os rf_<propriedade>.joblib e o divisao_treino_teste.csv "
                             "(a --output-dir de train_random_forest.py).")
    parser.add_argument("--csv", required=True, help="CSV usado no treinamento (base_500.csv).")
    parser.add_argument("--output-dir", default="resultados_shap", help="Pasta de saída.")
    parser.add_argument("--conjunto", choices=["todas", "treino", "teste"], default="todas",
                        help="Configurações a explicar (padrão: todas as 100, uma linha por configuração).")
    parser.add_argument("--propriedades", nargs="*", default=None,
                        help="Restringe a algumas propriedades (nomes como em rf_<propriedade>.joblib).")
    parser.add_argument("--interacoes", action="store_true",
                        help="Também calcula as interações entre variáveis (shap_interaction_values).")
    parser.add_argument("--sem-graficos", action="store_true", help="Só as tabelas, sem PNGs.")
    parser.add_argument("--decimais", type=int, default=6, help="Casas decimais dos CSVs (-1 = sem arredondar).")
    parser.add_argument("--decimal-brasileiro", action="store_true",
                        help="CSVs com vírgula decimal e ';' (Google Planilhas/Excel em pt-BR).")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    protocolo = carregar_protocolo(args.modelos_dir)
    df = ler_csv(args.csv)
    grupo_col = protocolo.get("agrupamento_por") or ("id_configuracao" if "id_configuracao" in df.columns else None)
    alvos = listar_alvos(args.modelos_dir, protocolo, args.propriedades)

    dados = selecionar_configuracoes(df, args.modelos_dir, args.conjunto, grupo_col)
    print(f"SHAP {getattr(shap, '__version__', '?')} | modelos: {len(alvos)} | conjunto: {args.conjunto} | "
          f"linhas explicadas: {len(dados)} ({'uma por configuração' if grupo_col else 'todas as árvores'})\n")

    mdi = None
    caminho_mdi = os.path.join(args.modelos_dir, "importancias_mdi.csv")
    if os.path.isfile(caminho_mdi):
        mdi = ler_csv(caminho_mdi).set_index("variavel")

    direcao, global_abs, nomes_prop_lista = [], {}, {}
    variaveis_ref = None
    for alvo in alvos:
        modelo = joblib.load(os.path.join(args.modelos_dir, f"rf_{alvo}.joblib"))
        variaveis = list(modelo.feature_names_in_)
        faltando = [v for v in variaveis if v not in dados.columns]
        if faltando:
            raise SystemExit(f"O CSV não tem as colunas {faltando} usadas pelo modelo de {alvo}.")
        variaveis_ref = variaveis_ref or variaveis
        nome_prop, unidade = info_propriedade(alvo, protocolo)
        nomes_prop_lista[alvo] = nome_prop
        X = dados[variaveis].astype(float)
        rotulos = [rotulo_variavel(v) for v in variaveis]
        valores = X.values * np.array([fator_variavel(v) for v in variaveis])   # valores para exibição

        explicador, phi, base, pred, erro = calcular_shap(modelo, X)
        tol = 1e-6 * max(1.0, float(np.abs(pred).max()))
        status = "OK" if erro <= tol else "ATENÇÃO"
        print(f"=== {nome_prop} [{unidade}] ===")
        print(f"  valor base (média do modelo) = {base:.6g} | aditividade: máx |base + Σ SHAP − predição| = "
              f"{erro:.2e} ({status})")

        # tabela de valores SHAP (um por configuração)
        tabela = pd.DataFrame({c: dados[c] for c in ([grupo_col] if grupo_col else []) + ["conjunto"]})
        for j, v in enumerate(variaveis):
            tabela[v] = X[v].values
        for j, v in enumerate(variaveis):
            tabela[f"shap_{v}"] = phi[:, j]
        tabela["valor_base"] = base
        tabela["predicao"] = pred
        salvar_csv(tabela, os.path.join(args.output_dir, f"shap_valores_{alvo}.csv"), args)

        linhas = tabela_direcao(alvo, nome_prop, variaveis, phi, valores)
        direcao.extend(linhas)
        global_abs[alvo] = pd.Series({l["variavel"]: l["shap_medio_abs"] for l in linhas})
        for l in sorted(linhas, key=lambda r: r["posicao"]):
            rho = "" if np.isnan(l["correlacao_spearman"]) else f" (ρ = {l['correlacao_spearman']:+.2f})"
            print(f"  {l['posicao']}º {l['variavel']:<22s} média |SHAP| = {l['shap_medio_abs']:.4g} "
                  f"({l['shap_pct']:.0f}%) | {l['tendencia']}{rho}")

        if not args.sem_graficos:
            titulo = nome_prop
            grafico_barras(os.path.join(args.output_dir, f"shap_barras_{alvo}.png"), phi, rotulos, titulo, unidade)
            grafico_beeswarm(os.path.join(args.output_dir, f"shap_beeswarm_{alvo}.png"), phi, valores,
                             rotulos, titulo, unidade)
            grafico_dependencia(os.path.join(args.output_dir, f"shap_dependencia_{alvo}.png"), phi, valores,
                                rotulos, titulo, unidade)
            for caso, idx in (("menor valor previsto", int(np.argmin(pred))),
                              ("maior valor previsto", int(np.argmax(pred)))):
                sufixo = "baixo" if caso.startswith("menor") else "alto"
                id_cfg = dados[grupo_col].iloc[idx] if grupo_col else idx
                grafico_waterfall(os.path.join(args.output_dir, f"shap_local_{alvo}_{sufixo}.png"),
                                  phi[idx], base, float(pred[idx]), valores[idx], rotulos, titulo, unidade,
                                  caso, id_cfg)
                print(f"  explicação local ({caso}): configuração {id_cfg}, predição = {pred[idx]:.4g} {unidade}")

        if args.interacoes:
            inter = np.asarray(explicador.shap_interaction_values(X), dtype=float)
            matriz = np.abs(inter).mean(axis=0)
            fora = ~np.eye(len(variaveis), dtype=bool)
            matriz_exib = matriz.copy()
            matriz_exib[fora] *= 2          # efeito total do par (as duas metades φ_ij e φ_ji)
            tab_int = pd.DataFrame(matriz_exib, index=variaveis, columns=variaveis)
            tab_int.index.name = "variavel"
            salvar_csv(tab_int.reset_index(), os.path.join(args.output_dir, f"shap_interacoes_{alvo}.csv"), args)
            if not args.sem_graficos:
                grafico_interacoes(os.path.join(args.output_dir, f"shap_interacoes_{alvo}.png"),
                                   matriz_exib, rotulos, nome_prop)
            pares = [(matriz_exib[i, j], variaveis[i], variaveis[j])
                     for i in range(len(variaveis)) for j in range(i + 1, len(variaveis))]
            maior = max(pares)
            print(f"  maior interação: {maior[1]} × {maior[2]} (média |interação| = {maior[0]:.3g})")
        print()

    # --------------------------- tabelas e gráficos entre propriedades ---------------------------
    resumo = pd.DataFrame(direcao)
    salvar_csv(resumo, os.path.join(args.output_dir, "shap_resumo_direcao.csv"), args)

    glob = pd.DataFrame(global_abs)
    glob.index.name = "variavel"
    salvar_csv(glob.reset_index(), os.path.join(args.output_dir, "shap_importancia_global.csv"), args)
    pct = 100 * glob / glob.sum(axis=0)

    if mdi is not None:
        linhas_cmp = []
        for alvo in alvos:
            if alvo not in mdi.columns:
                continue
            r_shap = glob[alvo].rank(ascending=False, method="min").astype(int)
            r_mdi = mdi[alvo].reindex(glob.index).rank(ascending=False, method="min").astype(int)
            for v in glob.index:
                linhas_cmp.append({"propriedade": alvo, "variavel": v,
                                   "shap_pct": float(pct.loc[v, alvo]), "posicao_shap": int(r_shap[v]),
                                   "mdi_pct": float(100 * mdi.loc[v, alvo]), "posicao_mdi": int(r_mdi[v])})
        if linhas_cmp:
            salvar_csv(pd.DataFrame(linhas_cmp), os.path.join(args.output_dir, "shap_vs_mdi.csv"), args)
            iguais = sum(1 for alvo in alvos if alvo in mdi.columns and
                         list(glob[alvo].sort_values(ascending=False).index) ==
                         list(mdi[alvo].reindex(glob.index).sort_values(ascending=False).index))
            print(f"Ranking das variáveis idêntico entre SHAP e MDI em {iguais} de {len(alvos)} propriedades "
                  "(detalhes em shap_vs_mdi.csv).")

    if not args.sem_graficos:
        grafico_mapa(os.path.join(args.output_dir, "shap_mapa_importancia.png"), pct.values,
                     [rotulo_variavel(v) for v in pct.index], [nomes_prop_lista[a] for a in pct.columns])

    versoes = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
               "shap": getattr(shap, "__version__", "?")}
    with open(os.path.join(args.output_dir, "shap_protocolo.json"), "w", encoding="utf-8") as f:
        json.dump({"explicador": "shap.TreeExplainer(modelo) padrão (tree_path_dependent)",
                   "conjunto": args.conjunto, "n_linhas_explicadas": int(len(dados)),
                   "uma_linha_por_configuracao": bool(grupo_col),
                   "modelos": alvos, "variaveis": variaveis_ref, "interacoes": args.interacoes,
                   "limiar_monotonia_spearman": LIMIAR_MONOTONIA, "versoes": versoes},
                  f, ensure_ascii=False, indent=2)

    print(f"Resultados salvos em '{args.output_dir}'.")
    print("Lembrete: SHAP descreve o comportamento do MODELO; não prova relações causais do CCO.")


if __name__ == "__main__":
    main()
