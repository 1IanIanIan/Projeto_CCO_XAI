#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_random_forest.py
========================
Projeto CCO-XAI — Etapa 5: Random Forest (Checklist, Projeto de Pesquisa 15.5-15.6
e Guia de Implementação 7.4-7.7 e cronograma de outubro).

Fluxo, na ordem do Checklist e do Guia:
  1. Dividir treinamento (80%) e teste (20%);
  2. Otimizar os hiperparâmetros por validação cruzada, usando SÓ o treino;
  3. Treinar um Random Forest independente para cada propriedade de saída;
  4. Avaliar no conjunto de teste: MAE, MSE, RMSE e R²;
  5. Salvar os modelos, as métricas e os gráficos observado x predito.

Reconhece dois formatos de CSV (detecção automática):
  - "banco":   banco_CCO_XAI_final.csv (100 configurações x 5 seeds; a seed não é entrada
               do modelo, em nenhum perfil). A divisão e a
               validação cruzada são AGRUPADAS por configuração, para que as 5 seeds
               de uma mesma configuração nunca fiquem separadas entre treino e teste
               (evita vazamento). A resistência equivalente é derivada: R_eq = deltaP/Q.
  - "compute": CSV de compute_cco_metrics.py (--colunas completo). Se vier das 500 simulações
               (traz id_configuracao), a divisão e a validação também são agrupadas, e as
               entradas constantes são retiradas do modelo.

Uso:
    python train_random_forest.py --input banco_CCO_XAI_final.csv --output-dir resultados_rf

Requisitos: pandas, numpy, scikit-learn, joblib, matplotlib
"""

import argparse
import json
import os
import platform

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV, GroupKFold, GroupShuffleSplit, KFold, LeaveOneOut,
    cross_val_score, train_test_split,
)

MMHG_PARA_PA = 133.3224          # 100 mmHg = 13332.24 Pa (README dos dados)
ML_MIN_PARA_M3_S = 1e-6 / 60.0   # 1 mL/min em m^3/s

ESQUEMAS = {
    "banco": {
        "descricao": "banco_CCO_XAI_final.csv (configurações x seeds)",
        # Pperf (e não deltaP): como Pterm é fixo, deltaP = Pperf - Pterm é redundante.
        # Qterm = Q/Nterm e Qperf_inferido = Q também são redundantes; ids e constantes ficam de fora.
        # A seed NÃO é entrada: só identifica o sorteio dos pontos terminais (não é um parâmetro
        # físico), e usá-la deixaria o modelo ajustar ruído. As 5 seeds de cada configuração
        # ficam sempre juntas na divisão (agrupamento por id_configuracao).
        "entradas": ["Pperf_mmHg", "gamma", "Q_ml_min", "Nterm"],
        "saidas": {
            "volume_mm3": ("Volume intravascular total", "mm³"),
            "comprimento_total_mm": ("Comprimento total da árvore", "mm"),
            "raio_medio_mm": ("Raio médio", "mm"),
            "Req_derivada_Pa_s_m3": ("Resistência equivalente (derivada de ΔP/Q)", "Pa·s/m³"),
            "wss_media_Pa": ("Tensão média de cisalhamento", "Pa"),
        },
        "necessarias": [
            "id_arvore", "id_configuracao", "Pperf_mmHg", "Pterm_mmHg", "deltaP_mmHg",
            "gamma", "Q_ml_min", "Nterm", "volume_mm3",
            "comprimento_total_mm", "raio_medio_mm", "wss_media_Pa",
        ],
        "grupo": "id_configuracao",
        "id": "id_arvore",
    },
    "compute": {
        "descricao": "CSV de compute_cco_metrics.py (--colunas completo)",
        "entradas": [
            "viscosity", "n_terminals", "perfusion_volume", "perfusion_pressure",
            "terminal_pressure", "blood_flow", "bifurcation_exponent",
        ],
        "saidas": {
            "total_intravascular_volume": ("Volume intravascular total", "mm³"),
            "total_tree_length": ("Comprimento total da árvore", "mm"),
            "mean_radius": ("Raio médio", "mm"),
            "equivalent_resistance": ("Resistência equivalente", "Pa·s/m³"),
            "mean_wall_shear_stress": ("Tensão média de cisalhamento (média simples, Eq. 20)", "Pa"),
        },
        "necessarias": None,  # entradas + saídas
        "grupo": None,
        "id": "sim_id",
    },
}


# Perfil do Projeto Integrador CCO-XAI (disciplina de Inteligência Artificial Explicável, UFOP).
# Entradas obrigatórias e targets obrigatórios, conforme o enunciado. NÃO entram como
# atributos: id_arvore, id_configuracao (só agrupa a validação), seed, outros targets,
# métricas derivadas da árvore nem grandezas que reproduzam o resultado a prever.
PERFIL_INTEGRADOR = {
    "entradas": ["deltaP_mmHg", "gamma", "Q_ml_min", "Nterm"],
    "saidas": {
        "volume_mm3": ("Volume intravascular total (V_intra)", "mm³"),
        "raio_root_mm": ("Raio do segmento proximal (raiz)", "mm"),
    },
    "necessarias": ["id_arvore", "id_configuracao", "deltaP_mmHg", "gamma", "Q_ml_min", "Nterm",
                    "volume_mm3", "raio_root_mm"],
    "repeticoes_padrao": 5,
}


# --------------------------------------------------------------------------
# Formatos de entrada
# --------------------------------------------------------------------------
def colunas_necessarias(esquema):
    esq = ESQUEMAS[esquema]
    return esq["necessarias"] or (esq["entradas"] + list(esq["saidas"]))


def detectar_esquema(df, escolha):
    """Decide qual formato de CSV foi fornecido (ou valida a escolha do usuário)."""
    if escolha != "auto":
        faltando = [c for c in colunas_necessarias(escolha) if c not in df.columns]
        if faltando:
            raise SystemExit(f"O CSV não tem as colunas do esquema '{escolha}': {faltando}")
        return escolha
    for nome in ("banco", "compute"):
        if all(c in df.columns for c in colunas_necessarias(nome)):
            return nome
    msg = ["O CSV não corresponde a nenhum formato conhecido. Colunas que faltam:"]
    for nome in ("banco", "compute"):
        faltando = [c for c in colunas_necessarias(nome) if c not in df.columns]
        msg.append(f"  - para '{nome}' ({ESQUEMAS[nome]['descricao']}): {faltando}")
    msg.append("Para o formato 'compute', gere o CSV com: python compute_cco_metrics.py "
               "--data-dir <pasta> --colunas completo --output base_cco.csv")
    raise SystemExit("\n".join(msg))


def preparar_banco(df):
    """Deriva a resistência equivalente e confere as suposições usadas para
    descartar colunas redundantes. Retorna (df, avisos, parametros_fixos)."""
    df = df.copy()
    avisos = []
    if not np.allclose(df["deltaP_mmHg"], df["Pperf_mmHg"] - df["Pterm_mmHg"]):
        avisos.append("deltaP_mmHg NÃO é igual a Pperf_mmHg - Pterm_mmHg em todas as linhas; "
                      "a premissa de que deltaP é redundante deixa de valer — revise as entradas.")
    q_si = df["Q_ml_min"] * ML_MIN_PARA_M3_S
    df["Req_derivada_Pa_s_m3"] = df["deltaP_mmHg"] * MMHG_PARA_PA / q_si
    fixos = {c: df[c].iloc[0] for c in ("Pterm_mmHg", "eta_Pa_s", "Vperf_m3")
             if c in df.columns and df[c].nunique() == 1}
    return df, avisos, fixos


def check_input_variability(df, entradas):
    """Avisa quando um parâmetro de entrada não varia: o Random Forest não
    aprende nada sobre uma variável constante."""
    constantes = [c for c in entradas if df[c].nunique() <= 1]
    if constantes:
        print("[AVISO] Parâmetros de entrada CONSTANTES nesta base (importância ~0):")
        for c in constantes:
            print(f"    - {c} (valor único: {df[c].iloc[0]})")
        print("        Para estudar a influência deles, é preciso simulações que os variem "
              "(ver Seção 2.2 do Guia — LHS).\n")


# --------------------------------------------------------------------------
# Hiperparâmetros
# --------------------------------------------------------------------------
def parse_max_features(value):
    """Interpreta --max-features (mesma semântica do scikit-learn):
      "sqrt"/"log2"; inteiro (ex.: 2 = duas variáveis por divisão); ou fração
      em (0, 1] (ex.: 0.3333; 1.0 = TODAS as variáveis, sem seleção aleatória)."""
    v = str(value).strip().lower()
    if v in ("sqrt", "log2"):
        return v
    try:
        if v.isdigit():
            n = int(v)
            if n < 1:
                raise ValueError
            return n
        f = float(v)
        if not (0.0 < f <= 1.0):
            raise ValueError
        return f
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"valor inválido para --max-features: '{value}'. Use 'sqrt', 'log2', "
            "um inteiro (ex.: 2) ou uma fração em (0, 1] (ex.: 0.3333 ou 1.0)."
        )


def format_max_features(value):
    """Floats sempre com ponto (1.0 = todas as variáveis), para não confundir
    com o inteiro 1 (= uma variável por divisão)."""
    if not isinstance(value, float):
        return str(value)
    texto = f"{value:.4g}"
    return texto if ("." in texto or "e" in texto) else texto + ".0"


def grade_hiperparametros(n_entradas):
    """Grade da otimização: nº de variáveis sorteadas por divisão (o 'm' do
    algoritmo) e tamanho mínimo das folhas. n_estimators fica fixo: mais árvores
    não causam overfitting (Breiman, 2001), apenas custo computacional."""
    return {
        "max_features": list(range(1, n_entradas + 1)),
        "min_samples_leaf": [1, 2, 5],
    }


# --------------------------------------------------------------------------
# Divisões treino/teste e validação cruzada
# --------------------------------------------------------------------------
def dividir_grupos(n_splits, random_state):
    """GroupKFold embaralhado quando a versão do scikit-learn permite."""
    try:
        return GroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    except TypeError:
        return GroupKFold(n_splits=n_splits)


def dividir_treino_teste(df, grupo_col, fracao_teste, random_state):
    """Divisão 80/20. Com grupos, cada configuração inteira (todas as seeds) vai
    para o treino OU para o teste."""
    idx = np.arange(len(df))
    if grupo_col is not None:
        gss = GroupShuffleSplit(n_splits=1, test_size=fracao_teste, random_state=random_state)
        tr, te = next(gss.split(idx, groups=df[grupo_col].values))
    else:
        tr, te = train_test_split(idx, test_size=fracao_teste, random_state=random_state)
    return np.sort(tr), np.sort(te)


def cv_do_treino(grupo_col, n_splits, random_state):
    if grupo_col is not None:
        return dividir_grupos(n_splits, random_state)
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def metricas(y_obs, y_pred):
    mse = mean_squared_error(y_obs, y_pred)
    return {"MAE": mean_absolute_error(y_obs, y_pred), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "R2": r2_score(y_obs, y_pred)}


# --------------------------------------------------------------------------
# Treinamento de uma propriedade
# --------------------------------------------------------------------------
def treinar_propriedade(df, entradas, alvo, grupo_col, idx_tr, idx_te, args):
    """Otimiza (validação cruzada no treino), treina e avalia no teste."""
    tr, te = df.iloc[idx_tr], df.iloc[idx_te]
    X_tr, y_tr, X_te, y_te = tr[entradas], tr[alvo], te[entradas], te[alvo]
    g_tr = tr[grupo_col] if grupo_col else None
    cv = cv_do_treino(grupo_col, args.folds, args.semente_modelo)

    base = RandomForestRegressor(n_estimators=args.n_estimators,
                                 random_state=args.semente_modelo, n_jobs=-1)
    if args.sem_otimizar:
        params = {"max_features": args.max_features, "min_samples_leaf": 1}
        model = clone(base).set_params(**params)
        scores = cross_val_score(model, X_tr, y_tr, cv=cv, groups=g_tr, scoring="r2")
        cv_media, cv_desvio = float(scores.mean()), float(scores.std(ddof=1))
        model.fit(X_tr, y_tr)
    else:
        busca = GridSearchCV(base, grade_hiperparametros(len(entradas)), cv=cv,
                             scoring="r2", refit=True, n_jobs=1)
        busca.fit(X_tr, y_tr, groups=g_tr)
        model, params = busca.best_estimator_, busca.best_params_
        i = busca.best_index_
        cv_media = float(busca.cv_results_["mean_test_score"][i])
        cv_desvio = float(busca.cv_results_["std_test_score"][i])

    y_pred = model.predict(X_te)
    m_dummy = metricas(y_te, DummyRegressor(strategy="mean").fit(X_tr, y_tr).predict(X_te))
    resultado = {
        "propriedade": alvo,
        "n_treino": len(idx_tr),
        "n_teste": len(idx_te),
        **metricas(y_te, y_pred),
        "R2_cv_treino_media": cv_media,
        "R2_cv_treino_desvio": cv_desvio,
        "R2_teste_aleatorio": np.nan,
        "MAE_dummy": m_dummy["MAE"],
        "RMSE_dummy": m_dummy["RMSE"],
        "_params": dict(params),
        "max_features": format_max_features(params["max_features"]),
        "min_samples_leaf": params["min_samples_leaf"],
        "n_estimators": args.n_estimators,
        "metodo_avaliacao": ("Teste 80/20 agrupado por configuração; validação cruzada "
                             f"GroupKFold({args.folds}) no treino" if grupo_col else
                             f"Teste 80/20; validação cruzada KFold({args.folds}) no treino"),
    }

    if args.comparar_aleatorio and grupo_col:
        # Demonstração do vazamento: mesma divisão 80/20, mas sorteando LINHAS.
        a_tr, a_te = train_test_split(np.arange(len(df)), test_size=args.teste_fracao,
                                      random_state=args.semente_teste)
        m = clone(model).fit(df.iloc[a_tr][entradas], df.iloc[a_tr][alvo])
        resultado["R2_teste_aleatorio"] = r2_score(df.iloc[a_te][alvo],
                                                   m.predict(df.iloc[a_te][entradas]))

    importancias = pd.Series(model.feature_importances_, index=entradas)
    return model, resultado, importancias, y_te, y_pred


def avaliar_poucas_amostras(df, entradas, alvo, args):
    """Base com menos de 30 simulações (ex.: as 9 do modelo M1): um teste 80/20
    teria 2 amostras e não diria nada. Usa Leave-One-Out, sem otimização."""
    X, y = df[entradas], df[alvo]
    model = RandomForestRegressor(n_estimators=args.n_estimators, max_features=args.max_features,
                                  random_state=args.semente_modelo, n_jobs=-1)
    y_pred = np.full(len(y), np.nan)
    for tr, te in LeaveOneOut().split(X):
        y_pred[te] = clone(model).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
    model.fit(X, y)
    resultado = {
        "propriedade": alvo, "n_treino": len(df), "n_teste": len(df), **metricas(y, y_pred),
        "R2_cv_treino_media": np.nan, "R2_cv_treino_desvio": np.nan, "R2_teste_aleatorio": np.nan,
        "max_features": format_max_features(args.max_features), "min_samples_leaf": 1,
        "n_estimators": args.n_estimators,
        "metodo_avaliacao": f"Leave-One-Out (n={len(df)}: amostra pequena demais para 80/20)",
    }
    return model, resultado, pd.Series(model.feature_importances_, index=entradas), y, y_pred


# --------------------------------------------------------------------------
# Saídas: CSVs e gráficos
# --------------------------------------------------------------------------
def salvar_csv(df, caminho, args, decimais=None):
    df = df.copy()
    casas = args.decimais if decimais is None else decimais
    if casas >= 0:
        cols = df.select_dtypes(include="number").columns
        df[cols] = df[cols].round(casas)
    if args.decimal_brasileiro:
        if "max_features" in df.columns:  # coluna de texto: troca o ponto por vírgula também
            df["max_features"] = df["max_features"].astype(str).str.replace(".", ",", regex=False)
        df.to_csv(caminho, index=False, sep=";", decimal=",", encoding="utf-8-sig")
    else:
        df.to_csv(caminho, index=False)


def _painel(ax, y_obs, y_pred, titulo, unidade, r2, rmse):
    ax.scatter(y_obs, y_pred, s=22, alpha=0.75, edgecolor="none")
    lo, hi = min(np.min(y_obs), np.min(y_pred)), max(np.max(y_obs), np.max(y_pred))
    m = 0.03 * (hi - lo if hi > lo else 1.0)
    ax.plot([lo - m, hi + m], [lo - m, hi + m], "k--", lw=1, label="predição perfeita")
    ax.set_xlim(lo - m, hi + m)
    ax.set_ylim(lo - m, hi + m)
    ax.set_xlabel(f"Observado ({unidade})")
    ax.set_ylabel(f"Predito ({unidade})")
    ax.set_title(titulo, fontsize=10)
    ax.text(0.04, 0.96, f"R² = {r2:.3f}\nRMSE = {rmse:.3g}", transform=ax.transAxes,
            va="top", fontsize=9, bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    ax.grid(alpha=0.25)


def gerar_graficos(dados, pasta, rotulo_conjunto):
    """Gráficos observado x predito (Guia, cronograma de outubro): um PNG por
    propriedade e um painel com todas."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[AVISO] matplotlib não instalado: gráficos não gerados (pip install matplotlib).")
        return []
    arquivos = []
    for alvo, d in dados.items():
        fig, ax = plt.subplots(figsize=(5.2, 5))
        _painel(ax, d["y_obs"], d["y_pred"], f"{d['nome']} — {rotulo_conjunto}",
                d["unidade"], d["R2"], d["RMSE"])
        fig.tight_layout()
        caminho = os.path.join(pasta, f"observado_vs_predito_{alvo}.png")
        fig.savefig(caminho, dpi=200)
        plt.close(fig)
        arquivos.append(caminho)
    n = len(dados)
    colunas = 3
    linhas = (n + colunas - 1) // colunas
    fig, axes = plt.subplots(linhas, colunas, figsize=(5 * colunas, 4.8 * linhas))
    axes = np.atleast_1d(axes).ravel()
    for ax, (alvo, d) in zip(axes, dados.items()):
        _painel(ax, d["y_obs"], d["y_pred"], d["nome"], d["unidade"], d["R2"], d["RMSE"])
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(f"Valores observados × preditos — {rotulo_conjunto}", fontsize=12)
    fig.tight_layout()
    caminho = os.path.join(pasta, "observado_vs_predito_todas.png")
    fig.savefig(caminho, dpi=200)
    plt.close(fig)
    arquivos.append(caminho)
    return arquivos


def _media_por_faixa(x, y, n_faixas=8):
    """Média de y em faixas de x com o mesmo número de pontos (para ver tendências)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 2 * n_faixas:
        n_faixas = max(2, len(x) // 5)
    bordas = np.unique(np.quantile(x, np.linspace(0, 1, n_faixas + 1)))
    if len(bordas) < 3:
        return np.array([]), np.array([])
    idx = np.clip(np.digitize(x, bordas[1:-1]), 0, len(bordas) - 2)
    xs, ys = [], []
    for k in range(len(bordas) - 1):
        m = idx == k
        if m.any():
            xs.append(x[m].mean())
            ys.append(y[m].mean())
    return np.array(xs), np.array(ys)


def _painel_resid_vs_pred(ax, y_pred, resid, titulo, unidade):
    ax.scatter(y_pred, resid, s=22, alpha=0.7, edgecolor="none")
    ax.axhline(0, color="k", ls="--", lw=1)
    xs, ys = _media_por_faixa(y_pred, resid)
    if len(xs):
        ax.plot(xs, ys, "o-", color="tab:red", lw=1.5, ms=4, label="média por faixa")
        ax.legend(fontsize=8, loc="best")
    ax.set_xlabel(f"Predito ({unidade})")
    ax.set_ylabel(f"Resíduo = observado − predito ({unidade})")
    ax.set_title(titulo, fontsize=10)
    ax.grid(alpha=0.25)


def _painel_hist_resid(ax, resid, unidade):
    ax.hist(resid, bins=15, edgecolor="white")
    ax.axvline(0, color="k", ls="--", lw=1)
    ax.axvline(np.mean(resid), color="tab:red", lw=1.5, label=f"média = {np.mean(resid):.3g}")
    ax.set_xlabel(f"Resíduo ({unidade})")
    ax.set_ylabel("Nº de árvores")
    ax.set_title(f"Distribuição dos resíduos (desvio = {np.std(resid, ddof=1):.3g})", fontsize=10)
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.25)


def gerar_graficos_residuos(dados, pasta, rotulo_conjunto):
    """Análise de resíduos (resíduo = observado - predito): um PNG por propriedade com
    (esq.) resíduo x predito, para ver viés e heterocedasticidade, e (dir.) histograma dos
    resíduos; mais um painel com todas as propriedades."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[AVISO] matplotlib não instalado: gráficos de resíduos não gerados.")
        return []
    arquivos = []
    for alvo, d in dados.items():
        resid = d["y_obs"] - d["y_pred"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
        _painel_resid_vs_pred(ax1, d["y_pred"], resid, f"{d['nome']}: resíduo × predito", d["unidade"])
        _painel_hist_resid(ax2, resid, d["unidade"])
        fig.suptitle(f"Análise de resíduos — {rotulo_conjunto}", fontsize=11)
        fig.tight_layout()
        caminho = os.path.join(pasta, f"residuos_{alvo}.png")
        fig.savefig(caminho, dpi=200)
        plt.close(fig)
        arquivos.append(caminho)
    n = len(dados)
    fig, axes = plt.subplots(n, 2, figsize=(11, 4.2 * n), squeeze=False)
    for (alvo, d), (ax1, ax2) in zip(dados.items(), axes):
        resid = d["y_obs"] - d["y_pred"]
        _painel_resid_vs_pred(ax1, d["y_pred"], resid, f"{d['nome']}: resíduo × predito", d["unidade"])
        _painel_hist_resid(ax2, resid, d["unidade"])
    fig.suptitle(f"Análise de resíduos — {rotulo_conjunto}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    caminho = os.path.join(pasta, "residuos_todas.png")
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    arquivos.append(caminho)
    return arquivos


def analisar_estabilidade(df, entradas, alvo, nome_alvo, grupo_col, idx_dev, params, args, n_rep,
                          n_perm=10):
    """Estabilidade da importância das variáveis (Projeto Integrador, Etapa 6).

    Repete o treinamento n_rep vezes em divisões AGRUPADAS do conjunto de DESENVOLVIMENTO
    (o teste final não é usado): em cada repetição, treina com ~80% das configurações do
    desenvolvimento e mede a importância (MDI e permutação) na validação interna (~20%).
    Usa os hiperparâmetros já escolhidos para a propriedade."""
    dev = df.iloc[idx_dev].reset_index(drop=True)
    linhas = []
    for r in range(1, n_rep + 1):
        semente = args.semente_modelo + r
        gss = GroupShuffleSplit(n_splits=1, test_size=args.teste_fracao, random_state=semente)
        i_tr, i_va = next(gss.split(np.arange(len(dev)), groups=dev[grupo_col].values))
        d_tr, d_va = dev.iloc[i_tr], dev.iloc[i_va]
        modelo = RandomForestRegressor(n_estimators=args.n_estimators, random_state=semente,
                                       n_jobs=-1, **params)
        modelo.fit(d_tr[entradas], d_tr[alvo])
        r2_val = float(r2_score(d_va[alvo], modelo.predict(d_va[entradas])))
        perm = permutation_importance(modelo, d_va[entradas], d_va[alvo], n_repeats=n_perm,
                                      random_state=semente, n_jobs=1)
        conjunto = (f"validação interna do desenvolvimento: {d_va[grupo_col].nunique()} configurações "
                    f"({len(d_va)} árvores); treino interno: {d_tr[grupo_col].nunique()} configurações")
        for metodo, valores, cfg in (
            ("MDI", modelo.feature_importances_,
             "feature_importances_ (redução de impureza), calculada no treino interno"),
            ("Permutação", perm.importances_mean,
             f"permutation_importance, {n_perm} repetições, métrica R², na validação interna"),
        ):
            posicao = pd.Series(valores, index=entradas).rank(ascending=False, method="min")
            for var, val in zip(entradas, valores):
                linhas.append({
                    "propriedade": alvo, "nome_propriedade": nome_alvo, "modelo": "RandomForest",
                    "repeticao": r, "semente": semente, "metodo": metodo,
                    "configuracao_tecnica": cfg, "conjunto_avaliacao": conjunto,
                    "R2_validacao_interna": r2_val, "variavel": var,
                    "importancia": float(val), "posicao": int(posicao[var]),
                })
    return pd.DataFrame(linhas)


def resumir_estabilidade(estab):
    """Posição média, frequência entre as duas mais importantes e média ± desvio da importância."""
    chaves = ["propriedade", "metodo", "variavel"]
    resumo = (estab.groupby(chaves, sort=False)
              .agg(importancia_media=("importancia", "mean"),
                   importancia_desvio=("importancia", lambda x: x.std(ddof=1)),
                   posicao_media=("posicao", "mean"),
                   freq_top2=("posicao", lambda x: float((x <= 2).mean())),
                   n_repeticoes=("repeticao", "nunique"))
              .reset_index())
    contexto = (estab.groupby(["propriedade", "metodo"], sort=False)
                .agg(modelo=("modelo", "first"), configuracao_tecnica=("configuracao_tecnica", "first"),
                     conjunto_avaliacao=("conjunto_avaliacao", "first"))
                .reset_index())
    resumo = resumo.merge(contexto, on=["propriedade", "metodo"])
    return resumo.sort_values(["propriedade", "metodo", "posicao_media"]).reset_index(drop=True)


def grafico_estabilidade(resumo, nomes, pasta):
    """Importância média ± desvio entre as repetições, por propriedade e método."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[AVISO] matplotlib não instalado: gráfico de estabilidade não gerado.")
        return None
    alvos = list(dict.fromkeys(resumo["propriedade"]))
    metodos = ["MDI", "Permutação"]
    fig, axes = plt.subplots(len(alvos), 2, figsize=(11, 3.3 * len(alvos)), squeeze=False)
    for i, alvo in enumerate(alvos):
        for j, metodo in enumerate(metodos):
            d = resumo[(resumo["propriedade"] == alvo) & (resumo["metodo"] == metodo)]
            d = d.sort_values("importancia_media")
            ax = axes[i][j]
            ax.barh(d["variavel"], d["importancia_media"], xerr=d["importancia_desvio"].fillna(0),
                    capsize=3, color="tab:blue" if metodo == "MDI" else "tab:orange")
            ax.set_title(f"{nomes.get(alvo, alvo)} — {metodo}", fontsize=10)
            ax.set_xlabel("importância média ± desvio entre as repetições"
                          if metodo == "MDI" else "queda média do R² ± desvio entre as repetições")
            ax.grid(alpha=0.25, axis="x")
    n_rep = int(resumo["n_repeticoes"].max())
    fig.suptitle(f"Estabilidade da importância das variáveis ({n_rep} divisões agrupadas do desenvolvimento)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    caminho = os.path.join(pasta, "estabilidade_importancia.png")
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    return caminho


def salvar_protocolo(args, nome_esquema, entradas, saidas, grupo_col, df, idx_tr, idx_te, relatorio, n_rep):
    """Protocolo da execução (sementes, divisão, hiperparâmetros, versões) para reprodutibilidade."""
    versoes = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}
    try:
        import sklearn
        versoes["scikit-learn"] = sklearn.__version__
    except ImportError:
        pass
    try:
        import matplotlib
        versoes["matplotlib"] = matplotlib.__version__
    except ImportError:
        pass
    protocolo = {
        "perfil": args.perfil,
        "formato_do_csv": nome_esquema,
        "arquivo_de_entrada": os.path.basename(args.input),
        "entradas": entradas,
        "alvos": {k: v[1] for k, v in saidas.items()},
        "agrupamento_por": grupo_col,
        "sementes": {"teste": args.semente_teste, "modelo": args.semente_modelo},
        "fracao_teste": args.teste_fracao,
        "n_arvores": {"treino": int(len(idx_tr)), "teste": int(len(idx_te))},
        "n_configuracoes": ({"treino": int(df.iloc[idx_tr][grupo_col].nunique()),
                             "teste": int(df.iloc[idx_te][grupo_col].nunique())} if grupo_col else None),
        "ids_configuracao_teste": (sorted(int(x) for x in df.iloc[idx_te][grupo_col].unique())
                                   if grupo_col else None),
        "validacao_cruzada_no_desenvolvimento": (f"GroupKFold({args.folds})" if grupo_col
                                                 else f"KFold({args.folds})"),
        "otimizacao_de_hiperparametros": (None if args.sem_otimizar else {
            "grade": grade_hiperparametros(len(entradas)), "criterio": "R² médio da validação cruzada",
            "dados": "somente o conjunto de desenvolvimento (treino)"}),
        "n_estimators": args.n_estimators,
        "hiperparametros_escolhidos": {r["propriedade"]: {"max_features": r["max_features"],
                                                          "min_samples_leaf": int(r["min_samples_leaf"])}
                                       for r in relatorio},
        "repeticoes_de_estabilidade": n_rep,
        "versoes": versoes,
    }
    caminho = os.path.join(args.output_dir, "protocolo_execucao.json")
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(protocolo, f, ensure_ascii=False, indent=2,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return caminho


# --------------------------------------------------------------------------
# Programa principal
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Treina e avalia os modelos Random Forest do projeto CCO-XAI."
    )
    parser.add_argument("--input", type=str, required=True,
                        help="CSV de entrada (banco_CCO_XAI_final.csv ou o CSV 'completo' "
                             "de compute_cco_metrics.py).")
    parser.add_argument("--esquema", choices=["auto", "banco", "compute"], default="auto",
                        help="Formato do CSV (padrão: detecta automaticamente).")
    parser.add_argument("--output-dir", type=str, default="resultados_rf",
                        help="Pasta de saída (modelos, relatório, predições, importâncias, gráficos).")
    parser.add_argument("--teste-fracao", type=float, default=0.2,
                        help="Fração reservada para teste (padrão: 0.2, ou seja, 80/20).")
    parser.add_argument("--folds", type=int, default=5,
                        help="Partições da validação cruzada feita no treino (padrão: 5).")
    parser.add_argument("--sem-otimizar", action="store_true",
                        help="Pula a busca de hiperparâmetros e usa --max-features fixo "
                             "(min_samples_leaf=1). Mais rápido; útil só para testes.")
    parser.add_argument("--max-features", type=parse_max_features, default=1 / 3,
                        help="Usado só com --sem-otimizar: variáveis sorteadas por divisão. "
                             "Aceita 'sqrt', 'log2', inteiro ou fração em (0, 1]. 1.0 = todas.")
    parser.add_argument("--n-estimators", type=int, default=300,
                        help="Número de árvores de cada Random Forest (padrão: 300).")
    parser.add_argument("--random-state", type=int, default=None,
                        help="Atalho: define --semente-teste e --semente-modelo de uma vez "
                             "(padrão: 42).")
    parser.add_argument("--semente-teste", type=int, default=None,
                        help="Semente da divisão treino/teste. Mantenha FIXA para que o conjunto de "
                             "teste seja sempre o mesmo (padrão: --random-state, ou 42).")
    parser.add_argument("--semente-modelo", type=int, default=None,
                        help="Semente dos modelos, da validação cruzada e das repetições de "
                             "estabilidade (padrão: --random-state, ou 42).")
    parser.add_argument("--perfil", choices=["tcc", "integrador"], default="tcc",
                        help="'tcc' (padrão): entradas e propriedades do TCC. 'integrador': Projeto "
                             "Integrador CCO-XAI (IA Explicável): entradas deltaP_mmHg, gamma, Q_ml_min "
                             "e Nterm (sem seed nem ids), alvos volume_mm3 e raio_root_mm e análise de "
                             "estabilidade. Exige o banco_CCO_XAI_final.csv.")
    parser.add_argument("--repeticoes", type=int, default=None,
                        help="Nº de treinamentos repetidos, em divisões agrupadas do conjunto de "
                             "DESENVOLVIMENTO (sem usar o teste), para medir a estabilidade da "
                             "importância das variáveis (MDI e permutação). Padrão: 5 no perfil "
                             "integrador, 0 no tcc.")
    parser.add_argument("--comparar-aleatorio", action="store_true",
                        help="Também reporta o R² de um teste 80/20 ALEATÓRIO (ignora as "
                             "configurações), para mostrar o vazamento entre seeds. Só no 'banco'.")
    parser.add_argument("--tensao", choices=["guia", "comprimento"], default="guia",
                        help="Qual tensão de cisalhamento modelar (só para CSV de compute_cco_metrics.py): "
                             "'guia' = média simples dos segmentos (Eq. 20 do Guia, padrão); "
                             "'comprimento' = média ponderada pelo comprimento, que é a definição do "
                             "gerador CCO (wss_media_Pa).")
    parser.add_argument("--sem-graficos", action="store_true", help="Não gera os gráficos PNG.")
    parser.add_argument("--decimais", type=int, default=4,
                        help="Casas decimais nos CSVs de saída (padrão: 4). -1 = precisão total.")
    parser.add_argument("--decimal-brasileiro", action="store_true",
                        help="CSVs com vírgula decimal e ';' (Google Planilhas/Excel em pt-BR).")
    args = parser.parse_args()

    semente_base = 42 if args.random_state is None else args.random_state
    args.semente_teste = semente_base if args.semente_teste is None else args.semente_teste
    args.semente_modelo = semente_base if args.semente_modelo is None else args.semente_modelo
    if args.repeticoes is None:
        args.repeticoes = PERFIL_INTEGRADOR["repeticoes_padrao"] if args.perfil == "integrador" else 0

    os.makedirs(args.output_dir, exist_ok=True)
    df = pd.read_csv(args.input)
    nome_esquema = detectar_esquema(df, args.esquema)
    esq = ESQUEMAS[nome_esquema]
    entradas, saidas = list(esq["entradas"]), dict(esq["saidas"])
    grupo_col, id_col = esq["grupo"], esq["id"]
    print(f"Base carregada: {len(df)} linhas | formato: {esq['descricao']} | perfil: {args.perfil}\n")
    if args.perfil == "integrador" and nome_esquema != "banco":
        raise SystemExit("O perfil 'integrador' usa o banco_CCO_XAI_final.csv fornecido pelo docente "
                         f"(formato 'banco'); o CSV informado foi reconhecido como '{nome_esquema}'.")

    observacoes = {}
    if args.perfil == "integrador":
        entradas = list(PERFIL_INTEGRADOR["entradas"])
        saidas = dict(PERFIL_INTEGRADOR["saidas"])
        faltando = [c for c in PERFIL_INTEGRADOR["necessarias"] if c not in df.columns]
        if faltando:
            raise SystemExit(f"O CSV não tem as colunas exigidas pelo perfil 'integrador': {faltando}")
        # Controle de vazamento: só as 4 entradas obrigatórias; nada de ids, seed, outros alvos
        # ou métricas derivadas da árvore.
        indevidas = [c for c in entradas if c not in PERFIL_INTEGRADOR["entradas"]]
        assert not indevidas, f"entradas não permitidas: {indevidas}"
        n_grupos = df[grupo_col].nunique()
        if n_grupos < args.folds:
            raise SystemExit(f"Há só {n_grupos} configurações; reduza --folds.")
        print(f"Entradas do modelo (as 4 obrigatórias do enunciado): {entradas}")
        print("Controle de vazamento: id_arvore, seed, outros targets e métricas derivadas NÃO são "
              "entradas; id_configuracao é usado só para agrupar a divisão e a validação.")
        print(f"Alvos: {list(saidas)}")
        print(f"Estrutura: {n_grupos} configurações x ~{len(df) / n_grupos:.0f} seeds.\n")
    elif nome_esquema == "banco":
        df, avisos, fixos = preparar_banco(df)
        for a in avisos:
            print(f"[AVISO] {a}")
        if fixos:
            print("Parâmetros FIXOS em todo o banco (não entram no modelo; descreva-os na "
                  "Metodologia): " + ", ".join(f"{k} = {v:g}" for k, v in fixos.items()))
        print(f"Entradas do modelo: {entradas}")
        print("Descartadas por redundância: deltaP_mmHg (= Pperf - Pterm), Qterm_m3_s (= Q/Nterm), "
              "Qperf_inferido_m3_s (= Q). Também ficam de fora: seed, ids e parâmetros constantes.")
        n_grupos = df[grupo_col].nunique()
        if n_grupos < args.folds:
            raise SystemExit(f"Há só {n_grupos} configurações; reduza --folds.")
        print(f"Estrutura: {n_grupos} configurações x ~{len(df) / n_grupos:.0f} seeds.")
        print("A 'seed' NÃO é entrada do modelo (só identifica o sorteio dos pontos terminais); "
              "as seeds de cada configuração ficam sempre juntas na divisão.\n")
        observacoes["Req_derivada_Pa_s_m3"] = ("derivada de deltaP/Q: determinística por "
                                               "construção do CCO (não é medida da árvore)")
    elif nome_esquema == "compute":
        # CSV gerado por compute_cco_metrics.py. Quando vem do formato das 500 simulações,
        # traz id_configuracao e id_arvore: a divisão e a validação passam a ser agrupadas.
        if "id_configuracao" in df.columns and df["id_configuracao"].notna().all():
            grupo_col = "id_configuracao"
        if "id_arvore" in df.columns:
            id_col = "id_arvore"
        if args.tensao == "comprimento":
            if "wss_length_weighted" not in df.columns:
                raise SystemExit("O CSV não tem a coluna wss_length_weighted. Gere-o de novo com a "
                                 "versão atual do compute_cco_metrics.py.")
            saidas = {("wss_length_weighted" if k == "mean_wall_shear_stress" else k): v
                      for k, v in saidas.items()}
            saidas["wss_length_weighted"] = ("Tensão média de cisalhamento (ponderada por comprimento)", "Pa")
        observacoes["equivalent_resistance"] = ("calculada por Poiseuille e coincide com deltaP/Q (restrição "
                                                "imposta pelo CCO): determinística por construção")
        if len(df) >= 30:
            constantes = [c for c in entradas if df[c].nunique() <= 1]
            if constantes:
                print("Parâmetros FIXOS em todas as simulações (não entram no modelo; descreva-os na "
                      "Metodologia): " + ", ".join(f"{c} = {df[c].iloc[0]:g}" for c in constantes))
                entradas = [c for c in entradas if c not in constantes]
            print(f"Entradas do modelo: {entradas}")
        if grupo_col:
            n_grupos = df[grupo_col].nunique()
            if n_grupos < args.folds:
                raise SystemExit(f"Há só {n_grupos} configurações; reduza --folds.")
            print(f"Estrutura: {n_grupos} configurações x ~{len(df) / n_grupos:.0f} seeds "
                  "(divisão e validação agrupadas por configuração).")
            print("A 'seed' NÃO é entrada do modelo (só identifica o sorteio dos pontos terminais); "
                  "as seeds de cada configuração ficam sempre juntas na divisão.\n")
        elif args.comparar_aleatorio:
            print("[AVISO] --comparar-aleatorio exige a coluna id_configuracao; ignorado.\n")
            args.comparar_aleatorio = False

    check_input_variability(df, entradas)

    poucas = grupo_col is None and len(df) < 30
    if poucas:
        print(f"[AVISO] Apenas {len(df)} simulações: serve para VALIDAR O PIPELINE (Seção 2.4 do "
              "Guia), não para conclusões científicas. Mínimo recomendado: 300.")
        print("        Usando Leave-One-Out em vez de teste 80/20 e sem otimização.\n")
        idx_tr = idx_te = np.arange(len(df))
        rotulo = "Leave-One-Out"
    else:
        idx_tr, idx_te = dividir_treino_teste(df, grupo_col, args.teste_fracao, args.semente_teste)
        if grupo_col:
            print(f"Divisão: treino = {len(idx_tr)} árvores ({df.iloc[idx_tr][grupo_col].nunique()} "
                  f"configurações) | teste = {len(idx_te)} árvores "
                  f"({df.iloc[idx_te][grupo_col].nunique()} configurações)")
        else:
            print(f"Divisão: treino = {len(idx_tr)} | teste = {len(idx_te)}")
        print(f"Sementes: teste = {args.semente_teste} | modelo e validação cruzada = {args.semente_modelo}")
        if args.sem_otimizar:
            print("Hiperparâmetros: FIXOS (--sem-otimizar).\n")
        else:
            g = grade_hiperparametros(len(entradas))
            print(f"Hiperparâmetros: busca em grade com validação cruzada no treino "
                  f"({np.prod([len(v) for v in g.values()])} combinações): {g}\n")
        rotulo = f"conjunto de teste (n={len(idx_te)})"

    relatorio, importancias_todas, graficos, estabilidade = [], {}, {}, []
    for alvo, (nome, unidade) in saidas.items():
        if poucas:
            model, res, imp, y_obs, y_pred = avaliar_poucas_amostras(df, entradas, alvo, args)
        else:
            model, res, imp, y_obs, y_pred = treinar_propriedade(
                df, entradas, alvo, grupo_col, idx_tr, idx_te, args)
        res["observacao"] = observacoes.get(alvo, "")
        res["unidade"] = unidade
        res.setdefault("MAE_dummy", np.nan)
        res.setdefault("RMSE_dummy", np.nan)
        resid_alvo = np.asarray(y_obs, dtype=float) - np.asarray(y_pred, dtype=float)
        res["residuo_medio"] = float(resid_alvo.mean())
        res["residuo_desvio"] = float(resid_alvo.std(ddof=1))
        relatorio.append(res)
        importancias_todas[alvo] = imp
        graficos[alvo] = {"nome": nome, "unidade": unidade, "y_obs": np.asarray(y_obs),
                          "y_pred": np.asarray(y_pred), "R2": res["R2"], "RMSE": res["RMSE"]}

        # Modelo avaliado: treinado só com o conjunto de treino (Checklist: "Salvar modelo").
        joblib.dump(model, os.path.join(args.output_dir, f"rf_{alvo}.joblib"))

        pred = pd.DataFrame({"y_observado": np.asarray(y_obs), "y_predito": np.asarray(y_pred),
                             "residuo": resid_alvo},
                            index=df.index[idx_te])
        if grupo_col:
            pred.insert(0, grupo_col, df.loc[pred.index, grupo_col].values)
        if id_col in df.columns:
            pred.insert(0, id_col, df.loc[pred.index, id_col].values)
        salvar_csv(pred, os.path.join(args.output_dir, f"predicoes_{alvo}.csv"), args)

        print(f"=== {nome} [{unidade}] ===")
        print(f"  avaliação: {res['metodo_avaliacao']}")
        print(f"  hiperparâmetros: max_features={res['max_features']}, "
              f"min_samples_leaf={res['min_samples_leaf']}, n_estimators={res['n_estimators']}")
        if not np.isnan(res["R2_cv_treino_media"]):
            print(f"  validação cruzada no treino: R² = {res['R2_cv_treino_media']:.3f} "
                  f"± {res['R2_cv_treino_desvio']:.3f}")
        print(f"  TESTE -> MAE = {res['MAE']:.6g} | MSE = {res['MSE']:.6g} | "
              f"RMSE = {res['RMSE']:.6g} | R² = {res['R2']:.4f}")
        print(f"  resíduos (observado − predito): média = {res['residuo_medio']:.4g} | "
              f"desvio = {res['residuo_desvio']:.4g} {unidade}")
        if not np.isnan(res["MAE_dummy"]):
            print(f"  referência ingênua (média do treino): MAE = {res['MAE_dummy']:.6g} | "
                  f"RMSE = {res['RMSE_dummy']:.6g} {unidade}")
        if not np.isnan(res["R2_teste_aleatorio"]):
            print(f"  R² com teste aleatório (inflado por vazamento entre seeds) = "
                  f"{res['R2_teste_aleatorio']:.4f}")
        if res["observacao"]:
            print(f"  [NOTA] {res['observacao']}")
        print("  importância das variáveis (Mean Decrease in Impurity):")
        for var, valor in imp.sort_values(ascending=False).items():
            print(f"    {var}: {valor:.4f}")
        print()

        if args.repeticoes > 0 and grupo_col and not poucas:
            estabilidade.append(analisar_estabilidade(
                df, entradas, alvo, nome, grupo_col, idx_tr, res["_params"], args, args.repeticoes))

    ordem = ["propriedade", "unidade", "n_treino", "n_teste", "MAE", "MSE", "RMSE", "R2",
             "MAE_dummy", "RMSE_dummy",
             "residuo_medio", "residuo_desvio",
             "R2_cv_treino_media", "R2_cv_treino_desvio", "R2_teste_aleatorio",
             "max_features", "min_samples_leaf", "n_estimators", "metodo_avaliacao", "observacao"]
    salvar_csv(pd.DataFrame(relatorio)[ordem], os.path.join(args.output_dir, "relatorio_metricas.csv"), args)
    imp_df = pd.DataFrame(importancias_todas)
    imp_df.index.name = "variavel"
    salvar_csv(imp_df.reset_index(), os.path.join(args.output_dir, "importancias_mdi.csv"), args)

    if not poucas:
        conjunto = pd.Series("treino", index=df.index)
        conjunto.iloc[idx_te] = "teste"
        divisao = pd.DataFrame({"conjunto": conjunto})
        if grupo_col:
            divisao.insert(0, grupo_col, df[grupo_col].values)
        if id_col in df.columns:
            divisao.insert(0, id_col, df[id_col].values)
        salvar_csv(divisao, os.path.join(args.output_dir, "divisao_treino_teste.csv"), args)

    extras = []
    if estabilidade:
        estab = pd.concat(estabilidade, ignore_index=True)
        resumo = resumir_estabilidade(estab)
        salvar_csv(estab, os.path.join(args.output_dir, "estabilidade_importancia_repeticoes.csv"),
                   args, decimais=(args.decimais if args.decimais < 0 else max(args.decimais, 6)))
        salvar_csv(resumo, os.path.join(args.output_dir, "estabilidade_importancia_resumo.csv"),
                   args, decimais=(args.decimais if args.decimais < 0 else max(args.decimais, 6)))
        extras += ["estabilidade_importancia_repeticoes.csv", "estabilidade_importancia_resumo.csv"]
        print(f"=== Estabilidade da importância ({args.repeticoes} divisões agrupadas do conjunto de "
              "desenvolvimento; o teste não é usado) ===")
        for alvo, nome_alvo in {a: n for a, (n, _) in saidas.items()}.items():
            for metodo in ("MDI", "Permutação"):
                d = resumo[(resumo["propriedade"] == alvo) & (resumo["metodo"] == metodo)]
                if d.empty:
                    continue
                print(f"  {nome_alvo} | {metodo}")
                for _, l in d.iterrows():
                    desvio = "" if np.isnan(l["importancia_desvio"]) else f" ± {l['importancia_desvio']:.4f}"
                    print(f"    {l['variavel']:<14s} importância {l['importancia_media']:.4f}{desvio} | "
                          f"posição média {l['posicao_media']:.1f} | entre as 2 mais importantes em "
                          f"{100 * l['freq_top2']:.0f}% das repetições")
        print()
        if not args.sem_graficos:
            caminho = grafico_estabilidade(resumo, {a: n for a, (n, _) in saidas.items()}, args.output_dir)
            if caminho:
                extras.append("estabilidade_importancia.png")

    if not poucas:
        salvar_protocolo(args, nome_esquema, entradas, saidas, grupo_col, df, idx_tr, idx_te,
                         relatorio, args.repeticoes if estabilidade else 0)
        extras.append("protocolo_execucao.json")

    n_graf = 0
    if not args.sem_graficos:
        n_graf = len(gerar_graficos(graficos, args.output_dir, rotulo))
        n_graf += len(gerar_graficos_residuos(graficos, args.output_dir, rotulo))

    print(f"Salvos em '{args.output_dir}': rf_<propriedade>.joblib (modelo treinado no conjunto de "
          "treino), relatorio_metricas.csv, importancias_mdi.csv, predicoes_<propriedade>.csv"
          + (", divisao_treino_teste.csv" if not poucas else "")
          + ("".join(", " + e for e in extras))
          + (f" e {n_graf} gráficos PNG." if n_graf else "."))
    print("\nPróximo passo (Seção 7.8 do Guia): aplicar SHAP sobre esses modelos.")


if __name__ == "__main__":
    main()
