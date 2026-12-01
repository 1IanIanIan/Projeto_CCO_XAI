#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compute_cco_metrics.py
=======================

Projeto CCO-XAI — Extração de propriedades morfométricas e hemodinâmicas
de árvores arteriais 3D geradas pelo método CCO (Constrained Constructive
Optimization), a partir dos arquivos VTK descritos no README dos dados
(pastas M1_NtermXXX/TreeNtermXXX_S1.vtk).

Calcula as 5 propriedades selecionadas no Guia de Implementação (Seção 6.9):
    1. Volume intravascular total   (V_total)
    2. Comprimento total da árvore  (L_total)
    3. Raio médio                   (r_medio)
    4. Resistência equivalente      (R_eq)
    5. Tensão média de cisalhamento (tau_medio)

Também calcula a ordem de Strahler e o nível de bifurcação de cada segmento,
além da profundidade máxima da árvore, e valida os resultados contra os
arquivos de referência do próprio conjunto de dados:
    - VolumeTreeXXX.txt                (Etapa 7 do README)
    - Metrica1_ArvoreXXX_3D.txt        (Etapa 8 do README — raio e nível)
    - ArvoreXXX_StrahlerOrders.txt     (Etapa 9 do README)

Uso
---
Processar todas as pastas M1_NtermXXX dentro de um diretório:
    python compute_cco_metrics.py --data-dir ./dados --output base_cco.csv

Processar um único arquivo VTK:
    python compute_cco_metrics.py --vtk TreeNterm2_S1.vtk

Requisitos: pyvista, numpy, pandas
    pip install pyvista numpy pandas
"""

import argparse
import glob
import math
import os
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

try:
    import pyvista as pv
except ImportError as exc:
    raise SystemExit(
        "Este script requer o PyVista. Instale com: pip install pyvista"
    ) from exc


# ---------------------------------------------------------------------------
# 1. Leitura do arquivo VTK
# ---------------------------------------------------------------------------
def read_tree_vtk(vtk_path, radius_field="raio"):
    """
    Lê um arquivo TreeNtermXXX_S1.vtk (DATASET POLYDATA) usando PyVista e
    devolve os pontos, os segmentos (pares de índices de nó) e o raio de
    cada segmento (mm), conforme a estrutura descrita no README.

    Retorna
    -------
    points   : np.ndarray (N, 3)  coordenadas dos nós, em mm
    segments : list[tuple(int, int)]  (nó_proximal, nó_distal) por segmento
    radii    : np.ndarray (Ns,)   raio de cada segmento, em mm
    """
    mesh = pv.read(vtk_path)
    points = np.asarray(mesh.points)

    # mesh.lines é um array "achatado": [n_pts, id0, id1, n_pts, id0, id1, ...]
    lines = np.asarray(mesh.lines)
    segments = []
    idx = 0
    while idx < len(lines):
        npts_cell = lines[idx]
        ids = lines[idx + 1: idx + 1 + npts_cell]
        # cada célula LINES do CCO conecta exatamente 2 nós (um segmento)
        segments.append((int(ids[0]), int(ids[-1])))
        idx += 1 + npts_cell

    # o campo de raio pode vir com nomes ligeiramente diferentes conforme
    # a versão do exportador; tenta o nome do README e cai para o primeiro
    # array de CELL_DATA disponível caso não encontre.
    if radius_field in mesh.cell_data:
        radii = np.asarray(mesh.cell_data[radius_field], dtype=float)
    elif len(mesh.cell_data.keys()) > 0:
        first_key = list(mesh.cell_data.keys())[0]
        radii = np.asarray(mesh.cell_data[first_key], dtype=float)
    else:
        raise ValueError(f"Nenhum CELL_DATA de raio encontrado em {vtk_path}")

    return points, segments, radii


# ---------------------------------------------------------------------------
# 2. Reconstrução da topologia da árvore (raiz -> filhos)
# ---------------------------------------------------------------------------
def build_children_map(segments, root=0):
    """
    A partir da lista de segmentos (arestas não direcionadas), reconstrói
    a árvore enraizada em `root` via busca em profundidade, devolvendo,
    para cada nó, a lista de (nó_filho, índice_do_segmento).
    """
    adjacency = defaultdict(list)
    for seg_idx, (a, b) in enumerate(segments):
        adjacency[a].append((b, seg_idx))
        adjacency[b].append((a, seg_idx))

    children = defaultdict(list)
    visited = {root}
    stack = [root]
    while stack:
        node = stack.pop()
        for neighbor, seg_idx in adjacency[node]:
            if neighbor not in visited:
                visited.add(neighbor)
                children[node].append((neighbor, seg_idx))
                stack.append(neighbor)
    return children


# ---------------------------------------------------------------------------
# 3. Cálculo das 5 propriedades
# ---------------------------------------------------------------------------
def compute_properties(points, segments, radii, mu, q_perf, root=0):
    """
    Calcula as 5 propriedades morfométricas/hemodinâmicas da árvore.

    Parâmetros
    ----------
    points   : (N,3) coordenadas dos nós, em mm
    segments : lista de (nó_proximal, nó_distal) por segmento
    radii    : raio de cada segmento, em mm
    mu       : viscosidade sanguínea, em Pa.s
    q_perf   : fluxo de perfusão total, em m^3/s (distribuído igualmente
               entre os terminais, como no método CCO)
    root     : índice do nó raiz (0, por convenção do gerador CCO)

    Retorna
    -------
    dict com: total_intravascular_volume (mm^3), total_tree_length (mm),
              mean_radius (mm), equivalent_resistance (Pa.s/m^3),
              mean_wall_shear_stress (Pa), n_terminals, n_segments
    """
    # --- comprimento de cada segmento (distância euclidiana), em mm ---
    p_a = points[[s[0] for s in segments]]
    p_b = points[[s[1] for s in segments]]
    length_mm = np.linalg.norm(p_b - p_a, axis=1)

    # --- 1) Volume intravascular total e 2) comprimento total ---
    total_tree_length = float(length_mm.sum())
    total_intravascular_volume = float(np.sum(math.pi * radii**2 * length_mm))

    # --- 3) Raio médio ---
    mean_radius = float(radii.mean())

    # --- topologia: filhos de cada nó, a partir da raiz ---
    children = build_children_map(segments, root=root)
    all_nodes = set()
    for a, b in segments:
        all_nodes.add(a)
        all_nodes.add(b)
    leaves = [n for n in all_nodes if n != root and len(children.get(n, [])) == 0]
    n_terminals = len(leaves)

    # número de terminais a jusante de cada nó (define como o fluxo se
    # divide nas bifurcações: cada terminal recebe a mesma vazão)
    n_term_downstream = {}

    def count_terminals(node):
        kids = children.get(node, [])
        if not kids:
            n_term_downstream[node] = 1
            return 1
        total = sum(count_terminals(c) for c, _ in kids)
        n_term_downstream[node] = total
        return total

    count_terminals(root)

    # --- conversão para SI (m) para os cálculos hemodinâmicos ---
    length_m = length_mm * 1e-3
    radii_m = radii * 1e-3

    # --- vazão em cada segmento (Lei de conservação de fluxo) ---
    q_seg = np.zeros(len(segments))
    for node, kids in children.items():
        for child, seg_idx in kids:
            q_seg[seg_idx] = (n_term_downstream[child] / n_terminals) * q_perf

    # --- resistência hidráulica de cada segmento (Lei de Poiseuille) ---
    r_seg = 8.0 * mu * length_m / (math.pi * radii_m**4)

    # --- 5) tensão de cisalhamento média ---
    tau_seg = 4.0 * mu * q_seg / (math.pi * radii_m**3)
    mean_wall_shear_stress = float(tau_seg.mean())  # Eq. 20 do Guia: média simples dos segmentos

    # Médias ponderadas, que são as definições usadas pelo gerador CCO em metricas_TreeN.csv:
    #   wss_media_Pa      = média de tau ponderada pelo COMPRIMENTO dos segmentos
    #   wss_area_media_Pa = média de tau ponderada pela ÁREA lateral (2*pi*r*L)
    wss_length_weighted = float(np.sum(tau_seg * length_mm) / np.sum(length_mm))
    area_lateral = 2.0 * math.pi * radii * length_mm
    wss_area_weighted = float(np.sum(tau_seg * area_lateral) / np.sum(area_lateral))

    # --- área de superfície (parede) de cada segmento e razão área/volume ---
    surface_area_mm2 = float(np.sum(2.0 * math.pi * radii * length_mm))
    area_volume_ratio = (surface_area_mm2 / total_intravascular_volume
                          if total_intravascular_volume > 0 else float("nan"))

    # --- queda de pressão em cada segmento (delta_P = R * Q) ---
    pressure_drop_seg = r_seg * q_seg  # Pa
    mean_pressure_drop = float(pressure_drop_seg.mean())
    max_pressure_drop = float(pressure_drop_seg.max())

    # --- 4) resistência equivalente da árvore (combinação série/paralelo) ---
    r_downstream = {}

    def calc_r_downstream(node):
        kids = children.get(node, [])
        if not kids:
            r_downstream[node] = 0.0
            return 0.0
        inv_total = 0.0
        for child, seg_idx in kids:
            branch_resistance = r_seg[seg_idx] + calc_r_downstream(child)
            inv_total += 1.0 / branch_resistance
        r_downstream[node] = 1.0 / inv_total
        return r_downstream[node]

    equivalent_resistance = calc_r_downstream(root)

    return {
        "total_intravascular_volume": total_intravascular_volume,  # mm^3
        "total_tree_length": total_tree_length,                    # mm
        "mean_radius": mean_radius,                                # mm
        "equivalent_resistance": equivalent_resistance,            # Pa.s/m^3
        "mean_wall_shear_stress": mean_wall_shear_stress,          # Pa (Eq. 20, média simples)
        "wss_length_weighted": wss_length_weighted,                # Pa (= wss_media_Pa do gerador)
        "wss_area_weighted": wss_area_weighted,                    # Pa (= wss_area_media_Pa do gerador)
        "surface_area": surface_area_mm2,                          # mm^2
        "area_volume_ratio": area_volume_ratio,                    # 1/mm
        "mean_pressure_drop": mean_pressure_drop,                  # Pa
        "max_pressure_drop": max_pressure_drop,                    # Pa
        "n_terminals": n_terminals,
        "n_segments": len(segments),
    }



# ---------------------------------------------------------------------------
# 3a. Propriedades adicionais do Guia (seções 5 e 6): diâmetro médio, comprimento
#     médio raiz-terminal, assimetria, erro da Lei de Murray, velocidade média,
#     potência dissipada e número de bifurcações.
#     Não alteram as 5 propriedades de saída dos modelos (compute_properties).
# ---------------------------------------------------------------------------
def compute_extra_properties(points, segments, radii, mu, q_perf, gamma, root=0):
    """
    Calcula as propriedades adicionais descritas no Guia de Implementação.

    Unidades: pontos e raios em mm; mu em Pa.s; q_perf em m^3/s.

    Retorna dict com:
      mean_diameter               (mm)      diâmetro médio, Eq. 6 do Guia
      mean_root_terminal_length   (mm)      comprimento médio dos caminhos raiz-terminal, Eq. 8
      mean_bifurcation_asymmetry  (-)       A = |r1 - r2| / (r1 + r2), média nas bifurcações, Eq. 9
      murray_error_mean           (mm^gamma) média de |r_p^g - r1^g - r2^g|, Eqs. 11 e 12
      murray_error_rel_mean       (-)       o mesmo erro dividido por r_p^g (adimensional)
      mean_velocity               (m/s)     média de v_i = Q_i / (pi r_i^2), Eq. 18
      total_power_dissipation     (W)       soma de R_i Q_i^2, Eq. 23
      n_bifurcations              (-)       número de bifurcações
    """
    segments = list(segments)
    radii = np.asarray(radii, dtype=float)
    points = np.asarray(points, dtype=float)

    p_a = points[[s[0] for s in segments]]
    p_b = points[[s[1] for s in segments]]
    length_mm = np.linalg.norm(p_b - p_a, axis=1)

    children = build_children_map(segments, root=root)

    # segmento que chega a cada nó (segmento "pai" do nó)
    parent_seg = {}
    for node, kids in children.items():
        for child, seg_idx in kids:
            parent_seg[child] = seg_idx

    # --- número de terminais a jusante de cada nó (para a vazão de cada segmento) ---
    n_down = {}
    stack = [(root, False)]
    while stack:
        node, done = stack.pop()
        kids = children.get(node, [])
        if not kids:
            n_down[node] = 1
        elif done:
            n_down[node] = sum(n_down[c] for c, _ in kids)
        else:
            stack.append((node, True))
            for c, _ in kids:
                stack.append((c, False))
    n_terminals = n_down[root]

    q_seg = np.zeros(len(segments))
    for node, kids in children.items():
        for child, seg_idx in kids:
            q_seg[seg_idx] = (n_down[child] / n_terminals) * q_perf

    length_m = length_mm * 1e-3
    radii_m = radii * 1e-3
    r_seg = 8.0 * mu * length_m / (math.pi * radii_m ** 4)

    # --- diâmetro médio ---
    mean_diameter = float(np.mean(2.0 * radii))

    # --- comprimento médio dos caminhos raiz-terminal (percurso iterativo) ---
    cum_len = {root: 0.0}
    stack = [root]
    terminais = []
    while stack:
        node = stack.pop()
        kids = children.get(node, [])
        if not kids and node != root:
            terminais.append(node)
        for child, seg_idx in kids:
            cum_len[child] = cum_len[node] + length_mm[seg_idx]
            stack.append(child)
    mean_root_terminal_length = float(np.mean([cum_len[t] for t in terminais]))

    # --- assimetria e erro da Lei de Murray, em cada bifurcação ---
    asym, err_abs, err_rel = [], [], []
    n_bif = 0
    for node, kids in children.items():
        if len(kids) < 2:
            continue
        n_bif += 1
        if len(kids) != 2 or node not in parent_seg:
            continue                      # bifurcações não binárias ou sem segmento pai
        r1, r2 = radii[kids[0][1]], radii[kids[1][1]]
        rp = radii[parent_seg[node]]
        asym.append(abs(r1 - r2) / (r1 + r2))
        e = abs(rp ** gamma - r1 ** gamma - r2 ** gamma)
        err_abs.append(e)
        err_rel.append(e / rp ** gamma)

    # --- velocidade média e potência dissipada ---
    velocity = q_seg / (math.pi * radii_m ** 2)            # m/s
    power_total = float(np.sum(r_seg * q_seg ** 2))        # W

    nan = float("nan")
    return {
        "mean_diameter": mean_diameter,
        "mean_root_terminal_length": mean_root_terminal_length,
        "mean_bifurcation_asymmetry": float(np.mean(asym)) if asym else nan,
        "murray_error_mean": float(np.mean(err_abs)) if err_abs else nan,
        "murray_error_rel_mean": float(np.mean(err_rel)) if err_rel else nan,
        "mean_velocity": float(velocity.mean()),
        "total_power_dissipation": power_total,
        "n_bifurcations": n_bif,
    }


# ---------------------------------------------------------------------------
# 3b. Ordem de Strahler
# ---------------------------------------------------------------------------
def compute_strahler_orders(segments, root=0):
    """
    Calcula a ordem de Strahler de cada segmento da árvore, seguindo a
    mesma convenção do ArvoreXXX_StrahlerOrders.txt do README:
      - um segmento que termina em nó folha (terminal) recebe ordem 0;
      - quando dois segmentos de mesma ordem se encontram num nó, o
        segmento acima (em direção à raiz) recebe ordem+1;
      - quando se encontram segmentos de ordens diferentes, o segmento
        acima herda a maior das duas ordens.

    Retorna
    -------
    dict {indice_do_segmento: ordem_de_strahler}
    """
    children = build_children_map(segments, root=root)
    orders = {}

    def calc(node):
        kids = children.get(node, [])
        if not kids:
            return None  # nó folha: não há segmento "acima" dele aqui
        child_orders = []
        for child, seg_idx in kids:
            if not children.get(child, []):
                seg_order = 0  # segmento termina num nó folha
            else:
                seg_order = calc(child)
            orders[seg_idx] = seg_order
            child_orders.append(seg_order)
        if len(child_orders) > 1 and len(set(child_orders)) == 1:
            return child_orders[0] + 1
        return max(child_orders)

    calc(root)
    return orders


# ---------------------------------------------------------------------------
# 3c. Nível de bifurcação e profundidade máxima da árvore
# ---------------------------------------------------------------------------
def compute_bifurcation_levels(segments, root=0):
    """
    Calcula o nível de bifurcação de cada segmento, seguindo a mesma
    convenção do Metrica1_ArvoreXXX_3D.txt do README:
      - o(s) segmento(s) que saem diretamente da raiz começam no nível 0;
      - o nível só aumenta em 1 depois que o segmento passa por um nó de
        bifurcação (nó com mais de um filho) — um nó com um único filho
        (continuação reta) não incrementa o nível.

    Retorna
    -------
    dict {indice_do_segmento: nivel_de_bifurcacao}
    """
    children = build_children_map(segments, root=root)
    seg_level = {}
    level_into = {root: 0}
    stack = [root]
    while stack:
        node = stack.pop()
        kids = children.get(node, [])
        this_level = level_into[node]
        is_bifurcation = len(kids) > 1
        child_level = this_level + 1 if is_bifurcation else this_level
        for child, seg_idx in kids:
            seg_level[seg_idx] = child_level
            level_into[child] = child_level
            stack.append(child)
    return seg_level


def compute_max_depth(segments, root=0):
    """
    Calcula a profundidade máxima da árvore (D_max, Seção 5.6 do Guia de
    Implementação): o maior número de segmentos percorridos entre a raiz
    e um vaso terminal.
    """
    children = build_children_map(segments, root=root)
    depth = {root: 0}
    stack = [root]
    max_depth = 0
    while stack:
        node = stack.pop()
        kids = children.get(node, [])
        if not kids:
            max_depth = max(max_depth, depth[node])
        for child, seg_idx in kids:
            depth[child] = depth[node] + 1
            stack.append(child)
    return max_depth


# ---------------------------------------------------------------------------
# 4. Validação opcional contra VolumeTreeXXX.txt, Metrica1_ArvoreXXX_3D.txt
#    e ArvoreXXX_StrahlerOrders.txt (Etapas 7, 8 e 9 do fluxo do README)
# ---------------------------------------------------------------------------
def validate_volume(folder, nterm, computed_volume_mm3, tol_pct=1.0, ref_path=None):
    """Compara o volume calculado com o valor de referência VolumeTreeXXX.txt,
    quando esse arquivo existir na mesma pasta.

    É tolerante a conteúdo extra no arquivo (ex.: anotações coladas junto
    com o número por engano): extrai apenas o primeiro número encontrado e
    reporta o restante como aviso, em vez de travar o processamento."""
    ref_path = ref_path or os.path.join(folder, f"VolumeTree{nterm}.txt")
    if not os.path.isfile(ref_path):
        return None
    with open(ref_path, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read().strip()

    match = re.match(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", raw)
    if not match:
        return {"status": "ERRO_LEITURA",
                "erro": f"Não foi possível encontrar um número no arquivo "
                        f"'{ref_path}'. Conteúdo: '{raw[:80]}'"}

    ref_value = float(match.group())
    extra = raw[match.end():].strip(" ,;\t\n")

    if ref_value == 0:
        return {"referencia_mm3": ref_value, "diferenca_pct": float("nan"),
                "status": "ERRO_LEITURA", "erro": "Valor de referência é zero."}

    diff_pct = 100.0 * abs(computed_volume_mm3 - ref_value) / ref_value
    status = "OK" if diff_pct <= tol_pct else "DIVERGENTE"
    result = {"referencia_mm3": ref_value, "diferenca_pct": diff_pct, "status": status}
    if extra:
        result["aviso"] = (f"conteúdo inesperado no arquivo '{ref_path}' "
                            f"(ignorado na comparação): '{extra[:80]}'")
    return result


def parse_metrica1_file(path):
    """Lê Metrica1_ArvoreXXX_3D.txt no formato
    'id_no_proximal id_no_distal raio(mm) nivel_bifurcacao #' e devolve um
    dict {(id_no_proximal, id_no_distal): {"radius": r, "level": nivel}}."""
    ref = {}
    with open(path, "r") as f:
        text = f.read()
    tokens = text.replace("#", " # ").split()
    i = 0
    while i < len(tokens):
        a = int(tokens[i])
        b = int(tokens[i + 1])
        radius = float(tokens[i + 2])
        level = int(tokens[i + 3])
        assert tokens[i + 4] == "#"
        ref[(a, b)] = {"radius": radius, "level": level}
        i += 5
    return ref


def validate_bifurcation_levels(folder, nterm, segments, computed_levels, radii=None, tol_pct=1.0,
                                ref_path=None):
    """Compara o nível de bifurcação (e, se disponível, o raio) calculados
    com o arquivo de referência Metrica1_ArvoreXXX_3D.txt, quando ele
    existir na mesma pasta."""
    ref_path = ref_path or os.path.join(folder, f"Metrica1_Arvore{nterm}_3D.txt")
    if not os.path.isfile(ref_path):
        return None
    ref = parse_metrica1_file(ref_path)
    n_checked = 0
    n_mismatch_level = 0
    n_mismatch_radius = 0
    for seg_idx, (a, b) in enumerate(segments):
        if (a, b) not in ref:
            continue
        n_checked += 1
        if ref[(a, b)]["level"] != computed_levels.get(seg_idx):
            n_mismatch_level += 1
        if radii is not None:
            diff_pct = 100.0 * abs(radii[seg_idx] - ref[(a, b)]["radius"]) / ref[(a, b)]["radius"]
            if diff_pct > tol_pct:
                n_mismatch_radius += 1
    status = "OK" if n_checked > 0 and n_mismatch_level == 0 and n_mismatch_radius == 0 else (
        "SEM_REFERENCIA" if n_checked == 0 else "DIVERGENTE")
    return {
        "n_checados": n_checked,
        "n_divergentes_nivel": n_mismatch_level,
        "n_divergentes_raio": n_mismatch_radius,
        "status": status,
    }


def parse_strahler_file(path):
    """Lê ArvoreXXX_StrahlerOrders.txt no formato
    'id_no_proximal id_no_distal & ordem_de_Strahler' e devolve um dict
    {(id_no_proximal, id_no_distal): ordem}."""
    ref = {}
    with open(path, "r") as f:
        text = f.read()
    # aceita tanto uma entrada por linha quanto tudo em uma linha só
    tokens = text.replace("&", " & ").split()
    i = 0
    while i < len(tokens):
        a = int(tokens[i])
        b = int(tokens[i + 1])
        assert tokens[i + 2] == "&"
        order = int(tokens[i + 3])
        ref[(a, b)] = order
        i += 4
    return ref


def validate_strahler(folder, nterm, segments, computed_orders, ref_path=None):
    """Compara as ordens de Strahler calculadas com o arquivo de referência
    ArvoreXXX_StrahlerOrders.txt, quando ele existir na mesma pasta."""
    ref_path = ref_path or os.path.join(folder, f"Arvore{nterm}_StrahlerOrders.txt")
    if not os.path.isfile(ref_path):
        return None
    ref = parse_strahler_file(ref_path)
    n_checked = 0
    n_mismatch = 0
    for seg_idx, (a, b) in enumerate(segments):
        if (a, b) not in ref:
            continue
        n_checked += 1
        if ref[(a, b)] != computed_orders.get(seg_idx):
            n_mismatch += 1
    status = "OK" if n_checked > 0 and n_mismatch == 0 else (
        "SEM_REFERENCIA" if n_checked == 0 else "DIVERGENTE")
    return {"n_checados": n_checked, "n_divergentes": n_mismatch, "status": status}


# ---------------------------------------------------------------------------
# 5. Varredura das pastas e construção da base CSV
#
#    Dois formatos de pasta são reconhecidos automaticamente:
#      "m1"         M1_NtermXXX/TreeNtermXXX_S1.vtk
#                   (parâmetros iguais para todas as árvores: opções --mu, --qperf, ...)
#      "resultados" TreeN/arquivos_VTK/TreeN.vtk  (500 simulações)
#                   (parâmetros DE CADA ÁRVORE, lidos de metricas_TreeN.csv)
# ---------------------------------------------------------------------------
MMHG_PARA_PA = 133.3224          # 100 mmHg = 13332.24 Pa (README dos dados)
ML_MIN_PARA_M3_S = 1e-6 / 60.0   # 1 mL/min em m^3/s
CAMPOS_PARAMETROS = ("id_arvore", "id_configuracao", "seed", "Nterm", "gamma",
                     "Q_ml_min", "Pperf_mmHg", "Pterm_mmHg", "eta_Pa_s", "Vperf_m3")


def find_tree_files(data_dir):
    """Encontra as árvores em data_dir, em qualquer profundidade:
    TreeNtermXXX_S1.vtk (formato M1) e arquivos_VTK/TreeN.vtk (formato resultados)."""
    antigo = sorted(glob.glob(os.path.join(data_dir, "**", "TreeNterm*_S1.vtk"), recursive=True))
    novo = glob.glob(os.path.join(data_dir, "**", "arquivos_VTK", "Tree*.vtk"), recursive=True)

    def numero(caminho):
        achado = re.search(r"(\d+)", os.path.basename(caminho))
        return int(achado.group(1)) if achado else 0

    novo.sort(key=numero)
    return antigo + novo


def extract_nterm(vtk_path):
    """Extrai o número de terminais a partir do nome do arquivo."""
    match = re.search(r"TreeNterm(\d+)_S1\.vtk", os.path.basename(vtk_path))
    if not match:
        raise ValueError(f"Não foi possível extrair Nterm de: {vtk_path}")
    return int(match.group(1))


def info_arvore(vtk_path):
    """Descreve uma árvore: formato, pasta e caminhos dos arquivos de referência."""
    pasta_vtk = os.path.dirname(vtk_path)
    if os.path.basename(pasta_vtk) == "arquivos_VTK":
        nome = os.path.splitext(os.path.basename(vtk_path))[0]          # ex.: "Tree17"
        m = re.fullmatch(r"Tree(\d+)", nome)
        if not m:
            raise ValueError(f"Nome de arquivo inesperado: {vtk_path}")
        pasta = os.path.dirname(pasta_vtk)
        return {
            "layout": "resultados", "nome": nome, "pasta": pasta, "id": int(m.group(1)),
            "ref_volume": os.path.join(pasta, f"Volume_{nome}.txt"),
            "ref_strahler": os.path.join(pasta, f"StrahlerOrders_{nome}.txt"),
            "ref_nivel": os.path.join(pasta, f"NivelBifucation_{nome}.txt"),
            "ref_metricas": os.path.join(pasta, f"metricas_{nome}.csv"),
            "log": os.path.join(pasta, "execucao.log"),
        }
    nterm = extract_nterm(vtk_path)
    return {"layout": "m1", "nome": f"Nterm{nterm}", "pasta": pasta_vtk, "id": nterm,
            "ref_volume": None, "ref_strahler": None, "ref_nivel": None,
            "ref_metricas": None, "log": None}


def ler_parametros_arvore(info, padroes):
    """Parâmetros de entrada de UMA árvore do formato 'resultados'.

    Ordem de prioridade: (1) metricas_TreeN.csv; (2) o comando gravado em
    execucao.log ('cco id_arvore id_configuracao seed Nterm gamma Q Pperf Pterm');
    (3) os valores padrão da linha de comando.
    Retorna (parametros, origem, linha_do_metricas_ou_None)."""
    par = dict(padroes)
    if os.path.isfile(info["ref_metricas"]):
        linha = pd.read_csv(info["ref_metricas"]).iloc[0]
        for campo in CAMPOS_PARAMETROS:
            if campo in linha.index and pd.notna(linha[campo]):
                par[campo] = linha[campo]
        return par, "metricas", linha
    if info["log"] and os.path.isfile(info["log"]):
        with open(info["log"], "r", encoding="utf-8", errors="replace") as f:
            achado = re.search(r"cco\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)",
                               f.read())
        if achado:
            g = achado.groups()
            par.update(id_arvore=int(g[0]), id_configuracao=int(g[1]), seed=int(g[2]),
                       Nterm=int(g[3]), gamma=float(g[4]), Q_ml_min=float(g[5]),
                       Pperf_mmHg=float(g[6]), Pterm_mmHg=float(g[7]))
            return par, "log", None
    return par, "cli", None


def validate_metricas_gerador(props, strahler_max, nivel_max, linha, tol_pct=0.1):
    """Compara o que calculamos a partir do VTK com as métricas que o próprio
    gerador CCO gravou em metricas_TreeN.csv (verificação independente).

    Valores contínuos: tolerância relativa de tol_pct %. Contagens: igualdade exata.
    A resistência equivalente é comparada com deltaP/Q, que é a restrição imposta pelo CCO."""
    itens = []
    if "deltaP_mmHg" in linha.index and "Q_ml_min" in linha.index:
        req_ref = (float(linha["deltaP_mmHg"]) * MMHG_PARA_PA
                   / (float(linha["Q_ml_min"]) * ML_MIN_PARA_M3_S))
        itens.append(("Req (vs deltaP/Q)", props["equivalent_resistance"], req_ref, True))
    continuos = [
        ("volume", props["total_intravascular_volume"], "volume_mm3"),
        ("comprimento_total", props["total_tree_length"], "comprimento_total_mm"),
        ("raio_medio", props["mean_radius"], "raio_medio_mm"),
        ("wss_media (ponderada por comprimento)", props["wss_length_weighted"], "wss_media_Pa"),
        ("wss_area_media (ponderada por área)", props["wss_area_weighted"], "wss_area_media_Pa"),
    ]
    exatos = [
        ("n_segmentos", props["n_segments"], "n_segmentos"),
        ("n_terminais", props["n_terminals"], "n_terminais_saida"),
        # A tabela do gerador conta o terminal como ordem 1; o arquivo por segmento (e o nosso
        # cálculo) usa terminal = 0. Por isso comparamos com +1.
        ("strahler_max (convenção terminal=1)", None if strahler_max is None else strahler_max + 1,
         "strahler_max"),
        ("nivel_bif_max", nivel_max, "nivel_bif_max"),
    ]
    for nome, nosso, coluna in continuos:
        if coluna in linha.index:
            itens.append((nome, nosso, float(linha[coluna]), True))
    for nome, nosso, coluna in exatos:
        if coluna in linha.index:
            itens.append((nome, nosso, float(linha[coluna]), False))

    resultado = {}
    for nome, nosso, ref, continuo in itens:
        if continuo:
            diff = 100.0 * abs(nosso - ref) / abs(ref) if ref != 0 else float("nan")
            ok = diff <= tol_pct
        else:
            diff = abs(nosso - ref)
            ok = diff == 0
        resultado[nome] = {"nosso": nosso, "gerador": ref, "diferenca": diff,
                           "status": "OK" if ok else "DIVERGENTE"}
    geral = "OK" if resultado and all(r["status"] == "OK" for r in resultado.values()) else "DIVERGENTE"
    return {"itens": resultado, "status": geral}


def build_dataset(data_dir, mu, p_perf, p_term, q_perf, v_perf, gamma, seed,
                   validate=True, verbose=True, export_fields="completo", resumo=False):
    """Percorre todas as árvores encontradas em data_dir, calcula as
    propriedades de cada uma e monta a base de dados tabular (uma linha
    por simulação, como na Tabela 6/7 do Guia de Implementação).

    No formato 'resultados', os parâmetros (mu, Q, pressões, gamma, seed, Nterm)
    vêm de cada árvore; no formato 'm1', dos argumentos mu, q_perf, p_perf, ...

    export_fields : "completo" (todas as colunas) ou "reduzido" (subconjunto enxuto).
    resumo        : em vez de uma linha por árvore, mostra só o progresso e o
                    resumo final das validações."""
    vtk_files = find_tree_files(data_dir)
    if not vtk_files:
        raise FileNotFoundError(
            f"Nenhuma árvore encontrada em {data_dir} (procurei TreeNterm*_S1.vtk e "
            "Tree*/arquivos_VTK/Tree*.vtk).")

    padroes = {"eta_Pa_s": mu, "Vperf_m3": v_perf * 1e-9, "gamma": gamma, "seed": seed,
               "Q_ml_min": q_perf / ML_MIN_PARA_M3_S, "Pperf_mmHg": p_perf / MMHG_PARA_PA,
               "Pterm_mmHg": p_term / MMHG_PARA_PA, "Nterm": None,
               "id_arvore": None, "id_configuracao": None}

    rows, erros = [], []
    origens = Counter()
    contagem = defaultdict(Counter)       # validação -> status -> nº de árvores
    total = len(vtk_files)

    for i, vtk_path in enumerate(vtk_files, start=1):
        # Qualquer falha ao ler/processar uma árvore não interrompe as demais.
        try:
            info = info_arvore(vtk_path)
            if info["layout"] == "resultados":
                par, origem, linha_ger = ler_parametros_arvore(info, padroes)
                origens[origem] += 1
                mu_i = float(par["eta_Pa_s"])
                q_i = float(par["Q_ml_min"]) * ML_MIN_PARA_M3_S
                pperf_i = float(par["Pperf_mmHg"]) * MMHG_PARA_PA
                pterm_i = float(par["Pterm_mmHg"]) * MMHG_PARA_PA
                vperf_i = float(par["Vperf_m3"]) * 1e9
                gamma_i, seed_i = float(par["gamma"]), int(par["seed"])
                nterm = int(par["Nterm"]) if par.get("Nterm") is not None else None
                sim_id = int(par["id_arvore"]) if par.get("id_arvore") is not None else info["id"]
                id_cfg = par.get("id_configuracao")
            else:
                linha_ger = None
                mu_i, q_i, pperf_i, pterm_i, vperf_i = mu, q_perf, p_perf, p_term, v_perf
                gamma_i, seed_i = gamma, seed
                nterm, sim_id, id_cfg = info["id"], i, None

            points, segments, radii = read_tree_vtk(vtk_path)
            props = compute_properties(points, segments, radii, mu=mu_i, q_perf=q_i)
            extras = compute_extra_properties(points, segments, radii, mu=mu_i, q_perf=q_i,
                                              gamma=gamma_i)
            strahler_orders = compute_strahler_orders(segments, root=0)
            strahler_max = max(strahler_orders.values()) if strahler_orders else None
            bifurcation_levels = compute_bifurcation_levels(segments, root=0)
            nivel_max = max(bifurcation_levels.values()) if bifurcation_levels else None
            max_depth = compute_max_depth(segments, root=0)
            if nterm is None:
                nterm = props["n_terminals"]
        except Exception as exc:
            print(f"[ERRO] Falha ao processar {vtk_path}: {exc}  -- pulando esta árvore.")
            erros.append({"vtk_file": vtk_path, "erro": str(exc)})
            continue

        row = {"sim_id": sim_id}
        if info["layout"] == "resultados":
            row["id_arvore"] = sim_id
            row["id_configuracao"] = int(id_cfg) if id_cfg is not None else np.nan
        row.update({
            "viscosity": mu_i,
            "n_terminals": nterm,
            "perfusion_volume": vperf_i,
            "perfusion_pressure": pperf_i,
            "terminal_pressure": pterm_i,
            "blood_flow": q_i,
            "bifurcation_exponent": gamma_i,
            "seed": seed_i,
            "total_intravascular_volume": props["total_intravascular_volume"],
            "total_tree_length": props["total_tree_length"],
            "mean_radius": props["mean_radius"],
            "equivalent_resistance": props["equivalent_resistance"],
            "mean_wall_shear_stress": props["mean_wall_shear_stress"],
            "wss_length_weighted": props["wss_length_weighted"],
            "wss_area_weighted": props["wss_area_weighted"],
            "surface_area": props["surface_area"],
            "area_volume_ratio": props["area_volume_ratio"],
            "mean_pressure_drop": props["mean_pressure_drop"],
            "max_pressure_drop": props["max_pressure_drop"],
            "n_segments": props["n_segments"],
            "strahler_max_order": strahler_max,
            "max_depth": max_depth,
            "mean_diameter": extras["mean_diameter"],
            "mean_root_terminal_length": extras["mean_root_terminal_length"],
            "mean_bifurcation_asymmetry": extras["mean_bifurcation_asymmetry"],
            "murray_error_mean": extras["murray_error_mean"],
            "murray_error_rel_mean": extras["murray_error_rel_mean"],
            "mean_velocity": extras["mean_velocity"],
            "total_power_dissipation": extras["total_power_dissipation"],
            "n_bifurcations": extras["n_bifurcations"],
            "vtk_file": vtk_path,
        })
        rows.append(row)

        # ------------------------------ validações ------------------------------
        checks = {}
        if validate:
            # Cada validação é protegida individualmente: um arquivo de referência
            # corrompido gera "ERRO_LEITURA", mas não derruba o lote.
            def rodar(nome, funcao):
                try:
                    r = funcao()
                except Exception as exc:
                    r = {"status": "ERRO_LEITURA", "erro": str(exc)}
                if r is not None:
                    checks[nome] = r
                    contagem[nome][r["status"]] += 1

            rodar("Volume", lambda: validate_volume(
                info["pasta"], info["id"], props["total_intravascular_volume"],
                ref_path=info["ref_volume"]))
            rodar("Strahler", lambda: validate_strahler(
                info["pasta"], info["id"], segments, strahler_orders, ref_path=info["ref_strahler"]))
            rodar("Nível/raio", lambda: validate_bifurcation_levels(
                info["pasta"], info["id"], segments, bifurcation_levels, radii=radii,
                ref_path=info["ref_nivel"]))
            if linha_ger is not None:
                try:
                    g = validate_metricas_gerador(props, strahler_max, nivel_max, linha_ger)
                except Exception as exc:
                    g = {"status": "ERRO_LEITURA", "erro": str(exc), "itens": {}}
                checks["Gerador"] = g
                contagem["Métricas do gerador (todas)"][g["status"]] += 1
                for nome_item, r in g["itens"].items():
                    contagem[f"  - {nome_item}"][r["status"]] += 1

        # ------------------------------- mensagens ------------------------------
        if resumo:
            if i % 50 == 0 or i == total:
                print(f"  ... {i}/{total} árvores processadas")
            continue
        if not verbose:
            continue

        if info["layout"] == "resultados":
            msg = (f"[{info['nome']} {i}/{total} | cfg {id_cfg} | seed {seed_i} | Nterm {nterm}] "
                   f"V={props['total_intravascular_volume']:.2f} mm^3 "
                   f"| L={props['total_tree_length']:.1f} mm "
                   f"| r_medio={props['mean_radius']:.4f} mm "
                   f"| Req={props['equivalent_resistance']:.3e} "
                   f"| tau(Eq.20)={props['mean_wall_shear_stress']:.2f} Pa "
                   f"| tau(comp.)={props['wss_length_weighted']:.2f} Pa")
            if checks:
                msg += " | validações: " + ", ".join(f"{k}: {v['status']}" for k, v in checks.items())
            print(msg)
            continue

        msg = (f"[Nterm={nterm:>4}] Vtotal={props['total_intravascular_volume']:.4f} mm^3 "
               f"| Ltotal={props['total_tree_length']:.2f} mm "
               f"| r_medio={props['mean_radius']:.4f} mm "
               f"| Req={props['equivalent_resistance']:.3e} Pa.s/m^3 "
               f"| tau_medio={props['mean_wall_shear_stress']:.3f} Pa "
               f"| delta_P_medio={props['mean_pressure_drop']:.3f} Pa "
               f"| area/vol={props['area_volume_ratio']:.4f} mm^-1 "
               f"| Strahler_max={strahler_max} "
               f"| D_max={max_depth}")
        cv = checks.get("Volume")
        if cv is not None:
            if cv["status"] == "ERRO_LEITURA":
                msg += f" | validação Vtotal: ERRO_LEITURA ({cv.get('erro', '')})"
            else:
                msg += f" | validação Vtotal: {cv['status']} (diff {cv['diferenca_pct']:.3f}%)"
                if cv.get("aviso"):
                    msg += f" [AVISO: {cv['aviso']}]"
        cs = checks.get("Strahler")
        if cs is not None:
            if cs["status"] == "ERRO_LEITURA":
                msg += f" | validação Strahler: ERRO_LEITURA ({cs.get('erro', '')})"
            else:
                msg += (f" | validação Strahler: {cs['status']} "
                        f"({cs['n_divergentes']}/{cs['n_checados']} divergentes)")
        cm = checks.get("Nível/raio")
        if cm is not None:
            if cm["status"] == "ERRO_LEITURA":
                msg += f" | validação Metrica1: ERRO_LEITURA ({cm.get('erro', '')})"
            else:
                msg += (f" | validação Metrica1 (nível/raio): {cm['status']} "
                        f"(nível: {cm['n_divergentes_nivel']}/{cm['n_checados']} div., "
                        f"raio: {cm['n_divergentes_raio']}/{cm['n_checados']} div.)")
        print(msg)

    # ------------------------------ resumo final --------------------------------
    if erros:
        print(f"\n[AVISO] {len(erros)} árvore(s) não puderam ser processadas e foram ignoradas:")
        for e in erros[:20]:
            print(f"  - {e['vtk_file']}: {e['erro']}")
        if len(erros) > 20:
            print(f"  ... e mais {len(erros) - 20}.")

    if origens:
        print("\nOrigem dos parâmetros de entrada:", dict(origens),
              "(metricas = metricas_TreeN.csv; log = execucao.log; cli = valores padrão da linha de comando)")
        if origens.get("cli"):
            print("[AVISO] Há árvores sem metricas_TreeN.csv nem execucao.log: usaram os valores "
                  "padrão de --mu, --qperf, --pperf, --pterm, --gamma e --seed, que podem estar errados.")

    if validate and contagem:
        print(f"\nResumo das validações ({len(rows)} árvores processadas):")
        for nome, cont in contagem.items():
            print(f"  {nome:<45s} " + ", ".join(f"{k}: {v}" for k, v in sorted(cont.items())))

    df = pd.DataFrame(rows)
    if "id_configuracao" in df.columns and df["id_configuracao"].isna().all():
        df = df.drop(columns=["id_arvore", "id_configuracao"], errors="ignore")
    elif "id_configuracao" in df.columns and not df["id_configuracao"].isna().any():
        df["id_configuracao"] = df["id_configuracao"].astype(int)

    if export_fields == "reduzido":
        colunas_reduzidas = [c for c in ("id_arvore", "id_configuracao") if c in df.columns] + [
            "sim_id",
            "n_terminals",                   # número de terminais
            "bifurcation_exponent",          # gamma
            "mean_pressure_drop",            # delta P (Pa, média por segmento)
            "area_volume_ratio",             # área / volume (mm^-1)
            "surface_area",                  # área total (mm^2) — componente do cálculo acima
            "total_intravascular_volume",    # V_total — propriedade oficial (morfométrica)
            "total_tree_length",             # L_total — propriedade oficial (morfométrica)
            "mean_radius",                   # r_barra — propriedade oficial (morfométrica)
            "equivalent_resistance",         # R_eq — propriedade oficial (hemodinâmica)
            "mean_wall_shear_stress",        # tau_barra (Eq. 20) — propriedade oficial (hemodinâmica)
        ]
        df = df[colunas_reduzidas]

    return df


# ---------------------------------------------------------------------------
# 6. Interface de linha de comando
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Calcula propriedades morfométricas e hemodinâmicas das "
                     "árvores arteriais CCO (arquivos VTK)."
    )
    parser.add_argument("--data-dir", type=str, default=None,
                         help="Diretório raiz contendo as pastas M1_NtermXXX.")
    parser.add_argument("--vtk", type=str, default=None,
                         help="Processa um único arquivo .vtk (modo rápido/teste).")
    parser.add_argument("--output", type=str, default="base_cco.csv",
                         help="Caminho do arquivo CSV de saída.")

    # Parâmetros físicos do modelo M1 (valores padrão conforme README)
    parser.add_argument("--mu", type=float, default=3.6e-3,
                         help="Viscosidade sanguínea, em Pa.s (padrão: 3.6e-3).")
    parser.add_argument("--pperf", type=float, default=13332.24,
                         help="Pressão de perfusão, em Pa (padrão README: 13332.24).")
    parser.add_argument("--pterm", type=float, default=9599.21,
                         help="Pressão terminal, em Pa (padrão README: 9599.21).")
    parser.add_argument("--qperf", type=float, default=8.3333e-6,
                         help="Fluxo de perfusão, em m^3/s (padrão README: 8.3333e-6).")
    parser.add_argument("--vperf", type=float, default=100000.0,
                         help="Volume de perfusão, em mm^3 (padrão README: 100000).")
    parser.add_argument("--gamma", type=float, default=3.0,
                         help="Expoente de bifurcação (Lei de Murray, padrão: 3).")
    parser.add_argument("--seed", type=int, default=1,
                         help="Seed do gerador aleatório (padrão README: 1).")
    parser.add_argument("--no-validate", action="store_true",
                         help="Não comparar com VolumeTreeXXX.txt.")
    parser.add_argument("--resumo", action="store_true",
                         help="Não imprime uma linha por árvore: mostra só o progresso e o resumo "
                              "final das validações (recomendado para as 500 simulações).")
    parser.add_argument("--colunas", type=str, choices=["completo", "reduzido"],
                         default="completo",
                         help="'completo' (padrão): todas as propriedades calculadas. "
                              "'reduzido': exporta apenas número de terminais, gamma "
                              "(expoente de bifurcação), delta_P médio e razão área/volume "
                              "(além de sim_id e vtk_file).")
    parser.add_argument("--decimais", type=int, default=6,
                         help="Número de casas decimais no CSV de saída (padrão: 6). "
                              "Use -1 para não arredondar (exportar com precisão total).")
    parser.add_argument("--decimal-brasileiro", action="store_true",
                         help="Exporta o CSV no padrão brasileiro: vírgula como separador "
                              "decimal e ponto e vírgula como separador de colunas — é o "
                              "formato que o Google Planilhas/Excel em Português (Brasil) "
                              "reconhece automaticamente como número, sem precisar mudar "
                              "nenhuma configuração ao importar.")

    args = parser.parse_args()

    if args.vtk:
        points, segments, radii = read_tree_vtk(args.vtk)
        props = compute_properties(points, segments, radii, mu=args.mu, q_perf=args.qperf)
        strahler_orders = compute_strahler_orders(segments, root=0)
        bifurcation_levels = compute_bifurcation_levels(segments, root=0)
        max_depth = compute_max_depth(segments, root=0)

        print(f"Arquivo: {args.vtk}")
        for key, value in props.items():
            print(f"  {key}: {value}")
        print(f"  max_depth (profundidade máxima): {max_depth}")
        print(f"  bifurcation_exponent (gamma, parâmetro de entrada): {args.gamma}")

        print("  ordem de Strahler / nível de bifurcação por segmento "
              "(proximal distal & Strahler | nível):")
        for seg_idx, (a, b) in enumerate(segments):
            print(f"    {a} {b} & {strahler_orders.get(seg_idx)} | nível {bifurcation_levels.get(seg_idx)}")
        return

    if not args.data_dir:
        raise SystemExit("Informe --data-dir (pasta com as simulações: M1_NtermXXX ou "
                          "TreeN/arquivos_VTK) ou --vtk (um único arquivo).")

    df = build_dataset(
        data_dir=args.data_dir, mu=args.mu, p_perf=args.pperf, p_term=args.pterm,
        q_perf=args.qperf, v_perf=args.vperf, gamma=args.gamma, seed=args.seed,
        validate=not args.no_validate, export_fields=args.colunas,
        resumo=args.resumo,
    )

    if args.decimais >= 0:
        colunas_numericas = df.select_dtypes(include="number").columns
        df[colunas_numericas] = df[colunas_numericas].round(args.decimais)

    if args.decimal_brasileiro:
        df.to_csv(args.output, index=False, sep=";", decimal=",")
    else:
        df.to_csv(args.output, index=False)

    print(f"\nBase de dados salva em: {args.output}  ({len(df)} simulações)")


if __name__ == "__main__":
    main()
