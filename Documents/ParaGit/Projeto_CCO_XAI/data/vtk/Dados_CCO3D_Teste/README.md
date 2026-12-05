===============================================================================
                 README – Simulações CCO3D (Modelo M1)
===============================================================================

Autor: Prof. Dr. Rafael Alves Bonfim de Queiroz
Projeto: CCO-XAI
Descrição:
Este conjunto de dados contém árvores arteriais tridimensionais geradas pelo
método Constrained Constructive Optimization (CCO3D). O objetivo é fornecer
modelos para o desenvolvimento, validação e teste de algoritmos destinados ao
cálculo de propriedades morfométricas e hemodinâmicas, bem como aplicações de
Aprendizado de Máquina.

===============================================================================
1. PARÂMETROS DA SIMULAÇÃO
===============================================================================

Modelo:
    M1

Pressão terminal (Pterm):
    72 mmHg
    = 9599.21 Pa

Pressão de perfusão (Pperf):
    100 mmHg
    = 13332.24 Pa

Fluxo de perfusão (Qperf):
    500 mL/min
    = 8.3333 × 10^-6 m³/s
    = 8333.33 mm³/s

Volume de perfusão (Vperf):
    100 cm³
    = 100000 mm³

Expoente de bifurcação (Lei de Murray):
    γ = 3

Seed (gerador aleatório):
    1

Número de terminais:
    Nterm (definido para cada simulação)

===============================================================================
2. CONJUNTO DE SIMULAÇÕES
===============================================================================

Com os parâmetros acima serão geradas árvores contendo diferentes números de
vasos terminais.

Nterm =

    2
    4
    8
    16
    32
    64
    128
    256
    512

Cada valor de Nterm gera uma nova pasta contendo todos os arquivos referentes à
respectiva árvore arterial.

Exemplo:

    M1_Nterm2
    M1_Nterm4
    M1_Nterm8
    ...
    M1_Nterm512

onde

M1
    identifica o conjunto de parâmetros utilizado.

NtermXXX
    indica o número de vasos terminais da árvore gerada.

Quanto maior o valor de Nterm, maior será a complexidade geométrica da árvore.

===============================================================================
3. ARQUIVOS DISPONÍVEIS EM CADA PASTA
===============================================================================

Cada pasta M1_NtermXXX contém os seguintes arquivos.

-----------------------------------------------------------------------
1) VolumeTreeXXX.txt
-----------------------------------------------------------------------

Exemplo:

    VolumeTree2.txt

Descrição:

Contém o volume intravascular total da árvore arterial.

Unidade:

    mm³

Exemplo:

    204.0861564

Significado:

Volume total ocupado pelos segmentos vasculares da árvore.

-----------------------------------------------------------------------
2) TreeNtermXXX_S1.vtk
-----------------------------------------------------------------------

Exemplo:

    TreeNterm2_S1.vtk

Descrição:

Arquivo VTK contendo toda a geometria tridimensional da árvore arterial.

O arquivo contém

• coordenadas dos nós;

• conectividade entre os segmentos;

• raio de cada segmento;

• geometria completa da árvore.

Unidades:

Coordenadas:
    mm

Raios:
    mm

Este é o principal arquivo utilizado para visualização no ParaView, PyVista ou
VTK.

-----------------------------------------------------------------------
3) Metrica1_ArvoreXXX_3D.txt
-----------------------------------------------------------------------

Exemplo:

    Metrica1_Arvore2_3D.txt

Cada linha representa um segmento da árvore arterial.

Formato:

id_no_proximal
id_no_distal
raio(mm)
nivel_bifurcacao

Exemplo:

0 2 1.0475810 0 #

Significado:

Campo 1:
    id do nó proximal

Campo 2:
    id do nó distal

Campo 3:
    raio do segmento (mm)

Campo 4:
    nível de bifurcação

Símbolo "#":
    indica o final da linha.

Exemplo:

0 2 1.0475810 0 #

↓

segmento entre os nós 0 e 2

raio = 1.0475810 mm

nível de bifurcação = 0

-----------------------------------------------------------------------
4) ArvoreXXX_StrahlerOrders.txt
-----------------------------------------------------------------------

Exemplo:

Arvore2_StrahlerOrders.txt

Descrição:

Contém a ordem de Strahler de cada segmento da árvore.

Formato:

id_no_proximal
id_no_distal
&
ordem_de_Strahler

Exemplo:

0 2 & 1

Significado:

Campo 1:
    id do nó proximal

Campo 2:
    id do nó distal

Campo 3:
    separador "&"

Campo 4:
    ordem de Strahler do segmento
    
-------------------------------------------------------------------------------
5) M1_NtermXXX.png
-------------------------------------------------------------------------------

Exemplos:

    M1_Nterm2.png
    M1_Nterm4.png
    M1_Nterm8.png
    ...
    M1_Nterm512.png

Descrição:

Cada pasta contém uma imagem (screenshot) da árvore arterial gerada para o
respectivo número de terminais.

As imagens foram obtidas a partir da visualização do modelo tridimensional
utilizando o ParaView e têm como objetivo fornecer uma referência visual rápida
da geometria da árvore arterial, permitindo verificar sua estrutura sem a
necessidade de abrir o arquivo VTK.

Cada imagem corresponde exatamente ao modelo armazenado no arquivo

    TreeNtermXXX_S1.vtk

e possibilita uma inspeção inicial da distribuição espacial dos vasos, do grau
de ramificação e da complexidade geométrica da árvore arterial.

As imagens são utilizadas apenas para fins de visualização e documentação. Para
a extração de propriedades morfométricas e hemodinâmicas devem ser utilizados os
arquivos VTK e os arquivos auxiliares descritos anteriormente.

Observação:

A numeração da imagem coincide com a pasta da simulação. Por exemplo,

    M1_Nterm2/
        ├── M1_Nterm2.png  		← Visualização da árvore
        ├── TreeNterm2_S1.vtk 		← Geometria 3D
        ├── VolumeTree2.txt 		← Volume total
        ├── Metrica1_Arvore2_3D.txt 	← Raios e níveis de bifurcação
        └── Arvore2_StrahlerOrders.txt 	← Ordens de Strahler

representa a árvore arterial contendo dois vasos terminais.

===============================================================================
4. FLUXO RECOMENDADO PARA O DESENVOLVIMENTO
===============================================================================

Sugere-se que o desenvolvimento seja realizado na seguinte ordem.

Etapa 1

Abrir o arquivo

    TreeNtermXXX_S1.vtk

utilizando PyVista.

↓

Etapa 2

Visualizar a árvore arterial.

↓

Etapa 3

Ler as coordenadas dos nós.

↓

Etapa 4

Ler a conectividade entre os segmentos.

↓

Etapa 5

Ler os raios dos segmentos.

↓

Etapa 6

Implementar o cálculo das propriedades morfométricas.

↓

Etapa 7

Comparar os resultados obtidos com

    VolumeTreeXXX.txt

↓

Etapa 8

Comparar os raios e níveis utilizando

    Metrica1_ArvoreXXX_3D.txt

↓

Etapa 9

Comparar a ordem de Strahler utilizando

    ArvoreXXX_StrahlerOrders.txt

===============================================================================
5. OBSERVAÇÕES IMPORTANTES
===============================================================================

• Todas as coordenadas estão em milímetros (mm).

• Todos os raios estão em milímetros (mm).

• Todos os volumes estão em milímetros cúbicos (mm³).

• As pressões (Pterm e Pperf) foram utilizadas durante a geração da árvore,
  mas não aparecem explicitamente nos arquivos VTK.

• O fluxo de perfusão foi considerado constante para todas as simulações deste
  conjunto de dados.

• Todas as árvores foram geradas utilizando a mesma seed (Seed = 1), variando
  apenas o número de terminais (Nterm).

===============================================================================
6. OBJETIVO DESTE CONJUNTO DE DADOS
===============================================================================

Este conjunto de modelos será utilizado para:

• desenvolver algoritmos de leitura de arquivos VTK;

• calcular propriedades morfométricas;

• calcular propriedades hemodinâmicas;

• validar os algoritmos desenvolvidos;

• construir bases de dados para aplicações de Aprendizado de Máquina;

• interpretar os resultados utilizando Random Forest e SHAP.

• fornecer uma referência visual da geometria de cada árvore arterial por meio
  de imagens (screenshots) geradas no ParaView.

===============================================================================
