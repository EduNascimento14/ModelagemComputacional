# Detecção e análise de pluma

**Relatório técnico | Modelagem Computacional | UNIFESP**
Profa. Raquel Lobosco · Experimento de 30 de novembro de 2026 · São José dos Campos, SP

## Resumo

O fluxo foi executado em 1.136 quadros. Dois ajustes YOLO11n foram testados no vídeo reservado de cada divisão. Em M1, o AP50 foi 0,418 e a IoU média de máscara, 0,000. Em M2, o AP50 foi 0,052 e a IoU média de máscara, 0,000. O controle cromático forneceu uma série temporal auxiliar. O ERA5 indicou vento de sul-sudeste para norte-noroeste na célula de grade comum.

## 1. Objetivo e perguntas

O objetivo é medir na imagem a presença, a forma e a evolução temporal de uma pluma de fumaça rosa e comparar sua projeção aparente com o vento de reanálise. As perguntas são se o detector transfere entre as duas gravações, quanto da região desenhada a segmentação recupera, como a geometria muda, se a ampliação por FSRCNN altera o resultado e em que medida o vento do ERA5 é compatível com a projeção observada.

## 2. Montagem e metadados

| Medição | Gravação informada | `creationdate` QuickTime | Bússola | Câmera (lat.; lon.) | Azimute; elevação; distância |
|---|---|---|---|---|---|
| M1 | 12h33 / 15h33 UTC | 12h33m19s / 15h33m19s UTC | 12h40 | −23,197500°; −45,910000° | 179° S; 564 m; 5,40 m |
| M2 | 12h38 / 15h38 UTC | 12h38m22s / 15h38m22s UTC | 12h39 | −23,197778°; −45,910000° | 84° L; 565 m; 6,43 m |

As leituras foram conferidas nas duas capturas JPEG fornecidas. O fuso é America/Sao_Paulo, UTC−03:00. A data QuickTime do iPhone confirma os minutos informados e dá a âncora de segundos para cada quadro. Os campos genéricos de criação do contêiner registram 07/12/2026 às 03:16:50 UTC (M1) e 03:21:39 UTC (M2), posteriores à captura. A associação meteorológica por medição usa os minutos informados. O CSV meteorológico por quadro usa a data QuickTime e os PTS relativos à primeira imagem.

| Medição | Câmera, vídeo | Duração da faixa | Quadros | PTS inicial–final | Intervalo de PTS |
|---|---|---|---|---|---|
| M1 | iPhone 17 Pro, H.264, 1920 × 1080, sem rotação | 22,3067 s | 669 | 0–22,273333 s | 0,021667–0,035 s |
| M2 | iPhone 17 Pro, H.264, 1920 × 1080, sem rotação | 15,5500 s | 467 | 0–15,516667 s | 0,015–0,035 s |

Os passos de PTS variaram, apesar da taxa média próxima a 30 quadros/s. Os MOV têm registro de cor BT.709. O QuickTime mostra −23,1976°, −45,9100° nos dois arquivos, com altitudes 562,311 m e 564,710 m. A latitude do vídeo e a da bússola diferem cerca de 11 m em M1 e 20 m em M2, dentro da ordem de grandeza da apresentação em segundos inteiros. A resolução de exibição de um segundo de arco é cerca de 31 m em latitude e 28 m em longitude nesse local. O erro instrumental e o referencial vertical permanecem desconhecidos. O azimute é uma leitura a 1° de resolução feita em captura posterior, com referência magnética ou verdadeira indeterminada. O alinhamento com o eixo óptico, a inclinação e a estabilidade angular da câmera carecem de medição.

A foto permite identificar o bastão de fumaça colorida para revelação e a marcação comercial de tamanho 20 mm. O protocolo informa 20 mm para a saída. A foto não permite medir a abertura efetiva. As coordenadas são da câmera. O diâmetro e as distâncias caracterizam a montagem, com profundidade da pluma variável e sem calibração geométrica. As dimensões são apresentadas em pixels equivalentes da imagem nativa.

## 3. Preparação, referência e divisão

A pluma visível é a fumaça rosa discernível do fundo, inclusive lóbulos separados quando ainda distinguíveis. A referência delimita a franja até o ponto em que o anotador ainda identifica fumaça. Inclui transparência visível e exclui postes, pessoa, vegetação, gramado, nuvens e fachadas. Fundo cinza ou verde sob fumaça translúcida, sombras, prédios e oclusões podem provocar falsas caixas ou máscaras fragmentadas. Um único anotador traçou polígonos aproximados sem ver as predições, em grade 480 × 270. Há 16 quadros de referência em M1 e 18 em M2. Como existe fumaça visível nas extremidades de ambas as gravações, os 6 negativos da avaliação são recortes com fundo sem pluma, mantidos como controles. Eles não medem a taxa de falsos alarmes em vídeos integralmente negativos.

O FFmpeg percorreu as duas gravações em ordem de apresentação, sem rotação, em BGR 960 × 540 por reamostragem de área. A origem dos pixels é o canto superior esquerdo. As áreas binárias da grade de trabalho foram multiplicadas por quatro, e as coordenadas foram mapeadas para 1920 × 1080. Os originais são acompanhados de SHA-256. O vídeo visual em 30 quadros/s ilustra caixas e máscaras. Os CSVs retêm a temporização original.

| Ajuste | Treino | Validação diagnóstica | Teste |
|---|---|---|---|
| Detector A | M1 | Três cenas procedurais, 24 imagens | M2 |
| Detector B | M2 | As mesmas cenas procedurais, separadas dos MOV | M1 |

O treino usa um quadro a cada 15 e caixas fracas obtidas da diferença de canais BGR da fumaça rosa. Os fundos de treino derivam do terço superior de M1 ou da faixa esquerda de M2. A validação procedural tem exemplos positivos e negativos rotulados pelo gerador e não compartilha pixels com os vídeos. O último checkpoint de cada ajuste foi escolhido por regra fixa. Nenhum quadro do vídeo sob teste foi usado nesse ajuste. As duas cenas experimentais têm a mesma data, local geral, equipamento e produto. A diferença de enquadramento é observável, mas a amostra não permite atribuir diferenças a fatores isolados ou estimar generalização entre locais e datas.

## 4. Detecção, máscara e super-resolução

O YOLO11n partiu de `yolo11n.pt` da Ultralytics. Foram 12 épocas por ajuste com imagens de entrada 416 px, lote 8, AdamW, taxa inicial 0,0015, semente 47 e execução determinística em CPU. Os aumentos incluem reflexão horizontal (0,30), translação (0,06), escala (0,20), rotação (2°) e pequenas variações HSV. Os arquivos de configuração exportam também os parâmetros restantes. A inferência usou NMS a 0,65. A operação usa confiança ≥ 0,25 e IoU ≥ 0,50 para contabilizar acertos. Caixas duplicadas ou mal localizadas contam como FP. AP usa ordenação por confiança e interpolação em 101 níveis de revocação, com amostragem de IoU 0,50:0,05:0,95 para mAP.

A caixa de maior confiança acima do limiar guia o MobileSAM em um recorte com margem, à resolução de entrada 512. A máscara é recolocada na posição original do recorte. Fez-se inferência SAM a cada quatro quadros e em todos os quadros da amostra manual. A geometria por cor é uma medida auxiliar disponível em todos os quadros. Seu limiar espectral e limitação vertical favorecem o núcleo rosa e podem perder franjas ou confundir elementos coloridos.

Foram comparadas três variantes por quadro positivo e controle negativo. A original usa a grade 960 × 540. As outras usam a mesma redução artificial a 480 × 270 seguida de bicúbica ou de FSRCNN ×2. A comparação tem a mesma geometria e saída 960 × 540 para as três variantes, com seleção da caixa por um critério comum. As métricas de máscara sobre todos os positivos atribuem zero aos casos sem máscara. O diagnóstico adicional fornece ao SAM a caixa de referência em quatro quadros por vídeo, o que permite examinar seus limites de segmentação na ausência de uma caixa correta do YOLO.

### Caixas na referência visual

| Medição | Variante | TP/FP/FN | Precisão | Revocação | AP50 | mAP |
| --- | --- | --- | --- | --- | --- | --- |
| M1 | original | 0/0/16 | n/d | 0,00 | 0,42 | 0,10 |
| M1 | bicubica | 0/0/16 | n/d | 0,00 | 0,42 | 0,10 |
| M1 | fsrcnn | 0/0/16 | n/d | 0,00 | 0,40 | 0,09 |
| M2 | original | 0/0/18 | n/d | 0,00 | 0,05 | 0,02 |
| M2 | bicubica | 0/0/18 | n/d | 0,00 | 0,08 | 0,03 |
| M2 | fsrcnn | 0/0/18 | n/d | 0,00 | 0,08 | 0,03 |

### Máscaras na referência visual

| Medição | Variante | Máscaras | IoU média | Dice médio | IoU com máscara |
| --- | --- | --- | --- | --- | --- |
| M1 | original | 0 | 0,00 | 0,00 | n/d |
| M1 | bicubica | 0 | 0,00 | 0,00 | n/d |
| M1 | fsrcnn | 0 | 0,00 | 0,00 | n/d |
| M2 | original | 0 | 0,00 | 0,00 | n/d |
| M2 | bicubica | 0 | 0,00 | 0,00 | n/d |
| M2 | fsrcnn | 0 | 0,00 | 0,00 | n/d |

As linhas de cada medição incluem 3 controles negativos além dos positivos de referência. As médias de máscara usam os quadros positivos. A coluna com máscara descreve apenas os quadros com máscara retornada. A indicação n/d identifica uma métrica indefinida.

Em M1, o FSRCNN mudou o AP50 em -0,013 e a IoU média de máscara em 0,000 em relação à bicúbica, usando a mesma redução. O controle cromático na grade original obteve IoU média de 0,684 frente às referências. Em 8 quadros fracos ou difusos, a IoU média do fluxo YOLO + SAM original foi 0,000. Nos 7 quadros de contraste forte, foi 0,000. Com caixas de referência, o MobileSAM obteve IoU média de 0,691 nos 4 quadros diagnósticos da variante original.

Em M2, o FSRCNN mudou o AP50 em 0,001 e a IoU média de máscara em 0,000 em relação à bicúbica, usando a mesma redução. O controle cromático na grade original obteve IoU média de 0,436 frente às referências. Em 9 quadros fracos ou difusos, a IoU média do fluxo YOLO + SAM original foi 0,000. Nos 6 quadros de contraste forte, foi 0,000. Com caixas de referência, o MobileSAM obteve IoU média de 0,613 nos 4 quadros diagnósticos da variante original.

### Revisão dos quadros

Em M1, o quadro 0 traz uma pluma pequena e fraca, perto da faixa entre gramado e árvores. A candidata YOLO de baixa confiança (aproximadamente 0,010) incidiu sobre as nuvens. O SAM acompanhou essa caixa e segmentou o céu no diagnóstico. Com a caixa de referência, o MobileSAM acompanhou a pluma pequena no quadro 0 e o núcleo rosa no quadro 120. As diferenças nos limites são compatíveis com a franja semitransparente e com a aproximação poligonal manual.

Em M2, os quadros 210, 240, 270 e 300 exibem fumaça intensa e alongada, com falhas no limiar do detector nas três versões. No diagnóstico do quadro 240, a caixa de referência permite ao SAM recuperar parte dos dois lóbulos, com inclusão de vegetação na região intermediária. No quadro 420, a máscara abrange parte da transição rosa–gramado e excede o contorno manual em trechos difusos. O pacote traz as montagens e os controles negativos, incluindo as candidatas rejeitadas pelo limiar principal.

Nas ampliações do quadro 0 de M1 e dos quadros 0, 240 e 420 de M2, ambas as reconstruções suavizaram filamentos, folhas e textura do gramado em relação à imagem original. O FSRCNN acentuou alguns limites de alto contraste em relação à bicúbica, inclusive junto a postes e à fonte. As bordas mais nítidas na ampliação podem refletir a reconstrução. Os exemplos `*_detalhe_sr.jpg` mostram exatamente o mesmo recorte nas três versões.

A candidata mais bem localizada de M1 foi a do quadro 240 (IoU de caixa 0,854, confiança 0,0098). Em M2, o quadro 15 apresentou o maior IoU de caixa (0,772, confiança 0,0018). Esses exemplos ilustram o pareamento de caixas abaixo de 0,25. O AP usa essa ordenação de candidatas, enquanto a revocação operacional foi zero nas duas amostras. Nos seis recortes negativos, houve zero falsos positivos no limiar, uma amostra pequena e sem alarmes suficientes para estimar precisão. Os arquivos `*_melhor_candidata_avaliacao.jpg` mostram os melhores pareamentos para auditoria.

## 5. Evolução aparente

O centroide usa a média das coordenadas dos pixels da máscara. A largura e a altura vêm do retângulo envolvente. A fração é a área dividida pela área do quadro. O eixo principal vem dos momentos centrais de segunda ordem, com ambiguidade intrínseca de 180° e orientação omitida quando a anisotropia fica abaixo de 0,1. Os passos usam o PTS, só entre centroides válidos com intervalo de até 0,30 s e distância de até 180 px, com interrupção quando a detecção necessária falha. Saltos excluídos permanecem identificáveis no CSV. O deslocamento entre extremos é a diferença das primeiras e últimas máscaras válidas. A taxa de passo é a distância em pixels dividida pelo intervalo, e o caminho somado depende da cadência.

### M1

O detector retornou caixa em 0 de 669 quadros no limiar operacional. Foram programadas 172 oportunidades de segmentação, incluindo as referências.

**YOLO + MobileSAM.** Zero máscaras válidas no limiar desta execução.

**Controle cromático.** 669 máscaras, área mediana de 25 032 px² e dimensões medianas 348 × 140 px. A fração mediana foi 1,21%. Do quadro 0 ao 668, o centroide mudou -21,0 px em x e -9,6 px em y. A taxa aparente mediana foi 16,9 px/s em 668 passos aceitos.

### M2

O detector retornou caixa em 7 de 467 quadros no limiar operacional. Foram programadas 127 oportunidades de segmentação, incluindo as referências.

**YOLO + MobileSAM.** 2 máscaras, área mediana de 28 190 px² e dimensões medianas 366 × 152 px. A fração mediana foi 1,36%. Do quadro 296 ao 340, o centroide mudou 21,6 px em x e -14,7 px em y. A sequência de máscaras válidas resultou em zero passos aceitos.

**Controle cromático.** 467 máscaras, área mediana de 58 672 px² e dimensões medianas 1 012 × 264 px. A fração mediana foi 2,83%. Do quadro 0 ao 466, o centroide mudou 128,7 px em x e 73,5 px em y. A taxa aparente mediana foi 375,2 px/s em 465 passos aceitos.

As trajetórias descrevem a forma visível e a composição da máscara. A emissão varia e partes da pluma aparecem, dissipam e saem do quadro. Variações entre centroides incluem esses efeitos e possíveis movimentos da câmera.

![M1 | Série temporal](resultados/M1/M1_temporal.png)

![M2 | Série temporal](resultados/M2/M2_temporal.png)

## 6. Integração com ERA5

Foi consultado o produto ERA5 atmosférico de nível único do Copernicus via arquivo histórico Open-Meteo, com `models=era5`, célula mais próxima e ajuste altimétrico da API desativado. A grade atmosférica distribuída é 0,25° × 0,25° com passos horários. Ambas as consultas retornaram a célula −23,25°, −46,00°, a cerca de 11 km das câmeras. A API forneceu diretamente u, v a 10 m sobre a superfície da grade (m/s) e temperatura a 2 m (°C). A procedência arquivada não indica `expver`; os valores podem ser preliminares. A consulta NetCDF direta no CDS ficou preparada, enquanto a execução reportada usa os valores públicos disponíveis via API.

| Hora UTC | u10 (m/s) | v10 (m/s) | Temperatura 2 m (°C) |
|---|---|---|---|
| 15h00 | −0,25 | +1,10 | 26,8 |
| 16h00 | −0,85 | +2,00 | 27,7 |

| Gravação | u10 (m/s) | v10 (m/s) | Temperatura (°C) | Módulo (m/s) | Vem de | Sopra para |
|---|---|---|---|---|---|---|
| M1 · 15h33 UTC | −0,58 | +1,60 | 27,30 | 1,70 | 160,0° | 340,0° |
| M2 · 15h38 UTC | −0,63 | +1,67 | 27,37 | 1,78 | 159,3° | 339,3° |

Interpolaram-se linearmente u, v e temperatura entre 15h00 e 16h00 UTC. Direções em sentido horário desde o norte verdadeiro. u é positivo para leste e v para norte. O rumo **para** onde sopra vem de `atan2(u, v)` módulo 360°. A direção meteorológica **de onde** vem é obtida somando 180°.

Como diagnóstico, assumindo os azimutes indicados como verdadeiros, alinhados ao centro e sem rotação lateral, a componente para a direita da câmera é `u cos(A) − v sen(A)`. Ela é +0,55 m/s em M1 e −1,73 m/s em M2. Nessa hipótese o vento segue principalmente para trás da câmera em M1 (−1,60 m/s no eixo frontal), e tem componente principalmente lateral para a esquerda em M2. Em M2 a fumaça visível se alonga para a direita do ponto de emissão em grande parte da gravação, com truncamento lateral frequente. O sinal visual de M2 diverge dessa projeção idealizada. Em M1, a pluma menor apresenta deslocamentos laterais e variação de extensão. A comparação do ERA5 é apenas qualitativa, pois a reanálise representa uma célula de aproximadamente 28 × 26 km e vento a 10 m, enquanto o lançamento foi próximo ao solo em escala de metros. A direção do vetor no plano da imagem depende da pose, perspectiva e referencial da bússola.

O procedimento de seleção da grade e associação por horário segue o princípio usado no notebook metodológico da professora. O texto do enunciado pede distinguir observação, vento e previsão. Como faltam geometria de câmera, vento local simultâneo e condições de emissão para validação, o trabalho não ajustou uma previsão física. [Notebook da professora](https://github.com/rjlobosco/modelagem_computacional/blob/main/Projeto_Pluma_ERA5_Colab.ipynb) · [ERA5 no Copernicus CDS](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) · [API histórica Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api)

## 7. Conclusão

O estudo mede mudanças de projeção em dois ângulos. M1 mostra fumaça mais compacta, com fundo urbano e contraste variável. M2 tem o emissor e a expansão lateral bem visíveis, embora a câmera esteja mais distante e o enquadramento corte parte da extensão em vários quadros. Esses efeitos de perspectiva, composição e contraste restringem a transferência do detector entre as sequências. A inspeção com caixas de referência indica que a qualidade das caixas é decisiva para a etapa de segmentação. A ampliação precisa ser avaliada pelo efeito nas predições, pois o ganho visual localizado de nitidez também altera bordas de fundo.

O controle cromático descreve a evolução aparente das duas tomadas e depende do pigmento rosa. A comparação meteorológica é qualitativa e mostra divergência de sinal em M2 sob a hipótese de orientação adotada. Duas tomadas no mesmo local e dia, referência de um anotador e ausência de vento local simultâneo delimitam as conclusões.

Com confiança mínima de 0,25, os dois ajustes tiveram zero acertos nos 34 quadros anotados. O FSRCNN reduziu ligeiramente o AP50 em M1 e deixou o valor praticamente estável em M2 frente à bicúbica, com revocação operacional zero em ambos. As séries de geometria dos 1.136 quadros vêm do controle cromático. As propostas YOLO + SAM são esparsas e não sustentam uma taxa temporal válida neste experimento.

## 8. Correspondência com o enunciado

| Seção do PDF | Evidência no projeto |
|---|---|
| Resumo e §1 · Objetivo e escopo | Relatório §§1–7 e notebook, células 1–6. |
| §2 · Perguntas de pesquisa | Relatório §§1, 4–7 e métricas por medição. |
| §§3.1–3.2 · Dados e metadados | `metadados/metadados.csv`, `*_quadros_pts.csv`, FFprobe bruto, originais e capturas no ZIP de entradas. |
| §4 · Divisão dos dados | `divisao_M[12].json`, `manifesto_treino_M[12].csv`, `referencia.json` e relatório §3. |
| §5 · Pré-processamento e super-resolução | `analyze.py`, `comparacao_referencia.csv`, exemplos alinhados e ampliações. |
| §6 · Treinamento do YOLO | `train.py`, `config.json`, logs, manifestos, checkpoints e métricas em cada medição. |
| §7 · Segmentação e caracterização | PNGs de máscara, comparações IoU/Dice, diagnóstico com caixas de referência e `por_quadro.csv`. |
| §8 · Análise temporal | Gráficos separados, vídeos, estados e deslocamentos nos CSVs. |
| §9 · ERA5 | `ERA5/era5_horario.csv`, `era5_medido.csv`, `era5_por_quadro.csv`, resposta arquivada e `requisicao_cds.json`. |
| §10 · Reprodutibilidade | Notebook executável, README, dependências, versão efetiva, parâmetros, hashes e pacotes externos. |

## Referências técnicas

[YOLO11 — Ultralytics](https://docs.ultralytics.com/models/yolo11) · [MobileSAM — Ultralytics](https://docs.ultralytics.com/models/mobile-sam) · [FSRCNN ×2 — implementação e peso](https://github.com/Saafke/FSRCNN_Tensorflow) · [ERA5 — DOI do produto](https://doi.org/10.24381/cds.adbb2d47)
