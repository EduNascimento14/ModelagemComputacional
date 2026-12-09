# Detecção e caracterização de uma pluma de fumaça colorida

Modelagem Computacional · UNIFESP · Profa. Raquel Lobosco
São José dos Campos, SP · Experimento de 30 de novembro de 2026

**Integrantes**

- Eduardo Nascimento — RA 168.800
- Rebeka Wolpi — RA 176598
- Aline Breda Kuster — RA 168495

[Abrir o simulador](https://htmlpreview.github.io/?https://github.com/EduNascimento14/ModelagemComputacional/blob/main/experimento_2026/simulador/abrir.html) | [Assistir à apresentação (3min04s)](https://htmlpreview.github.io/?https://github.com/EduNascimento14/ModelagemComputacional/blob/main/experimento_2026/apresentacao/index.html) | [Abrir no Google Colab](https://colab.research.google.com/github/EduNascimento14/ModelagemComputacional/blob/main/experimento_2026/Projeto_Pluma_2026.ipynb) | [Ler em PDF](experimento_2026/Relatorio_Final.pdf)

[Baixar o simulador para usar offline](https://github.com/EduNascimento14/ModelagemComputacional/raw/refs/heads/main/experimento_2026/simulador/index.html) · [Baixar o vídeo (MP4)](https://github.com/EduNascimento14/ModelagemComputacional/raw/refs/heads/main/experimento_2026/apresentacao/apresentacao.mp4) · [Dados e figuras](experimento_2026/resultados/final/) · [Reproduzir a análise](experimento_2026/README.md)

## Resumo

Dois vídeos de uma emissão de fumaça rosa permitiram comparar a influência do localizador na forma segmentada. Cada gravação foi testada com o detector treinado na outra. Em 34 quadros com contorno de referência, o MobileSAM guiado pelo YOLO gerou 30 máscaras ao reduzir a confiança mínima de 0,075 para 0,015. A IoU média, incluindo as ausências, passou de 0,154 para 0,399 na primeira tomada e de 0,057 para 0,253 na segunda. A caixa obtida pela cor forneceu máscara em todos os positivos, com IoU de 0,658 e 0,457, respectivamente. Houve um alarme cromático nos seis recortes de fundo. A segunda tomada, com fumaça alongada e frequentemente truncada, permaneceu mais difícil de segmentar. A área e o centroide foram medidos em pixels nos 1.136 quadros. O vento de grade foi associado aos horários das tomadas e alimentou dois cenários horizontais de advecção e difusão.

## Objetivo

Determinar até que ponto o localizador delimita a fumaça visível e como a origem da caixa altera a máscara. Avaliam-se também as variações da forma e do centroide, o efeito da super-resolução e a compatibilidade qualitativa com o vento. As observações dizem respeito à projeção bidimensional do pigmento visível.

### Tabela 1. Condições das duas tomadas

| Grandeza | M1 | M2 |
| --- | --- | --- |
| Gravação informada / UTC | 12h33 / 15h33 | 12h38 / 15h38 |
| Captura da bússola | 12h40 | 12h39 |
| Câmera, latitude / longitude (°) | −23,197500 / −45,910000 | −23,197778 / −45,910000 |
| Azimute / elevação indicada | 179° / 564 m | 84° / 565 m |
| Distância câmera–fonte | 5,40 m | 6,43 m |
| Quadros / duração do vídeo | 669 / 22,307 s | 467 / 15,550 s |

Ambas as tomadas foram gravadas com iPhone 17 Pro, 1.920 × 1.080 px, H.264, BT.709 e rotação de 0°. A foto mostra o rótulo de bastão de fumaça colorida para revelação e a inscrição “20 mm”. A dimensão da saída foi informada como 20 mm. A foto documenta o produto e carece de referência metrológica.

<!-- pagina -->

## Metodologia

### Referência visual e divisão por sequência

Pluma é a região de fumaça rosa distinguível do céu, vegetação, gramado, edificações ou pessoa junto à fonte. Um anotador delimitou a franja até o último gradiente visível e incluiu lóbulos separados quando discerníveis. Os polígonos foram traçados em 480 × 270 px e rasterizados na grade de análise de 960 × 540 px. A transparência da fumaça torna o limite uma convenção visual. Os 16 quadros positivos de M1 e 18 de M2 foram mantidos como referências fixas. Os seis controles de teste são recortes sem pluma, três por gravação. Há fumaça visível desde o início até o fim dos dois MOV.

Para testar M1, o YOLO foi treinado apenas em M2, e vice-versa. O treino usa um quadro a cada 15, com 45 positivos de M1 e 32 de M2 e um recorte de fundo por positivo. As caixas iniciais de cor foram revisadas para abranger fumaça tênue, lóbulos alongados e saídas pela borda. Em M2, 24 das 32 caixas revisadas atingem a borda direita. A largura mediana de treino foi de 338 px em M1 e 1.018 px em M2 na escala nativa. A validação procedural reuniu 24 imagens de três cenas. O último checkpoint foi fixado em 12 épocas. A escolha de limiar e margem aproveitou os resultados cruzados e tem caráter exploratório.

### Localização, segmentação e medidas

Usou-se YOLO11n da Ultralytics 8.3.230, inicializado no peso oficial, classe única, semente 47, lote 8, treino a 416 px e inferência a 512 px. AdamW partiu de 0,0015. As ampliações incluíram escala de 0,20, translação de 0,06, rotação de até 2°, variações HSV e inversão horizontal com probabilidade 0,30. A supressão de caixas sobrepostas usou IoU 0,65. A caixa de maior confiança permitiu comparar os limiares 0,015, 0,035 e 0,075, com e sem expansão lateral de 10% por lado.

O MobileSAM congelado opera em um recorte local com entrada de 256 px e contexto ao redor da caixa. O prompt é a caixa do detector, o retângulo envolvente dos pixels cromáticos ou, para diagnóstico, o retângulo dos polígonos manuais. A segmentação por cor exige R−G ≥ 16, B−G ≥ 15, R > 73 e B > 75, seguida de abertura 3 × 3 e remoção de componentes menores que 32 px. Aplicou-se a toda a imagem. O limiar não distingue pigmento e objetos de tonalidade semelhante.

O YOLO é executado em todos os quadros. Na análise de uma entrada livre, sua caixa guia o SAM. Na opção específica para rosa, a caixa cromática tem prioridade no SAM. Na ausência de máscara nessa proposta, usa-se a proposta YOLO + SAM e, se ambas estiverem vazias, a cor direta. Cada linha identifica o método que produziu os pixels. O modelo de uso foi ajustado nas duas gravações. As séries completas descrevem essa execução.

<!-- pagina -->

## Resultados da segmentação

### Tabela 2. Qualidade por origem da máscara nos testes cruzados

| Teste | Proposta | Cobertura | IoU | Dice | Alarmes¹ |
| --- | --- | --- | --- | --- | --- |
| M1 | YOLO + SAM | 13/16 | 0,399 | 0,523 | 0/3 |
| M1 | Caixa cromática + SAM | 16/16 | 0,658 | 0,790 | 0/3 |
| M1 | Caixa manual + SAM | 16/16 | 0,665 | 0,796 | — |
| M1 | Cor direta | 16/16 | 0,684 | 0,807 | 0/3 |
| M1 | Escolha por acordo com a cor | 16/16 | 0,665 | 0,795 | 0/3 |
| M2 | YOLO + SAM | 17/18 | 0,253 | 0,385 | 0/3 |
| M2 | Caixa cromática + SAM | 18/18 | 0,457 | 0,604 | 1/3 |
| M2 | Caixa manual + SAM | 18/18 | 0,500 | 0,655 | — |
| M2 | Cor direta | 18/18 | 0,429 | 0,573 | 1/3 |
| M2 | Escolha por acordo com a cor | 18/18 | 0,414 | 0,562 | 1/3 |

¹ Alarmes são máscaras não vazias em recortes de fundo. A caixa manual deriva da referência e só existe nos positivos. IoU = interseção/união. Dice = 2 × interseção/(área prevista + área anotada). As médias atribuem zero a cada positivo sem máscara. Cobertura é o número de máscaras não vazias dividido pelo total de positivos, independentemente do acerto espacial.

O limiar de 0,015 com a caixa original maximizou a IoU média entre vídeos dentre as configurações com até um alarme nos seis controles. O perfil anterior (0,075) cobriu 4/16 e 3/18, com IoU de 0,154 e 0,057. A expansão do prompt em 10% com limiar 0,015 reduziu a IoU de M1 de 0,399 para 0,261 e elevou a de M2 de 0,253 para 0,263. A ampliação sistemática introduziu fundo suficiente para prejudicar o ganho médio.

Na opção específica para rosa, todos os positivos cruzados receberam máscara da caixa cromática. A seleção entre duas máscaras pela maior IoU com a cor direta também foi testada. Em M2, essa regra reduziu a IoU para 0,414. Por isso, o reprocessamento das gravações usa prioridade à caixa cromática. A cor direta superou as propostas do SAM em M1. A própria caixa manual produziu IoU média de apenas 0,500 em M2, indicando dificuldade adicional do segmentador ou ambiguidade na referência.

### Tabela 3. IoU em quadros fracos ou difusos

| Teste | Condição | Quadros | YOLO + SAM | Cor + SAM | Manual + SAM |
| --- | --- | --- | --- | --- | --- |
| M1 | fraco | 5 | 0,252 | 0,590 | 0,625 |
| M1 | difuso | 3 | 0,538 | 0,637 | 0,643 |
| M2 | fraco | 3 | 0,317 | 0,348 | 0,465 |
| M2 | difuso | 6 | 0,212 | 0,435 | 0,480 |

<!-- pagina -->

## Inspeção visual da primeira medição

![Figura 1. M1, início. A referência contém fumaça fraca junto à fonte. O YOLO treinado em M2 ficou abaixo do limiar e a área classificada ficou vazia.](experimento_2026/resultados/final/exemplos/M1/0000_yolo.jpg)

*Figura 1. M1, início. A referência contém fumaça fraca junto à fonte. O YOLO treinado em M2 ficou abaixo do limiar e a área classificada ficou vazia.*

![Figura 2. M1, mesmo instante da Figura 1. A caixa cromática forneceu ao SAM uma região para segmentar a fumaça pequena. As áreas branca e colorida representam a mesma máscara.](experimento_2026/resultados/final/exemplos/M1/0000_cor.jpg)

*Figura 2. M1, mesmo instante da Figura 1. A caixa cromática forneceu ao SAM uma região para segmentar a fumaça pequena. As áreas branca e colorida representam a mesma máscara.*

![Figura 3. M1, pluma desenvolvida. A proposta YOLO + SAM recupera a parte principal da fumaça. A IoU compara os pixels previstos ao polígono do anotador.](experimento_2026/resultados/final/exemplos/M1/0180_yolo.jpg)

*Figura 3. M1, pluma desenvolvida. A proposta YOLO + SAM recupera a parte principal da fumaça. A IoU compara os pixels previstos ao polígono do anotador.*

<!-- pagina -->

## Inspeção visual da segunda medição

![Figura 4. M2, quadro 15. A caixa do YOLO treinado em M1 localiza a pluma próxima da fonte. A máscara obtém IoU de aproximadamente 0,67.](experimento_2026/resultados/final/exemplos/M2/0015_yolo.jpg)

*Figura 4. M2, quadro 15. A caixa do YOLO treinado em M1 localiza a pluma próxima da fonte. A máscara obtém IoU de aproximadamente 0,67.*

![Figura 5. M2, quadro 240. A segmentação guiada pelo YOLO cobre um fragmento de uma pluma extensa com lóbulos separados e truncamento lateral.](experimento_2026/resultados/final/exemplos/M2/0240_yolo.jpg)

*Figura 5. M2, quadro 240. A segmentação guiada pelo YOLO cobre um fragmento de uma pluma extensa com lóbulos separados e truncamento lateral.*

![Figura 6. M2, recorte negativo do primeiro quadro. Um pequeno agrupamento de cor no fundo foi suficiente para gerar uma caixa e uma máscara espúrias. A IoU é zero diante da referência vazia.](experimento_2026/resultados/final/exemplos/M2/0000_neg_cor.jpg)

*Figura 6. M2, recorte negativo do primeiro quadro. Um pequeno agrupamento de cor no fundo foi suficiente para gerar uma caixa e uma máscara espúrias. A IoU é zero diante da referência vazia.*

<!-- pagina -->

## Ocupação no plano da imagem

A frequência em cada pixel é a soma das máscaras binárias dividida por todos os quadros do vídeo. Quadros sem máscara contribuem zero. As cores representam a frequência, sem ponderação por confiança. A sobreposição usa o primeiro quadro da própria gravação.

![Figura 7. M1. Frequência sobre o primeiro quadro. Denominador de 669 quadros. Modo sensor, com 669 estimativas de registro e deslocamento P95 dos cantos de 0,8 px na grade de trabalho.](experimento_2026/resultados/final/M1/ocupacao_sobreposta.png)

*Figura 7. M1. Frequência sobre o primeiro quadro. Denominador de 669 quadros. Modo sensor, com 669 estimativas de registro e deslocamento P95 dos cantos de 0,8 px na grade de trabalho.*

![Figura 8. M2. Frequência sobre o primeiro quadro. Denominador de 467 quadros. Modo registrado, com 467 estimativas de registro e deslocamento P95 dos cantos de 26,3 px na grade de trabalho.](experimento_2026/resultados/final/M2/ocupacao_sobreposta.png)

*Figura 8. M2. Frequência sobre o primeiro quadro. Denominador de 467 quadros. Modo registrado, com 467 estimativas de registro e deslocamento P95 dos cantos de 26,3 px na grade de trabalho.*

Pontos ORB no fundo, fora da máscara dilatada, estimaram transformação de similaridade para o primeiro quadro com RANSAC. Exigiram-se ao menos dez correspondências consistentes, 45% de inliers e cobertura espacial mínima de 2,5%. Com pelo menos 90% dos quadros registráveis, alinhou-se quando o percentil 95 do deslocamento máximo dos cantos excedeu 2 px na grade de trabalho. No registro, áreas fora da vista e quadros sem transformação contribuem zero ao denominador global. O arquivo de suporte permite identificá-los.

<!-- pagina -->

## Evolução temporal e forma aparente

![Figura 9. Séries de M1 e M2 obtidas com o modelo de uso e opção rosa. As escalas verticais são individuais. Magenta indica caixa cromática + SAM, azul indica YOLO + SAM e ocre indica cor direta. Cinza indica ausência de máscara. O eixo principal é axial e admite 0° ≡ 180°.](experimento_2026/resultados/final/series_comparadas.png)

*Figura 9. Séries de M1 e M2 obtidas com o modelo de uso e opção rosa. As escalas verticais são individuais. Magenta indica caixa cromática + SAM, azul indica YOLO + SAM e ocre indica cor direta. Cinza indica ausência de máscara. O eixo principal é axial e admite 0° ≡ 180°.*

Área, dimensões e centroide foram convertidos da grade de trabalho para a grade nativa orientada. A fração é a área segmentada dividida pela área do quadro. A orientação corresponde ao autovetor principal da covariância dos pixels. Eixos com anisotropia inferior a 0,1 ficaram indefinidos. A razão largura/altura e as componentes x e y constam no CSV. Os passos ligam apenas máscaras consecutivas do mesmo método com intervalo de até 0,5 s. Uma variação abrupta pode resultar da troca de lóbulo segmentado.

Nos terços inicial, central e final, as áreas medianas de M1 foram 13.548, 43.868 e 23.492 px². Em M2 foram 96.820, 218.884 e 171.276 px². O crescimento até o terço central e a redução posterior ocorreram nas duas tomadas. Em todos os 669 quadros de M1 e 467 de M2, a máscara selecionada veio do SAM com caixa cromática. A distância maior de M2 coexistiu com maior fração ocupada e mais truncamento, sob outro enquadramento.

<!-- pagina -->

## Deslocamento do centroide e volume

![Figura 10. Centroides no sensor e coordenadas ao longo do tempo. A cor nos painéis superiores representa o PTS relativo. A origem das coordenadas fica no canto superior esquerdo.](experimento_2026/resultados/final/trajetorias.png)

*Figura 10. Centroides no sensor e coordenadas ao longo do tempo. A cor nos painéis superiores representa o PTS relativo. A origem das coordenadas fica no canto superior esquerdo.*

### Tabela 4. Síntese da análise de cada vídeo completo

| Grandeza | M1 | M2 |
| --- | --- | --- |
| Área mediana (px²) | 23496 | 165652 |
| Largura / altura medianas (px) | 340 / 112 | 1008 / 298 |
| Fração mediana (%) | 1,13 | 7,99 |
| Quadros sem máscara final | 0 | 0 |
| Δx / Δy entre extremos (px) | 29,9 / -17,3 | 268,8 / 64,3 |
| Distância entre extremos (px) | 34,6 | 276,3 |
| Passo mediano (px) / taxa (px/s) | 2,0 / 60,4 | 23,1 / 692,7 |

Os centróides inicial e final descrevem extremos observados. A taxa por quadro é a norma da diferença entre centroides dividida pelo intervalo de PTS. Crescimento, desaparecimento de filamentos e movimento de câmera também alteram essas medidas.

### Volume condicional

Com escala espacial válida s (m/px), profundidade efetiva h (m) e fator de forma f, V = A × s² × h × f (m³). A representa a área em px². Uma mudança de +10% em s aumenta V em 21% com os demais termos fixos. A sensibilidade a h ou f é linear. O programa aceita mínimo, nominal e máximo para cada parâmetro. Faltam profundidade e escala aplicáveis a toda a pluma. O volume físico das duas tomadas permanece indeterminado.

<!-- pagina -->

## Meteorologia e dispersão simulada

### Tabela 5. Condições de grade no horário de cada gravação

Os horários informados foram convertidos de America/Sao_Paulo (UTC−3) para UTC. Para as duas câmeras, a célula mais próxima do ERA5 de níveis simples, acessada via Open-Meteo, está em 23,25° S e 46,00° O. A grade de 0,25° corresponde a aproximadamente 28 × 26 km no local. Interpolou-se linearmente entre 15h00 e 16h00 UTC, com pesos para 16h de 0,550 e 0,633. Os campos são vento a 10 m e temperatura a 2 m. Uma observação de grade pode divergir do vento junto ao bastão.

| Teste | u / v (m/s) | Rapidez (m/s) | De / para (°) | T a 2 m (°C) |
| --- | --- | --- | --- | --- |
| M1 | -0,580 / 1,595 | 1,70 | 160,0 / 340,0 | 27,30 |
| M2 | -0,630 / 1,670 | 1,78 | 159,3 / 339,3 | 27,37 |

![Figura 11. M1, evolução horizontal simulada em três instantes. O losango marca a fonte estimada, o círculo marca a câmera e a seta ciano acompanha o transporte (u, v). A escala é métrica e a intensidade é expressa em unidades arbitrárias por m².](experimento_2026/resultados/final/cenario/M1_evolucao_superior.png)

*Figura 11. M1, evolução horizontal simulada em três instantes. O losango marca a fonte estimada, o círculo marca a câmera e a seta ciano acompanha o transporte (u, v). A escala é métrica e a intensidade é expressa em unidades arbitrárias por m².*

![Figura 12. M2, evolução horizontal simulada em três instantes. O losango marca a fonte estimada, o círculo marca a câmera e a seta ciano acompanha o transporte (u, v). A escala é métrica e a intensidade é expressa em unidades arbitrárias por m².](experimento_2026/resultados/final/cenario/M2_evolucao_superior.png)

*Figura 12. M2, evolução horizontal simulada em três instantes. O losango marca a fonte estimada, o círculo marca a câmera e a seta ciano acompanha o transporte (u, v). A escala é métrica e a intensidade é expressa em unidades arbitrárias por m².*

Cada emissão de 1 u.a./s soma pulsos gaussianos com largura inicial de 0,50 m. O centro de cada pulso de idade τ segue (uτ, vτ) e sua variância por eixo é 0,50² + 2Kτ. A integração usa ponto médio, passo máximo 0,20 s e K nominal de 0,30 m²/s. K de 0,10 e 0,80 m²/s delimitam cenários adicionais. A fonte é projetada da câmera pela distância e pelo azimute nominal, assumidos horizontais e em relação ao norte verdadeiro. Essa posição é aproximada.

<!-- pagina -->

## Discussão e limitações

### Transferência do detector e efeito da super-resolução

### Tabela 6. Detector cruzado e reconstruções com o perfil de máscara

| Teste | Entrada | AP50 | mAP50–95 | IoU SAM | Máscaras |
| --- | --- | --- | --- | --- | --- |
| M1 | Original | 0,391 | 0,102 | 0,399 | 13/16 |
| M1 | Bicúbica ×2 | 0,161 | 0,024 | 0,335 | 16/16 |
| M1 | FSRCNN ×2 | 0,157 | 0,027 | 0,323 | 16/16 |
| M2 | Original | 0,028 | 0,011 | 0,253 | 17/18 |
| M2 | Bicúbica ×2 | 0,026 | 0,010 | 0,229 | 17/18 |
| M2 | FSRCNN ×2 | 0,022 | 0,008 | 0,223 | 17/18 |

Com a entrada original e confiança 0,015, a precisão e a revocação operacionais da caixa de maior confiança foram 0,385 e 0,312 em M1 e 0,118 e 0,111 em M2. AP usa todas as caixas até 20 por imagem, a partir de confiança 0,001, com interpolação de precisão em 101 pontos de revocação. A mAP agrega IoU de 0,50 a 0,95. AP e precisão da caixa escolhida medem aspectos distintos.

A comparação pareada reduziu 960 × 540 px para 480 × 270 px e restaurou a mesma grade por bicúbica ou FSRCNN ×2. Os pesos cruzados, prompts por YOLO e referências foram mantidos. Os recortes ampliados mostram suavização de folhas e filamentos e realce de algumas bordas de fundo. A IoU do SAM caiu de 0,399 para 0,323 em M1 e de 0,253 para 0,223 em M2 com FSRCNN. O ganho de cobertura em M1 coexistiu com pior concordância espacial. A análise temporal conserva a entrada original.

### Escala e orientação

As tags QuickTime registram 12h33min19s e 12h38min22s. O contêiner indica 07/12/2026, data posterior compatível com a geração das cópias. Para associar o ERA5 adotaram-se os horários informados, com precisão de minuto. Para diferenças entre quadros adotaram-se os PTS. O GPS QuickTime indica −23,1976°, −45,9100° nos dois arquivos. As capturas da bússola foram posteriores, às 12h40 e 12h39. A resolução de um segundo de arco equivale a aproximadamente 31 m em latitude e 28 m em longitude, maior que a distância câmera–fonte. A acurácia instrumental, inclinação da câmera e referência de norte permanecem desconhecidas.

Azimutes meteorológicos são medidos em sentido horário a partir do norte. A direção de origem difere em 180° do transporte. Sob a hipótese de câmera nivelada e azimute verdadeiro A, a componente para a direita é u cos A − v sen A, aproximadamente +0,55 m/s em M1 e −1,73 m/s em M2. A extensão frequente da fumaça à direita em M2 diverge do sinal previsto por essa projeção idealizada. A dispersão próxima ao solo, a perspectiva e o recorte da imagem impedem transformar essa divergência em erro de previsão. Os campos em metros e as máscaras em pixels não têm correspondência espacial calibrada.

## Conclusão

A redução do limiar tornou o YOLO mais útil como localizador. Cobertura elevada, porém, coexistiu com baixos valores de IoU em M2. A caixa cromática sustentou a série temporal dos dois vídeos e introduziu um falso positivo no fundo. O contraste, o pigmento e os limites do quadro condicionam a interpretação geométrica. O cenário horizontal traduz hipóteses sobre emissão, vento e difusão. Uma terceira gravação reservada, com anotações independentes, é necessária para avaliar o modelo final e a escolha dos parâmetros.

<!-- pagina -->

## Reprodutibilidade e correspondência com o enunciado

Cada seção do enunciado foi conferida com o código, os dados e as saídas. Os caminhos abaixo são relativos a experimento_2026, salvo indicação do pacote. As tabelas por quadro conservam as ausências e a origem do método.

| Seção do PDF | Evidência |
| --- | --- |
| 1. Objetivo e escopo | Resumo e objetivo deste relatório. Definição operacional em referencia.json. |
| 2. Perguntas de pesquisa | Tabelas 2–6 e Figuras 1–12. Discussão sobre contraste, vento, trajetória e super-resolução. |
| 3. Dados e metadados | Tabela 1, resultados/metadados.csv e dados/ no pacote. metadados/ inclui PTS, duração e FFprobe. |
| 4. Divisão dos dados | resultados/divisao_M1.json e divisao_M2.json, manifestos de treino e seis recortes de teste em referencia.json. |
| 5. Pré-processamento e super-resolução | super_resolucao.py, final/sr_pareada.csv e final/super_resolucao/ em resultados/. Mesma grade e referências. |
| 6. Treinamento YOLO | train.py, caixas_treino_revisadas.json, resultados/revisao/treinos/, modelo/pesos.json e Tabela 6. |
| 7. Segmentação e atributos | avaliar_propostas.py, propostas_resumo.csv, propostas_por_quadro.csv, exemplos/ e medidas por quadro em resultados/final/. |
| 8. Análise temporal | Figuras 7–10. por_quadro.csv, mapas e registros de câmera nas pastas M1 e M2 de resultados/final/. |
| 9. ERA5 | Tabela meteorológica, Figuras 11–12, resultados/ERA5/ e resultados/final/cenario/. |
| 10. Reprodutibilidade | README, notebook, dependências, hashes e quatro checkpoints cruzados no pacote. Arquivos executados e verificação em resultados_completos/. |

### Verificação funcional

A análise livre foi executada em kernel Jupyter local com os pesos congelados, usando um PNG do quadro 240 de M2 e um MP4 vertical de 41 quadros derivado de M1 a partir de 7 s (360 × 640 px). Esses arquivos verificam leitura, inferência e exportação. Na foto, a máscara YOLO + SAM mediu 76.660 px², 760 × 326 px e 3,70% do quadro. A avaliação da generalização permanece reservada a uma nova gravação.

## Referências

Lobosco, R. Projeto de detecção e análise de pluma. Enunciado da disciplina de Modelagem Computacional, UNIFESP. Documento original no pacote.

Ultralytics. YOLO11. [Documentação do modelo](https://docs.ultralytics.com/models/yolo11/). Kirillov, A. et al. Segment Anything, 2023. [Artigo](https://arxiv.org/abs/2304.02643). Zhang, C. et al. Faster Segment Anything, 2023. [Artigo](https://arxiv.org/abs/2306.14289).

Dong, C., Loy, C. C., Tang, X. Accelerating the Super-Resolution Convolutional Neural Network, 2016. [Artigo](https://arxiv.org/abs/1608.00367). Copernicus Climate Change Service. ERA5 hourly data on single levels. [Produto](https://doi.org/10.24381/cds.adbb2d47). Open-Meteo. [Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api).
