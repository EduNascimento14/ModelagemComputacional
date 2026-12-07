# Revisão da detecção e segmentação de pluma

**Relatório técnico | Modelagem Computacional | UNIFESP**
Profa. Raquel Lobosco · Medições de 30 de novembro de 2026, São José dos Campos, SP

## Resumo

Revisaram-se 77 quadros de treino e conservaram-se 77 recortes negativos, com dois ajustes YOLO11n cruzados. A troca isolada de rótulos em 416 mudou o mAP50–95 médio entre vídeos de 0,057 para 0,026. Os acertos operacionais em 0,25 foram 0 com os pesos anteriores e 0 com a revisão. O perfil exploratório produziu 4 acertos de caixa única nos 34 positivos, com 3 falsos positivos de caixa única e 0 alertas nos seis recortes de controle. A avaliação independente do modelo ajustado em ambos os vídeos permanece pendente.

## 1. Pergunta e protocolo

A entrega anterior teve zero acertos em 34 quadros positivos anotados no limiar de confiança 0,25. Esta revisão mediu três fatores distintos: alteração das caixas de treino, mudança de escala e contexto em inferência e alteração do limiar. O detector localiza uma região candidata. O SAM classifica os pixels guiado pela caixa. A qualidade das máscaras depende tanto de uma caixa útil quanto da capacidade do segmentador de separar fumaça translúcida do fundo.

Foi mantida a avaliação cruzada por sequência. O modelo que testa M1 foi treinado em M2, e o modelo que testa M2 foi treinado em M1. Em cada divisão, o outro vídeo ficou fora do treino. O teste usou as referências anteriores, com 16 quadros positivos e 3 recortes negativos em M1, e 18 positivos e 3 recortes negativos em M2. Os recortes são controles derivados dos vídeos e não estimam a taxa de falsos alarmes em gravações independentes. Não havia uma terceira sequência real para calibrar hiperparâmetros. Uma validação procedural de 24 imagens, separada dos MOV, foi mantida como diagnóstico e difere visualmente da captura real. A leitura dos limiares no cruzado é exploratória.

## 2. Revisão das caixas de treino

Mantiveram-se os quadros a cada 15 imagens e os recortes negativos da versão anterior. Em M1, o negativo é a faixa superior do quadro de treino; em M2, os 35% da esquerda. Para quadros já anotados no vídeo de treino, a caixa foi obtida dos extremos do polígono. Nos demais, a revisão visual registrou os extremos da fumaça discernível, incluindo lóbulos e franjas distinguíveis, e limitou caixas cortadas à borda visível do quadro. Compararam-se as caixas cromáticas antigas e a imagem. As referências do vídeo de teste permaneceram iguais. As caixas revisadas codificam a incerteza da borda pela inspeção visual, sem uma segunda anotação independente.

| Treino | Quadros | Recortes | IoU mediana | IoU < 0,80 | Largura mediana | Borda direita |
| --- | --- | --- | --- | --- | --- | --- |
| M1 | 45 | 45 | 0,810 | 21 | 338 px | 0 |
| M2 | 32 | 32 | 0,870 | 11 | 1 018 px | 24 |

A IoU da auditoria compara a caixa antiga à revista no mesmo quadro, sem tratar uma como verdade exata. A largura mediana observada nos rótulos revisados de M2 foi cerca de três vezes a de M1. Em M2, 24 das 32 caixas chegaram à borda direita. A distribuição de tamanho e posição diferiu entre as duas tomadas.

![M1 | Caixa anterior em ciano, caixa revisada em laranja](resultados/revisao/rotulos/M1_revisao_caixas.jpg)

![M2 | Caixa anterior em ciano, caixa revisada em laranja](resultados/revisao/rotulos/M2_revisao_caixas.jpg)

## 3. Detecção cruzada antes e depois

A ablação treinou dois YOLO11n revisados por 12 épocas, entrada 416, lote 8, semente 47, AdamW e os mesmos aumentos da versão anterior. Usou-se o último checkpoint. O comparativo também avaliou os mesmos checkpoints em 512 e 640 apenas na inferência, além de um recorte fixo amplificado em 416. O recorte foi igual para os dois vídeos e conservou as caixas anotadas. Ele altera escala e contexto da imagem, sem isolar posição da câmera, orientação e fundo. Em todos os casos mantiveram-se NMS 0,65 e até 20 candidatas por imagem, com escore mínimo 0,001 para calcular AP.

Para precisão e revocação, um acerto exige IoU de caixa ≥ 0,50. Caixas duplicadas ou mal localizadas contam como falsos positivos. AP50 e mAP50–95 usam a ordenação completa das candidatas, sem o corte operacional da tabela. O modo de uso envia ao SAM apenas a caixa de maior confiança. Os resultados desse critério de caixa única aparecem em colunas separadas no CSV de sensibilidade.

| Teste | Versão, lado e limiar | TP | FP | Precisão | Revocação | AP50 | mAP50–95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | Anterior · 416 · 0,25 | 0 | 0 | n/d | 0,000 | 0,418 | 0,098 |
| M1 | Revisado · 416 · 0,25 | 0 | 0 | n/d | 0,000 | 0,181 | 0,041 |
| M1 | Revisado · 512 · 0,075 | 3 | 2 | 0,600 | 0,188 | 0,391 | 0,102 |
| M2 | Anterior · 416 · 0,25 | 0 | 0 | n/d | 0,000 | 0,052 | 0,016 |
| M2 | Revisado · 416 · 0,25 | 0 | 1 | 0,000 | 0,000 | 0,024 | 0,012 |
| M2 | Revisado · 512 · 0,075 | 1 | 3 | 0,250 | 0,056 | 0,028 | 0,011 |

n/d indica precisão indefinida em ausência de caixa acima do limiar. TP e FP contam caixas. Diversas caixas podem ser devolvidas no mesmo quadro.

**mAP50–95 por configuração de entrada.**

| Teste | Versão | 416 | 512 | 640 | Zoom 416 |
| --- | --- | --- | --- | --- | --- |
| M1 | anterior | 0,098 | 0,207 | 0,123 | 0,161 |
| M1 | revisado | 0,041 | 0,102 | 0,036 | 0,125 |
| M2 | anterior | 0,016 | 0,004 | 0,003 | 0,001 |
| M2 | revisado | 0,012 | 0,011 | 0,002 | 0,004 |

**Critério de uso com apenas a caixa de maior confiança.**

| Teste | Versão | Lado | Limiar | TP top | FP top | Alertas de fundo |
| --- | --- | --- | --- | --- | --- | --- |
| M1 | anterior | 416 | 0,005 | 7 | 11 | 2 |
| M1 | anterior | 416 | 0,075 | 0 | 0 | 0 |
| M1 | revisado | 416 | 0,075 | 0 | 0 | 0 |
| M1 | anterior | 512 | 0,075 | 0 | 0 | 0 |
| M1 | revisado | 512 | 0,075 | 3 | 1 | 0 |
| M2 | anterior | 416 | 0,005 | 2 | 15 | 0 |
| M2 | anterior | 416 | 0,075 | 1 | 2 | 0 |
| M2 | revisado | 416 | 0,075 | 1 | 4 | 0 |
| M2 | anterior | 512 | 0,075 | 0 | 8 | 0 |
| M2 | revisado | 512 | 0,075 | 1 | 2 | 0 |

Em M1, a troca de rótulos em 416 mudou o mAP50–95 de 0,098 para 0,041. Com os pesos antigos, 11 dos 16 positivos tinham ao menos uma candidata com IoU ≥ 0,50 desde o escore 0,001. Esse total inclui caixas que o modo de uso descartaria por confiança baixa ou por posição no ranking.

Em M2, a troca de rótulos em 416 mudou o mAP50–95 de 0,016 para 0,012. Com os pesos antigos, 5 dos 18 positivos tinham ao menos uma candidata com IoU ≥ 0,50 desde o escore 0,001. Esse total inclui caixas que o modo de uso descartaria por confiança baixa ou por posição no ranking.

O limiar de 0,25 explica por que a execução antiga não devolveu acertos operacionais apesar de haver caixas úteis no ranking. Baixar o limiar recupera parte dessas caixas e também aceita predições deslocadas e alertas nos controles. O número de positivos sem candidata localizada mostra que o problema de localização continua em parte da amostra, sobretudo em M2. Os efeitos diferentes de resolução e recorte em M1 e M2 são compatíveis com sensibilidade a escala e contexto. Os dois enquadramentos também diferem em fundo, projeção e contraste; o desenho atual não separa essas causas no mundo real.

Em 640 e 0,10, o anterior chegou a 5 acertos de caixa única com 5 falsos positivos, e o revisado a 5 com 4. A escolha de 512 priorizou o mAP médio dos pesos revisados, que avalia a ordenação das caixas em vários cortes e IoUs. O resultado de um único limiar pode favorecer outra resolução.

Na validação procedural dos pesos revisados, os acertos de caixa única foram treino da outra sequência para M1 em 0,075: 0/18, treino da outra sequência para M1 em 0,250: 0/18, treino da outra sequência para M2 em 0,075: 0/18, treino da outra sequência para M2 em 0,250: 0/18. A diferença entre os fundos procedurais e os MOV limita a calibração para uso experimental. O ponto de operação foi escolhido exploratoriamente no conjunto cruzado.

![Sensibilidade nas referências cruzadas em resolução 416](resultados/revisao/sensibilidade_limiar.png)

## 4. Segmentação e contribuição cromática

O primeiro comparativo usou MobileSAM 512 com a mesma margem em torno das caixas anteriores e revisadas. Depois, mantendo a caixa do YOLO revisado, comparou-se MobileSAM 256 e 512, com ou sem um ponto positivo na região rosa dentro da caixa. A dica usa o ponto mais interno do componente cromático medido pela transformada de distância. O comparativo também inclui a máscara cromática sozinha e o SAM com a caixa da referência como diagnóstico de prompt. Esses diagnósticos têm finalidade diferente do detector em uso.

IoU e Dice foram calculados nos quadros positivos. Uma ausência de máscara recebe zero. A coluna de IoU condicional inclui somente quadros com saída. O controle cromático sozinho tem sua própria linha e sua própria máscara. Em uso, a alternativa cromática pode ser habilitada para lacunas do fluxo YOLO + SAM. O campo `prompt_sam` identifica caixa simples e caixa com ponto rosa.

| Teste | Método | Máscaras | IoU | Dice | IoU condicional |
| --- | --- | --- | --- | --- | --- |
| M1 | Anterior 0,25 | 0/16 | 0,000 | 0,000 | n/d |
| M1 | Revisado 0,25 | 0/16 | 0,000 | 0,000 | n/d |
| M1 | Anterior no limiar escolhido | 0/16 | 0,000 | 0,000 | n/d |
| M1 | Revisado, caixa 512 | 4/16 | 0,142 | 0,180 | 0,569 |
| M1 | Revisado, caixa 256 | 4/16 | 0,154 | 0,189 | 0,616 |
| M1 | Revisado, caixa + ponto 512 | 4/16 | 0,152 | 0,189 | 0,608 |
| M1 | Revisado, caixa + ponto 256 | 4/16 | 0,165 | 0,199 | 0,660 |
| M1 | Controle cromático | 16/16 | 0,684 | 0,807 | 0,684 |
| M1 | SAM com caixa de referência | 16/16 | 0,653 | 0,787 | 0,653 |
| M2 | Anterior 0,25 | 0/18 | 0,000 | 0,000 | n/d |
| M2 | Revisado 0,25 | 1/18 | 0,015 | 0,024 | 0,274 |
| M2 | Anterior no limiar escolhido | 3/18 | 0,045 | 0,069 | 0,272 |
| M2 | Revisado, caixa 512 | 3/18 | 0,052 | 0,073 | 0,310 |
| M2 | Revisado, caixa 256 | 3/18 | 0,057 | 0,078 | 0,339 |
| M2 | Revisado, caixa + ponto 512 | 3/18 | 0,048 | 0,068 | 0,287 |
| M2 | Revisado, caixa + ponto 256 | 3/18 | 0,059 | 0,081 | 0,353 |
| M2 | Controle cromático | 18/18 | 0,436 | 0,579 | 0,436 |
| M2 | SAM com caixa de referência | 18/18 | 0,552 | 0,702 | 0,552 |
| M1 | Anterior no lado e limiar escolhidos | 0/16 | 0,000 | 0,000 | n/d |
| M1 | Revisado 416 no limiar escolhido | 0/16 | 0,000 | 0,000 | n/d |
| M2 | Anterior no lado e limiar escolhidos | 8/18 | 0,069 | 0,116 | 0,155 |
| M2 | Revisado 416 no limiar escolhido | 5/18 | 0,098 | 0,141 | 0,351 |

A regra de escolha selecionou Revisado, caixa 256. A comparação do ponto cromático foi feita com a mesma caixa prevista. O controle cromático reflete este pigmento rosa e também pode incluir objetos de cor semelhante. O teste com caixas de referência serve para distinguir problemas do detector e do recorte de dificuldades de segmentar a fumaça.

O controle cromático atingiu IoU média de 0,684 em M1 e 0,436 em M2. O SAM com caixa de referência atingiu 0,653 e 0,552, respectivamente. O distanciamento dessas linhas em relação ao fluxo com caixas previstas mostra o peso dos quadros sem caixa útil. Em 256, o ganho médio do ponto cromático sobre a caixa simples ficou abaixo da regra de adoção.

![M1, quadro 330 | acerto](resultados/revisao/M1/acerto_0330.jpg)

![M2, quadro 240 | caixa mal localizada](resultados/revisao/M2/mal_localizada_0240.jpg)

![M2, quadro 0 | pluma sem caixa aceita](resultados/revisao/M2/pluma_perdida_0000.jpg)

Os painéis usam contorno verde como referência e sobreposição amarela para a máscara. A galeria completa inclui as candidatas antigas bem localizadas abaixo de 0,25 e as falhas de localização e de confiança encontradas na revisão. Em M2, o quadro 240 teve confiança 0,124 e IoU 0,118. O acerto no quadro 15 teve confiança 0,087 e IoU 0,731. A ordem de confiança e a qualidade de localização divergiram nesses exemplos.

## 5. Modelo para novas mídias e verificação

Depois da comparação cruzada, ajustou-se um modelo final nos dois vídeos com caixas revisadas. A avaliação independente desse checkpoint fica pendente até a obtenção de uma nova gravação anotada. O perfil entregue foi escolhido por uma regra exploratória, usando resolução e limiar da comparação e critérios de ganho de IoU para o SAM. Os parâmetros e SHA-256 estão junto dos pesos. O modo `analise` carrega o checkpoint e aceita uma nova imagem ou vídeo local ou enviado pelo Colab sem repetir o treino.

Perfil entregue com YOLO 512, confiança 0,075, SAM 256 e caixa sem ponto adicional. O aumento de resolução exige ganho mínimo de 0,020 no mAP médio, com perda individual máxima de 0,020. O limiar usa o melhor F1 com caixa única, precisão de pelo menos 0,50 e até um alerta em seis recortes de fundo. Sem candidato dentro desses limites, mantém-se 0,25. A seleção da máscara favorece 256 e caixa simples quando ficam perto da melhor IoU média e exige ganho para habilitar um ponto rosa. Essa escolha deve ser testada em gravação independente.

| Entrada | Quadros | YOLO + SAM | Somente cor | Sem máscara |
| --- | --- | --- | --- | --- |
| M1 | 669 | 669 | 0 | 0 |
| M2 | 467 | 459 | 8 | 0 |
| imagem_M2 | 1 | 1 | 0 | 0 |
| video_retrato_M1 | 41 | 41 | 0 | 0 |

Os 669 e 467 quadros originais foram reprocessados. O notebook executou o modo de análise com o PNG do quadro 240 de M2 e com um recorte de 41 quadros de M1 em 360 × 640. Os quatro fluxos leram o mesmo SHA-256 do peso final. Foram conferidos os contadores, as máscaras binárias, as medidas e as prévias.

![Imagem avulsa de teste | original, máscara e sobreposição](resultados/revisao/uso/imagem_M2/painel.jpg)

Os arquivos de uso incluem máscara binária, painel, área em pixels quadrados, largura, altura, razão, fração, centroide e eixo. Nos vídeos, incluem gráficos de medidas e deslocamento, mapas de ocupação, estados de ausência de caixa ou máscara e uma prévia anotada. A imagem avulsa e o clipe vertical de verificação foram derivados do material de ajuste e exercitam as entradas e a exportação, sem medir generalização. O manifesto anotado do notebook permite avaliar uma gravação reservada quando estiver disponível.

A associação ao ERA5, as opções físicas condicionais e os cenários de vista superior continuam no notebook. A revisão atual usa apenas medidas aparentes nos vídeos. [Relatório anterior com detalhes do ERA5 e da simulação](https://github.com/EduNascimento14/ModelagemComputacional/blob/4a563b62a81e2920ff7c504dedf6530164e4ae6b/experimento_2026/RELATORIO.md)

## 6. Conclusão e arquivos

O comparativo isolado dos rótulos em 416 variou -0,031 no mAP50–95 médio e 0 acerto(s) no corte original de 0,25. A IoU média de máscara, com igual peso por vídeo, foi 0,000 no fluxo anterior a 0,25 e 0,105 no perfil revisado exploratório. As diferenças entre enquadramentos e o desempenho nos recortes negativos evidenciam limites da calibração com duas sequências. A área aparente continua mensurável via máscaras, com procedência explícita de cada método. O modelo para novas mídias e a nova rotina de avaliação aguardam um vídeo anotado independente.

| Evidência | Local |
|---|---|
| Correções de rótulos e auditoria | `caixas_treino_revisadas.json` e `resultados/revisao/rotulos/` |
| Cruzado antes e depois | `detector.csv`, `limiares.csv` e `diagnostico_caixas.csv` |
| Comparação de máscaras | `mascaras_por_quadro.csv`, `mascaras_resumo.csv` e painéis `M1/` e `M2/` |
| Configuração do modelo final | `perfil_inferencia.json`, parâmetros, hashes e registros dos treinos |
| Verificação de imagem e vídeo | `verificacao.json`, resultados e mídia derivada nos pacotes |
| Reprodução | Notebook no mesmo endereço, `README.md`, pacote de modelos e pacote de resultados |
