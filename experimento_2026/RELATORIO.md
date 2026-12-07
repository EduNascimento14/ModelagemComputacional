# Detecção e análise de pluma

**Relatório técnico atualizado | Modelagem Computacional | UNIFESP**
Profa. Raquel Lobosco · São José dos Campos, SP · Experimento de 30 de novembro de 2026

## Resumo

O modelo para uso foi ajustado com os dois MOV e os pesos foram congelados. O reprocessamento percorreu 1 136 quadros, com 891 máscaras YOLO + SAM, 245 máscaras cromáticas e 0 quadros sem máscara. A análise de um PNG e de um vídeo vertical derivado foi executada no Jupyter. Os resultados do modelo final descrevem o reprocessamento do material de treino. O experimento também produziu mapas de ocupação, associação ao ERA5 e cenários simulados em vista superior. O volume físico permaneceu indeterminado nas entradas experimentais.

## 1. Papel do YOLO e dados do experimento

O YOLO11n sinaliza se existe uma candidata à classe pluma e devolve a caixa e sua confiança. Essa caixa funciona como indicação espacial para o MobileSAM, que produz a máscara binária. As medidas de forma e posição vêm da máscara. A opção para fumaça rosa tenta recuperar uma máscara pela cor quando YOLO + SAM ficam sem saída. O método efetivamente usado consta de cada linha, painel e prévia em vídeo.

| Medição | Hora local / UTC | Bússola | Câmera (latitude, longitude) | Azimute | Elevação | Câmera–fonte |
|---|---|---|---|---|---|---|
| M1 | 12h33 / 15h33 | 12h40 | −23,197500°, −45,910000° | 179° S | 564 m | 5,40 m |
| M2 | 12h38 / 15h38 | 12h39 | −23,197778°, −45,910000° | 84° L | 565 m | 6,43 m |

Os vídeos originais vieram de um iPhone 17 Pro e têm 1920 × 1080 pixels. M1 tem 669 quadros e 22,3067 s de faixa. M2 tem 467 quadros e 15,55 s. Os PTS efetivos entre o primeiro e o último quadro abrangem 22,273333 s e 15,516667 s. O QuickTime registra 12h33m19s e 12h38m22s em America/Sao_Paulo. A consulta ERA5 foi associada aos horários informados. A referência magnética ou verdadeira e o alinhamento óptico da bússola são desconhecidos. A saída de 20 mm é um dado informado da montagem. O rótulo da foto indica tamanho 20 mm.

A fumaça visível é a região rosa discernível. A franja difusa pode ser confundida com o fundo. As caixas usam o contorno discernível inclusive quando a pluma tem partes separadas. Os polígonos manuais são aproximações; fachadas, folhagem, sombra, céu e gramado sob a fumaça dificultam a separação.

## 2. Ajuste final, avaliação cruzada e uso em novas mídias

O modo de treinamento ajustou um YOLO11n final em CPU por 12 épocas, entrada 416 px, lote 8, semente 47 e AdamW com taxa inicial 0,0015. Partiu do mesmo peso YOLO11n registrado no catálogo. O treino teve 34 quadros com caixas derivadas dos polígonos manuais, 38 com caixas cromáticas aproximadas e 12 recortes de fundo. A validação diagnóstica teve 24 imagens procedurais produzidas pelo gerador existente. O checkpoint da última época foi congelado. A pasta de pesos inclui o SHA-256 e as fontes do ajuste.

A avaliação cruzada preservada ajustou um modelo para cada MOV e avaliou no outro. No limiar de confiança 0,25, ambos tiveram zero acertos nos 34 quadros positivos anotados. O AP50, que usa a ordenação inclusive das candidatas com confiança abaixo de 0,25, foi 0,418 em M1 e 0,052 em M2 nas versões originais. A comparação pareada anterior com bicúbica e FSRCNN também segue disponível no modo cruzado. Esses números descrevem os checkpoints cruzados. [Relatório e protocolo da avaliação cruzada](https://github.com/EduNascimento14/ModelagemComputacional/blob/00c38511c2268fdb2ee44ef468251db9c9a90fed/experimento_2026/RELATORIO.md)

A validação do modelo final em gravação independente permanece pendente. Os dois MOV e os quadros de referência usados nesta atualização entraram no ajuste final. As contagens e métricas abaixo servem como diagnóstico de reprocessamento. Para testar o checkpoint em outra sessão anotada, o modo de análise aceita um manifesto com procedência e PNGs binários na grade nativa orientada. Ele calcula IoU e Dice das máscaras e acertos, precisão e revocação das caixas a IoU ≥ 0,50. Uma correspondência de SHA-256 detecta mídia idêntica à de treino. A origem declarada continua necessária para identificar derivados e gravações relacionadas.

## 3. Reprocessamento e verificação dos modos

O modo de análise carregou os pesos já congelados. A inferência YOLO percorreu todos os quadros, com caixa de maior confiança acima de 0,25, entrada 416 px e NMS 0,65. O MobileSAM recebeu a caixa em recorte com margem e entrada 256 px. As imagens foram orientadas antes da redução, com lado máximo de 960 px; as medidas são expressas na grade nativa orientada. Quando habilitado, o controle rosa usa limiares fixos nas diferenças dos canais RGB e pode incluir elementos magenta do fundo.

| Medição | Quadros | YOLO + SAM | Controle rosa | Sem máscara |
| --- | --- | --- | --- | --- |
| M1 | 669 | 484 | 185 | 0 |
| M2 | 467 | 407 | 60 | 0 |

| Medição | Área mediana (px²) | Fração mediana (%) | Área máxima (px²) | Tempo do pico (s) | Passo mediano (px) | Taxa mediana (px/s) |
| --- | --- | --- | --- | --- | --- | --- |
| M1 | 23 484 | 1,13 | 60 208 | 11,77 | 1,58 | 47,3 |
| M2 | 171 160 | 8,25 | 397 816 | 8,48 | 18,65 | 559,4 |

Medianas de área e fração calculadas sobre máscaras válidas. Passo e taxa medidos somente nos pares aceitos. As métricas a seguir usam referências que entraram no treino final.

| Medição | Anotações | Acertos YOLO | Revocação | IoU SAM | IoU saída final |
| --- | --- | --- | --- | --- | --- |
| M1 | 16 | 10 | 0,625 | 0,412 | 0,655 |
| M2 | 18 | 16 | 0,889 | 0,408 | 0,447 |

Os painéis selecionam início registrado, desenvolvimento, trecho final, baixo contraste local de luminância e uma falha do fluxo YOLO + SAM quando observada. A classificação de dissipação aparente usa redução da área no trecho final com o mesmo método de máscara. Branco indica pluma na máscara binária. Preto indica fundo. A sobreposição mostra contorno, centroide e eixo principal quando existem. Os painéis abaixo são exemplos representativos; a seleção completa e os PTS estão no pacote.

![M1 | Desenvolvimento selecionado](resultados/modelo_final/M1/painel_desenvolvimento.jpg)

![M2 | Desenvolvimento selecionado](resultados/modelo_final/M2/painel_desenvolvimento.jpg)

Em M1, os centroides dos quadros observados 0 e 668 diferiram -21,0 px em x e -9,6 px em y. Essa diferença entre extremos descreve a projeção das duas máscaras nos instantes correspondentes.

Em M2, os centroides dos quadros observados 0 e 466 diferiram 287,5 px em x e 97,5 px em y. Essa diferença entre extremos descreve a projeção das duas máscaras nos instantes correspondentes.

M1 mostra uma pluma menor sobre a faixa entre árvores e gramado. M2 mostra uma expansão lateral mais larga, com corte pela borda direita e pluma sobre vegetação e gramado. A maior distância informada em M2 não impediu maior ocupação aparente. Os enquadramentos, as direções e a perspectiva diferem entre as medições.

O notebook rodou em Jupyter local em CPU com o peso final para o PNG do quadro 240 de M2 e para um MP4 vertical de 360 × 640 obtido de M1 por recorte central do trecho iniciado em 7 s. São verificações derivadas dos MOV de treino. O MP4 teve 41 quadros e manteve a proporção vertical. A extensão para avaliação anotada foi exercitada com a máscara de referência do PNG. Os dois MOV completos foram reprocessados separadamente pela mesma interface de análise.

![PNG derivado de M2 | quadro 240](resultados/modelo_final/verificacao/painel_imagem.jpg)

A imagem avulsa produziu YOLO+SAM, área aparente de 205 784 px², largura de 1 050 px e altura de 270 px. O centroide foi (1 457,9, 394,6) px e o eixo, 176,7°. A IoU de máscara frente à anotação desse quadro foi 0,330. Parte do fundo sob a fumaça entrou na máscara, e regiões difusas abaixo ficaram incompletas. O recorte vertical produziu 41 máscaras YOLO + SAM. O recorte adicional de fundo, obtido no setor superior esquerdo do PNG, produziu 1 saída sem máscara com o controle rosa desativado.

## 4. Evolução temporal e ocupação

A área é o número de pixels classificados como pluma na grade de trabalho, convertido para a área equivalente na grade nativa. Largura e altura vêm do retângulo envolvente. A fração divide a área pelo total do quadro. O centroide usa a média das coordenadas dos pixels da máscara. O eixo principal é axial e deriva dos momentos de segunda ordem. Ângulos aumentam a partir de x para a direita, com y para baixo.

O deslocamento por passo usa a diferença entre centroides consecutivos do mesmo método, com intervalo positivo de até 0,50 s. A taxa aparente é a distância euclidiana em pixels dividida por esse intervalo. A ausência de máscara e as trocas de método interrompem o cálculo. As taxas incorporam mudanças de forma, enquadramento, oclusão e emissão. O mapa de ocupação divide as contagens por pixel pelo total de quadros, inclusive os sem máscara. Os mapas usam a mesma escala de 0 a 1 e distinguem os dois métodos.

![M1 | Medidas e taxas por quadro](resultados/modelo_final/M1/evolucao.png)

![M2 | Medidas e taxas por quadro](resultados/modelo_final/M2/evolucao.png)

![M1 | Ocupação no plano da imagem](resultados/modelo_final/M1/ocupacao.png)

![M2 | Ocupação no plano da imagem](resultados/modelo_final/M2/ocupacao.png)

## 5. Volume condicional

Os resultados experimentais apresentam área em px². O volume físico ficou indeterminado porque a escala na região visível e a profundidade da pluma não foram medidas. Distância câmera–fonte e diâmetro nominal da saída são parâmetros da montagem.

A opção de volume usa V = A × s² × d × f. A é a área em px², s é a escala em m/px válida no plano observado, d é a profundidade equivalente e f é um fator de forma adimensional. A aproximação supõe escala compatível com a posição e profundidade da máscara. O programa combina os extremos positivos fornecidos para produzir mínimo, nominal e máximo. Esse intervalo é uma sensibilidade de hipóteses. Variar a escala em −10% ou +10% muda a área em −19% ou +21%. Profundidade e fator de forma atuam linearmente.

A fórmula foi conferida sinteticamente com uma máscara idealizada de 10.000 px², escala de 0,005 m/px, profundidade de 1 m e fator de forma 0,8. O nominal resultou em 0,20 m³. Os parâmetros ilustrativos do README produzem 0,085 a 0,393 m³. Esses valores são um teste da opção de cálculo.

## 6. ERA5 e cenário de dispersão em vista superior

O ERA5 de nível único foi associado às medições com os valores horários de 15h00 e 16h00 UTC. A célula atmosférica mais próxima foi a mesma nas duas consultas (−23,25°, −46,00°), em grade de 0,25°. As componentes u (leste) e v (norte) são do vento a 10 m, e a temperatura é a 2 m. A interpolação entre as horas foi feita em componentes e em temperatura. A estimativa representa a grade da reanálise. [Produto ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) · [Arquivo histórico utilizado](https://open-meteo.com/en/docs/historical-weather-api)

| Medição | u10 (m/s) | v10 (m/s) | Temperatura (°C) | Vento vem de | Vento sopra para |
|---|---|---|---|---|---|
| M1 | −0,58 | +1,60 | 27,30 | 160,0° | 340,0° |
| M2 | −0,63 | +1,67 | 27,37 | 159,3° | 339,3° |

Se a direção da bússola coincidir com o azimute verdadeiro e com o eixo da câmera, a componente à direita é +0,55 m/s em M1 e −1,73 m/s em M2. Em M2 o crescimento visível para a direita do emissor diverge dessa projeção idealizada. A proximidade ao chão, a perspectiva, a referência da bússola e a escala da grade limitam a interpretação. O ERA5 fornece contexto, com vento a 10 m sobre o terreno representativo da grade.

A visualização superior usa a solução de advecção e difusão 2D por puffs gaussianos do estudo anterior da REVAP, adaptada para vento constante interpolado por medição. A fonte foi aproximada projetando a distância câmera–fonte no azimute indicado, tratado como verdadeiro para o cenário. A emissão contínua começa no tempo zero hipotético, com 1 unidade arbitrária/s, desvio inicial de 0,50 m e passos de emissão de cerca de 0,20 s. Os cenários usam difusividades de 0,10, 0,30 e 0,80 m²/s. A variância de cada puff após tempo de advecção τ é σ₀² + 2Kτ, e seu centro é deslocado por (uτ, vτ). [Estudo anterior da REVAP](https://github.com/EduNascimento14/ModelagemComputacional/blob/main/Projeto_REVAP_SAM_ERA5.ipynb)

| Medição | Avanço advectivo (m) | σ baixa (m) | σ nominal (m) | σ alta (m) |
| --- | --- | --- | --- | --- |
| M1 | 37,80 | 2,17 | 3,69 | 5,99 |
| M2 | 27,70 | 1,83 | 3,09 | 5,01 |

O avanço é o módulo do deslocamento do centro do puff mais antigo no cenário. σ é o desvio-padrão horizontal desse puff. A integral numérica do campo reproduziu a massa unitária emitida dentro da tolerância verificada de 2%. A comparação com a imagem permanece qualitativa porque os referenciais e as grandezas são diferentes, sem calibração de pose, profundidade ou correspondência entre massa simulada e aparência óptica.

![M1 | Cenários simulados em vista superior](resultados/modelo_final/cenario/M1_cenario_superior.png)

![M2 | Cenários simulados em vista superior](resultados/modelo_final/cenario/M2_cenario_superior.png)

## 7. Conclusão e evidências

O fluxo com pesos congelados analisou os dois vídeos completos e as entradas derivadas. Obteve 891 máscaras YOLO + SAM no reprocessamento dos MOV, com separação explícita do controle cromático. A avaliação cruzada anterior documenta a transferência entre as duas gravações. O próximo teste de desempenho do modelo final depende de gravação e anotação independentes. As medidas óticas, a consulta meteorológica e os campos simulados têm métodos próprios de obtenção. A calibração física da pluma segue indisponível.

| Solicitação | Evidência entregue |
|---|---|
| Treino separado e análise de mídia nova | Notebook no mesmo endereço e `train.py`, `uso.py`, pesos e proveniência. |
| Avaliação preservada e teste independente futuro | `resultados/M1`, `resultados/M2` e manifesto opcional documentado. |
| Original, máscara e sobreposição | `paineis/`, `mascaras/`, `paineis.csv` e vídeos anotados das duas medições. |
| Medidas, trajetória e ocupação | `por_quadro.csv`, gráficos e `ocupacao.npz` por medição. |
| Volume e cenário superior | Estado de calibração por quadro, opção documentada, PNGs e tabelas simuladas. |
| Verificação e reprodução | `verificacao.json`, pacote de modelos, pacote de resultados e [README](README.md). |
