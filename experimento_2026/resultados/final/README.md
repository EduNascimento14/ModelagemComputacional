# Resultados do experimento

[Relatório final](../../Relatorio_Final.pdf) · [Notebook](../../Projeto_Pluma_2026.ipynb) · [Pacote com entradas, pesos, máscaras e vídeos](https://github.com/EduNascimento14/ModelagemComputacional/releases/download/submissao-pluma-2026/Pluma_Submissao_Final.zip)

| Resultado | Medição 1 | Medição 2 |
|---|---|---|
| Medidas e identificação do método por quadro | [CSV de M1](M1/por_quadro.csv) | [CSV de M2](M2/por_quadro.csv) |
| Ocupação sobre a cena | [Mapa de M1](M1/ocupacao_sobreposta.png) | [Mapa de M2](M2/ocupacao_sobreposta.png) |
| Movimento da câmera e regra de registro | [M1](M1/mapa.json) | [M2](M2/mapa.json) |
| Séries temporais | [M1](M1/evolucao.png) | [M2](M2/evolucao.png) |
| Painéis do reprocessamento completo | [Exemplos de M1](M1/paineis/) | [Exemplos de M2](M2/paineis/) |
| Painéis do teste cruzado | [M1](exemplos/M1/) | [M2](exemplos/M2/) |
| Cenário simulado em vista superior | [M1](cenario/M1_evolucao_superior.png) | [M2](cenario/M2_evolucao_superior.png) |

A [comparação das propostas](propostas_resumo.csv) inclui cobertura, IoU, Dice e alarmes nos recortes de fundo. Consulte também a [avaliação por referência](propostas_por_quadro.csv), os [estratos de contraste](contraste.csv), a [comparação pareada de super-resolução](sr_resumo.csv), as [caixas operacionais](detector_operacional.csv) e as [medidas resumidas](series_resumo.json).

Os identificadores `yolo_conf_margem` descrevem a confiança mínima e a expansão em cada lado da caixa. `cor_SAM` e `manual_SAM` indicam a origem da caixa. `cor_direta` é o controle sem SAM. `rosa_yolo_*` seleciona uma das máscaras pela concordância com o pigmento. `prioridade_cor_yolo_*` aplica a prioridade cromática usada na análise das duas medições. Nos recortes negativos, o diagnóstico manual recebe uma referência vazia.

A pasta [entrada livre](entrada_livre/) reúne a foto e o clipe derivados para verificar a execução sem treino. A [resposta do ERA5 e sua associação temporal](../ERA5/) e as [auditorias das caixas de treinamento](../revisao/rotulos/) completam a documentação. As máscaras PNG de todos os quadros, os campos simulados e as prévias MP4 estão no pacote completo.
