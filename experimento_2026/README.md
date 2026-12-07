# Detecção e análise de pluma

Projeto de Modelagem Computacional da UNIFESP. O notebook que já estava em uso continua no [mesmo endereço do Colab](https://colab.research.google.com/github/EduNascimento14/ModelagemComputacional/blob/main/experimento_2026/Projeto_Pluma_2026.ipynb). Consulte o [relatório técnico](RELATORIO.md) e os [resultados resumidos do modelo final](resultados/modelo_final/).

## Começar no Colab

1. Abra o notebook e deixe `MODO = 'analise'`. Selecione GPU quando disponível.
2. Envie `Pluma_Atualizada_Modelos.zip` quando for solicitado. Se já extraiu o pacote no ambiente, indique `PLUMA_ASSETS` e `PLUMA_PESOS_FINAL`. O notebook verifica o SHA-256 dos pesos iniciais e o peso final acompanhado de proveniência.
3. Envie uma imagem ou vídeo ou ajuste `ENTRADA` para um caminho local do Colab, como `Path('/content/meu_video.mp4')`. O notebook também aceita caminhos de um Drive previamente montado. Análises de fumaça rosa podem ativar `COR_ROSA = True`. Na interface de upload padrão, envie um arquivo de mídia por vez.
4. Execute as células e baixe `Pluma_Nova_Execucao.zip` pela aba Arquivos. O modo `analise` carrega os pesos; cada nova mídia passa apenas pela inferência e pela exportação.

`MODO = 'treinar'` usa os dois MOV originais de `Pluma_Entradas.zip` para ajustar o modelo final. Ele grava um novo checkpoint em `treino_final_*/pesos/`. Depois do treino, indique o caminho desse checkpoint no modo `analise`. `MODO = 'cruzado'` usa os dois pesos cruzados incluídos no pacote. Os [resultados de M1](resultados/M1/metricas.csv) e [M2](resultados/M2/metricas.csv) da avaliação cruzada permanecem disponíveis.

## Execução local

Extraia o pacote de modelos e use Python 3.12. Instale o FFmpeg e deixe `ffmpeg` e `ffprobe` no PATH ou aponte `PLUMA_FFMPEG_DIR` para a pasta dos executáveis. Em um ambiente virtual:

```sh
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r experimento_2026/requirements.txt jupyterlab
python -m pip install --force-reinstall --no-deps opencv-contrib-python==4.11.0.86
jupyter lab
```

Abra `experimento_2026/Projeto_Pluma_2026.ipynb`, configure a entrada e execute. A última instalação garante o módulo `cv2.dnn_superres` usado pela avaliação cruzada. O notebook preserva o par PyTorch/torchvision do Colab e seleciona GPU quando o PyTorch detecta CUDA.

O mesmo analisador pode ser chamado pela linha de comando, a partir da raiz do pacote:

```sh
python experimento_2026/uso.py --entrada minha_imagem.png --pesos pesos/yolo_pluma_final.pt --proveniencia pesos/pesos.json --sam assets/mobile_sam.pt --saida minhas_saidas/imagem
python experimento_2026/uso.py --entrada meu_video.mov --pesos pesos/yolo_pluma_final.pt --proveniencia pesos/pesos.json --sam assets/mobile_sam.pt --saida minhas_saidas/video --cor-rosa
python experimento_2026/train.py --data dados --assets assets --out meus_treinos/ajuste_01 --fold final
```

Use uma pasta de saída distinta por entrada ou versão. `--device 0` seleciona GPU CUDA quando disponível. `--confianca`, `--max-lado` e `--sam-lado` permitem mudar o limiar e as resoluções de trabalho. Para automatizar o notebook, também estão disponíveis `PLUMA_ENTRADA`, `PLUMA_MODO`, `PLUMA_PESOS_FINAL`, `PLUMA_PROVENIENCIA`, `PLUMA_DADOS`, `PLUMA_SAIDA`, `PLUMA_COR_ROSA` e `PLUMA_DEVICE`. Um lote pode ser fornecido como JSON em `PLUMA_LOTE_JSON`, com identificadores de pastas como chaves e caminhos de mídia como valores.

## Saídas

| Arquivo | Conteúdo |
|---|---|
| `por_quadro.csv` | Tempo, método da máscara, estado YOLO + SAM, confiança e caixa do YOLO, geometria, deslocamento e estado do volume. Imagem avulsa tem uma linha. |
| `mascaras/` | PNGs na grade de trabalho. Branco é pluma, preto é fundo. Preto integral indica ausência de máscara válida quando `metodo_mascara=sem_mascara`. |
| `paineis/` e `paineis.csv` | Original orientado, máscara e sobreposição. Incluem quadro, tempo, método, estado e regra de seleção. |
| `evolucao.png` e `centroides.png` | Séries de vídeo, trajetória de centroides e intervalos sem saída YOLO + SAM. As taxas usam PTS e passos entre máscaras consecutivas do mesmo método. |
| `ocupacao.png` e `ocupacao.npz` | Frequência por pixel na grade de trabalho, consolidada e separada por método. O denominador é o total de quadros, inclusive os sem máscara. |
| `video_anotado.mp4` | Prévia sem áudio em taxa constante, com o método exibido. Use o CSV para os tempos reais. |
| `execucao.json` | Proveniência, hashes, versões, escala da grade, parâmetros de inferência e contagem por método. |
| `avaliacao_anotada.csv` e `avaliacao_anotada.json` | Avaliação opcional de uma entrada anotada. Caixas a IoU ≥ 0,50 e métricas de máscara para SAM e saída final. |

A jornada normal de inferência usa a caixa de maior confiança do YOLO11n a partir de 0,25 e o MobileSAM guiado por essa caixa. Se habilitado, o controle rosa atua somente quando esse caminho fica sem máscara e aplica diferenças fixas entre os canais de cor. A saída marca `YOLO+SAM`, `cromatico_rosa` ou `sem_mascara`. O controle rosa é sensível a objetos de cor semelhante. O eixo principal é axial no intervalo de 0 a 180 graus, com x para a direita e y para baixo. Os pixels reportados correspondem à grade nativa depois da orientação da mídia. As áreas são estimativas da máscara da grade de trabalho remapeada para a grade nativa.

## Teste anotado

Use PNGs binários de mesma largura e altura da mídia orientada. Numere os quadros a partir de zero. Uma imagem avulsa usa quadro 0. Um PNG totalmente preto representa um quadro anotado sem pluma. Exemplo de manifesto:

```json
{
  "origem": "Identificador da gravação, sessão e protocolo de anotação",
  "independente_declarado": false,
  "quadros": [{"quadro": 0, "mascara": "m001.png"}]
}
```

Passe `--anotacoes manifesto.json` ou configure `PLUMA_ANOTACOES`. Em lote, use `PLUMA_ANOTACOES_JSON` com um caminho por entrada. Declare independência somente quando a gravação, a sessão e as anotações estiverem reservadas e sem sobreposição com o treino. A verificação por SHA-256 detecta cópias idênticas. Recortes e quadros extraídos precisam ser identificados pela procedência. A versão entregue ainda carece de uma gravação independente para avaliar o modelo final.

## Volume condicional

Sem calibração física, o CSV informa `indeterminado_sem_calibracao` e mantém a área em px². Use `--calibracao arquivo.json` ou `PLUMA_CALIBRACAO` somente quando uma escala válida da região segmentada e uma hipótese de profundidade estiverem disponíveis. Modelo de arquivo ilustrativo, com valores fictícios:

```json
{
  "calibracao": "Explique como a escala foi medida no plano de interesse",
  "hipotese_geometrica": "Explique a profundidade suposta e o fator de forma",
  "escala_m_por_px": [0.0045, 0.0050, 0.0055],
  "profundidade_m": [0.7, 1.0, 1.3],
  "fator_forma": [0.6, 0.8, 1.0]
}
```

As tríades indicam mínimo, nominal e máximo. Um valor isolado mantém o parâmetro fixo. Calcula-se `V = A_px × escala² × profundidade × fator de forma`. A faixa combina os extremos dos parâmetros e representa sensibilidade às hipóteses, sem interpretação probabilística. A escala atua ao quadrado e profundidade e fator de forma atuam linearmente. O diâmetro de 20 mm da saída e a distância câmera–fonte caracterizam a montagem e são insuficientes para medir a profundidade da pluma.

## Meteorologia e vista superior

Para refazer o ERA5 e os cenários dos dois MOV, ative `PLUMA_ERA5_REPROCESSAR=1` e informe a pasta de originais. A consulta usa o [ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) via Open-Meteo ou a resposta arquivada. `weather.py` também recebe um NetCDF do CDS e exporta u, v e temperatura. `cenario.py` aceita `--fontes` com JSON de lat/lon e origem por medição, além das opções de emissão, difusão e passo temporal. Os mapas de cima são cenários simulados. As frequências em pixels e a simulação em metros usam grades diferentes e carecem de calibração para uma comparação quantitativa.

## Pacotes da entrega

- `Pluma_Atualizada_Modelos.zip` contém código, notebook, pesos finais e cruzados, pesos de partida e registros de treino.
- `Pluma_Atualizada_Resultados.zip` contém reanálises, painéis, máscaras, vídeos, gráficos, entradas derivadas de verificação, tabelas ERA5, cenários e relatório em PDF.
- `Pluma_Entradas.zip` contém os MOV originais, as fotos de referência e o enunciado, acompanhados de SHA-256.
