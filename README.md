# Detecção e análise de pluma de fumaça colorida

Projeto experimental de Modelagem Computacional · UNIFESP · São José dos Campos, 30 de novembro de 2026.

**[Abrir no Google Colab](https://colab.research.google.com/github/EduNascimento14/ModelagemComputacional/blob/main/experimento_2026/Projeto_Pluma_2026.ipynb) · [Relatório final em PDF](experimento_2026/Relatorio_Final.pdf) · [Resultados e figuras](experimento_2026/resultados/final/) · [Baixar o pacote completo](https://github.com/EduNascimento14/ModelagemComputacional/releases/download/submissao-pluma-2026/Pluma_Submissao_Final.zip)**

## Analisar uma foto ou um vídeo

1. Abra o Colab e selecione `MODO = 'analise'`. A instalação é feita na primeira célula de código. O modelo YOLO treinado acompanha o repositório. O notebook verifica os pesos e obtém o MobileSAM quando necessário.
2. Indique o arquivo em `ENTRADA` (por exemplo, `Path('/content/pluma.mp4')`) ou escolha uma mídia no seletor de upload. Uma imagem gera uma linha de medidas e um painel. Um vídeo gera ainda séries temporais, mapas e prévia anotada.
3. O modo padrão usa YOLO e SAM. Para fumaça rosa, `COR_ROSA = True` também executa o SAM com a caixa da região cromática. O CSV identifica a origem da máscara. Para uma nova sessão de medição, use uma pasta de saída vazia.
4. Execute as células e baixe `Pluma_Nova_Execucao.zip` pela aba Arquivos. A análise usa os pesos salvos. Treinar exige escolher explicitamente outro modo.

## Reproduzir a entrega

O pacote completo contém os MOV intactos e os documentos de campo em `dados/`, as dependências em `experimento_2026/requirements.txt`, os pesos em `assets/`, `experimento_2026/modelo/`, `pesos_cruzados/` e `pesos_revisados_cruzados/`, além das saídas completas em `resultados_completos/`. O manifesto SHA-256 cobre cada arquivo do pacote.

| Modo | Entradas e saídas |
|---|---|
| `experimento` | Selecione o ZIP completo quando solicitado. Reprocessa M1 e M2 com a opção rosa, associa o ERA5 arquivado e gera duas vistas superiores no próprio Colab. |
| `comparar` | Usa os pesos de cada divisão para testar o outro vídeo. Exporta as referências pareadas, sensibilidade das caixas e as medidas por origem da máscara em `propostas/`. |
| `cruzado` | Reproduz o controle da super-resolução com as referências fixas, pesos da primeira avaliação, bicúbica e FSRCNN ×2. |
| `treinar` | Ajusta o YOLO11n nos dois MOV com os rótulos revisados e salva os pesos e o registro na pasta do treino. Para produzir novos pesos cruzados, use `train.py --fold M1 M2` com os mesmos dados e rótulos. |

A variável `PLUMA_SAIDA` define o diretório de execução. `PLUMA_DADOS` e `PLUMA_ASSETS` indicam diretórios já extraídos. `PLUMA_PACOTE` indica o ZIP. `PLUMA_PESOS_FINAL` e `PLUMA_PROVENIENCIA` permitem trocar o checkpoint e seu registro. `PLUMA_LOTE_JSON` recebe um objeto com nomes de saída e caminhos de mídia. A opção `PLUMA_ERA5_REPROCESSAR=1` também habilita os dois cenários no modo de análise livre, desde que os MOV do experimento estejam disponíveis.

## Execução local

Extraia o ZIP em uma pasta vazia. Use Python 3.12 e FFmpeg com `ffmpeg` e `ffprobe` no PATH. No Windows, `PLUMA_FFMPEG_DIR` aceita o diretório desses executáveis. Na raiz do pacote, em um ambiente virtual ativo, execute:

```sh
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r experimento_2026/requirements.txt jupyterlab
python -m pip install --force-reinstall --no-deps opencv-contrib-python==4.11.0.86
jupyter lab experimento_2026/Projeto_Pluma_2026.ipynb
```

Para analisar uma mídia diretamente, substitua o caminho de entrada. Acrescente `--cor-rosa` apenas para o pigmento correspondente.

```sh
python experimento_2026/uso.py --entrada foto.png --pesos experimento_2026/modelo/yolo_pluma_revisado.pt --proveniencia experimento_2026/modelo/pesos.json --sam assets/mobile_sam.pt --saida saida/foto
```

## Saídas por entrada

| Arquivo ou pasta | Conteúdo |
|---|---|
| `por_quadro.csv` | Tempo por PTS, caixa, confiança, origem da máscara, área em px², dimensões e centroide em px, razão largura/altura, fração, eixo em graus, deslocamento em px e taxa em px/s. Campo vazio representa medida indisponível. |
| `mascaras/`, `paineis/`, `paineis.csv` | PNGs de máscara na grade de trabalho, exemplos original/binária/sobreposição e índice temporal. Branco indica pluma. Preto indica fundo. |
| `evolucao.png`, `centroides.png`, `video_anotado.mp4` | Geometria, trajetória no sensor e prévia sem áudio. O MP4 de visualização usa taxa constante. Os tempos originais estão no CSV. |
| `ocupacao_sobreposta.png`, `mapa.json`, `registro_camera.csv` | Ocupação sobre o quadro inicial, denominador, teste de movimento de câmera e transformação por quadro. Os NPZ guardam contagens no sensor, no registro e suporte espacial. |
| `execucao.json` | Origem e hash da entrada, pesos, parâmetros, calibração e contagem por método. |
| `avaliacao_anotada.*` | Comparação opcional com máscaras de referência independentes fornecidas para a mídia. |

`YOLO+SAM` usa a caixa do detector. `cor+SAM` usa a caixa cromática. `cromatico_rosa` identifica pixels de cor direta quando as duas propostas do SAM estão vazias. `sem_mascara` identifica ausência de saída. A opção rosa prioriza a máscara do SAM com caixa cromática quando disponível. A caixa e o estado do YOLO são registrados em todos os modos.

## Calibração e teste anotado opcionais

Para volume, passe `--calibracao arquivo.json` ou `PLUMA_CALIBRACAO`. O JSON deve conter `calibracao` e `hipotese_geometrica` como descrições, `escala_m_por_px` para a grade **nativa orientada**, `profundidade_m` e `fator_forma`. Cada número admite a tríade [mínimo, nominal, máximo]. A expressão é V = área em px² × escala² × profundidade × fator. A execução grava os três volumes em m³. A área projetada é a grandeza disponível nos MOV desta entrega.

Para avaliação externa, passe `--anotacoes manifesto.json` ou `PLUMA_ANOTACOES`. Use o formato abaixo e PNGs binários na resolução nativa orientada. O quadro zero representa a foto avulsa ou o primeiro quadro do vídeo.

```json
{"origem":"Identificador da sessão e do anotador","independente_declarado":true,"quadros":[{"quadro":0,"mascara":"referencias/0000.png"}]}
```

Declare independência somente para uma sessão reservada do treino e da seleção de parâmetros. A verificação funcional publicada usa um PNG extraído de M2 e um trecho vertical de M1.

## Arquivos para consulta

O [índice de resultados](experimento_2026/resultados/final/README.md) reúne mapas, séries, painéis, meteorologia e tabelas. O [relatório acadêmico](experimento_2026/Relatorio_Final.pdf) apresenta a interpretação, as hipóteses físicas e a correspondência entre as dez seções do enunciado e as evidências.
