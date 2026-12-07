# Experimento de detecção e análise de pluma

Modelagem Computacional, Profa. Raquel Lobosco, UNIFESP. Experimento realizado em São José dos Campos em 30/11/2026.

- [Abrir o notebook no Colab](https://colab.research.google.com/github/EduNascimento14/ModelagemComputacional/blob/main/experimento_2026/Projeto_Pluma_2026.ipynb)
- [Relatório técnico e conferência do enunciado](RELATORIO.md)
- [Anotações de referência](referencia.json)
- [Resultados resumidos](resultados/)

O notebook que já havia sido compartilhado continua no [mesmo endereço](https://colab.research.google.com/github/EduNascimento14/ModelagemComputacional/blob/main/Projeto_REVAP_SAM_ERA5.ipynb). Ele aponta para este experimento e mantém o estudo anterior da REVAP.

## Entradas

| Pacote | Conteúdo |
|---|---|
| `Pluma_Entradas.zip` | Dois MOV originais, capturas JPEG da bússola, foto JPEG do bastão, PDF do enunciado e SHA-256. |
| `Pluma_Projeto_Resultados.zip` | Notebook, código, configuração, relatório, pesos iniciais e ajustados, resultados completos e resposta ERA5 arquivada. |

Os ZIPs acompanham a entrega do projeto. Os vídeos, quadros experimentais e pesos ajustados ficam no material baixável. As tabelas e curvas resumidas também estão neste repositório.

## Colab

1. Abra o notebook pelo link acima e selecione uma GPU, quando disponível.
2. Envie `Pluma_Entradas.zip` quando a célula de entradas solicitar. Se já estiver usando o Drive, monte-o e aponte `PLUMA_DADOS` para a pasta que contém os dois MOV. A célula extrai o ZIP em `dados/` sem modificar o arquivo de origem.
3. Execute as células em ordem. A primeira instala as bibliotecas preservando o par PyTorch/torchvision do Colab. Os pesos iniciais são verificados por SHA-256 depois do download.
4. Para reaproveitar o treino, extraia do pacote `pesos_executados/` para o diretório de execução ou configure `PLUMA_PESOS`. Para refazer os dois ajustes, use `PLUMA_REFAZER_TREINO=1`. Em CPU, o treino e a inferência podem levar vários minutos.
5. Baixe `Pluma_Resultados_Reproduzidos.zip` na aba Arquivos do Colab.

## Execução local

Use Python 3.12 e FFmpeg com os comandos `ffmpeg` e `ffprobe` no PATH. No Windows, também é possível definir `PLUMA_FFMPEG_DIR` com a pasta que contém os dois executáveis. A execução de referência usou FFmpeg 9.1. Extraia `Pluma_Projeto_Resultados.zip` e coloque `Pluma_Entradas.zip` ao lado do notebook. Em um ambiente virtual ativado, instale primeiro o par PyTorch/torchvision. Para a configuração CPU testada no Windows:

```sh
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt jupyterlab
python -m pip install --force-reinstall --no-deps opencv-contrib-python==4.11.0.86
jupyter lab
```

Abra `Projeto_Pluma_2026.ipynb` e execute as células. A última reinstalação garante a presença de `cv2.dnn_superres`, pois os pacotes OpenCV compartilham o módulo `cv2`. Os scripts aceitam `--device 0` em um ambiente CUDA funcional. Para execução via linha de comando, com o ZIP de entradas extraído em `dados/` e os pesos iniciais em `assets/`:

```sh
python train.py --data dados --assets assets --out saida_pluma/treino --device cpu
python weather.py --out saida_pluma/ERA5 --meta saida_pluma/treino --raw resultados/ERA5/era5_open_meteo.json
python analyze.py --data dados --assets assets --out saida_pluma/analise --meta saida_pluma/treino --weights saida_pluma/treino/treinos --device cpu
```

O notebook realiza a preparação de metadados separadamente e pode reaproveitar os pesos. Use `--seq M1` ou `--seq M2` em `analyze.py` para reproduzir uma medição. As variáveis de ambiente aceitas no notebook incluem `PLUMA_PROJETO`, `PLUMA_DADOS`, `PLUMA_SAIDA`, `PLUMA_ASSETS`, `PLUMA_PESOS`, `PLUMA_DEVICE` e `PLUMA_ERA5_JSON`.

## Organização das saídas

| Caminho | Evidência |
|---|---|
| `metadados/` | Inventário dos MOV, FFprobe bruto e PTS por quadro. |
| `treinos/treino_M[12]/` | Parâmetros Ultralytics, resultados de ajuste e SHA-256 dos checkpoints. |
| `manifesto_treino_M[12].csv` e `divisao_M[12].json` | Procedência, quadros, rótulos fracos, negativos e divisão. |
| `analise/M[12]/por_quadro.csv` | Timestamps, caixa, estados e descritores. Prefixo `sam_` para MobileSAM e `cor_` para o controle de cor. |
| `analise/M[12]/predicoes.csv` | Caixas após NMS, inclusive escores baixos usados para AP. |
| `analise/M[12]/metricas.csv` e `comparacao_referencia.csv` | Precisão, revocação, AP, métricas de máscara e comparação pareada. |
| `analise/M[12]/exemplos/` e `mascaras/` | Referências, controles negativos, variantes com os mesmos índices, ampliações e diagnósticos SAM. PNGs binários na grade 960 × 540. |
| `analise/M[12]/*.png` e `video_anotado.mp4` | Gráficos e prévia visual em 30 quadros/s, sem áudio. A legenda identifica o método da máscara exibida. |
| `ERA5/` | Resposta da API sem credencial, consulta CDS preparada e associação horária, por medição e por quadro. |

Os números de quadro começam em 0. O CSV temporal usa o primeiro PTS como origem e mantém os tempos reais do decodificador. Caixas e medidas nos CSVs estão na grade equivalente a 1920 × 1080, com x para a direita e y para baixo. O eixo principal está em graus no intervalo [0,180), em relação ao eixo x, e só é preenchido acima do limiar de anisotropia. Campos vazios correspondem a ausência de medida. A posição da câmera vem da bússola, enquanto o UTC estimado de cada quadro usa a data QuickTime de captura ancorada no primeiro PTS.

A entrada meteorológica pública pode ser atualizada omitindo `--raw` em `weather.py`. Para a extração alternativa pelo Copernicus CDS, aceite os termos do produto e configure a credencial na forma indicada na documentação. Rode `weather.py --out saida_pluma/ERA5 --cds`, ou passe `--netcdf arquivo.nc` se o NetCDF já estiver disponível. [Produto ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) · [API histórica Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api)

O protocolo e as decisões de interpretação constam do [relatório técnico](RELATORIO.md). O catálogo e as somas SHA-256 dos modelos de partida estão em [modelos.json](modelos.json).

Para reeditar os painéis de melhor pareamento de caixa, rode `python casos.py --analise saida_pluma/analise`. Esses painéis usam as candidatas exportadas e identificam casos abaixo do limiar operacional.
