# K-means en GPU con CUDA

Implementación del algoritmo K-means en GPU con CUDA, con dos versiones (básica y avanzada) comparadas contra una referencia en CPU.

**Arquitecturas Avanzadas de Computadores — Universidad de Antioquia**

## Resultados principales

| Versión | ms/iteración (N = 4 194 304, K = 3) | Speedup vs CPU |
|---|---|---|
| CPU (i5-12500H) | 15.91 | 1.0× |
| GPU basic | 9.19 | 1.7× |
| GPU advanced (64 hilos) | 1.14 | **14.0×** |

GPU: NVIDIA GeForce RTX 3050 Laptop (Ampere, 16 SMs).

## Estructura

```
├── src/
│   ├── kmeans_cpu.c          # código base en CPU
│   ├── kmeans_cpu_time.c     # CPU con medición de tiempo
│   ├── kmeans_basic_gpu.cu   # GPU versión básica
│   ├── kmeans_adv_gpu.cu     # GPU versión avanzada
│   └── device_query.cu       # características de la GPU
├── data/
│   └── small_input.csv       # datos de prueba (los demás se generan)
├── scripts/
│   ├── gen_data.py           # genera los datasets
│   ├── bench.sh              # barrido de hilos por bloque
│   ├── plot_tiempos.py       # gráfica de tiempos
│   ├── make_gif.py           # GIF de las iteraciones
│   └── choose_k.py           # elección de K (2 a 8) con silhouette
└── results/                  # salidas, tiempos, figuras y GIF
```

## Uso

```bash
# Datos
python scripts/gen_data.py 4194304 data/blobs_4M.csv
python scripts/gen_data.py 20000 data/blobs_20k.csv

# Compilar
gcc -O3 src/kmeans_cpu_time.c -o kmeans_cpu_time -lm
nvcc -O3 -arch=native src/kmeans_basic_gpu.cu -o kmeans_basic
nvcc -O3 -arch=native src/kmeans_adv_gpu.cu -o kmeans_adv

# Ejecutar: <datos> [hilos] [bloques] [dump|-] [K] [semilla]
./kmeans_cpu_time data/blobs_4M.csv
./kmeans_basic data/blobs_4M.csv 256
./kmeans_adv data/blobs_4M.csv 64

# Experimentos
./scripts/bench.sh && python scripts/plot_tiempos.py
./kmeans_adv data/blobs_20k.csv 64 0 dump && python scripts/make_gif.py data/blobs_20k.csv
python scripts/choose_k.py data/blobs_20k.csv blobs_20k
```

**Requisitos:** CUDA 12+, gcc, Python 3 con numpy, pandas, matplotlib y scikit-learn.

