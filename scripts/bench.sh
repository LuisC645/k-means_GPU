#!/bin/bash
# Barrido de hilos por bloque para basic y advanced con blobs_4M (3 repeticiones)
# Salida: results/tiempos_gpu.csv  (version,threads,blocks,iters,per_iter_ms)
DATA=data/blobs_4M.csv
OUT=results/tiempos_gpu.csv

echo "version,threads,blocks,iters,per_iter_ms" > $OUT

for t in 32 64 128 256 512 1024; do
  for r in 1 2 3; do
    for prog in ./kmeans_basic ./kmeans_adv; do
      # Toma la última línea ("basic N=... threads=... per_iter=...") y la pasa a CSV
      $prog $DATA $t | tail -1 | \
        sed -E 's/^([a-z]+) N=[0-9]+ (K=[0-9]+ )?threads=([0-9]+) blocks=([0-9]+) iters=([0-9]+) total=[0-9.]+ ms per_iter=([0-9.]+) ms/\1,\3,\4,\5,\6/' >> $OUT
    done
  done
  echo "listo threads=$t"
done
echo "Guardado en $OUT"