# Gráfica: tiempo por iteración vs hilos por bloque (basic y advanced) + línea de la CPU
import pandas as pd
import matplotlib.pyplot as plt

CPU_MS = 15.912   # mediana de la CPU con blobs_4M (results/tiempos_cpu.txt)

df = pd.read_csv("results/tiempos_gpu.csv")
# Mediana y desviación estándar de las 3 repeticiones por versión y número de hilos
res = df.groupby(["version", "threads"])["per_iter_ms"].agg(["median", "std"]).reset_index()
print(res.to_string(index=False))
res.to_csv("results/tiempos_gpu_resumen.csv", index=False)

plt.figure(figsize=(7, 4.5))
for version, nombre in [("basic", "GPU basic"), ("adv", "GPU advanced")]:
    g = res[res.version == version]
    plt.errorbar(g.threads, g["median"], yerr=g["std"], marker="o", capsize=3, label=nombre)
plt.axhline(CPU_MS, color="gray", linestyle="--", label="CPU (i5-12500H)")

plt.xscale("log", base=2)
plt.xticks([32, 64, 128, 256, 512, 1024], ["32", "64", "128", "256", "512", "1024"])
plt.xlabel("Hilos por bloque")
plt.ylabel("Tiempo por iteración (ms)")
plt.title("K-means, N = 4 194 304, K = 3 (RTX 3050 Laptop)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("results/tiempos_vs_hilos.png", dpi=200)
print("Guardado results/tiempos_vs_hilos.png")