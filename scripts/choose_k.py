# Opcional: variar K de 2 a 8 y elegir el mejor con la métrica silhouette
# Para cada K se prueban varias semillas (inicialización Forgy) y se conserva la de
# menor WCSS (K-means puede caer en mínimos locales). Luego se calculan:
#   - Silhouette (métrica estándar principal, mayor es mejor)
#   - Davies-Bouldin (confirmación, menor es mejor)
#   - WCSS (método del codo)
# Uso: python scripts/choose_k.py data/blobs_20k.csv [etiqueta]
import sys
import subprocess
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score, davies_bouldin_score

data = sys.argv[1]
tag = sys.argv[2] if len(sys.argv) > 2 else "blobs_20k"
SEEDS = [1, 2, 3, 4, 5]
pts = np.loadtxt(data, delimiter=",").reshape(-1, 2)

def run(K, seed):
    """Corre kmeans_adv en modo dump y devuelve (etiquetas, centroides) finales."""
    subprocess.run(["./kmeans_adv", data, "64", "0", "dump", str(K), str(seed)],
                   check=True, stdout=subprocess.DEVNULL)
    raw = open("results/frames.bin", "rb").read()
    N, Kf = np.frombuffer(raw[:8], dtype=np.int32)
    frame = 4 * N + 8 * Kf                      # etiquetas + centroides de una iteración
    last = raw[len(raw) - frame:]               # última iteración = resultado final
    lab = np.frombuffer(last[:4 * N], dtype=np.int32)
    cen = np.frombuffer(last[4 * N:], dtype=np.float32).reshape(2, Kf).T
    return lab, cen

rows = []
for K in range(2, 9):
    best = None
    for seed in SEEDS:
        lab, cen = run(K, seed)
        wcss = float(((pts - cen[lab]) ** 2).sum())   # suma de distancias² a su centroide
        if best is None or wcss < best[0]:
            best = (wcss, seed, lab)
    wcss, seed, lab = best
    n_lab = len(np.unique(lab))                       # clusters no vacíos
    sil = silhouette_score(pts, lab, sample_size=min(len(pts), 10000), random_state=0) if n_lab > 1 else float("nan")
    db = davies_bouldin_score(pts, lab) if n_lab > 1 else float("nan")
    rows.append((K, seed, wcss, sil, db))
    print(f"K={K}  semilla={seed}  WCSS={wcss:.4g}  silhouette={sil:.4f}  Davies-Bouldin={db:.4f}")

ks, seeds, wcss, sil, db = map(np.array, zip(*rows))
k_sil, k_db = ks[np.nanargmax(sil)], ks[np.nanargmin(db)]
print(f"Mejor K por silhouette: {k_sil}  |  por Davies-Bouldin: {k_db}")

np.savetxt(f"results/eleccion_k_{tag}.csv", np.column_stack([ks, seeds, wcss, sil, db]),
           delimiter=",", header="K,semilla,WCSS,silhouette,davies_bouldin", comments="", fmt="%g")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(ks, wcss, "o-"); ax[0].set(xlabel="K", ylabel="WCSS", title="Método del codo")
ax[1].plot(ks, sil, "o-", color="C2")
ax[1].axvline(k_sil, color="gray", linestyle="--", label=f"Mejor K = {k_sil}")
ax[1].set(xlabel="K", ylabel="Silhouette", title="Silhouette (mayor es mejor)")
ax[1].legend()
for a in ax: a.grid(alpha=0.3)
fig.suptitle(f"Elección de K ({tag})")
fig.tight_layout()
fig.savefig(f"results/eleccion_k_{tag}.png", dpi=200)
print(f"Guardado results/eleccion_k_{tag}.png y .csv")