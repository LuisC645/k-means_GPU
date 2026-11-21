# GIF de las iteraciones de K-means a partir de results/frames.bin (modo dump de kmeans_adv)
# Formato de frames.bin:
#   N (int), K (int), cx[K], cy[K] iniciales,
#   y por cada iteración: labels[N] (int), cx[K], cy[K] (float)
# Uso: python scripts/make_gif.py data/blobs_20k.csv
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

pts = np.loadtxt(sys.argv[1], delimiter=",")          # puntos originales (N x 2)

raw = open("results/frames.bin", "rb").read()
N, K = np.frombuffer(raw[:8], dtype=np.int32)
pos = 8
c0 = np.frombuffer(raw[pos:pos + 8 * K], dtype=np.float32).reshape(2, K)   # iniciales
pos += 8 * K

frames = [(None, c0)]                                   # cuadro 0: sin etiquetas
while pos < len(raw):
    lab = np.frombuffer(raw[pos:pos + 4 * N], dtype=np.int32); pos += 4 * N
    c = np.frombuffer(raw[pos:pos + 8 * K], dtype=np.float32).reshape(2, K); pos += 8 * K
    frames.append((lab, c))

fig, ax = plt.subplots(figsize=(6, 6))
xlim = (pts[:, 0].min() - 1, pts[:, 0].max() + 1)       # ejes fijos en todos los cuadros
ylim = (pts[:, 1].min() - 1, pts[:, 1].max() + 1)

def draw(f):
    ax.clear()
    lab, c = frames[f]
    if lab is None:
        ax.scatter(pts[:, 0], pts[:, 1], s=3, c="lightgray")
        ax.set_title("Centroides iniciales")
    else:
        ax.scatter(pts[:, 0], pts[:, 1], s=3, c=lab, cmap="tab10", vmin=0, vmax=9)
        ax.set_title(f"Iteración {f}")
    ax.scatter(c[0], c[1], s=200, c="black", marker="X", edgecolors="white")
    ax.set_xlim(xlim); ax.set_ylim(ylim)

anim = FuncAnimation(fig, draw, frames=len(frames))
anim.save("results/kmeans.gif", writer=PillowWriter(fps=1))
print(f"results/kmeans.gif: {len(frames)} cuadros")