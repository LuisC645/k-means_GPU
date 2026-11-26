# GIF de las iteraciones de K-means a partir de results/frames.txt (modo dump de kmeans_adv)
# Formato de frames.txt:
#   N <N> K <K>
#   ITER 0            -> centroides iniciales (sin etiquetas)
#   C <x> <y>         (K líneas)
#   ITER 1
#   L <etiqueta_0> <etiqueta_1> ... <etiqueta_N-1>
#   C <x> <y>         (K líneas)
#   ...
# Uso: python scripts/make_gif.py data/blobs_20k.csv
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

pts = np.loadtxt(sys.argv[1], delimiter=",").reshape(-1, 2)   # puntos originales (N x 2)

# ---- Leer frames.txt ----
frames = []          # lista de (etiquetas o None, centroides K x 2)
labels, cents = None, []

with open("results/frames.txt") as f:
    for line in f:
        parts = line.split()
        if not parts:
            continue
        tag = parts[0]
        if tag == "N":                       # cabecera: N <N> K <K>
            N, K = int(parts[1]), int(parts[3])
        elif tag == "ITER":                  # empieza un cuadro nuevo
            if cents:                        # guardar el cuadro anterior
                frames.append((labels, np.array(cents)))
            labels, cents = None, []
        elif tag == "L":                     # etiquetas de todos los puntos
            labels = np.array(parts[1:], dtype=int)
        elif tag == "C":                     # un centroide
            cents.append([float(parts[1]), float(parts[2])])

if cents:                                    # guardar el último cuadro
    frames.append((labels, np.array(cents)))

print(f"N={N}, K={K}, cuadros={len(frames)}")

# ---- Dibujar ----
fig, ax = plt.subplots(figsize=(6, 6))
xlim = (pts[:, 0].min() - 1, pts[:, 0].max() + 1)   # ejes fijos en todos los cuadros
ylim = (pts[:, 1].min() - 1, pts[:, 1].max() + 1)

def draw(f):
    ax.clear()
    lab, c = frames[f]
    if lab is None:                                   # cuadro 0: sin asignación todavía
        ax.scatter(pts[:, 0], pts[:, 1], s=3, c="lightgray")
        ax.set_title("Centroides iniciales")
    else:
        ax.scatter(pts[:, 0], pts[:, 1], s=3, c=lab, cmap="tab10", vmin=0, vmax=9)
        ax.set_title(f"Iteración {f}")
    ax.scatter(c[:, 0], c[:, 1], s=200, c="black", marker="X", edgecolors="white")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

anim = FuncAnimation(fig, draw, frames=len(frames))
anim.save("results/kmeans.gif", writer=PillowWriter(fps=1))
print("Guardado results/kmeans.gif")