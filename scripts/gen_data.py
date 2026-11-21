import sys
import numpy as np
from sklearn.datasets import make_blobs

# n datos, ruta salida
n, out = int(sys.argv[1]), sys.argv[2]

# genera n puntos 2D en 3 grupos gaussianos. Los centros salen al azar dentro de [−10, 10] y la dispersión es 1.5.
X, _ = make_blobs(n_samples=n, centers=3, cluster_std=1.5, random_state=42)

# Guardar
np.savetxt(out, X, delimiter=",", fmt="%.6f")