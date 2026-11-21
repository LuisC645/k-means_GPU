// kmeans_basic.cu — Versión GPU BÁSICA de K-means
// Traducción directa del código CPU del profesor:
//   - assign_clusters_cpu    -> kernel assign_kernel (1 hilo por punto)
//   - acumulación de sumas   -> kernel accumulate_kernel (atomicAdd en memoria global)
//   - nuevos centroides y movimiento -> en la CPU, con la misma lógica del profesor
// Uso: ./kmeans_basic data.csv [hilos_por_bloque]
#include <stdio.h>
#include <stdlib.h>
#include <float.h>
#include <cuda_runtime.h>

#define MAX_POINTS 10000000

// Revisa el resultado de cada llamada CUDA y aborta con un mensaje si falla
#define CHECK(call)                                                        \
    do {                                                                   \
        cudaError_t e = (call);                                            \
        if (e != cudaSuccess) {                                            \
            printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__,           \
                   cudaGetErrorString(e));                                 \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

// ---------------- Lectura del CSV (igual al profesor) ----------------
int load_csv(const char *filename, float **out_points)
{
    FILE *f = fopen(filename, "r");
    if (!f) { printf("Error: cannot open file %s\n", filename); return -1; }

    // En C++ (nvcc) malloc necesita el cast explícito a (float *)
    float *points = (float *)malloc(MAX_POINTS * 2 * sizeof(float));
    if (!points) { printf("Error allocating memory\n"); fclose(f); return -1; }

    int count = 0;
    float x, y;
    while (fscanf(f, "%f,%f", &x, &y) == 2) {
        if (count >= MAX_POINTS) break;
        points[2 * count] = x;
        points[2 * count + 1] = y;
        count++;
    }
    fclose(f);
    *out_points = points;
    return count;
}

// ---------------- KERNEL 1: asignación ----------------
// Es el cuerpo del "for i" de assign_clusters_cpu: cada hilo procesa UN punto
__global__ void assign_kernel(const float *points, const float *centroids,
                              int *labels, int N, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // índice global = el "i" del for
    if (i < N) {                                     // sobran hilos en el último bloque
        float px = points[2 * i];
        float py = points[2 * i + 1];

        float best_dist = FLT_MAX;
        int best_c = -1;
        for (int c = 0; c < K; c++) {                // el for interno queda igual
            float dx = px - centroids[2 * c];
            float dy = py - centroids[2 * c + 1];
            float d = dx * dx + dy * dy;
            if (d < best_dist) { best_dist = d; best_c = c; }
        }
        labels[i] = best_c;
    }
}

// ---------------- KERNEL 2: acumulación ----------------
// Es el primer "for i" de update_centroids_cpu. Muchos hilos suman en el MISMO
// cluster al mismo tiempo, por eso se usa atomicAdd (evita la race condition)
__global__ void accumulate_kernel(const float *points, const int *labels,
                                  float *sum, int *count, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        int c = labels[i];
        atomicAdd(&sum[2 * c],     points[2 * i]);       // sum[2c]   += x
        atomicAdd(&sum[2 * c + 1], points[2 * i + 1]);   // sum[2c+1] += y
        atomicAdd(&count[c], 1);                         // count[c]++
    }
}

// ---------------- K-means en GPU (versión básica) ----------------
// Devuelve las iteraciones hechas; en ms_iter deja el tiempo del ciclo (cudaEvent)
int kmeans_gpu_basic(float *h_points, float *h_centroids, int N, int K,
                     int max_iters, float epsilon, int threads, float *ms_iter)
{
    // 1) Reservar memoria en la GPU (una sola vez)
    float *d_points, *d_centroids, *d_sum;
    int *d_labels, *d_count;
    CHECK(cudaMalloc(&d_points,    N * 2 * sizeof(float)));
    CHECK(cudaMalloc(&d_centroids, K * 2 * sizeof(float)));
    CHECK(cudaMalloc(&d_labels,    N * sizeof(int)));
    CHECK(cudaMalloc(&d_sum,       K * 2 * sizeof(float)));
    CHECK(cudaMalloc(&d_count,     K * sizeof(int)));

    // Copias en la CPU de las sumas y conteos (para calcular los centroides)
    float *h_sum = (float *)malloc(K * 2 * sizeof(float));
    int *h_count = (int *)malloc(K * sizeof(int));

    // 2) Copiar puntos y centroides iniciales a la GPU (una sola vez)
    CHECK(cudaMemcpy(d_points, h_points, N * 2 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_centroids, h_centroids, K * 2 * sizeof(float), cudaMemcpyHostToDevice));

    // Bloques suficientes para cubrir N: ceil(N / threads)
    int blocks = (N + threads - 1) / threads;

    // Eventos para medir el tiempo en la GPU
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    int iters = max_iters;
    for (int it = 0; it < max_iters; it++) {
        // 3a) Poner sumas y conteos en cero (equivale al calloc del profesor)
        CHECK(cudaMemset(d_sum, 0, K * 2 * sizeof(float)));
        CHECK(cudaMemset(d_count, 0, K * sizeof(int)));

        // 3b) Lanzar los dos kernels
        assign_kernel<<<blocks, threads>>>(d_points, d_centroids, d_labels, N, K);
        accumulate_kernel<<<blocks, threads>>>(d_points, d_labels, d_sum, d_count, N);
        CHECK(cudaGetLastError());   // detecta errores de lanzamiento

        // 4) Traer sumas y conteos a la CPU (cudaMemcpy también espera a los kernels)
        CHECK(cudaMemcpy(h_sum, d_sum, K * 2 * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(h_count, d_count, K * sizeof(int), cudaMemcpyDeviceToHost));

        // 5) Nuevos centroides y movimiento: MISMA lógica de update_centroids_cpu
        float movement = 0.0f;
        for (int c = 0; c < K; c++) {
            float newx = h_centroids[2 * c];
            float newy = h_centroids[2 * c + 1];
            if (h_count[c] > 0) {                       // cluster vacío: no se mueve
                newx = h_sum[2 * c] / h_count[c];
                newy = h_sum[2 * c + 1] / h_count[c];
            }
            float dx = newx - h_centroids[2 * c];
            float dy = newy - h_centroids[2 * c + 1];
            movement += dx * dx + dy * dy;
            h_centroids[2 * c] = newx;
            h_centroids[2 * c + 1] = newy;
        }

        // 6) Enviar los centroides nuevos a la GPU para la siguiente iteración
        CHECK(cudaMemcpy(d_centroids, h_centroids, K * 2 * sizeof(float), cudaMemcpyHostToDevice));

        if (movement < epsilon) {
            printf("Converged after %d iterations.\n", it);
            iters = it + 1;
            break;
        }
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);              // esperar a que la GPU llegue a "stop"
    cudaEventElapsedTime(ms_iter, start, stop);

    // 7) Liberar memoria
    cudaFree(d_points); cudaFree(d_centroids); cudaFree(d_labels);
    cudaFree(d_sum); cudaFree(d_count);
    free(h_sum); free(h_count);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    return iters;
}

int main(int argc, char **argv)
{
    if (argc < 2) { printf("Usage: %s data.csv [threads]\n", argv[0]); return 1; }
    int threads = (argc >= 3) ? atoi(argv[2]) : 256;   // hilos por bloque (configurable)

    float *points = NULL;
    int N = load_csv(argv[1], &points);
    if (N <= 0) return 1;

    int K = 3;
    float centroids[6] = {0, 0, 5, 5, 10, 10};   // mismas semillas del profesor
    int max_iters = 10;
    float ep = 1e-4f;

    printf("Loaded %d points.\n", N);

    // Crear el contexto CUDA ANTES de medir (la primera llamada CUDA es lenta)
    CHECK(cudaFree(0));

    float ms = 0;
    int iters = kmeans_gpu_basic(points, centroids, N, K, max_iters, ep, threads, &ms);

    printf("\nFinal centroids:\n");
    for (int c = 0; c < K; c++)
        printf("C%d = (%f, %f)\n", c, centroids[2 * c], centroids[2 * c + 1]);

    printf("basic N=%d threads=%d blocks=%d iters=%d total=%.3f ms per_iter=%.3f ms\n",
           N, threads, (N + threads - 1) / threads, iters, ms, ms / iters);

    free(points);
    return 0;
}