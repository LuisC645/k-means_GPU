#include <stdio.h>
#include <stdlib.h>
#include <float.h>
#include <cuda_runtime.h>

#define MAX_POINTS 10000000

__device__ inline float dist2(float px, float py, float cx, float cy)
{
    float dx = px - cx;
    float dy = py - cy;
    return dx * dx + dy * dy;
}

// csv
int load_csv(const char *filename, float **out_points)
{
    FILE *f = fopen(filename, "r");
    if (!f)
    {
        printf("Error: cannot open file %s\n", filename);
        return -1;
    }

    // En C++ (nvcc) malloc necesita el cast obligatorio a (float *)
    float *points = (float *)malloc(MAX_POINTS * 2 * sizeof(float));

    if (!points)
    {
        printf("Error allocating memory\n");
        fclose(f);
        return -1;
    }

    int count = 0;
    float x, y;

    while (fscanf(f, "%f,%f", &x, &y) == 2) 
    {
        if (count >= MAX_POINTS) break;
        points[2 * count] = x; // Recorrer y guardar por el contador
        points[2 * count + 1] = y;
        count++;
    }

    fclose(f);
    *out_points = points; // Points es variable local
    return count;
}

// kernel 1: cada hilo procesa un punto, busca el centroide y escribe el label
__global__ void assign_kernel(
                            const float *points, 
                            const float *centroids, 
                            int *labels, 
                            int N, int K
                        )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) // sobran hilos en el último bloque
    { 
        float px = points[2 * i];
        float py = points[2 * i + 1];

        float best_dist = FLT_MAX;
        int best_c = -1;

        for (int c = 0; c < K; c++)
        {
            float cx = centroids[2 * c];
            float cy = centroids[2 * c + 1];

            float d = dist2(px, py, cx, cy);
            if (d < best_dist)
            {
                best_dist = d;
                best_c = c;
            }
        }

        labels[i] = best_c;
    }
}

// kernel 2: acumulacion de sumas y conteos
__global__ void accumulate_kernel(
                                const float *points, 
                                const int *labels,
                                float *sum, 
                                int *count, 
                                int N
                            )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) {
        int c = labels[i];
        atomicAdd(&sum[2 * c],     points[2 * i]); // sum[2c]   += x 
        atomicAdd(&sum[2 * c + 1], points[2 * i + 1]); // sum[2c+1] += y
        atomicAdd(&count[c], 1); // count[c]++
    }
}

// k-means gpu v1
int kmeans_gpu_basic(
                    float *h_points, 
                    float *h_centroids, 
                    int N, int K, 
                    int max_iters, 
                    float epsilon, 
                    int threads, 
                    float *ms_iter
                )
{
    // Reservar mem gpu
    float *d_points, *d_centroids, *d_sum;
    int *d_labels, *d_count;
    
    // cudaMalloc(void** devPtr, size_t size);
    cudaMalloc(&d_points,    N * 2 * sizeof(float));
    cudaMalloc(&d_centroids, K * 2 * sizeof(float));
    cudaMalloc(&d_labels,    N * sizeof(int));
    cudaMalloc(&d_sum,       K * 2 * sizeof(float));
    cudaMalloc(&d_count,     K * sizeof(int));

    // Copias en CPU de las sumas y conteos (para calcular los centroides)
    float *h_sum = (float *)malloc(K * 2 * sizeof(float));
    int *h_count = (int *)malloc(K * sizeof(int));

    // Copiar puntos y centroides iniciales a GPU
    // cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind); - es sincrona
    cudaMemcpy(d_points, h_points, N * 2 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_centroids, h_centroids, K * 2 * sizeof(float), cudaMemcpyHostToDevice);

    // Bloques suficientes para cubrir N: ceil(N / threads)
    int blocks = (N + threads - 1) / threads;

    // Eventos para medir el tiempo en la GPU
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    int iters = max_iters;

    for (int it = 0; it < max_iters; it++) {
        // Poner sumas y conteos en cero (calloc)
        cudaMemset(d_sum, 0, K * 2 * sizeof(float));
        cudaMemset(d_count, 0, K * sizeof(int));

        // Iniciar dos kernels
        assign_kernel<<<blocks, threads>>>(d_points, d_centroids, d_labels, N, K);
        accumulate_kernel<<<blocks, threads>>>(d_points, d_labels, d_sum, d_count, N);

        // data a la CPU (cudaMemcpy espera a los kernels)
        cudaMemcpy(h_sum, d_sum, K * 2 * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_count, d_count, K * sizeof(int), cudaMemcpyDeviceToHost);

        // Nuevos centroides + movimiento (misma lógica que update_centroids_cpu)
        float movement = 0.0f;

        for (int c = 0; c < K; c++)
        {
            float newx = h_centroids[2 * c];
            float newy = h_centroids[2 * c + 1];

            if (h_count[c] > 0) // cluster vacío: no se mueve
            {
                newx = h_sum[2 * c] / h_count[c];
                newy = h_sum[2 * c + 1] / h_count[c];
            }

            float dx = newx - h_centroids[2 * c];
            float dy = newy - h_centroids[2 * c + 1];
            movement += dx * dx + dy * dy;

            h_centroids[2 * c] = newx;
            h_centroids[2 * c + 1] = newy;
        }

        // Centroides nuevos a la GPU para la siguiente iteracion
        cudaMemcpy(d_centroids, h_centroids, K * 2 * sizeof(float), cudaMemcpyHostToDevice);

        if (movement < epsilon) {
            printf("Converged after %d iterations.\n", it);
            iters = it + 1;
            break;
        }
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);              // esperar a que la GPU llegue a "stop"
    cudaEventElapsedTime(ms_iter, start, stop);

    // Liberar memoria
    cudaFree(d_points); cudaFree(d_centroids); cudaFree(d_labels);
    cudaFree(d_sum); cudaFree(d_count);
    free(h_sum); free(h_count);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    return iters;
}

int main(int argc, char **argv)
{
    if (argc < 2) 
    { 
        printf("Usage: %s data.csv [threads]\n", argv[0]); 
        return 1; 
    }

    int threads = (argc >= 3) ? atoi(argv[2]) : 256;   // hilos por bloque (configurable)

    float *points = NULL;
    int N = load_csv(argv[1], &points);
    if (N <= 0) 
    { 
        return 1; 
    }

    int K = 3;
    float centroids[6] = {0, 0, 5, 5, 10, 10}; 

    printf("Loaded %d points.\n", N);

    int max_iters = 10;
    float ep = 1e-4f;

    

    // Crear el contexto CUDA ANTES de medir (la primera llamada CUDA es lenta)
    cudaFree(0);

    float ms = 0;
    int iters = kmeans_gpu_basic(points, centroids, N, K, max_iters, ep, threads, &ms);

    printf("\nFinal centroids:\n");
    for (int c = 0; c < K; c++)
    {
        printf("C%d = (%f, %f)\n", c, centroids[2 * c], centroids[2 * c + 1]);
    }

    printf("basic N=%d threads=%d blocks=%d iters=%d total=%.3f ms per_iter=%.3f ms\n",
           N, threads, (N + threads - 1) / threads, iters, ms, ms / iters);

    free(points);
    return 0;
}

// - assign_clusters_cpu -> kernel assign_kernel (1 hilo por punto)
// - acumulación de sumas -> kernel accumulate_kernel (atomicAdd en memoria global)
// - nuevos centroides y movimiento -> en la CPU, con la misma lógica

// Compilar: nvcc -O3 -arch=native src/kmeans_basic_gpu.cu -o kmeans_basic
// Uso: ./kmeans_basic <datos.csv> [hilos_por_bloque - 256 def]
// ./kmeans_basic data/small_input.csv

// Final centroids:
// C0 = (0.033333, 0.033333)
// C1 = (5.000000, 5.000000)
// C2 = (10.075000, 9.975000)