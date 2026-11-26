#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <cuda_runtime.h>

#define MAX_POINTS 10000000

// Mi grafica solamente acepta 16 bloques activos por SM -> 32 x 16 = 512 bloques activos en total (grid-stride)
#define MAX_K 16 // máximo de clusters (tamaño de los arreglos en constante y compartida)


// Centroides en memoria constante
__constant__ float c_cx[MAX_K];
__constant__ float c_cy[MAX_K];

__device__ inline float dist2(float px, float py, float cx, float cy)
{
    float dx = px - cx;
    float dy = py - cy;
    return dx * dx + dy * dy;
}

// csv directo a SoA: un arreglo para todas las x y otro para todas las y
int load_csv_soa(const char *filename, float **out_x, float **out_y)
{
    FILE *f = fopen(filename, "r");
    if (!f)
    {
        printf("Error: cannot open file %s\n", filename);
        return -1;
    }

    float *x = (float *)malloc(MAX_POINTS * sizeof(float));
    float *y = (float *)malloc(MAX_POINTS * sizeof(float));

    if (!x || !y)
    {
        printf("Error allocating memory\n");
        fclose(f);
        return -1;
    }

    int count = 0;
    float px, py;

    while (fscanf(f, "%f,%f", &px, &py) == 2)
    {
        if (count >= MAX_POINTS) break;
        x[count] = px;
        y[count] = py;
        count++;
    }

    fclose(f);
    *out_x = x;
    *out_y = y;
    return count;
}

// kernel 1: asignar + acumular
// grid-stride: cada hilo procesa varios puntos
// sumas parciales por bloque en memoria compartida
__global__ void assign_accumulate_kernel(
                                        const float *__restrict__ x,
                                        const float *__restrict__ y,
                                        int *__restrict__ labels,
                                        float *sum_x,
                                        float *sum_y,
                                        int *count,
                                        int N, int K
                                    )
{
    // Sumas parciales (Una por bloque compartida entre todos los hilos del bloque)
    // Para 512 copias los 64 hilos usan la misma y suma al cluster correspondiente
    // shared hace uso de streaming multiprocessor -> más rapida que global
    __shared__ float s_sx[MAX_K]; 
    __shared__ float s_sy[MAX_K];
    __shared__ int s_cnt[MAX_K];

    // Setear en 0
    for (int c = threadIdx.x; c < K; c += blockDim.x)
    {
        s_sx[c] = 0.0f;
        s_sy[c] = 0.0f;
        s_cnt[c] = 0;
    }

    __syncthreads(); // no se suima sin estar en 0

    // Stride reduce num de bloques y permite que los hilos recorran el arreglo de puntos
    int stride = blockDim.x * gridDim.x; // Saltar hilo a la otra pos para ejecutar libre

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += stride)
    {
        float px = x[i];
        float py = y[i];

        float best_dist = FLT_MAX;
        int best_c = -1;

        for (int c = 0; c < K; c++)
        {
            float d = dist2(px, py, c_cx[c], c_cy[c]); // centroides desde memoria constante
            if (d < best_dist)
            {
                best_dist = d;
                best_c = c;
            }
        }

        labels[i] = best_c;

        // acumular en la memoria compartida del bloque (no en global)
        atomicAdd(&s_sx[best_c], px);
        atomicAdd(&s_sy[best_c], py);
        atomicAdd(&s_cnt[best_c], 1);
    }
    __syncthreads(); // todos los hilos del bloque terminaron de sumar

    // (c) 1 atomic global por bloque y por cluster
    for (int c = threadIdx.x; c < K; c += blockDim.x)
    {
        atomicAdd(&sum_x[c], s_sx[c]);
        atomicAdd(&sum_y[c], s_sy[c]);
        atomicAdd(&count[c], s_cnt[c]);
    }
}

// kernel 2: nuevos centroides + movimiento
__global__ void update_kernel(
                            float *cx,
                            float *cy,
                            const float *sum_x,
                            const float *sum_y,
                            const int *count,
                            float *movement,
                            int K
                        )
{
    float mov = 0.0f;

    for (int c = 0; c < K; c++)
    {
        float newx = cx[c];
        float newy = cy[c];

        if (count[c] > 0) // cluster vacío: no se mueve
        {
            newx = sum_x[c] / count[c];
            newy = sum_y[c] / count[c];
        }

        float dx = newx - cx[c];
        float dy = newy - cy[c];
        mov += dx * dx + dy * dy;

        cx[c] = newx;
        cy[c] = newy;
    }

    *movement = mov;
}

// k-means gpu adv
int kmeans_gpu_adv(
                    float *h_x,
                    float *h_y,
                    float *h_centroids,
                    int N, int K,
                    int max_iters,
                    float epsilon,
                    int threads,
                    int blocks,
                    int dump,
                    float *ms_iter
                )
{
    
    float h_cx[MAX_K], h_cy[MAX_K];
    for (int c = 0; c < K; c++)
    {
        h_cx[c] = h_centroids[2 * c];
        h_cy[c] = h_centroids[2 * c + 1];
    }

    // Reservar mem gpu
    float *d_x, *d_y, *d_cx, *d_cy, *d_sx, *d_sy, *d_mov;
    int *d_labels, *d_cnt;

    cudaMalloc(&d_x, N * sizeof(float));
    cudaMalloc(&d_y, N * sizeof(float));
    cudaMalloc(&d_labels, N * sizeof(int));
    cudaMalloc(&d_cx, K * sizeof(float));
    cudaMalloc(&d_cy, K * sizeof(float));
    cudaMalloc(&d_sx, K * sizeof(float));
    cudaMalloc(&d_sy, K * sizeof(float));
    cudaMalloc(&d_cnt, K * sizeof(int));
    cudaMalloc(&d_mov, sizeof(float));

    // Copiar puntos y centroides iniciales a GPU
    cudaMemcpy(d_x, h_x, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_y, h_y, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cx, h_cx, K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cy, h_cy, K * sizeof(float), cudaMemcpyHostToDevice);

    // Centroides iniciales a la memoria constante
    cudaMemcpyToSymbol(c_cx, h_cx, K * sizeof(float));
    cudaMemcpyToSymbol(c_cy, h_cy, K * sizeof(float));

    // Solo para el GIF: archivo de texto con N, K, centroides iniciales y cada iteración
    FILE *fd = NULL;
    int *h_labels = NULL;
    if (dump)
    {
        fd = fopen("results/frames.txt", "w");
        h_labels = (int *)malloc(N * sizeof(int));

        fprintf(fd, "N %d K %d\n", N, K);
        fprintf(fd, "ITER 0\n"); 
        for (int c = 0; c < K; c++)
            fprintf(fd, "C %f %f\n", h_cx[c], h_cy[c]);
    }

    // Eventos para medir el tiempo en la GPU
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    int iters = max_iters;

    for (int it = 0; it < max_iters; it++)
    {
        // Poner sumas y conteos en cero (calloc)
        cudaMemset(d_sx, 0, K * sizeof(float));
        cudaMemset(d_sy, 0, K * sizeof(float));
        cudaMemset(d_cnt, 0, K * sizeof(int));

        // Asignar + acumular, y luego actualizar centroides
        assign_accumulate_kernel<<<blocks, threads>>>(d_x, d_y, d_labels, d_sx, d_sy, d_cnt, N, K);
        update_kernel<<<1, 1>>>(d_cx, d_cy, d_sx, d_sy, d_cnt, d_mov, K);

        // Centroides nuevos a la memoria constante (gpu a gpu)
        // un kernel no puede escribir en memoria constante
        cudaMemcpyToSymbol(c_cx, d_cx, K * sizeof(float), 0, cudaMemcpyDeviceToDevice);
        cudaMemcpyToSymbol(c_cy, d_cy, K * sizeof(float), 0, cudaMemcpyDeviceToDevice);

        // cudaMemcpy espera a los kernels
        float movement;
        cudaMemcpy(&movement, d_mov, sizeof(float), cudaMemcpyDeviceToHost);

        // GIF: etiquetas de esta iteración y centroides resultantes
        if (dump)
        {
            cudaMemcpy(h_labels, d_labels, N * sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_cx, d_cx, K * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_cy, d_cy, K * sizeof(float), cudaMemcpyDeviceToHost);
            
            fprintf(fd, "ITER %d\n", it + 1);
            for (int c = 0; c < K; c++)
                fprintf(fd, "C %f %f\n", h_cx[c], h_cy[c]);
        }

        if (movement < epsilon)
        {
            printf("Converged after %d iterations.\n", it);
            iters = it + 1;
            break;
        }
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(ms_iter, start, stop);

    cudaMemcpy(h_cx, d_cx, K * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_cy, d_cy, K * sizeof(float), cudaMemcpyDeviceToHost);
    for (int c = 0; c < K; c++)
    {
        h_centroids[2 * c] = h_cx[c];
        h_centroids[2 * c + 1] = h_cy[c];
    }

    // Liberar memoria
    if (dump)
    {
        fclose(fd);
        free(h_labels);
    }
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_labels);
    cudaFree(d_cx); cudaFree(d_cy);
    cudaFree(d_sx); cudaFree(d_sy); cudaFree(d_cnt); cudaFree(d_mov);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    return iters;
}

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        printf("Usage: %s data.csv [threads] [blocks] [dump|-]\n", argv[0]);
        return 1;
    }

    int threads = (argc >= 3) ? atoi(argv[2]) : 256;               // hilos por bloque
    int blocks = (argc >= 4) ? atoi(argv[3]) : 0;                  // 0 = 32 x SMs
    int dump = (argc >= 5) && strcmp(argv[4], "dump") == 0;        // GIF

    float *x = NULL, *y = NULL;
    int N = load_csv_soa(argv[1], &x, &y);
    if (N <= 0)
    {
        return 1;
    }

    int K = 3;
    float centroids[6] = {0, 0, 5, 5, 10, 10}; 
    //float centroids[10] = {0, 0, 5, 5, 10, 10, 15, 15, 20, 20};
    

    int max_iters = 10;
    float ep = 1e-4f;

    printf("Loaded %d points.\n", N);

    // Crear el contexto cuda antes de medir (la primera llamada CUDA es lenta)
    cudaFree(0);

    // Bloques por defecto: 32 x SMs (grid-stride)
    if (blocks <= 0)
    {
        int numSMs;
        cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, 0);
        blocks = 32 * numSMs;
    }

    float ms = 0;
    int iters = kmeans_gpu_adv(x, y, centroids, N, K, max_iters, ep, threads, blocks, dump, &ms);

    printf("\nFinal centroids:\n");
    for (int c = 0; c < K; c++)
    {
        printf("C%d = (%f, %f)\n", c, centroids[2 * c], centroids[2 * c + 1]);
    }

    printf("adv N=%d threads=%d blocks=%d iters=%d total=%.3f ms per_iter=%.3f ms\n",
           N, threads, blocks, iters, ms, ms / iters);

    free(x);
    free(y);
    return 0;
}

// Compilar: nvcc -O3 -arch=native src/kmeans_adv_gpu.cu -o kmeans_adv
// Uso: ./kmeans_adv <datos.csv> [hilos - 256 def] [bloques - 0 = 32 x SMs] [dump|-]
// ./kmeans_adv data/small_input.csv

// Final centroids (small_input):
// C0 = (0.033333, 0.033333)
// C1 = (5.000000, 5.000000)
// C2 = (10.075000, 9.975000)