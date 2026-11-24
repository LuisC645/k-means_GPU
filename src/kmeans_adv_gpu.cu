#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <cuda_runtime.h>

#define MAX_POINTS 10000000
#define MAX_K 16 // máximo de clusters (tamaño de los arreglos en constante y compartida)

// Centroides en memoria constante: solo lectura para los kernels, con caché,
// ideal cuando todos los hilos de un warp leen el mismo valor (broadcast)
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
        x[count] = px; // SoA: x e y en arreglos separados
        y[count] = py;
        count++;
    }

    fclose(f);
    *out_x = x;
    *out_y = y;
    return count;
}

// kernel 1: asignar + acumular en un solo kernel (fusionado)
// - grid-stride: cada hilo procesa varios puntos
// - sumas parciales por bloque en memoria compartida
// - al final, 1 atomic global por bloque y por cluster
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
    // Sumas parciales de ESTE bloque (cada bloque tiene su propia copia)
    __shared__ float s_sx[MAX_K];
    __shared__ float s_sy[MAX_K];
    __shared__ int s_cnt[MAX_K];

    // (a) sumas del bloque en cero
    for (int c = threadIdx.x; c < K; c += blockDim.x)
    {
        s_sx[c] = 0.0f;
        s_sy[c] = 0.0f;
        s_cnt[c] = 0;
    }
    __syncthreads(); // barrera 1: nadie suma antes de que estén en cero

    // (b) grid-stride: i, i + stride, i + 2*stride, ...
    int stride = blockDim.x * gridDim.x; // total de hilos en la grilla

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += stride)
    {
        float px = x[i]; // SoA: hilos consecutivos leen posiciones consecutivas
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

        // acumular en la memoria COMPARTIDA del bloque (no en global)
        atomicAdd(&s_sx[best_c], px);
        atomicAdd(&s_sy[best_c], py);
        atomicAdd(&s_cnt[best_c], 1);
    }
    __syncthreads(); // barrera 2: todos los hilos del bloque terminaron de sumar

    // (c) 1 atomic global por bloque y por cluster
    for (int c = threadIdx.x; c < K; c += blockDim.x)
    {
        atomicAdd(&sum_x[c], s_sx[c]);
        atomicAdd(&sum_y[c], s_sy[c]);
        atomicAdd(&count[c], s_cnt[c]);
    }
}

// kernel 2: nuevos centroides + movimiento (misma lógica que update_centroids_cpu)
// K es muy pequeño: lo hace un solo hilo, pero los datos no salen de la GPU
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

// k-means gpu v2 (advanced)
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
    // Centroides iniciales del formato del profesor (AoS) a SoA
    float h_cx[MAX_K], h_cy[MAX_K];
    for (int c = 0; c < K; c++)
    {
        h_cx[c] = h_centroids[2 * c];
        h_cy[c] = h_centroids[2 * c + 1];
    }

    // Reservar mem gpu
    float *d_x, *d_y, *d_cx, *d_cy, *d_sx, *d_sy, *d_mov;
    int *d_labels, *d_cnt;

    cudaMalloc(&d_x,      N * sizeof(float));
    cudaMalloc(&d_y,      N * sizeof(float));
    cudaMalloc(&d_labels, N * sizeof(int));
    cudaMalloc(&d_cx,     K * sizeof(float));
    cudaMalloc(&d_cy,     K * sizeof(float));
    cudaMalloc(&d_sx,     K * sizeof(float));
    cudaMalloc(&d_sy,     K * sizeof(float));
    cudaMalloc(&d_cnt,    K * sizeof(int));
    cudaMalloc(&d_mov,    sizeof(float));

    // Copiar puntos y centroides iniciales a GPU (una sola vez)
    cudaMemcpy(d_x, h_x, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_y, h_y, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cx, h_cx, K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cy, h_cy, K * sizeof(float), cudaMemcpyHostToDevice);

    // Centroides iniciales a la memoria constante
    cudaMemcpyToSymbol(c_cx, h_cx, K * sizeof(float));
    cudaMemcpyToSymbol(c_cy, h_cy, K * sizeof(float));

    // Solo para el GIF: archivo binario con N, K, centroides iniciales y cada iteración
    FILE *fd = NULL;
    int *h_labels = NULL;
    if (dump)
    {
        fd = fopen("results/frames.bin", "wb");
        h_labels = (int *)malloc(N * sizeof(int));
        fwrite(&N, sizeof(int), 1, fd);
        fwrite(&K, sizeof(int), 1, fd);
        fwrite(h_cx, sizeof(float), K, fd); // cuadro 0: centroides iniciales
        fwrite(h_cy, sizeof(float), K, fd);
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

        // Asignar + acumular, y luego actualizar centroides (todo en la GPU)
        assign_accumulate_kernel<<<blocks, threads>>>(d_x, d_y, d_labels, d_sx, d_sy, d_cnt, N, K);
        update_kernel<<<1, 1>>>(d_cx, d_cy, d_sx, d_sy, d_cnt, d_mov, K);

        cudaError_t err = cudaGetLastError(); // ¿falló el lanzamiento de los kernels?
        if (err != cudaSuccess)
        {
            printf("CUDA error: %s\n", cudaGetErrorString(err));
            exit(1);
        }

        // Centroides nuevos a la memoria constante (GPU -> GPU, sin pasar por la CPU)
        // un kernel no puede escribir en memoria constante: se hace desde la CPU
        cudaMemcpyToSymbol(c_cx, d_cx, K * sizeof(float), 0, cudaMemcpyDeviceToDevice);
        cudaMemcpyToSymbol(c_cy, d_cy, K * sizeof(float), 0, cudaMemcpyDeviceToDevice);

        // Solo 1 float cruza el bus por iteración (cudaMemcpy espera a los kernels)
        float movement;
        cudaMemcpy(&movement, d_mov, sizeof(float), cudaMemcpyDeviceToHost);

        // GIF: etiquetas de esta iteración y centroides resultantes
        if (dump)
        {
            cudaMemcpy(h_labels, d_labels, N * sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_cx, d_cx, K * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_cy, d_cy, K * sizeof(float), cudaMemcpyDeviceToHost);
            fwrite(h_labels, sizeof(int), N, fd);
            fwrite(h_cx, sizeof(float), K, fd);
            fwrite(h_cy, sizeof(float), K, fd);
        }

        if (movement < epsilon)
        {
            printf("Converged after %d iterations.\n", it);
            iters = it + 1;
            break;
        }
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop); // esperar a que la GPU llegue a "stop"
    cudaEventElapsedTime(ms_iter, start, stop);

    // Centroides finales a la CPU, en el formato del profesor (AoS)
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
        printf("Usage: %s data.csv [threads] [blocks] [dump|-] [K] [seed]\n", argv[0]);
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
    float centroids[2 * MAX_K] = {0, 0, 5, 5, 10, 10};

    int max_iters = 10;
    float ep = 1e-4f;

    // Opcional (elección de K): si se pasa K, inicialización Forgy (K puntos al azar)
    if (argc >= 6)
    {
        K = atoi(argv[5]);
        int seed = (argc >= 7) ? atoi(argv[6]) : 1;

        if (K < 1 || K > MAX_K)
        {
            printf("K debe estar entre 1 y %d\n", MAX_K);
            return 1;
        }

        srand(seed); // semilla fija -> reproducible
        for (int c = 0; c < K; c++)
        {
            int idx = rand() % N;
            centroids[2 * c] = x[idx];
            centroids[2 * c + 1] = y[idx];
        }
        max_iters = 100; // K distinto puede necesitar más iteraciones
    }

    printf("Loaded %d points.\n", N);

    // Crear el contexto CUDA ANTES de medir (la primera llamada CUDA es lenta)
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

    printf("adv N=%d K=%d threads=%d blocks=%d iters=%d total=%.3f ms per_iter=%.3f ms\n",
           N, K, threads, blocks, iters, ms, ms / iters);

    free(x);
    free(y);
    return 0;
}

// - SoA: x e y separados -> lecturas coalescidas
// - assign + accumulate en un solo kernel -> cada punto se lee una vez por iteración
// - grid-stride con 32 x SMs bloques -> bloques independientes de N
// - centroides en __constant__ -> broadcast al warp
// - sumas parciales por bloque en __shared__ -> 1 atomic global por bloque y cluster
// - update_kernel en la GPU -> solo 1 float cruza el bus por iteración

// Compilar: nvcc -O3 -arch=native src/kmeans_adv_gpu.cu -o kmeans_adv
// Uso: ./kmeans_adv <datos.csv> [hilos - 256 def] [bloques - 0 = 32 x SMs] [dump|-] [K] [semilla]
// ./kmeans_adv data/small_input.csv
// ./kmeans_adv data/blobs_4M.csv 64                 -> medición (mejor configuración)
// ./kmeans_adv data/blobs_20k.csv 64 0 dump         -> genera results/frames.bin para el GIF
// ./kmeans_adv data/blobs_20k.csv 64 0 - 5 1        -> K = 5, semilla 1 (opcional de K)

// Final centroids (small_input):
// C0 = (0.033333, 0.033333)
// C1 = (5.000000, 5.000000)
// C2 = (10.075000, 9.975000)