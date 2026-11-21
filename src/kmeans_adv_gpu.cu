// kmeans_adv_gpu.cu — Versión GPU AVANZADA de K-means
// Mejoras respecto a la basic:
//   1. SoA: x e y en arreglos separados -> lecturas coalescidas (slide 17)
//   2. Un solo kernel que asigna Y acumula -> cada punto se lee una vez por iteración
//   3. Grid-stride loop con 32 x SMs bloques -> bloques independientes de N (slide 13)
//   4. Centroides en memoria __constant__ -> todo el warp lee el mismo centroide (slide 15)
//   5. Sumas parciales por bloque en memoria __shared__ -> 1 atomic global por bloque
//      y cluster, en vez de 1 por punto (slide 15, __syncthreads slide 14)
//   6. Centroides y movimiento calculados en la GPU -> por iteración solo se copia
//      1 float (el movimiento) por el bus PCIe (slide 5)
// Uso: ./kmeans_adv data.csv [hilos_por_bloque] [bloques] [modo] [K] [semilla]
//   bloques = 0 (o se omite) -> 32 x SMs
//   modo = dump -> guarda results/frames.bin para el GIF (NO usar al medir); "-" = normal
//   K y semilla (opcional, para elegir K): inicialización Forgy (K puntos al azar)
//   Sin K: K = 3 con las semillas del profesor (versión usada en las mediciones)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <cuda_runtime.h>

#define MAX_POINTS 10000000
#define MAX_K 16   // máximo de clusters (tamaño de los arreglos en constante/compartida)

#define CHECK(call)                                                        \
    do {                                                                   \
        cudaError_t e = (call);                                            \
        if (e != cudaSuccess) {                                            \
            printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__,           \
                   cudaGetErrorString(e));                                 \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

// Centroides en memoria constante (solo lectura para los kernels, con caché)
__constant__ float c_cx[MAX_K];
__constant__ float c_cy[MAX_K];

// ---------------- Lectura del CSV directo a SoA ----------------
int load_csv_soa(const char *filename, float **out_x, float **out_y)
{
    FILE *f = fopen(filename, "r");
    if (!f) { printf("Error: cannot open file %s\n", filename); return -1; }

    // SoA: un arreglo para todas las x y otro para todas las y
    float *x = (float *)malloc(MAX_POINTS * sizeof(float));
    float *y = (float *)malloc(MAX_POINTS * sizeof(float));
    if (!x || !y) { printf("Error allocating memory\n"); fclose(f); return -1; }

    int count = 0;
    float px, py;
    while (fscanf(f, "%f,%f", &px, &py) == 2) {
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

// ---------------- KERNEL 1: asignar + acumular (fusionado) ----------------
__global__ void assign_accumulate_kernel(const float *__restrict__ x,
                                         const float *__restrict__ y,
                                         int *__restrict__ labels,
                                         float *sum_x, float *sum_y, int *count,
                                         int N, int K)
{
    // Sumas parciales de ESTE bloque (memoria compartida: rápida, on-chip)
    __shared__ float s_sx[MAX_K];
    __shared__ float s_sy[MAX_K];
    __shared__ int   s_cnt[MAX_K];

    // (a) Poner en cero las sumas del bloque
    for (int c = threadIdx.x; c < K; c += blockDim.x) {
        s_sx[c] = 0.0f; s_sy[c] = 0.0f; s_cnt[c] = 0;
    }
    __syncthreads();   // nadie suma antes de que estén en cero

    // (b) Grid-stride: cada hilo procesa i, i+stride, i+2*stride, ...
    int stride = blockDim.x * gridDim.x;   // total de hilos en la grilla
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += stride) {
        float px = x[i];    // SoA: hilos consecutivos leen posiciones consecutivas
        float py = y[i];

        float best_dist = FLT_MAX;
        int best_c = -1;
        for (int c = 0; c < K; c++) {      // centroides desde memoria constante
            float dx = px - c_cx[c];
            float dy = py - c_cy[c];
            float d = dx * dx + dy * dy;
            if (d < best_dist) { best_dist = d; best_c = c; }
        }
        labels[i] = best_c;

        // Acumular en la memoria COMPARTIDA del bloque (no en global)
        atomicAdd(&s_sx[best_c], px);
        atomicAdd(&s_sy[best_c], py);
        atomicAdd(&s_cnt[best_c], 1);
    }
    __syncthreads();   // todos los hilos del bloque terminaron de sumar

    // (c) Un solo atomic global por bloque y por cluster
    for (int c = threadIdx.x; c < K; c += blockDim.x) {
        atomicAdd(&sum_x[c], s_sx[c]);
        atomicAdd(&sum_y[c], s_sy[c]);
        atomicAdd(&count[c], s_cnt[c]);
    }
}

// ---------------- KERNEL 2: nuevos centroides + movimiento ----------------
// K es muy pequeño: lo hace un solo hilo, con la MISMA lógica de update_centroids_cpu
__global__ void update_kernel(float *cx, float *cy, const float *sum_x,
                              const float *sum_y, const int *count,
                              float *movement, int K)
{
    float mov = 0.0f;
    for (int c = 0; c < K; c++) {
        float newx = cx[c];
        float newy = cy[c];
        if (count[c] > 0) {                 // cluster vacío: no se mueve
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

// ---------------- K-means en GPU (versión avanzada) ----------------
int kmeans_gpu_adv(float *h_x, float *h_y, float *h_centroids, int N, int K,
                   int max_iters, float epsilon, int threads, int blocks,
                   int dump, float *ms_iter)
{
    // Centroides iniciales del formato del profesor (AoS) a SoA
    float h_cx[MAX_K], h_cy[MAX_K];
    for (int c = 0; c < K; c++) { h_cx[c] = h_centroids[2 * c]; h_cy[c] = h_centroids[2 * c + 1]; }

    // 1) Reservar memoria en la GPU
    float *d_x, *d_y, *d_cx, *d_cy, *d_sx, *d_sy, *d_mov;
    int *d_labels, *d_cnt;
    CHECK(cudaMalloc(&d_x, N * sizeof(float)));
    CHECK(cudaMalloc(&d_y, N * sizeof(float)));
    CHECK(cudaMalloc(&d_labels, N * sizeof(int)));
    CHECK(cudaMalloc(&d_cx, K * sizeof(float)));
    CHECK(cudaMalloc(&d_cy, K * sizeof(float)));
    CHECK(cudaMalloc(&d_sx, K * sizeof(float)));
    CHECK(cudaMalloc(&d_sy, K * sizeof(float)));
    CHECK(cudaMalloc(&d_cnt, K * sizeof(int)));
    CHECK(cudaMalloc(&d_mov, sizeof(float)));

    // 2) Copiar datos y centroides iniciales (una sola vez)
    CHECK(cudaMemcpy(d_x, h_x, N * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_y, h_y, N * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_cx, h_cx, K * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_cy, h_cy, K * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpyToSymbol(c_cx, h_cx, K * sizeof(float)));
    CHECK(cudaMemcpyToSymbol(c_cy, h_cy, K * sizeof(float)));

    // Solo para el GIF: archivo y buffer de etiquetas
    FILE *fd = NULL;
    int *h_labels = NULL;
    if (dump) {
        fd = fopen("results/frames.bin", "wb");
        h_labels = (int *)malloc(N * sizeof(int));
        fwrite(&N, sizeof(int), 1, fd);                 // cabecera: N y K
        fwrite(&K, sizeof(int), 1, fd);
        fwrite(h_cx, sizeof(float), K, fd);             // cuadro 0: centroides iniciales
        fwrite(h_cy, sizeof(float), K, fd);
    }

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    int iters = max_iters;
    for (int it = 0; it < max_iters; it++) {
        // 3a) Sumas en cero
        CHECK(cudaMemset(d_sx, 0, K * sizeof(float)));
        CHECK(cudaMemset(d_sy, 0, K * sizeof(float)));
        CHECK(cudaMemset(d_cnt, 0, K * sizeof(int)));

        // 3b) Asignar + acumular, y luego actualizar centroides (todo en la GPU)
        assign_accumulate_kernel<<<blocks, threads>>>(d_x, d_y, d_labels, d_sx, d_sy, d_cnt, N, K);
        update_kernel<<<1, 1>>>(d_cx, d_cy, d_sx, d_sy, d_cnt, d_mov, K);
        CHECK(cudaGetLastError());

        // 3c) Centroides nuevos a la memoria constante (GPU -> GPU, sin pasar por la CPU)
        CHECK(cudaMemcpyToSymbol(c_cx, d_cx, K * sizeof(float), 0, cudaMemcpyDeviceToDevice));
        CHECK(cudaMemcpyToSymbol(c_cy, d_cy, K * sizeof(float), 0, cudaMemcpyDeviceToDevice));

        // 4) Solo 1 float cruza el bus por iteración (y esta copia sincroniza)
        float movement;
        CHECK(cudaMemcpy(&movement, d_mov, sizeof(float), cudaMemcpyDeviceToHost));

        if (dump) {   // GIF: etiquetas de esta iteración y centroides resultantes
            CHECK(cudaMemcpy(h_labels, d_labels, N * sizeof(int), cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(h_cx, d_cx, K * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(h_cy, d_cy, K * sizeof(float), cudaMemcpyDeviceToHost));
            fwrite(h_labels, sizeof(int), N, fd);
            fwrite(h_cx, sizeof(float), K, fd);
            fwrite(h_cy, sizeof(float), K, fd);
        }

        if (movement < epsilon) {
            printf("Converged after %d iterations.\n", it);
            iters = it + 1;
            break;
        }
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(ms_iter, start, stop);

    // 5) Centroides finales a la CPU, en el formato del profesor
    CHECK(cudaMemcpy(h_cx, d_cx, K * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_cy, d_cy, K * sizeof(float), cudaMemcpyDeviceToHost));
    for (int c = 0; c < K; c++) { h_centroids[2 * c] = h_cx[c]; h_centroids[2 * c + 1] = h_cy[c]; }

    if (dump) { fclose(fd); free(h_labels); }
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_labels); cudaFree(d_cx); cudaFree(d_cy);
    cudaFree(d_sx); cudaFree(d_sy); cudaFree(d_cnt); cudaFree(d_mov);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    return iters;
}

int main(int argc, char **argv)
{
    if (argc < 2) { printf("Usage: %s data.csv [threads] [blocks] [dump|-] [K] [seed]\n", argv[0]); return 1; }
    int threads = (argc >= 3) ? atoi(argv[2]) : 256;
    int blocks  = (argc >= 4) ? atoi(argv[3]) : 0;
    int dump    = (argc >= 5) && strcmp(argv[4], "dump") == 0;

    float *x = NULL, *y = NULL;
    int N = load_csv_soa(argv[1], &x, &y);
    if (N <= 0) return 1;

    int K = 3;
    float centroids[2 * MAX_K] = {0, 0, 5, 5, 10, 10};   // mismas semillas del profesor
    int max_iters = 10;
    float ep = 1e-4f;

    // [OPCIONAL K] Si se pasa K: inicialización Forgy (K puntos del dataset al azar)
    if (argc >= 6) {
        K = atoi(argv[5]);
        int seed = (argc >= 7) ? atoi(argv[6]) : 1;
        if (K < 1 || K > MAX_K) { printf("K debe estar entre 1 y %d\n", MAX_K); return 1; }
        srand(seed);                        // semilla fija -> reproducible
        for (int c = 0; c < K; c++) {
            int idx = rand() % N;           // punto al azar como centroide inicial
            centroids[2 * c] = x[idx];
            centroids[2 * c + 1] = y[idx];
        }
        max_iters = 100;                    // K distinto puede necesitar más iteraciones
    }

    printf("Loaded %d points.\n", N);
    CHECK(cudaFree(0));   // crear el contexto CUDA antes de medir

    // Bloques por defecto: 32 x SMs (grid-stride, slide 13)
    if (blocks <= 0) {
        int numSMs;
        CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, 0));
        blocks = 32 * numSMs;
    }

    float ms = 0;
    int iters = kmeans_gpu_adv(x, y, centroids, N, K, max_iters, ep, threads, blocks, dump, &ms);

    printf("\nFinal centroids:\n");
    for (int c = 0; c < K; c++)
        printf("C%d = (%f, %f)\n", c, centroids[2 * c], centroids[2 * c + 1]);

    printf("adv N=%d K=%d threads=%d blocks=%d iters=%d total=%.3f ms per_iter=%.3f ms\n",
           N, K, threads, blocks, iters, ms, ms / iters);

    free(x); free(y);
    return 0;
}