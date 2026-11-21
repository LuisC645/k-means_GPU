// src/device_query.cu — características de la GPU
#include <stdio.h>
#include <cuda_runtime.h>

int main()
{
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, 0); // GPU número 0 (la única)

    int clk, memClk;
    cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0);
    cudaDeviceGetAttribute(&memClk, cudaDevAttrMemoryClockRate, 0);

    // Ancho de banda teórico = 2 (DDR) × reloj memoria (Hz) × bus (bytes)
    double bw = 2.0 * memClk * 1e3 * (p.memoryBusWidth / 8) / 1e9;

    printf("Nombre                  : %s\n", p.name);
    printf("Compute capability      : %d.%d\n", p.major, p.minor);
    printf("SMs                     : %d\n", p.multiProcessorCount);
    printf("Reloj GPU               : %.0f MHz\n", clk / 1e3);
    printf("Warp size               : %d\n", p.warpSize);
    printf("Max hilos por bloque    : %d\n", p.maxThreadsPerBlock);
    printf("Max hilos por SM        : %d\n", p.maxThreadsPerMultiProcessor);
    printf("Max bloques por SM      : %d\n", p.maxBlocksPerMultiProcessor);
    printf("Registros por bloque    : %d\n", p.regsPerBlock);
    printf("Mem. compartida/bloque  : %zu KB\n", p.sharedMemPerBlock / 1024);
    printf("Mem. compartida/SM      : %zu KB\n", p.sharedMemPerMultiprocessor / 1024);
    printf("L2                      : %d KB\n", p.l2CacheSize / 1024);
    printf("Memoria global          : %.2f GB\n", p.totalGlobalMem / 1073741824.0);
    printf("Bus de memoria          : %d bits\n", p.memoryBusWidth);
    printf("Reloj memoria           : %.0f MHz\n", memClk / 1e3);
    printf("Ancho de banda teórico  : %.1f GB/s\n", bw);
    return 0;
}

// nvcc -O3 -arch=native src/device_query.cu -o device_query
// ./device_query | tee results/device_query.txt
// nvcc --version | tail -2 | tee -a results/device_query.txt
// nvidia-smi --query-gpu=name,driver_version --format=csv | tee -a results/device_query.txt