#include <cstdio>

__global__ void hello() {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    printf("%d\n", x);
}

int main() {
    hello<<<2, 4>>>();
    cudaDeviceSynchronize();
    return 0;
}
