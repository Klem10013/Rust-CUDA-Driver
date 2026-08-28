__global__ void vecAdd(float* A, float* B, float* C)
{
     // calculate which element this thread is responsible for computing
     int workIndex = threadIdx.x + blockDim.x * blockIdx.x;
     C[workIndex] = (A[workIndex] + B[workIndex]) * 2;
}
