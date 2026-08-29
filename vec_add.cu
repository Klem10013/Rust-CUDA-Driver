extern "C" __global__ void vecAdd2(float* A, float* B, float* C, size_t vec_size)
{
     // calculate which element this thread is responsible for computing
     int workIndex = threadIdx.x + blockDim.x * blockIdx.x;
     if workIndex < vec_size{
        C[workIndex] = (A[workIndex] + B[workIndex]) * 2;
     } 
}
