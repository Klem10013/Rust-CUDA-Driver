extern "C" __global__ void vecAdd2(float* A, float* B, float* C, size_t vec_size)
{
     int workIndex = threadIdx.x + blockDim.x * blockIdx.x;
     for (int i = 0; i<1000; i ++){
        if (workIndex < vec_size){
            C[workIndex] = (A[workIndex] + B[workIndex]) * 2;
        }
     }
}
