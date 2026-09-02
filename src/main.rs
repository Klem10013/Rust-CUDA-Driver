mod GPU;

use std::ffi::{c_void, CStr, CString};
use std::os::raw::{c_char, c_float, c_int};
use std::{ptr, time};
use std::mem::size_of;
use crate::GPU::{dim3, CUdeviceptr, Gpu};

fn main() {

    let mut gpu : Gpu = Gpu::new();
    gpu.load_ptx_file(&"./vec_add.ptx".to_string());
    gpu.get_function(&"vecAdd2".to_string());

    //Allocate Memory
    let array_size = 2_073_600;
    let ptr_a : *mut c_float = Gpu::malloc_host(array_size);
    let ptr_b : *mut c_float = Gpu::malloc_host(array_size);
    let ptr_c : *mut c_float = Gpu::malloc_host(array_size);

    let ptr_a_gpu : CUdeviceptr = Gpu::malloc::<c_float>(array_size);
    let ptr_b_gpu : CUdeviceptr = Gpu::malloc::<c_float>(array_size);
    let ptr_c_gpu : CUdeviceptr = Gpu::malloc::<c_float>(array_size);

    unsafe {
        for i in 0..array_size {
            *(ptr_a.add(i)) = i as c_float;
            *(ptr_b.add(i)) = (i * 2) as c_float;
        }
    }

    Gpu::mem_copy::<c_float>(ptr_a_gpu,ptr_a as CUdeviceptr,array_size);
    Gpu::mem_copy::<c_float>(ptr_b_gpu,ptr_b as CUdeviceptr,array_size);

    let mut params : [*mut c_void; 4] = [
        &ptr_a_gpu as *const _ as *mut c_void,
        &ptr_b_gpu as *const _ as *mut c_void,
        &ptr_c_gpu as *const _ as *mut c_void,
        &(array_size as i32) as *const _ as *mut c_void
    ];

    println!("{:?}", params);

    let thread_per_blocks = 256;
    let block = ((array_size as u32) + thread_per_blocks - 1) / thread_per_blocks;
    let start = time::Instant::now();

    let blocks  : dim3 = dim3::new_1d(block);
    let threads : dim3 = dim3::new_1d(thread_per_blocks);

    gpu.launch_kernel(blocks,threads,params.as_mut_ptr());
    gpu.synchronize();

    println!("Time Gpu take = {} micro sec",time::Instant::now().duration_since(start).as_micros());

    Gpu::mem_copy::<c_float>(ptr_c as CUdeviceptr,ptr_c_gpu,array_size);

    Gpu::free(ptr_a_gpu);
    Gpu::free(ptr_b_gpu);
    Gpu::free(ptr_c_gpu);


    unsafe {
    let start = time::Instant::now();
    for i in 0..array_size {
            if *(ptr_c.add(i)) != (*(ptr_a.add(i)) + *(ptr_b.add(i))) * 2f32 {
                panic!("Ptr are not the same c {} (a+b)*2 {} i {}", *(ptr_c.add(i)), (*(ptr_a.add(i)) + *(ptr_b.add(i))) * 2f32, i);
            }
        }
    }
    println!("Time Cpu take = {} micro sec",time::Instant::now().duration_since(start).as_micros());

    Gpu::free_host(ptr_a);
    Gpu::free_host(ptr_b);
    Gpu::free_host(ptr_c);

    //Destroy context
    gpu.destroy_ctx();
}