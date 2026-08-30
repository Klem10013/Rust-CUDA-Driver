use std::ffi::{c_void, CStr, CString};
use std::os::raw::{c_char, c_float, c_int};
use std::{ptr, time};
use std::mem::size_of;

const ERROR_PANIC : bool = false;

type CUresult = c_int;
type CUdevice = c_int;
type CUcontext = *mut c_void;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;
type CUdeviceptr = *mut c_void;
type CUstream = *mut c_void;
fn check(res: CUresult, what: &str) {
    if res != 0 {
        let mut p_string : *const c_char = ptr::null_mut();
        let error : String;
        unsafe {
            cuGetErrorString(res, &mut p_string);
            error = CString::from_raw(p_string as *mut c_char).into_string().unwrap();
        }
        let message = format!("CUDA call '{what}' failed with error code {error}");
        if ERROR_PANIC{
            panic!("{}", message);
        }else{
            println!("{}", message);
            std::process::exit(1);
        }
    }
}

#[link(name = "cuda")]
unsafe extern "C" {
    fn cuInit(flags: u32) -> CUresult;
    fn cuDeviceGet(device : *mut CUdevice , ordinal : c_int) -> CUresult;
    fn cuDeviceGetName(name : *mut u8, len : c_int, dev : CUdevice) -> CUresult;
    fn cuDeviceTotalMem_v2(bytes : *mut usize, dev : CUdevice) -> CUresult;
    fn cuDevicePrimaryCtxRetain(pctx : *mut CUcontext, dev : CUdevice) -> CUresult;
    fn cuDevicePrimaryCtxRelease(dev : CUdevice) -> CUresult;
    fn cuDevicePrimaryCtxReset(dev : CUdevice) -> CUresult;

    fn cuCtxCreate_v2(pctx : &mut CUcontext, flags: u32, dev : CUdevice) -> CUresult;
    fn cuCtxDestroy_v2(pctx : CUcontext) -> CUresult;

    fn cuModuleLoad(module : *mut CUmodule, fname : *const c_char) -> CUresult;
    fn cuModuleLoadData(module : *mut CUmodule, image : *const c_void) -> CUresult;
    fn cuModuleGetFunction(hfunc : &mut CUfunction, hmod : CUmodule, name : *const c_char) -> CUresult;

    fn cuGetErrorString(error : CUresult, p_str : *mut *const c_char ) -> *const c_char;

    fn cuMemAllocHost_v2(host_p : *mut *mut c_void, bytesize : usize) -> CUresult;
    fn cuMemAlloc_v2(device_ptr : *mut CUdeviceptr, bytesize : usize) -> CUresult;

    fn cuMemFreeHost(p : *mut c_void) -> CUresult;
    fn cuMemFree_v2(p : CUdeviceptr) -> CUresult;
    fn cuMemcpy(dst_p : CUdeviceptr, src : CUdeviceptr, bytesize : usize) -> CUresult;

    fn cuLaunchKernel(f : CUfunction, grid_dim_x : u32, grid_dim_y : u32, grid_dim_z : u32, block_dim_x : u32, block_dim_y : u32, block_dim_z : u32, shared_mem_bytes : u32, h_stream : CUstream, kernel_params : *mut *mut c_void, extra : *mut *mut c_void) -> CUresult;
    fn cuCtxSynchronize() -> CUresult;
}

fn main() {
    let n: usize = 8;
    let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..n).map(|i| (i as f32) * 10.0).collect();
    let mut c: Vec<f32> = vec![0.0; n];

    unsafe {

        let mut device: CUdevice = 0;
        let mut device_name : [u8; 256] = [0; 256];
        let mut device_mem_bytes : usize = 0;
        let mut pctx : CUcontext = ptr::null_mut();

        let fname  = CString::new("./vec_add.ptx").unwrap();
        let mut module : CUmodule = ptr::null_mut();
        let function_name = CString::new("vecAdd2").unwrap();
        let mut function : CUfunction = ptr::null_mut();

        //flag 0x04 = CU_CTX_SCHED_BLOCKING_SYNC (Set blocking synchronization as default scheduling)
        let ctx_flags : u32 = 0x04;
        //Init Cuda
        check(cuInit(0),"cudaInit");

        //Get the GPU
        check(cuDeviceGet(&mut device, 0), "cuDeviceGet");

        check(cuDeviceGetName(device_name.as_mut_ptr(),256,device), "cuDeviceGetName");

        check(cuDeviceTotalMem_v2(&mut device_mem_bytes,device),"cuDeviceGetTotalMem");

        println!("Device {} with {} MiB", String::from_utf8(device_name.to_vec()).unwrap(),device_mem_bytes/1024/1024);

        //Create the context on the gpu for the cuda program to run
        check(cuCtxCreate_v2(&mut pctx,ctx_flags,device), "cuCtxCreate");

        //Load the ptx file
        check(cuModuleLoad(&mut module, fname.as_ptr()),"cuModuleLoad");

        //Get the function needed
        check(cuModuleGetFunction(&mut function, module, function_name.as_ptr()),"cuModuleGetFunction");


        //Allocate Memory
        let array_size = 2_073_600;
        let mut ptr_a : *mut c_float = ptr::null_mut();
        let mut ptr_b : *mut c_float = ptr::null_mut();
        let mut ptr_c : *mut c_float = ptr::null_mut();


        let mut ptr_a_cpu : CUdeviceptr = ptr::null_mut();
        let mut ptr_b_cpu : CUdeviceptr = ptr::null_mut();
        let mut ptr_c_cpu : CUdeviceptr = ptr::null_mut();

        println!("Size {}",array_size*size_of::<c_float>());

        check(cuMemAllocHost_v2((&mut ptr_a) as *mut *mut c_float as *mut  *mut c_void , array_size*size_of::<c_float>()),"cuMemAllocHost_v2");
        check(cuMemAllocHost_v2((&mut ptr_b) as *mut *mut c_float as *mut  *mut c_void , array_size*size_of::<c_float>()),"cuMemAllocHost_v2");
        check(cuMemAllocHost_v2((&mut ptr_c) as *mut *mut c_float as *mut  *mut c_void , array_size*size_of::<c_float>()),"cuMemAllocHost_v2");

        check(cuMemAlloc_v2(&mut ptr_a_cpu, array_size*size_of::<c_float>()),"cuMemAlloc_v2");
        check(cuMemAlloc_v2(&mut ptr_b_cpu, array_size*size_of::<c_float>()),"cuMemAlloc_v2");
        check(cuMemAlloc_v2(&mut ptr_c_cpu, array_size*size_of::<c_float>()),"cuMemAlloc_v2");

        for i in 0..array_size{
            *(ptr_a.add(i)) = i as c_float;
            *(ptr_b.add(i)) = (i*2) as c_float;
        }


        check(cuMemcpy(ptr_a_cpu,ptr_a as CUdeviceptr,array_size*size_of::<c_float>()),"cuMemcpy");
        check(cuMemcpy(ptr_b_cpu,ptr_b as CUdeviceptr,array_size*size_of::<c_float>()),"cuMemcpy");

        let mut params : [*mut c_void; 4] = [
            &ptr_a_cpu as *const _ as *mut c_void,
            &ptr_b_cpu as *const _ as *mut c_void,
            &ptr_c_cpu as *const _ as *mut c_void,
            &(array_size as i32) as *const _ as *mut c_void,];

        let thread_per_blocks = 256;
        let blocks = ((array_size as u32) + thread_per_blocks - 1) / thread_per_blocks;
        let start = time::Instant::now();
        check(cuLaunchKernel(function,blocks,1,1, thread_per_blocks,1,1, 0, ptr::null_mut(),params.as_mut_ptr(),ptr::null_mut()),"cuLaunchKernel");
        check(cuCtxSynchronize(),"cuCtxSynchronize");
        println!("Time Gpu take = {} micro sec",time::Instant::now().duration_since(start).as_micros());

        check(cuMemcpy(ptr_c as CUdeviceptr,ptr_c_cpu ,array_size*size_of::<c_float>()),"cuMemcpy");



        //print!("c = [");
        //for i in 0..array_size{
        //    print!("{},", *(ptr_c.add(i)))
        //}
        //println!("]");


        check(cuMemFree_v2(ptr_a_cpu),"cuMemFree");
        check(cuMemFree_v2(ptr_b_cpu),"cuMemFree");
        check(cuMemFree_v2(ptr_c_cpu),"cuMemFree");


        let start = time::Instant::now();
        for i in 0..array_size {
           if *(ptr_c.add(i)) != (*(ptr_a.add(i)) + *(ptr_b.add(i)))*2f32{
               panic!("cuMemDestroy");
           }
        }
        println!("Time Cpu take = {} micro sec",time::Instant::now().duration_since(start).as_micros());

        check(cuMemFreeHost(ptr_a as *mut c_void),"cuMemFreeHost");
        check(cuMemFreeHost(ptr_b as *mut c_void),"cuMemFreeHost");
        check(cuMemFreeHost(ptr_c as *mut c_void),"cuMemFreeHost");

        //Destroy context
        check(cuCtxDestroy_v2(pctx), "cuCtxDestroy");
    }
}