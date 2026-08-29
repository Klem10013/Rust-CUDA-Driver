use std::ffi::{c_void, CStr, CString};
use std::os::raw::{c_char, c_float, c_int};
use std::ptr;
use std::mem::size_of;

const ERROR_PANIC : bool = false;

type CUresult = c_int;
type CUdevice = c_int;
type CUcontext = *mut c_void;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;
type CUdeviceptr = *mut c_void;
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

    fn cuGetErrorString(error : CUresult, pStr : *mut *const c_char ) -> *const c_char;

    fn cuMemAllocHost_v2(host_p : *mut *mut c_void, bytesize : usize) -> CUresult;
    fn cuMemAlloc_v2(device_ptr : *mut CUdeviceptr, bytessize : usize) -> CUresult;

    fn cuMemFreeHost(p : *mut c_void) -> CUresult;
    fn cuMemFree_v2(p : CUdeviceptr) -> CUresult;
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

        //Allocate Memory
        let ptr_a : *mut c_float = ptr::null_mut();
        let ptr_b : *mut c_float = ptr::null_mut();
        let ptr_c : *mut c_float = ptr::null_mut();

        let mut ptr_a_cpu : CUdeviceptr = ptr::null_mut();
        let mut ptr_b_cpu : CUdeviceptr = ptr::null_mut();
        let mut ptr_c_cpu : CUdeviceptr = ptr::null_mut();

        check(cuMemAllocHost_v2(&mut (ptr_a as *mut c_void) , 10*size_of::<c_float>()),"cuMemAllocHost_v2");
        check(cuMemAllocHost_v2(&mut (ptr_b as *mut c_void) , 10*size_of::<c_float>()),"cuMemAllocHost_v2");
        check(cuMemAllocHost_v2(&mut (ptr_c as *mut c_void) , 10*size_of::<c_float>()),"cuMemAllocHost_v2");

        check(cuMemAlloc_v2(&mut ptr_a_cpu, 10*size_of::<c_float>()),"cuMemAlloc_v2");
        check(cuMemAlloc_v2(&mut ptr_b_cpu, 10*size_of::<c_float>()),"cuMemAlloc_v2");
        check(cuMemAlloc_v2(&mut ptr_c_cpu, 10*size_of::<c_float>()),"cuMemAlloc_v2");


        check(cuMemFreeHost(ptr_a as *mut c_void),"cuMemFreeHost");
        check(cuMemFreeHost(ptr_b as *mut c_void),"cuMemFreeHost");
        check(cuMemFreeHost(ptr_c as *mut c_void),"cuMemFreeHost");

        check(cuMemFree_v2(ptr_a_cpu),"cuMemFree");
        check(cuMemFree_v2(ptr_b_cpu),"cuMemFree");
        check(cuMemFree_v2(ptr_c_cpu),"cuMemFree");
        //Load the ptx file
        check(cuModuleLoad(&mut module, fname.as_ptr()),"cuModuleLoad");

        //Get the function needed
        check(cuModuleGetFunction(&mut function, module, function_name.as_ptr()),"cuModuleGetFunction");

        //Destroy context
        check(cuCtxDestroy_v2(pctx), "cuCtxDestroy");

    }

    println!("a = {a:?}");
    println!("b = {b:?}");
    println!("c = {c:?}  (expected: a[i] + b[i])");
}