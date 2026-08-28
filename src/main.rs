use std::ffi::{c_void, CStr, CString};
use std::os::raw::{c_char, c_int};
use std::ptr;


type CUresult = c_int;
type CUdevice = c_int;
type CUcontext = *mut c_void;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;
type CUdeviceptr = u64;
type CUstream = *mut c_void;

/*

const RTLD_NOW: c_int = 2;
type CuInitFn = unsafe extern "C" fn(u32) -> CUresult;
type CuDeviceGetFn = unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult;
type CuDeviceGetNameFn = unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult;
type CuCtxCreateFn = unsafe extern "C" fn(*mut CUcontext, u32, CUdevice) -> CUresult;
type CuModuleLoadDataFn = unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult;
type CuModuleGetFunctionFn =
unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult;
type CuMemAllocFn = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult;
type CuMemcpyHtoDFn = unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult;
type CuMemcpyDtoHFn = unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
type CuMemFreeFn = unsafe extern "C" fn(CUdeviceptr) -> CUresult;
type CuLaunchKernelFn = unsafe extern "C" fn(
    CUfunction,
    u32,
    u32,
    u32, // grid dim x,y,z
    u32,
    u32,
    u32, // block dim x,y,z
    u32, // shared mem bytes
    CUstream,
    *mut *mut c_void, // kernel params
    *mut *mut c_void, // extra
) -> CUresult;
type CuCtxSynchronizeFn = unsafe extern "C" fn() -> CUresult;


struct Cuda {
    init: CuInitFn,
    device_get: CuDeviceGetFn,
    device_get_name: CuDeviceGetNameFn,
    ctx_create: CuCtxCreateFn,
    module_load_data: CuModuleLoadDataFn,
    module_get_function: CuModuleGetFunctionFn,
    mem_alloc: CuMemAllocFn,
    memcpy_htod: CuMemcpyHtoDFn,
    memcpy_dtoh: CuMemcpyDtoHFn,
    mem_free: CuMemFreeFn,
    launch_kernel: CuLaunchKernelFn,
    ctx_synchronize: CuCtxSynchronizeFn,
}

impl Cuda {
        Cuda {
            init: load_sym(handle, "cuInit"),
            device_get: load_sym(handle, "cuDeviceGet"),
            device_get_name: load_sym(handle, "cuDeviceGetName"),
            ctx_create: load_sym(handle, "cuCtxCreate_v2"),
            module_load_data: load_sym(handle, "cuModuleLoadData"),
            module_get_function: load_sym(handle, "cuModuleGetFunction"),
            mem_alloc: load_sym(handle, "cuMemAlloc_v2"),
            memcpy_htod: load_sym(handle, "cuMemcpyHtoD_v2"),
            memcpy_dtoh: load_sym(handle, "cuMemcpyDtoH_v2"),
            mem_free: load_sym(handle, "cuMemFree_v2"),
            launch_kernel: load_sym(handle, "cuLaunchKernel"),
            ctx_synchronize: load_sym(handle, "cuCtxSynchronize"),
        }
    }
}
*/

fn check(res: CUresult, what: &str) {
    if res != 0 {
        panic!("CUDA call '{what}' failed with error code {res}");
    }
}

const VEC_ADD_PTX: &str = r#"
.version 8.0
.target sm_52
.address_size 64

	// .globl	_Z6vecAddPfS_S_

.visible .entry _Z6vecAddPfS_S_(
	.param .u64 _Z6vecAddPfS_S__param_0,
	.param .u64 _Z6vecAddPfS_S__param_1,
	.param .u64 _Z6vecAddPfS_S__param_2
)
{
	.reg .f32 	%f<5>;
	.reg .b32 	%r<5>;
	.reg .b64 	%rd<11>;


	ld.param.u64 	%rd1, [_Z6vecAddPfS_S__param_0];
	ld.param.u64 	%rd2, [_Z6vecAddPfS_S__param_1];
	ld.param.u64 	%rd3, [_Z6vecAddPfS_S__param_2];
	cvta.to.global.u64 	%rd4, %rd3;
	cvta.to.global.u64 	%rd5, %rd2;
	cvta.to.global.u64 	%rd6, %rd1;
	mov.u32 	%r1, %tid.x;
	mov.u32 	%r2, %ntid.x;
	mov.u32 	%r3, %ctaid.x;
	mad.lo.s32 	%r4, %r2, %r3, %r1;
	mul.wide.s32 	%rd7, %r4, 4;
	add.s64 	%rd8, %rd6, %rd7;
	ld.global.f32 	%f1, [%rd8];
	add.s64 	%rd9, %rd5, %rd7;
	ld.global.f32 	%f2, [%rd9];
	add.f32 	%f3, %f1, %f2;
	add.f32 	%f4, %f3, %f3;
	add.s64 	%rd10, %rd4, %rd7;
	st.global.f32 	[%rd10], %f4;
	ret;

}

"#;

#[link(name = "cuda")]
unsafe extern "C" {
    fn cuInit(flags: u32) -> CUresult;
    fn cuDeviceGet(device : *mut CUdevice , ordinal : c_int) -> CUresult;
    fn cuDeviceGetName(name : *mut u8, len : c_int, dev : CUdevice) -> CUresult;
    fn cuDeviceTotalMem(bytes : *mut usize, dev : CUdevice) -> CUresult;
    fn cuDevicePrimaryCtxRetain(pctx : *mut CUcontext, dev : CUdevice) -> CUresult;
    fn cuDevicePrimaryCtxRelease(dev : CUdevice) -> CUresult;
    fn cuDevicePrimaryCtxReset(dev : CUdevice) -> CUresult;

    fn cuCtxCreate(pctx : &mut CUcontext, flags: u32, dev : CUdevice) -> CUresult;
    fn cuCtxDestroy(pctx : CUcontext) -> CUresult;

    fn cuModuleLoad(module : *mut CUmodule, fname : *const c_char) -> CUresult;
    fn cuModuleLoadData(module : *mut CUmodule, image : *const c_void) -> CUresult;
    fn cuModuleGetFunction(hfunc : &mut CUfunction, hmod : CUmodule, name : *const c_char) -> CUresult;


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
        let function_name = CString::new("_Z6vecAddPfS_S_").unwrap();
        let mut function : CUfunction = ptr::null_mut();

        check(cuInit(0),"cudaInit");

        check(cuDeviceGet(&mut device, 0), "cuDeviceGet");

        check(cuDeviceGetName(device_name.as_mut_ptr(),256,device), "cuDeviceGetName");

        check(cuDeviceTotalMem(&mut device_mem_bytes,device),"cuDeviceGetTotalMem");

        println!("Device {} with {} MiB", String::from_utf8(device_name.to_vec()).unwrap(),device_mem_bytes/1024/1024);

        //check(cuDevicePrimaryCtxRetain(&mut pctx,device),"cuDevicePrimaryCtxRetain");

        check(cuCtxCreate(&mut pctx,0,device), "cuCtxCreate");
        check(cuModuleLoad(&mut module, fname.as_ptr()),"cuModuleLoad");
        //let ptx_c = CString::new(VEC_ADD_PTX).unwrap();
        //check(cuModuleLoadData(&mut module, ptx_c.as_ptr() as *const c_void), "cuModuleLoadData");

        check(cuModuleGetFunction(&mut function, module, function_name.as_ptr()),"cuModuleGetFunction");

        //check(cuDevicePrimaryCtxRelease(device),"cuDevicePrimaryCtxRelease");
        check(cuCtxDestroy(pctx), "cuCtxDestroy");

        /*
        let bytes = n * std::mem::size_of::<f32>();
        let mut d_a: CUdeviceptr = 0;
        let mut d_b: CUdeviceptr = 0;
        let mut d_c: CUdeviceptr = 0;
        check((cuda.mem_alloc)(&mut d_a, bytes), "cuMemAlloc a");
        check((cuda.mem_alloc)(&mut d_b, bytes), "cuMemAlloc b");
        check((cuda.mem_alloc)(&mut d_c, bytes), "cuMemAlloc c");

        check(
            (cuda.memcpy_htod)(d_a, a.as_ptr() as *const c_void, bytes),
            "memcpy a",
        );
        check(
            (cuda.memcpy_htod)(d_b, b.as_ptr() as *const c_void, bytes),
            "memcpy b",
        );

        let n_i32 = n as i32;
        let mut params: [*mut c_void; 4] = [
            &d_a as *const _ as *mut c_void,
            &d_b as *const _ as *mut c_void,
            &d_c as *const _ as *mut c_void,
            &n_i32 as *const _ as *mut c_void,
        ];

        let threads_per_block: u32 = 256;
        let blocks = ((n as u32) + threads_per_block - 1) / threads_per_block;

        check(
            (cuda.launch_kernel)(
                function,
                blocks,
                1,
                1,
                threads_per_block,
                1,
                1,
                0,
                ptr::null_mut(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ),
            "cuLaunchKernel",
        );
        check((cuda.ctx_synchronize)(), "cuCtxSynchronize");

        check(
            (cuda.memcpy_dtoh)(c.as_mut_ptr() as *mut c_void, d_c, bytes),
            "memcpy c back",
        );

        (cuda.mem_free)(d_a);
        (cuda.mem_free)(d_b);
        (cuda.mem_free)(d_c);
         */
    }

    println!("a = {a:?}");
    println!("b = {b:?}");
    println!("c = {c:?}  (expected: a[i] + b[i])");
}