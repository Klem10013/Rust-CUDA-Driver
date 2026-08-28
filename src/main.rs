use std::ffi::{c_void, CStr, CString};
use std::os::raw::{c_char, c_int};
use std::ptr;


type CUresult = c_int;
type CUdevice = c_int;
type CUcontext = *mut c_void;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;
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

    }

    println!("a = {a:?}");
    println!("b = {b:?}");
    println!("c = {c:?}  (expected: a[i] + b[i])");
}