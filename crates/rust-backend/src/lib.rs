use triton_backend::bindings;
use std::ffi::CStr;
use std::ptr;
use std::sync::{Mutex, Arc};
use std::collections::HashMap;

mod loader;
use loader::ModelLoader;

// Global state to hold loaded libraries properly. 
// Triton gives us a `void* state` in ModelInstanceInitialize, but we need to keep the Library loaded.
// 
// Structure:
// Backend: Global initialization (nothing to do usually).
// Model: When ModelInitialize is called, we can inspect parameters, but usually we just return success.
// ModelInstance: 
//   - Initialize: Compile & Load .so. Create the instance of the *inner* model.
//   - Execute: Forward to inner.
//   - Finalize: Drop inner.
//
// We need to store the `libloading::Library` in the instance state so it doesn't get unloaded.

struct InstanceState {
    library: Arc<libloading::Library>, // Keep library alive
    inner_state: *mut std::ffi::c_void, // Pointer to user model's state
}

#[no_mangle]
pub extern "C" fn TRITONBACKEND_Initialize(backend: *mut bindings::TRITONBACKEND_Backend) -> *mut bindings::TRITONSERVER_Error {
    eprintln!("RustBackend: TRITONBACKEND_Initialize called");
    // We could check backend version matching here.
    ptr::null_mut()
}

#[no_mangle]
pub extern "C" fn TRITONBACKEND_ModelInitialize(model: *mut bindings::TRITONBACKEND_Model) -> *mut bindings::TRITONSERVER_Error {
    eprintln!("RustBackend: TRITONBACKEND_ModelInitialize called");
    ptr::null_mut()
}

#[no_mangle]
pub extern "C" fn TRITONBACKEND_ModelFinalize(model: *mut bindings::TRITONBACKEND_Model) -> *mut bindings::TRITONSERVER_Error {
    eprintln!("RustBackend: TRITONBACKEND_ModelFinalize called");
    ptr::null_mut()
}


#[no_mangle]
pub extern "C" fn TRITONBACKEND_ModelInstanceInitialize(instance: *mut bindings::TRITONBACKEND_ModelInstance) -> *mut bindings::TRITONSERVER_Error {
    eprintln!("RustBackend: TRITONBACKEND_ModelInstanceInitialize called");
    unsafe {
        // 1. Get Model Name and Location
        // 1. Get Model Name to derive the repository path.
        // We first need to get the Model object from the Instance.
        let mut model: *mut bindings::TRITONBACKEND_Model = ptr::null_mut();
        bindings::TRITONBACKEND_ModelInstanceModel(instance, &mut model);

        // In the Triton C-API, we retrieve the model name to locate the artifacts.
        
        eprintln!("RustBackend: Calling TRITONBACKEND_ModelName");
        let mut name_ptr: *const std::ffi::c_char = ptr::null();
        bindings::TRITONBACKEND_ModelName(model, &mut name_ptr);
        let name_cstr = CStr::from_ptr(name_ptr);
        let name = name_cstr.to_string_lossy();
        eprintln!("RustBackend: Model Name: {}", name);
        
        // Construct the path to the model version directory.
        // Convention: /opt/tritonserver/model_repository/<model_name>/1
        let model_path = std::path::PathBuf::from("/opt/tritonserver/model_repository").join(name.as_ref()).join("1");
        
        eprintln!("RustBackend: Loading model source from {:?}", model_path);

        // 2. Compile and Load
        match ModelLoader::load(&model_path) {
            Ok(lib) => {
                let lib_arc = Arc::new(lib);
                
                eprintln!("RustBackend: Loading symbol TRITONBACKEND_ModelInstanceInitialize");
                let init_fn: libloading::Symbol<unsafe extern "C" fn(*mut bindings::TRITONBACKEND_ModelInstance) -> *mut bindings::TRITONSERVER_Error> 
                    = match unsafe { lib_arc.get(b"TRITONBACKEND_ModelInstanceInitialize") } {
                        Ok(sym) => sym,
                        Err(e) => {
                             eprintln!("RustBackend Error: Failed to load symbol TRITONBACKEND_ModelInstanceInitialize: {}", e);
                             return ptr::null_mut();
                        }
                    };
                
                eprintln!("RustBackend: Calling inner initialize");
                let err = init_fn(instance);
                if !err.is_null() {
                    eprintln!("RustBackend: Inner initialize returned error");
                    return err;
                }
                
                // 4. Preserve Inner State + Library
                // The inner initialize has set the state on the instance.
                // We need to Wrap it.
                let mut inner_state: *mut std::ffi::c_void = ptr::null_mut();
                bindings::TRITONBACKEND_ModelInstanceState(instance, &mut inner_state);
                
                let wrapper = Box::new(InstanceState {
                    library: lib_arc,
                    inner_state,
                });
                
                bindings::TRITONBACKEND_ModelInstanceSetState(instance, Box::into_raw(wrapper) as *mut std::ffi::c_void);
                
                eprintln!("RustBackend: Model instance initialized successfully");
                ptr::null_mut()
            },
            Err(e) => {
                let err_msg = format!("RustBackend Error: {}", e);
                eprintln!("{}", err_msg);
                let c_msg = std::ffi::CString::new(err_msg).unwrap();
                // Return generic error code 1 (UNKNOWN)
                bindings::TRITONSERVER_ErrorNew(1, c_msg.as_ptr())
            }
        }
    }
}

#[no_mangle]
pub extern "C" fn TRITONBACKEND_ModelInstanceExecute(
    instance: *mut bindings::TRITONBACKEND_ModelInstance,
    requests: *mut *mut bindings::TRITONBACKEND_Request,
    request_count: u32,
) -> *mut bindings::TRITONSERVER_Error {
    unsafe {
        // Unwrap Wrapper
        let mut wrapper_ptr: *mut std::ffi::c_void = ptr::null_mut();
        bindings::TRITONBACKEND_ModelInstanceState(instance, &mut wrapper_ptr);
        
        if wrapper_ptr.is_null() {
            let msg = std::ffi::CString::new("RustBackend: Model instance state is null (likely init failed)").unwrap();
            return bindings::TRITONSERVER_ErrorNew(1, msg.as_ptr());
        }

        let wrapper = &*(wrapper_ptr as *mut InstanceState);
        
        // Restore Inner State for the call
        // The inner logic expects ITS state to be in the instance.
        // We temporarily swap it.
        bindings::TRITONBACKEND_ModelInstanceSetState(instance, wrapper.inner_state);
        
        // Call Inner Execute
        eprintln!("RustBackend: Calling inner execute");
        let exec_fn: libloading::Symbol<unsafe extern "C" fn(*mut bindings::TRITONBACKEND_ModelInstance, *mut *mut bindings::TRITONBACKEND_Request, u32) -> *mut bindings::TRITONSERVER_Error> 
            = wrapper.library.get(b"TRITONBACKEND_ModelInstanceExecute").unwrap();
            
        let ret = exec_fn(instance, requests, request_count);
        eprintln!("RustBackend: Returned from inner execute");
        
        // Restore Wrapper State
        bindings::TRITONBACKEND_ModelInstanceSetState(instance, wrapper_ptr);
        
        ret
    }
}

#[no_mangle]
pub extern "C" fn TRITONBACKEND_ModelInstanceFinalize(instance: *mut bindings::TRITONBACKEND_ModelInstance) -> *mut bindings::TRITONSERVER_Error {
     unsafe {
        let mut wrapper_ptr: *mut std::ffi::c_void = ptr::null_mut();
        bindings::TRITONBACKEND_ModelInstanceState(instance, &mut wrapper_ptr);
        
        if !wrapper_ptr.is_null() {
            let wrapper = Box::from_raw(wrapper_ptr as *mut InstanceState);
            
            // Swap state for finalize
            bindings::TRITONBACKEND_ModelInstanceSetState(instance, wrapper.inner_state);
            
            let fin_fn: libloading::Symbol<unsafe extern "C" fn(*mut bindings::TRITONBACKEND_ModelInstance) -> *mut bindings::TRITONSERVER_Error> 
                = wrapper.library.get(b"TRITONBACKEND_ModelInstanceFinalize").unwrap();
            
            let _ = fin_fn(instance);
            
            // Wrapper and Library dropped here.
        }
        
        ptr::null_mut()
    }
}
