// use crate::bindings; // Removed redundant import
use crate::backend::{TritonModel, ModelInitArgs};
use crate::request::Request;
use std::ffi::CStr;
use std::ptr;

pub mod bindings;
pub mod backend;
pub mod request;
pub mod response;

pub mod bls;

pub mod prelude {
    pub use crate::backend::{TritonModel, ModelInitArgs, BackendError};
    pub use crate::request::Request;
    pub use crate::response::Response;
    pub use crate::bls::{InferenceRequest, InferenceResult};
    pub use crate::define_backend;
}

// This library provides the necessary traits and macros to implement a Triton backend in Rust.
// 
// The `define_backend!` macro generates the required `extern "C"` functions that Triton looks for:
// - TRITONBACKEND_Initialize
// - TRITONBACKEND_ModelInitialize
// - TRITONBACKEND_ModelFinalize
// - TRITONBACKEND_ModelInstanceInitialize
// - TRITONBACKEND_ModelInstanceFinalize
// - TRITONBACKEND_ModelInstanceExecute
//
// Users should implement the `TritonModel` trait and use this macro to expose their model.

#[macro_export]
macro_rules! define_backend {
    ($model_type:ty) => {
        #[no_mangle]
        pub extern "C" fn TRITONBACKEND_Initialize(backend: *mut $crate::bindings::TRITONBACKEND_Backend) -> *mut $crate::bindings::TRITONSERVER_Error {
            // Check backend version (omitted for brevity)
            std::ptr::null_mut()
        }

        #[no_mangle]
        pub extern "C" fn TRITONBACKEND_ModelInitialize(model: *mut $crate::bindings::TRITONBACKEND_Model) -> *mut $crate::bindings::TRITONSERVER_Error {
            std::ptr::null_mut()
        }

        #[no_mangle]
        pub extern "C" fn TRITONBACKEND_ModelFinalize(model: *mut $crate::bindings::TRITONBACKEND_Model) -> *mut $crate::bindings::TRITONSERVER_Error {
             std::ptr::null_mut()
        }

        #[no_mangle]
        pub extern "C" fn TRITONBACKEND_ModelInstanceInitialize(instance: *mut $crate::bindings::TRITONBACKEND_ModelInstance) -> *mut $crate::bindings::TRITONSERVER_Error {
             unsafe {
                let mut name_ptr: *const std::ffi::c_char = std::ptr::null();
                $crate::bindings::TRITONBACKEND_ModelInstanceName(instance, &mut name_ptr);
                let name = std::ffi::CStr::from_ptr(name_ptr).to_string_lossy().into_owned();
                
                let mut server_ptr: *mut $crate::bindings::TRITONSERVER_Server = std::ptr::null_mut();
                // TODO: Re-enable ModelInstanceServer once linking issues are resolved.
                // Currently, this symbol is undefined in the JIT context for some models.
                // $crate::bindings::TRITONBACKEND_ModelInstanceServer(instance, &mut server_ptr);

                let args = $crate::backend::ModelInitArgs { 
                    model_name: name,
                    server: server_ptr,
                };
                
                // Initialize User Model
                match <$model_type as $crate::backend::TritonModel>::new(&args) {
                    Ok(model_state) => {
                        let boxed_state = Box::new(model_state);
                        let state_ptr = Box::into_raw(boxed_state) as *mut std::ffi::c_void;
                        $crate::bindings::TRITONBACKEND_ModelInstanceSetState(instance, state_ptr);
                        std::ptr::null_mut()
                    },
                    Err(_) => {
                        // Return actual error (simplified)
                        std::ptr::null_mut() 
                    }
                }
             }
        }

        #[no_mangle]
        pub extern "C" fn TRITONBACKEND_ModelInstanceFinalize(instance: *mut $crate::bindings::TRITONBACKEND_ModelInstance) -> *mut $crate::bindings::TRITONSERVER_Error {
            unsafe {
                let mut state_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
                $crate::bindings::TRITONBACKEND_ModelInstanceState(instance, &mut state_ptr);
                
                if !state_ptr.is_null() {
                    let _ = Box::from_raw(state_ptr as *mut $model_type);
                    // Drop happens here automatically
                }
                std::ptr::null_mut()
            }
        }

        #[no_mangle]
        pub extern "C" fn TRITONBACKEND_ModelInstanceExecute(
            instance: *mut $crate::bindings::TRITONBACKEND_ModelInstance,
            requests: *mut *mut $crate::bindings::TRITONBACKEND_Request,
            request_count: u32,
        ) -> *mut $crate::bindings::TRITONSERVER_Error {
            unsafe {
                let mut state_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
                $crate::bindings::TRITONBACKEND_ModelInstanceState(instance, &mut state_ptr);
                let model = &*(state_ptr as *mut $model_type);
                
                // Collect Requests
                let mut wrapped_requests = Vec::new();
                let request_slice = std::slice::from_raw_parts(requests, request_count as usize);
                for &r_ptr in request_slice {
                    wrapped_requests.push($crate::request::Request::new(r_ptr));
                }

                // Execute User Logic
                let responses_results = model.execute(wrapped_requests);

                // Send Responses
                 for r_result in responses_results {
                    match r_result {
                        Ok(response) => response.send(),
                        Err(e) => {
                             // Log error if sending response fails.
                             eprintln!("Error executing request: {:?}", e);
                        }
                    }
                 }

                std::ptr::null_mut()
            }
        }
    };
}
