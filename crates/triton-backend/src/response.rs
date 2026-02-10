use crate::bindings;
use crate::request::Request;
use std::ptr;
use std::ffi::CString;

/// Represents an Inference Response to be sent back to the client.
pub struct Response {
    ptr: *mut bindings::TRITONBACKEND_Response,
}

impl Response {
    /// Creates a new Response object associated with a specific Request.
    /// You must create exactly one Response for every Request received.
    pub fn new(request: &Request) -> Self {
        unsafe {
            let mut ptr: *mut bindings::TRITONBACKEND_Response = ptr::null_mut();
            let err = bindings::TRITONBACKEND_ResponseNew(&mut ptr, request.ptr);
            if !err.is_null() {
                 bindings::TRITONSERVER_ErrorDelete(err);
                 // Panic on response creation failure as we cannot recover or report error otherwise
                 panic!("Failed to create response");
            }
            Self { ptr }
        }
    }

    /// Adds an output tensor to the response.
    ///
    /// # Arguments
    /// * `name` - The name of the output (must match `config.pbtxt`, e.g., "OUTPUT0").
    /// * `dtype` - The data type of the output (e.g., `INT64`).
    /// * `shape` - The dimensions of the output tensor.
    /// * `data` - The raw bytes of the output data. 
    ///
    /// This method asks Triton to allocate a buffer, then copies your `data` into it.
    pub fn add_output(&mut self, name: &str, dtype: bindings::TRITONSERVER_DataType, shape: &[i64], data: &[u8]) {
        unsafe {
            let c_name = CString::new(name).unwrap();
            let mut output_ptr: *mut bindings::TRITONBACKEND_Output = ptr::null_mut();
            
            // 1. Declare Output
            let err = bindings::TRITONBACKEND_ResponseOutput(
                self.ptr, 
                &mut output_ptr, 
                c_name.as_ptr(), 
                dtype, 
                shape.as_ptr(), 
                shape.len() as u32
            );
             if !err.is_null() {
                 bindings::TRITONSERVER_ErrorDelete(err);
                 return;
             }

            // 2. Allocate Buffer (Asking Triton for buffer)
            let mut out_buffer_ptr: *mut std::ffi::c_void = ptr::null_mut();
            let mut memory_type = bindings::TRITONSERVER_MemoryType::TRITONSERVER_MEMORY_CPU;
            let mut memory_type_id: i64 = 0;
            
            let err = bindings::TRITONBACKEND_OutputBuffer(
                output_ptr, 
                &mut out_buffer_ptr, 
                data.len(), 
                &mut memory_type, 
                &mut memory_type_id
            );
             if !err.is_null() {
                 bindings::TRITONSERVER_ErrorDelete(err);
                 return;
             }
            
            // 3. Copy Data
            if !out_buffer_ptr.is_null() {
                 std::ptr::copy_nonoverlapping(data.as_ptr(), out_buffer_ptr as *mut u8, data.len());
            }
        }
    }

    pub fn send(self) {
        unsafe {
            let error: *mut bindings::TRITONSERVER_Error = ptr::null_mut();
            
            // Mark the response as complete (FINAL)
            // TRITONSERVER_RESPONSE_COMPLETE_FINAL = 1
            let err = bindings::TRITONBACKEND_ResponseSend(self.ptr, 1, error); 
             if !err.is_null() {
                 bindings::TRITONSERVER_ErrorDelete(err);
             }
        }
    }
}
