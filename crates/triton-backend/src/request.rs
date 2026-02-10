use crate::bindings;
use std::ffi::CStr;
use std::ptr;

/// Represents an Inference Request received from a client.
///
/// A request contains one or more input tensors (e.g., an image, a sentence).
/// You use this struct to retrieve the input data processing.
pub struct Request {
    pub(crate) ptr: *mut bindings::TRITONBACKEND_Request,
}

/// Represents a single Input Tensor within a Request.
///
/// Use this to inspect the shape, data type, and raw data bytes of the input.
pub struct InputTensor {
    name: String,
    data_type: bindings::TRITONSERVER_DataType,
    shape: Vec<i64>,
    
    /// The raw byte buffer of the tensor data.
    /// For example, if this is a UINT8 image of [H, W, 3], this buffer contains H*W*3 bytes.
    buffer: Vec<u8>, 
}

impl InputTensor {
    /// Returns the data type of the tensor (e.g., UINT8, FP32).
    pub fn data_type(&self) -> bindings::TRITONSERVER_DataType {
        self.data_type
    }
    
    /// Returns the shape of the tensor as a slice of dimensions (e.g., `[1, 224, 224, 3]`).
    pub fn shape(&self) -> &Vec<i64> {
        &self.shape
    }
    
    /// Returns the raw data buffer. 
    /// You typically cast this to a slice of your expected type (e.g., `&[u8]` or `&[f32]`).
    pub fn buffer(&self) -> &Vec<u8> {
        &self.buffer
    }
}

impl Request {
    pub fn new(ptr: *mut bindings::TRITONBACKEND_Request) -> Self {
        Self { ptr }
    }

    /// Retrieves an input tensor by name.
    ///
    /// The `name` must match the input name defined in `config.pbtxt` (e.g., "INPUT0").
    /// Returns `None` if the input is missing or if an error occurs.
    pub fn input(&self, name: &str) -> Option<InputTensor> {
        unsafe {
             let c_name = std::ffi::CString::new(name).ok()?;
             let mut input_ptr: *mut bindings::TRITONBACKEND_Input = ptr::null_mut();
             
             // ... implementation details omitted for doc brevity ...
             let err = bindings::TRITONBACKEND_RequestInput(self.ptr, c_name.as_ptr(), &mut input_ptr);
             if !err.is_null() {
                 bindings::TRITONSERVER_ErrorDelete(err);
                 return None;
             }
             if input_ptr.is_null() {
                 return None;
             }

             // Get Input Properties
             let mut name_ptr: *const i8 = ptr::null();
             let mut dtype: bindings::TRITONSERVER_DataType = bindings::TRITONSERVER_DataType::TRITONSERVER_TYPE_INVALID;
             let mut shape_ptr: *const i64 = ptr::null();
             let mut dims_count: u32 = 0;
             let mut byte_size: u32 = 0;
             let mut buffer_count: u32 = 0;

             let err = bindings::TRITONBACKEND_InputProperties(
                 input_ptr, &mut name_ptr, &mut dtype, &mut shape_ptr, &mut dims_count, &mut byte_size, &mut buffer_count
             );
             if !err.is_null() {
                 bindings::TRITONSERVER_ErrorDelete(err);
                 return None;
             }

             // Retrieve buffer details. 
             // Note: Triton supports scattered buffers, but we currently assume a single contiguous buffer for simplicity.
             let mut buffer_ptr: *const std::ffi::c_void = ptr::null();
             let mut buffer_byte_size: usize = 0;
             let mut memory_type = bindings::TRITONSERVER_MemoryType::TRITONSERVER_MEMORY_CPU;
             let mut memory_type_id: i64 = 0;

             let err = bindings::TRITONBACKEND_InputBuffer(
                 input_ptr, 0, &mut buffer_ptr, &mut buffer_byte_size, &mut memory_type, &mut memory_type_id
             );
              if !err.is_null() {
                 bindings::TRITONSERVER_ErrorDelete(err);
                 return None;
             }
            
            // Create InputTensor.
            // We copy the data into a Rust Vec<u8> for safety and ownership management.
            let mut data = vec![0u8; buffer_byte_size];
            if !buffer_ptr.is_null() {
                std::ptr::copy_nonoverlapping(buffer_ptr as *const u8, data.as_mut_ptr(), buffer_byte_size);
            }
            
            let shape_slice = std::slice::from_raw_parts(shape_ptr, dims_count as usize);

            Some(InputTensor {
                name: CStr::from_ptr(name_ptr).to_string_lossy().into_owned(),
                data_type: dtype,
                shape: shape_slice.to_vec(),
                buffer: data,
            })
        }
    }
}
