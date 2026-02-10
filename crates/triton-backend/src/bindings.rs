#![allow(non_upper_case_globals)]
#![allow(non_camel_case_types)]
#![allow(non_snake_case)]

use libc::{c_char, c_void, size_t, uint32_t, int64_t};

pub type TRITONSERVER_Error = c_void;
pub type TRITONBACKEND_Backend = c_void;
pub type TRITONBACKEND_Model = c_void;
pub type TRITONBACKEND_ModelInstance = c_void;
pub type TRITONBACKEND_Request = c_void;
pub type TRITONBACKEND_Response = c_void;
pub type TRITONBACKEND_Input = c_void;
pub type TRITONBACKEND_Output = c_void;
pub type TRITONSERVER_Message = c_void;
pub type TRITONSERVER_Server = c_void;
pub type TRITONSERVER_InferenceRequest = c_void;
pub type TRITONSERVER_InferenceResponse = c_void;
pub type TRITONSERVER_ResponseAllocator = c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TRITONSERVER_DataType {
    TRITONSERVER_TYPE_INVALID,
    TRITONSERVER_TYPE_BOOL,
    TRITONSERVER_TYPE_UINT8,
    TRITONSERVER_TYPE_UINT16,
    TRITONSERVER_TYPE_UINT32,
    TRITONSERVER_TYPE_UINT64,
    TRITONSERVER_TYPE_INT8,
    TRITONSERVER_TYPE_INT16,
    TRITONSERVER_TYPE_INT32,
    TRITONSERVER_TYPE_INT64,
    TRITONSERVER_TYPE_FP16,
    TRITONSERVER_TYPE_FP32,
    TRITONSERVER_TYPE_FP64,
    TRITONSERVER_TYPE_BYTES,
    TRITONSERVER_TYPE_BF16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TRITONSERVER_MemoryType {
    TRITONSERVER_MEMORY_CPU,
    TRITONSERVER_MEMORY_CPU_PINNED,
    TRITONSERVER_MEMORY_GPU,
}

extern "C" {
    // Backend API
    pub fn TRITONBACKEND_BackendName(backend: *mut TRITONBACKEND_Backend, name: *mut *const c_char) -> *mut TRITONSERVER_Error;
    
    // Model API
    pub fn TRITONBACKEND_ModelName(model: *mut TRITONBACKEND_Model, name: *mut *const c_char) -> *mut TRITONSERVER_Error;
    
    // ModelInstance API
    pub fn TRITONBACKEND_ModelInstanceName(instance: *mut TRITONBACKEND_ModelInstance, name: *mut *const c_char) -> *mut TRITONSERVER_Error;
    pub fn TRITONBACKEND_ModelInstanceSetState(instance: *mut TRITONBACKEND_ModelInstance, state: *mut c_void) -> *mut TRITONSERVER_Error;
    pub fn TRITONBACKEND_ModelInstanceState(instance: *mut TRITONBACKEND_ModelInstance, state: *mut *mut c_void) -> *mut TRITONSERVER_Error;
    pub fn TRITONBACKEND_ModelInstanceServer(instance: *mut TRITONBACKEND_ModelInstance, server: *mut *mut TRITONSERVER_Server) -> *mut TRITONSERVER_Error;
    pub fn TRITONBACKEND_ModelInstanceModel(instance: *mut TRITONBACKEND_ModelInstance, model: *mut *mut TRITONBACKEND_Model) -> *mut TRITONSERVER_Error;

    
    // Request API
    pub fn TRITONBACKEND_RequestInputCount(request: *mut TRITONBACKEND_Request, count: *mut uint32_t) -> *mut TRITONSERVER_Error;
    pub fn TRITONBACKEND_RequestInputName(request: *mut TRITONBACKEND_Request, index: uint32_t, name: *mut *const c_char) -> *mut TRITONSERVER_Error;
    pub fn TRITONBACKEND_RequestInput(request: *mut TRITONBACKEND_Request, name: *const c_char, input: *mut *mut TRITONBACKEND_Input) -> *mut TRITONSERVER_Error;
    
    // Input API
    pub fn TRITONBACKEND_InputProperties(
        input: *mut TRITONBACKEND_Input,
        name: *mut *const c_char,
        datatype: *mut TRITONSERVER_DataType,
        shape: *mut *const int64_t,
        dims_count: *mut uint32_t,
        byte_size: *mut uint32_t,
        buffer_count: *mut uint32_t
    ) -> *mut TRITONSERVER_Error;
    
    pub fn TRITONBACKEND_InputBuffer(
        input: *mut TRITONBACKEND_Input,
        index: uint32_t,
        buffer: *mut *const c_void,
        buffer_byte_size: *mut size_t,
        memory_type: *mut TRITONSERVER_MemoryType,
        memory_type_id: *mut int64_t
    ) -> *mut TRITONSERVER_Error;

    // Response API
    pub fn TRITONBACKEND_ResponseNew(response: *mut *mut TRITONBACKEND_Response, request: *mut TRITONBACKEND_Request) -> *mut TRITONSERVER_Error;
    pub fn TRITONBACKEND_ResponseOutput(
        response: *mut TRITONBACKEND_Response,
        output: *mut *mut TRITONBACKEND_Output,
        name: *const c_char,
        datatype: TRITONSERVER_DataType,
        shape: *const int64_t,
        dims_count: uint32_t
    ) -> *mut TRITONSERVER_Error;
    
    pub fn TRITONBACKEND_OutputBuffer(
        output: *mut TRITONBACKEND_Output,
        buffer: *mut *mut c_void,
        buffer_byte_size: size_t,
        memory_type: *mut TRITONSERVER_MemoryType,
        memory_type_id: *mut int64_t
    ) -> *mut TRITONSERVER_Error;

    pub fn TRITONBACKEND_ResponseSend(
        response: *mut TRITONBACKEND_Response,
        flags: uint32_t,
        error: *mut TRITONSERVER_Error
    ) -> *mut TRITONSERVER_Error;

    // Error API
    pub fn TRITONSERVER_ErrorDelete(error: *mut TRITONSERVER_Error);
    pub fn TRITONSERVER_ErrorNew(code: u32, msg: *const c_char) -> *mut TRITONSERVER_Error;

    // BLS / Server API
    pub fn TRITONSERVER_ServerInferenceRequestNew(
        request: *mut *mut TRITONSERVER_InferenceRequest,
        server: *mut TRITONSERVER_Server,
        model_name: *const c_char,
        model_version: int64_t
    ) -> *mut TRITONSERVER_Error;

    pub fn TRITONSERVER_InferenceRequestSetId(
        request: *mut TRITONSERVER_InferenceRequest,
        id: *const c_char
    ) -> *mut TRITONSERVER_Error;

    pub fn TRITONSERVER_InferenceRequestAddInput(
        request: *mut TRITONSERVER_InferenceRequest,
        name: *const c_char,
        datatype: TRITONSERVER_DataType,
        shape: *const int64_t,
        dims_count: uint32_t
    ) -> *mut TRITONSERVER_Error;

    pub fn TRITONSERVER_InferenceRequestAppendInputData(
        request: *mut TRITONSERVER_InferenceRequest,
        name: *const c_char,
        base: *const c_void,
        byte_size: size_t,
        memory_type: TRITONSERVER_MemoryType,
        memory_type_id: int64_t
    ) -> *mut TRITONSERVER_Error;
    
    pub fn TRITONSERVER_InferenceRequestSetReleaseCallback(
        request: *mut TRITONSERVER_InferenceRequest,
        callback: Option<unsafe extern "C" fn(*mut TRITONSERVER_InferenceRequest, u32, *mut c_void)>,
        userp: *mut c_void
    ) -> *mut TRITONSERVER_Error;

    pub fn TRITONSERVER_ServerInferAsync(
        server: *mut TRITONSERVER_Server,
        request: *mut TRITONSERVER_InferenceRequest,
        allocator: *mut TRITONSERVER_ResponseAllocator,
        allocator_userp: *mut c_void,
        response_callback: Option<unsafe extern "C" fn(*mut TRITONSERVER_Server, *mut TRITONSERVER_InferenceResponse, *mut c_void)>,
        userp: *mut c_void
    ) -> *mut TRITONSERVER_Error;
    
    pub fn TRITONSERVER_InferenceResponseDelete(response: *mut TRITONSERVER_InferenceResponse) -> *mut TRITONSERVER_Error;
    pub fn TRITONSERVER_InferenceResponseError(response: *mut TRITONSERVER_InferenceResponse) -> *mut TRITONSERVER_Error;
    pub fn TRITONSERVER_InferenceResponseOutputCount(response: *mut TRITONSERVER_InferenceResponse, count: *mut u32) -> *mut TRITONSERVER_Error;
    // ... we would need Output iterator or getter. 
    // simplified: just Error check is good for step 1 of verification.

    // Allocator API
    pub fn TRITONSERVER_ResponseAllocatorNew(
        allocator: *mut *mut TRITONSERVER_ResponseAllocator,
        alloc_fn: Option<unsafe extern "C" fn(*mut TRITONSERVER_ResponseAllocator, *const c_char, size_t, TRITONSERVER_MemoryType, int64_t, *mut c_void, *mut *mut c_void, *mut size_t, *mut TRITONSERVER_MemoryType, *mut int64_t) -> *mut TRITONSERVER_Error>,
        release_fn: Option<unsafe extern "C" fn(*mut TRITONSERVER_ResponseAllocator, *mut c_void, *mut c_void, size_t, TRITONSERVER_MemoryType, int64_t) -> *mut TRITONSERVER_Error>,
        start_fn: Option<unsafe extern "C" fn(*mut TRITONSERVER_ResponseAllocator, *mut c_void) -> *mut TRITONSERVER_Error>
    ) -> *mut TRITONSERVER_Error;
}
