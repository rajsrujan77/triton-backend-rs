use crate::bindings;
use crate::request::Request;
use crate::response::Response;
use thiserror::Error;

#[derive(Error, Debug)]
pub enum BackendError {
    #[error("Triton Error: {0}")]
    Triton(String),
    #[error("Unknown Error")]
    Unknown,
}

/// Argument passed to the `new` method of `TritonModel`.
/// It contains context about the model instance being initialized.
pub struct ModelInitArgs {
    /// The name of the model (e.g., "simple_model").
    pub model_name: String,
    
    /// A raw pointer to the `TRITONSERVER_Server` object.
    /// This is used for advanced features like BLS (Business Logic Scripting),
    /// allowing your model to query other models.
    pub server: *mut crate::bindings::TRITONSERVER_Server,
}

/// The main trait that every Rust model must implement.
///
/// This trait defines the lifecycle of a model instance: 
/// initialization (`new`) and execution (`execute`).
pub trait TritonModel: Sized {
    /// Initializes a new instance of the model.
    ///
    /// This is called once when Triton loads the model instance.
    /// Use this to load weights, configuration files, or setup resources.
    ///
    /// # Arguments
    /// * `args` - Initialization arguments including model name and server pointer.
    fn new(args: &ModelInitArgs) -> Result<Self, BackendError>;
    
    /// Executes the model inference for a batch of requests.
    ///
    /// This is the core logic of your model. Triton batches requests together
    /// for efficiency. You must process all `requests` and return a `Response` (or Error)
    /// for each one, in the same order.
    ///
    /// # Arguments
    /// * `requests` - A vector of `Request` objects containing inputs.
    ///
    /// # Returns
    /// * A vector of Results, where each Result corresponds to a request at the same index.
    fn execute(&self, requests: Vec<Request>) -> Vec<Result<Response, BackendError>>;
}

