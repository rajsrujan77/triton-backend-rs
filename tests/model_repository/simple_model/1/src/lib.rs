use triton_backend::prelude::*;

struct SimpleModel;

impl TritonModel for SimpleModel {
    fn new(args: &ModelInitArgs) -> Result<Self, BackendError> {
        println!("SimpleModel Initialized: {}", args.model_name);
        Ok(SimpleModel)
    }

    fn execute(&self, requests: Vec<Request>) -> Vec<Result<Response, BackendError>> {
        requests.into_iter().map(|req| {
            let mut response = Response::new(&req);
            
            // Logic: Get 'INPUT0', inspect shape, return shape as 'OUTPUT0'
            if let Some(input) = req.input("INPUT0") {
                let shape = input.shape();
                
                // Convert shape (Vec<i64>) to byte buffer
                let output_data: Vec<u8> = shape.iter()
                    .flat_map(|&dim| dim.to_ne_bytes().to_vec())
                    .collect();
                
                let output_shape = vec![shape.len() as i64];

                // Use the correct constant from bindings usually, but here we just pass generic
                // Assuming bindings access via prelude or direct crate if needed.
                // triton_backend::bindings::TRITONSERVER_DataType::TRITONSERVER_TYPE_INT64
                // But simplified:
                let dtype = triton_backend::bindings::TRITONSERVER_DataType::TRITONSERVER_TYPE_INT64;
                
                response.add_output(
                    "OUTPUT0",
                    dtype,
                    &output_shape,
                    &output_data
                );
            }

            Ok(response)
        }).collect()
    }
}

// Define the backend entry points
define_backend!(SimpleModel);
