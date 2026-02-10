import tritonclient.http as httpclient
import numpy as np

def test_simple_model():
    client = httpclient.InferenceServerClient(url="localhost:8000")
    
    # Create random image input [1, 224, 224, 3]
    input_data = np.random.randint(0, 255, (1, 224, 224, 3)).astype(np.uint8)
    
    inputs = [
        httpclient.InferInput("INPUT0", input_data.shape, "UINT8")
    ]
    inputs[0].set_data_from_numpy(input_data)
    
    outputs = [
        httpclient.InferRequestedOutput("OUTPUT0")
    ]
    
    # Infer
    res = client.infer(model_name="simple_model", inputs=inputs, outputs=outputs)
    
    # Verify Output
    output_data = res.as_numpy("OUTPUT0")
    print(f"Output Shape Data: {output_data}")
    
    expected = np.array([1, 224, 224, 3], dtype=np.int64)
    if np.array_equal(output_data, expected):
        print("SUCCESS: Output matches input shape!")
    else:
        print(f"FAILURE: Expected {expected}, got {output_data}")

if __name__ == "__main__":
    test_simple_model()
