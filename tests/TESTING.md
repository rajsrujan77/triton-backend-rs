# Testing the Rust Triton Backend

This directory contains the necessary infrastructure to build, deploy, and test the custom Rust backend for Triton Inference Server. The tests verify that the backend can dynamically compile (JIT) and execute a Rust model (`simple_model`).

## Directory Structure

- **`Dockerfile`**: Defines the Docker image for the test environment. It:
  - Installs Rust and dependencies.
  - Builds the `rust-backend` (the runner).
  - Copies the `triton-backend` source (the SDK).
  - Sets up the `simple_model` in the model repository.
- **`run_test.sh`**: An automated script that orchestrates the entire testing workflow (build -> run server -> run client -> verify).
- **`test_client.py`**: A Python client script that sends an inference request to the server and verifies the output shape.
- **`model_repository/`**: Contains the source code and configuration for the test model (`simple_model`).

## Prerequisites

- **Docker**: Must be installed and running.
- **Python 3**: Required to run the test client if running manually (the `run_test.sh` script uses your local python environment).
- **Triton Client**: `tritonclient[http]` python package (installed in your environment).

## Running Tests (Automated)

The easiest way to run the tests is using the provided shell script. It handles building the Docker image from the project root context and managing the container lifecycle.

1.  **Navigate to the `tests` directory**:
    ```bash
    cd tests
    ```

2.  **Run the script**:
    ```bash
    ./run_test.sh
    ```

**What happens:**
1.  Isolates the build context to the project root.
2.  Builds the `triton-rust-jit` Docker image.
3.  Starts a container named `triton-jit-test`.
4.  Waits for the Triton Server to become healthy (HTTP 200 on `/v2/health/ready`).
5.  Executes `test_client.py`.
6.  Prints "SUCCESS" if the inference output matches expectations.

## Running Tests (Manual)

If you need to debug or prefer running steps manually, follow these instructions. **Ensure you run these commands from the project root** (one level up from this directory).

### 1. Build the Docker Image
```bash
docker build -f tests/Dockerfile -t triton-rust-jit .
```

### 2. Start the Triton Server
Run the container, exposing the necessary ports (8000: HTTP, 8001: GRPC, 8002: Metrics).
```bash
docker run --rm --name triton-jit-debug \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  triton-rust-jit
```
*Note: Add `--log-verbose=1` to the command arguments for detailed backend logs.*

### 3. Run the Inference Client
In a separate terminal (while the server is running):
```bash
python3 tests/test_client.py
```

## Troubleshooting

- **Server fails to start**:
  - Check the container logs: `docker logs triton-jit-debug`.
  - Look for "RustBackend Error" or linker errors (e.g., "undefined symbol").
  - Ensure the `simple_model` compiled successfully (logs will show "Compiling model at...").

- **Client Timeout**:
  - This usually means the backend received the request but failed to send a `FINAL` response.
  - Check if `Response::send` is using the correct flag (`1`).

- **Compilation Errors**:
  - If the JIT compilation fails, the error variants will be logged to stderr.
  - You can inspect the compiled artifacts inside the container at `/opt/tritonserver/model_repository/simple_model/1/target/release`.
