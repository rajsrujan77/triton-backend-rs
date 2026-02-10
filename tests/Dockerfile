# Use Triton Server as base image
FROM nvcr.io/nvidia/tritonserver:24.03-py3

# Install Rust
# We need standard tools for JIT compilation inside the container
RUN apt-get update && apt-get install -y curl build-essential
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
ENV PATH="/root/.cargo/bin:${PATH}"

WORKDIR /app

# Copy Workspace
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

# Build the generic rust-backend (The Runner)
# We only build rust-backend, triton-backend is a dependency
RUN cargo build --release -p rust-backend

# --- Setup Triton Environment ---

# 1. Install the Rust Backend (Runner)
RUN mkdir -p /opt/tritonserver/backends/rust_backend
RUN cp target/release/librust_backend.so /opt/tritonserver/backends/rust_backend/libtriton_rust_backend.so

# 2. Install the SDK Source for User Models
# We place it in a known location so user Cargo.toml can find it
RUN mkdir -p /opt/triton-backend
RUN cp -r crates/triton-backend/* /opt/triton-backend/

# 3. Setup Model Repository with Source Code
WORKDIR /opt/tritonserver/model_repository

# Simple Model
RUN mkdir -p simple_model/1
COPY tests/model_repository/simple_model/config.pbtxt simple_model/config.pbtxt
# We need to copy the *source* of simple_model.
# Since I haven't created "examples/simple-model" on disk yet (I skipped it in favor of putting it directly in repo),
# I will Create it now via COPY or just manually create files in the next step.
# For this Dockerfile, let's assume I will create `model_repository/simple_model/1/src` and `Cargo.toml` locally first.
COPY tests/model_repository/simple_model/1 simple_model/1/

# Expose ports
EXPOSE 8000 8001 8002

# Run Triton
CMD ["tritonserver", "--model-repository=/opt/tritonserver/model_repository"]
