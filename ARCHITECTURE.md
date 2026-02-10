# Triton Rust Backend: The Ultimate Guide

Welcome! This document explains the **Triton Rust Backend** project. Whether you are new to Rust or new to Triton, this guide will help you understand how everything fits together.

---

## 🚀 What is this project?

This is a **custom backend** for the [NVIDIA Triton Inference Server](https://github.com/triton-inference-server/server).

Normally, to write a Rust backend for Triton, you have to:
1.  Write complex C-FFI code.
2.  Manually compile your code into a `.so` (Shared Object) file.
3.  Copy that file into specific directories.

**This project changes that.** It acts like a "Just-In-Time" (JIT) compiler.
You simply **write Rust source code** in your model repository, and when Triton starts, this backend **automatically compiles and loads your code**.

---

## 📂 Project Structure: The Two Main Parts

The project is split into two "crates" (Rust libraries) in the `crates/` directory.

### 1. `crates/triton-backend` (The SDK)
**"The Toolbelt"**

This is the library *you* use when writing a model. It hides all the scary C pointers and unsafe code behind nice, safe Rust structs.

*   **`src/lib.rs`**: The main entry point. Exports the `define_backend!` macro, which handles all the boilerplate setup for you.
*   **`src/backend.rs`**: Defines the `TritonModel` trait. Think of this as the "Contract". You promise to implement `new()` and `execute()`, and Triton promises to call them.
*   **`src/request.rs`**: A wrapper for incoming requests. It lets you easily get inputs like `request.input("image")` and check their shape/data.
*   **`src/response.rs`**: A wrapper for sending answers back. It handles memory allocation so you don't have to (which prevents memory leaks!).
*   **`src/bindings.rs`**: The raw C definitions. **Ignore this** unless you are debugging deep internals. It's the bridge to C++.

### 2. `crates/rust-backend` (The Engine)
**"The Runner"**

This is the actual backend loaded by Triton (`libtriton_rust_backend.so`). Its job is to find *your* code and run it.

*   **`src/lib.rs`**: Implements the Triton C-API hooks (`Initialize`, `Execute`, etc.). But instead of doing inference, it acts as a **Proxy**. It forwards everything to your loaded model.
*   **`src/loader.rs`**: The "Magician".
    1.  It looks at your model directory (e.g., `/models/my_model/1/`).
    2.  It sees `Cargo.toml`.
    3.  It runs `cargo build --release`.
    4.  It finds the generated `.so` file and loads it into memory using `libloading`.

---

## 🧬 Lifecycle of a Request

Here is what happens when a client sends a request to your model:

1.  **Client** sends HTTP Request (e.g., Image -> Input0).
2.  **Triton Server** receives it and groups it into a batch.
3.  **Triton** calls `TRITONBACKEND_ModelInstanceExecute` in **rust-backend**.
4.  **rust-backend** (The Proxy) looks up your compiled model.
5.  **rust-backend** calls `your_model.execute(requests)`.
6.  **Your Code**:
    *   You read `requests[i]`.
    *   You process data.
    *   You create a `Response`.
7.  **rust-backend** returns the results to Triton.
8.  **Triton** sends HTTP Response to Client.

---

## 📝 How to Write a Model

To create a new model, you just need two files in your model repository (e.g., `model_repository/my_model/1/`):

### 1. `Cargo.toml`
Tells Rust how to build your code.
```toml
[package]
name = "my-model"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib"] # Important: Compiled as a generic library

[dependencies]
# Depend on the SDK (path is set up in Docker)
triton-backend = { path = "/opt/triton-backend" }
```

### 2. `src/lib.rs`
Your actual logic.
```rust
use triton_backend::prelude::*;

struct MyModel;

impl TritonModel for MyModel {
    fn new(args: &ModelInitArgs) -> Result<Self, BackendError> {
        println!("Model loaded: {}", args.model_name);
        Ok(MyModel)
    }

    fn execute(&self, requests: Vec<Request>) -> Vec<Result<Response, BackendError>> {
        // Iterate over requests and return one response for each
        requests.into_iter().map(|req| {
            let mut response = Response::new(&req);
            // ... do logic ...
            Ok(response)
        }).collect()
    }
}

// Generates the C-API entry points so the Runner can talk to your model
define_backend!(MyModel);
```

---

## ❓ FAQ for Beginners

**Q: Why `unsafe`?**
A: Triton is written in C++. To talk to it, Rust needs to use raw pointers, which are "unsafe" because they can point to invalid memory. The `triton-backend` crate wraps these in `unsafe` blocks so *your* code can remain Safe.

**Q: What happens if my code doesn't compile?**
A: When Triton loads the model, `loader.rs` will capture the `cargo build` error and print it to the Triton logs. The model load will fail, and Triton will report it as "unavailable".

**Q: Can I use third-party crates?**
A: Yes! Just add them to your `Cargo.toml` (e.g., `serde`, `image`, `torch-sys`). The backend will download and compile them automatically.
