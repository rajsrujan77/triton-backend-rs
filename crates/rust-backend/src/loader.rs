use std::path::{Path, PathBuf};
use std::process::Command;
use libloading::Library;
use thiserror::Error;

#[derive(Error, Debug)]
pub enum LoaderError {
    #[error("IO Error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Compilation Failed: {0}")]
    CompilationFailed(String),
    #[error("Library Load Failed: {0}")]
    LoadFailed(#[from] libloading::Error),
    #[error("Model Source Not Found at {0}")]
    SourceNotFound(String),
}

pub struct ModelLoader;

impl ModelLoader {
    /// Compiles and loads a Rust model from the given repository path.
    /// Expects a `Cargo.toml` or `src/lib.rs` in the model version directory.
    pub fn load(model_path: &Path) -> Result<Library, LoaderError> {
        let cargo_toml = model_path.join("Cargo.toml");
        
        let manifest_path = if cargo_toml.exists() {
            cargo_toml
        } else {
            // TODO: Fallback to generating Cargo.toml for simple .rs files?
            // For now, strongly require Cargo.toml for the source model.
            return Err(LoaderError::SourceNotFound(model_path.display().to_string()));
        };

        println!("Compiling model at: {:?}", manifest_path);

        // Run cargo build --release
        let output = Command::new("cargo")
            .arg("build")
            .arg("--release")
            .arg("--manifest-path")
            .arg(&manifest_path)
            .output()?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(LoaderError::CompilationFailed(stderr.to_string()));
        }

        // Locate the generated shared library in the target directory.
        // For standard layouts, this is <model_path>/target/release/.
        let target_dir = model_path.join("target/release");
        
        let dylib_ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
        
        let found_lib = std::fs::read_dir(&target_dir)?
            .filter_map(Result::ok)
            .find(|entry| {
                let path = entry.path();
                if let Some(ext) = path.extension() {
                    ext == dylib_ext
                } else {
                    false
                }
            })
            .map(|entry| entry.path());

        let lib_path = found_lib.ok_or_else(|| {
             LoaderError::CompilationFailed("Build success but no shared library found in target/release".into())
        })?;

        println!("Loading library: {:?}", lib_path);
        
        // Load the shared library.
        // Safety: The library is built from the source in the trusted model repository.
        let lib = unsafe { Library::new(lib_path)? };
        
        Ok(lib)
    }
}
