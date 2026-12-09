//! `spile` command line.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use spile::gguf::GgufFile;

const USAGE: &str = "usage: spile inspect <model.gguf> [--tensors]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("inspect") => {
            let mut path: Option<PathBuf> = None;
            let mut show_tensors = false;
            for a in &args[1..] {
                match a.as_str() {
                    "--tensors" => show_tensors = true,
                    other if !other.starts_with('-') => path = Some(PathBuf::from(other)),
                    other => {
                        eprintln!("unknown flag {other}\n{USAGE}");
                        return ExitCode::from(2);
                    }
                }
            }
            let Some(path) = path else {
                eprintln!("{USAGE}");
                return ExitCode::from(2);
            };
            match inspect(&path, show_tensors) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("spile: {path}: {e}", path = path.display());
                    ExitCode::FAILURE
                }
            }
        }
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn inspect(path: &Path, show_tensors: bool) -> Result<(), Box<dyn std::error::Error>> {
    let file = GgufFile::open(path)?;
    let g = file.parse()?;
    println!("file     {}", path.display());
    println!("version  {}", g.version);
    println!("align    {}", g.alignment());
    println!("metadata {}", g.metadata_count());
    println!("tensors  {}", g.tensor_count());
    if let Some(v) = g.get("general.architecture").and_then(|v| v.as_str()) {
        println!("arch     {v}");
    }
    if let Some(v) = g.get("general.name").and_then(|v| v.as_str()) {
        println!("name     {v}");
    }
    if show_tensors {
        println!();
        println!("{:<48} {:>20} {:>7} {:>12}", "tensor", "shape", "type", "MiB");
        for t in g.tensors() {
            // dims[0] is innermost; print the conventional outermost-first shape.
            let shape: Vec<String> = t.dims.iter().rev().map(|d| d.to_string()).collect();
            let bytes = t.n_bytes().unwrap_or(0);
            println!(
                "{:<48} {:>20} {:>7} {:>12.2}",
                t.name,
                shape.join("x"),
                t.ty.name(),
                bytes as f64 / (1024.0 * 1024.0)
            );
        }
    }
    Ok(())
}
