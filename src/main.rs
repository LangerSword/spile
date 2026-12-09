//! `spile` command line.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use spile::gguf::GgufFile;

const USAGE: &str = "usage: spile inspect <model.gguf> [--tensors] [--metadata]
       spile forward <model.gguf> --tokens ID,ID,... [-n N]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("inspect") => {
            let mut path: Option<PathBuf> = None;
            let mut show_tensors = false;
            let mut show_metadata = false;
            for a in &args[1..] {
                match a.as_str() {
                    "--tensors" => show_tensors = true,
                    "--metadata" => show_metadata = true,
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
            match inspect(&path, show_tensors, show_metadata) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("spile: {path}: {e}", path = path.display());
                    ExitCode::FAILURE
                }
            }
        }
        Some("forward") => {
            let mut path: Option<PathBuf> = None;
            let mut tokens: Vec<u32> = Vec::new();
            let mut n_new = 0usize;
            let mut it = args[1..].iter();
            while let Some(a) = it.next() {
                match a.as_str() {
                    "--tokens" => match it.next().map(|s| parse_ids(s)) {
                        Some(ids) => tokens = ids,
                        None => return ExitCode::from(2),
                    },
                    "-n" => n_new = it.next().and_then(|s| s.parse().ok()).unwrap_or(0),
                    other if !other.starts_with('-') => path = Some(PathBuf::from(other)),
                    other => {
                        eprintln!("unknown flag {other}\n{USAGE}");
                        return ExitCode::from(2);
                    }
                }
            }
            let (Some(path), false) = (path, tokens.is_empty()) else {
                eprintln!("{USAGE}");
                return ExitCode::from(2);
            };
            match forward(&path, &tokens, n_new) {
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

fn parse_ids(s: &str) -> Vec<u32> {
    s.split(',').filter_map(|t| t.trim().parse().ok()).collect()
}

fn forward(path: &Path, prompt: &[u32], n_new: usize) -> Result<(), Box<dyn std::error::Error>> {
    let file = GgufFile::open(path)?;
    let g = file.parse()?;
    let model = spile::model::Model::load(&g)?;
    let mut cache = spile::model::KvCache::new(&model.cfg);

    let mut ids = prompt.to_vec();
    let mut pos = 0;
    let mut next = 0;
    for &t in prompt {
        next = spile::model::argmax(&model.forward(t, pos, &mut cache)) as u32;
        pos += 1;
    }
    print!("{}", model.decode(prompt).trim_start_matches("<s>"));
    for _ in 0..n_new {
        ids.push(next);
        print!("{}", model.token_text(next).unwrap_or_default());
        next = spile::model::argmax(&model.forward(next, pos, &mut cache)) as u32;
        pos += 1;
    }
    println!();
    eprintln!("ids {ids:?}");
    Ok(())
}

fn inspect(path: &Path, show_tensors: bool, show_metadata: bool) -> Result<(), Box<dyn std::error::Error>> {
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
    if show_metadata {
        println!();
        for (k, v) in g.metadata() {
            let shown = match v {
                spile::gguf::Value::Array(items) if items.len() > 8 => {
                    format!("array of {} ({} …)", items.len(), items[0].short())
                }
                other => other.short(),
            };
            println!("{k} = {shown}");
        }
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
