//! Read text from stdin and print detection metadata as TSV.
use std::io::{self, Read, Write};
use std::path::PathBuf;

use astrlink::{Cancellation, Error, Model, Options};

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            let _ = writeln!(io::stderr(), "Error: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let directory = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .ok_or("usage: scan MODEL_DIR < input.txt")?;
    let options = Options::default();
    let max_bytes = options.max_bytes;
    let model = Model::load(&directory, options)?;
    let mut bytes = Vec::with_capacity(max_bytes + 1);
    io::stdin()
        .take(max_bytes as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > max_bytes {
        return Err(Error::InputLimit {
            unit: "byte",
            limit: max_bytes,
        }
        .into());
    }
    let text = std::str::from_utf8(&bytes)?;
    let mut session = model.session(64)?;
    let result = session.scan(text, 0.8, &Cancellation::default())?;
    let stdout = io::stdout();
    let mut out = stdout.lock();
    for span in result.spans {
        // Print offsets only. The input can contain personal data or secrets.
        if let Err(error) = writeln!(
            out,
            "{}\t{}\t{:?}\t{:.6}",
            span.bytes.start, span.bytes.end, span.category, span.confidence
        ) {
            if error.kind() == io::ErrorKind::BrokenPipe {
                return Ok(());
            }
            return Err(error.into());
        }
    }
    Ok(())
}
