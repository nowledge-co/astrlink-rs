//! Read and verify the fixed AstrLink model before decoding any of its bytes.

use std::fs::File;
use std::path::Path;

use sha2::{Digest, Sha256};

use crate::error::Error;

pub(crate) struct Assets {
    pub(crate) model: Vec<u8>,
    pub(crate) data: Vec<u8>,
    pub(crate) data_file: &'static str,
    pub(crate) tokenizer: Vec<u8>,
}

#[derive(serde::Deserialize)]
struct Pin {
    file: &'static str,
    size: usize,
    sha256: &'static str,
}

#[derive(serde::Deserialize)]
#[serde(bound(deserialize = "'de: 'static"))]
struct Manifest {
    model: Pin,
    data: Pin,
    tokenizer: Pin,
}

pub(crate) fn load(dir: &Path) -> Result<Assets, Error> {
    let manifest: Manifest = serde_json::from_str(include_str!("../model.json"))
        .map_err(|e| Error::Model(format!("embedded model.json: {e}")))?;
    Ok(Assets {
        model: read_verified(dir, &manifest.model)?,
        data: read_verified(dir, &manifest.data)?,
        data_file: manifest.data.file,
        tokenizer: read_verified(dir, &manifest.tokenizer)?,
    })
}

fn read_verified(dir: &Path, pin: &Pin) -> Result<Vec<u8>, Error> {
    use std::io::Read;

    let path = dir.join(pin.file);
    let file = open_regular(&path).map_err(|source| Error::Io {
        path: path.clone(),
        source,
    })?;
    // One extra byte detects oversized files while bounding the read itself.
    let mut bytes = Vec::with_capacity(pin.size + 1);
    file.take(pin.size as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|source| Error::Io { path, source })?;
    if bytes.len() != pin.size || format!("{:x}", Sha256::digest(&bytes)) != pin.sha256 {
        return Err(Error::Integrity { file: pin.file });
    }
    Ok(bytes)
}

fn open_regular(path: &Path) -> std::io::Result<File> {
    // O_NONBLOCK keeps a FIFO from waiting for a writer; the metadata check then rejects non-files.
    #[cfg(unix)]
    let file = {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(path)?
    };
    #[cfg(not(unix))]
    let file = File::open(path)?;
    if !file.metadata()?.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "not a regular file",
        ));
    }
    Ok(file)
}
