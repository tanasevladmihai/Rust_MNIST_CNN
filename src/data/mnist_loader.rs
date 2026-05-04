use crate::data::dataset::Dataset;
use anyhow::{Context, Result, bail};
use ndarray::{Array1, Array4};
use std::{
    fs,
    path::{Path, PathBuf},
};

const IMAGE_MAGIC: u32 = 2051;
const LABEL_MAGIC: u32 = 2049;
const MNIST_ROWS: usize = 28;
const MNIST_COLS: usize = 28;

#[derive(Clone)]
pub struct MnistData {
    pub train: Dataset,
    pub test: Dataset,
}

pub fn load_mnist(data_dir: impl AsRef<Path>) -> Result<MnistData> {
    let data_dir = data_dir.as_ref();
    let train_images = resolve_file(
        data_dir,
        &["train-images.idx3-ubyte", "train-images-idx3-ubyte"],
    )?;
    let train_labels = resolve_file(
        data_dir,
        &["train-labels.idx1-ubyte", "train-labels-idx1-ubyte"],
    )?;
    let test_images = resolve_file(
        data_dir,
        &["t10k-images.idx3-ubyte", "t10k-images-idx3-ubyte"],
    )?;
    let test_labels = resolve_file(
        data_dir,
        &["t10k-labels.idx1-ubyte", "t10k-labels-idx1-ubyte"],
    )?;

    Ok(MnistData {
        train: load_split(&train_images, &train_labels)?,
        test: load_split(&test_images, &test_labels)?,
    })
}

pub fn load_split(image_path: impl AsRef<Path>, label_path: impl AsRef<Path>) -> Result<Dataset> {
    let images = load_images(image_path)?;
    let labels = load_labels(label_path)?;
    if images.dim().0 != labels.len() {
        bail!(
            "MNIST image/label count mismatch: {} images, {} labels",
            images.dim().0,
            labels.len()
        );
    }
    Ok(Dataset::new(images, labels))
}

pub fn load_images(path: impl AsRef<Path>) -> Result<Array4<f32>> {
    let path = path.as_ref();
    let bytes = fs::read(path)
        .with_context(|| format!("failed to read MNIST images {}", path.display()))?;
    if bytes.len() < 16 {
        bail!("MNIST image file {} is too short", path.display());
    }

    let magic = read_u32_be(&bytes, 0)?;
    let count = read_u32_be(&bytes, 4)? as usize;
    let rows = read_u32_be(&bytes, 8)? as usize;
    let cols = read_u32_be(&bytes, 12)? as usize;

    if magic != IMAGE_MAGIC {
        bail!("invalid MNIST image magic {magic}, expected {IMAGE_MAGIC}");
    }
    if rows != MNIST_ROWS || cols != MNIST_COLS {
        bail!("expected MNIST images to be 28x28, found {rows}x{cols}");
    }

    let expected_len = 16 + count * rows * cols;
    if bytes.len() != expected_len {
        bail!(
            "MNIST image file {} has {} bytes, expected {}",
            path.display(),
            bytes.len(),
            expected_len
        );
    }

    let mut images = Array4::zeros((count, rows, cols, 1));
    let mut offset = 16;
    for n in 0..count {
        for h in 0..rows {
            for w in 0..cols {
                images[[n, h, w, 0]] = bytes[offset] as f32 / 255.0;
                offset += 1;
            }
        }
    }

    Ok(images)
}

pub fn load_labels(path: impl AsRef<Path>) -> Result<Array1<usize>> {
    let path = path.as_ref();
    let bytes = fs::read(path)
        .with_context(|| format!("failed to read MNIST labels {}", path.display()))?;
    if bytes.len() < 8 {
        bail!("MNIST label file {} is too short", path.display());
    }

    let magic = read_u32_be(&bytes, 0)?;
    let count = read_u32_be(&bytes, 4)? as usize;
    if magic != LABEL_MAGIC {
        bail!("invalid MNIST label magic {magic}, expected {LABEL_MAGIC}");
    }

    let expected_len = 8 + count;
    if bytes.len() != expected_len {
        bail!(
            "MNIST label file {} has {} bytes, expected {}",
            path.display(),
            bytes.len(),
            expected_len
        );
    }

    let mut labels = Array1::zeros(count);
    for index in 0..count {
        let label = bytes[8 + index] as usize;
        if label > 9 {
            bail!("MNIST label {label} at index {index} is outside 0..=9");
        }
        labels[index] = label;
    }

    Ok(labels)
}

fn resolve_file(data_dir: &Path, candidates: &[&str]) -> Result<PathBuf> {
    for candidate in candidates {
        let path = data_dir.join(candidate);
        if path.exists() {
            return Ok(path);
        }
    }

    bail!(
        "missing MNIST file in {}. Tried: {}",
        data_dir.display(),
        candidates.join(", ")
    )
}

fn read_u32_be(bytes: &[u8], offset: usize) -> Result<u32> {
    let slice = bytes
        .get(offset..offset + 4)
        .context("unexpected end of IDX header")?;
    Ok(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_big_endian_u32() {
        let bytes = [0, 0, 8, 3];
        assert_eq!(read_u32_be(&bytes, 0).unwrap(), 2051);
    }
}
