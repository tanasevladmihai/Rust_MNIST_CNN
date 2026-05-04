use crate::layers::LayerCheckpoint;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::{fs, path::Path};

pub const CHECKPOINT_FORMAT_VERSION: u32 = 1;
pub const LENET5_ARCHITECTURE: &str = "mnist-lenet5-nhwc-v1";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Checkpoint {
    pub format_version: u32,
    pub architecture: String,
    pub epoch: usize,
    pub learning_rate: f32,
    pub train_accuracy: Option<f32>,
    pub test_accuracy: Option<f32>,
    pub layers: Vec<LayerCheckpoint>,
}

pub fn save_checkpoint_file(checkpoint: &Checkpoint, path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).with_context(|| {
            format!("failed to create checkpoint directory {}", parent.display())
        })?;
    }

    let json =
        serde_json::to_string_pretty(checkpoint).context("failed to serialize checkpoint")?;
    fs::write(path, json)
        .with_context(|| format!("failed to write checkpoint {}", path.display()))?;
    Ok(())
}

pub fn load_checkpoint_file(path: impl AsRef<Path>) -> Result<Checkpoint> {
    let path = path.as_ref();
    let json = fs::read_to_string(path)
        .with_context(|| format!("failed to read checkpoint {}", path.display()))?;
    let checkpoint = serde_json::from_str(&json)
        .with_context(|| format!("failed to parse checkpoint {}", path.display()))?;
    Ok(checkpoint)
}
