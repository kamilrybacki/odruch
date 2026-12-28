//! Keeps what the model has learned on disk: the directions of every reflex as JSON, and its gate in
//! Nemalite's own format.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, ensure};
use nemalite::WeightArtifact;
use serde::{Deserialize, Serialize};

use crate::probe::Probe;
use crate::reflex::{Push, Reflex};
use crate::teach::Watched;

/// What cannot be found in the weight file.
#[derive(Serialize, Deserialize)]
struct Wiring {
    name: String,
    layer: usize,
    strength: f32,
    probe: Probe,
    pushes: Vec<Push>,
}

fn paths(directory: &Path, name: &str) -> (PathBuf, PathBuf) {
    (
        directory.join(format!("{name}.json")),
        directory.join(format!("{name}.gate")),
    )
}

pub fn save(directory: &Path, reflex: &Reflex) -> Result<()> {
    fs::create_dir_all(directory)?;
    let (wiring_path, gate_path) = paths(directory, &reflex.name);
    let wiring = Wiring {
        name: reflex.name.clone(),
        layer: reflex.layer,
        strength: reflex.strength,
        probe: reflex.probe.clone(),
        pushes: reflex.pushes.clone(),
    };
    fs::write(wiring_path, serde_json::to_string(&wiring)?)?;
    fs::write(gate_path, reflex.gate.to_bytes())?;
    Ok(())
}

/// Loads a reflex and proves its law again, so nobody has to trust the file.
pub fn load(directory: &Path, name: &str) -> Result<Reflex> {
    let (wiring_path, gate_path) = paths(directory, name);
    let text = fs::read_to_string(&wiring_path)
        .with_context(|| format!("{} is missing, run `odruch teach`", wiring_path.display()))?;
    let wiring: Wiring = serde_json::from_str(&text)?;
    let gate = WeightArtifact::from_bytes(&fs::read(gate_path)?)
        .map_err(|error| anyhow::anyhow!("damaged gate: {}", error.message()))?;
    let reflex = Reflex {
        name: wiring.name,
        layer: wiring.layer,
        probe: wiring.probe,
        gate,
        pushes: wiring.pushes,
        strength: wiring.strength,
    };
    ensure!(reflex.is_proven()?, "the gate of `{name}` breaks its law");
    Ok(reflex)
}

/// What every lesson is taught against. Takes minutes to collect, so it is worth keeping.
pub fn save_everyday(directory: &Path, everyday: &[Watched]) -> Result<()> {
    fs::create_dir_all(directory)?;
    Ok(fs::write(
        directory.join("everyday.bin"),
        postcard::to_stdvec(everyday)?,
    )?)
}

pub fn load_everyday(directory: &Path) -> Result<Vec<Watched>> {
    let path = directory.join("everyday.bin");
    let bytes = fs::read(&path)
        .with_context(|| format!("{} is missing, run `odruch teach`", path.display()))?;
    postcard::from_bytes(&bytes).context("everyday.bin is damaged, run `odruch teach`")
}
