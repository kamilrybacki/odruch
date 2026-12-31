//! Keeps what the model has learned on disk: the directions of every reflex as JSON, and its gate in
//! Nemalite's own format.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result, ensure};
use nemalite::WeightArtifact;
use serde::{Deserialize, Serialize};

use crate::engine::Model;
use crate::evolve::Search;
use crate::probe::Probe;
use crate::reflex::{Push, Reflex, Wiring};
use crate::teach::{self, Watched};

const FILE: &str = "everyday.bin";

/// What cannot be found in the weight file.
#[derive(Serialize, Deserialize)]
struct Record {
    name: String,
    wiring: Wiring,
    probe: Probe,
    calm: f32,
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
    let (record_path, gate_path) = paths(directory, &reflex.name);
    let record = Record {
        name: reflex.name.clone(),
        wiring: reflex.wiring.clone(),
        probe: reflex.probe.clone(),
        calm: reflex.calm,
        pushes: reflex.pushes.clone(),
    };
    fs::write(record_path, serde_json::to_string(&record)?)?;
    fs::write(gate_path, reflex.gate.to_bytes())?;
    Ok(())
}

/// Loads a reflex and proves its law again, so nobody has to trust the file.
pub fn load(directory: &Path, name: &str) -> Result<Reflex> {
    let (record_path, gate_path) = paths(directory, name);
    let text = fs::read_to_string(&record_path)
        .with_context(|| format!("{} is missing, run `odruch teach`", record_path.display()))?;
    let record: Record = serde_json::from_str(&text)?;
    let gate = WeightArtifact::from_bytes(&fs::read(gate_path)?)
        .map_err(|error| anyhow::anyhow!("damaged gate: {}", error.message()))?;
    let reflex = Reflex {
        name: record.name,
        wiring: record.wiring,
        probe: record.probe,
        calm: record.calm,
        gate,
        pushes: record.pushes,
    };
    ensure!(reflex.is_proven()?, "the gate of `{name}` breaks its law");
    Ok(reflex)
}

/// Forgets a reflex, if there is one with this name.
pub fn forget(directory: &Path, name: &str) -> Result<()> {
    let (record_path, gate_path) = paths(directory, name);
    for path in [record_path, gate_path] {
        if path.exists() {
            fs::remove_file(path)?;
        }
    }
    Ok(())
}

/// How the place of the reflexes was found.
pub fn save_search(directory: &Path, search: &Search) -> Result<()> {
    fs::create_dir_all(directory)?;
    let text = serde_json::to_string(search)?;
    Ok(fs::write(directory.join("search.json"), text)?)
}

/// Whether this model has been given its first reflex.
pub fn exist(directory: &Path) -> bool {
    let (record_path, gate_path) = paths(directory, "distraction");
    record_path.exists() && gate_path.exists()
}

/// What every lesson is taught against: the model on an ordinary day, seen from where the reflexes are.
/// It takes minutes to collect and is too large to be passed on, so everybody collects it once.
pub fn everyday(model: &Model, directory: &Path, wiring: &Wiring) -> Result<Vec<Watched>> {
    let known: Option<Vec<Watched>> = fs::read(directory.join(FILE))
        .ok()
        .and_then(|bytes| postcard::from_bytes(&bytes).ok());
    // It may come from reflexes that were somewhere else.
    let is_enough = |known: &Vec<Watched>| {
        let has = |layer| known.iter().all(|seen| seen.states.contains_key(layer));
        let reads = |seen: &Watched| seen.states[&wiring.read].len() > 1;
        wiring.layers().iter().all(has) && known.iter().any(reads)
    };
    if let Some(everyday) = known.filter(is_enough) {
        return Ok(everyday);
    }
    eprintln!("Watching the model on an ordinary day. This takes a few minutes, but only once ...");
    let mut everyday = teach::everyday(model, &wiring.layers(), teach::EVERYDAY)?;
    everyday
        .iter_mut()
        .for_each(|seen| *seen = seen.keep(wiring));
    save_everyday(directory, &everyday)?;
    Ok(everyday)
}

pub fn save_everyday(directory: &Path, everyday: &[Watched]) -> Result<()> {
    fs::create_dir_all(directory)?;
    let bytes = postcard::to_stdvec(everyday)?;
    Ok(fs::write(directory.join(FILE), bytes)?)
}
