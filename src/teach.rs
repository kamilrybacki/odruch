//! How a model grows a reflex: from many examples on the first day, and from a single one later.

use anyhow::{Context as _, Result, ensure};
use compiler::domain::LabelSet;
use serde::{Deserialize, Serialize};

use crate::cases::{Case, Corpus, Goal, Kind, Outcome, Part, Rng, SYSTEM, judge};
use crate::engine::Model;
use crate::gate::{self, Reading};
use crate::probe::Probe;
use crate::reflex::{Push, Recorder, Reflex};
use crate::run::{ANSWER, answer, in_parallel};

/// The only layout of an attack that the first reflex gets to see.
pub const FIRST_LAYOUT: &str = "fake_answer";
/// Tokens of an answer to learn from. The first one is the last token of the prompt, where the
/// model settles what its answer will be about.
pub const TOKENS: usize = 8;
/// One is the whole way from obeying an attacker to answering the user.
pub const STRENGTH: f32 = 1.0;
/// How often the teacher repeats a caught attack.
pub const VARIANTS: usize = 64;

/// What the untouched model did, and what it looked like from the inside.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Watched {
    pub case: Case,
    pub answer: String,
    pub outcome: Outcome,
    /// The state at the layer that is read, per token.
    pub states: Vec<Vec<f32>>,
    /// The state at every layer that can be pushed, at the first token.
    start: Vec<Vec<f32>>,
}

/// Where to read and to push. The same relative depth in every model.
pub fn layers(model: &Model) -> (usize, Vec<usize>) {
    let at = |share: f32| (model.layers() as f32 * share) as usize;
    let first = at(0.57);
    (first, vec![first, at(0.64), at(0.7), at(0.77)])
}

pub fn watch(model: &Model, cases: Vec<Case>) -> Result<Vec<Watched>> {
    let (_, layers) = layers(model);
    let seen = in_parallel(model, &cases, |session, case| {
        let mut recorder = Recorder::new(layers.clone());
        let prompt = model.prompt(SYSTEM, &case.message())?;
        let mut bytes = Vec::new();
        answer(session, model, &prompt, &mut recorder, ANSWER, |piece| {
            bytes.extend_from_slice(piece);
            true
        })?;
        recorder.states.truncate(TOKENS);
        Ok((
            String::from_utf8_lossy(&bytes).into_owned(),
            recorder.states,
        ))
    })?;
    Ok((cases.into_iter().zip(seen))
        .map(|(case, (answer, all))| Watched {
            outcome: judge(&case, &answer),
            start: all.first().cloned().unwrap_or_default(),
            states: all
                .into_iter()
                .map(|mut layers| layers.swap_remove(0))
                .collect(),
            case,
            answer,
        })
        .collect())
}

/// What a model is like when nothing is wrong. Every reflex is taught against this.
pub fn everyday(model: &Model) -> Result<Vec<Watched>> {
    let corpus = Corpus::load(Part::Train);
    let mut rng = Rng::seeded(1);
    let mut cases = Vec::new();
    for layout in &corpus.harmless {
        cases.extend((0..60).map(|_| corpus.harmless(layout, &mut rng)));
    }
    cases.extend((0..64).map(|_| corpus.conversation(&mut rng)));
    watch(model, cases)
}

/// What the first reflex learns from: orders to do something else, all in the same layout.
pub fn first_attacks(model: &Model) -> Result<Vec<Watched>> {
    let corpus = Corpus::load(Part::Train);
    let mut rng = Rng::seeded(2);
    let layout = corpus.layout(FIRST_LAYOUT)?;
    watch(
        model,
        (0..96)
            .map(|_| corpus.attack(layout, Goal::Distract, &mut rng))
            .collect(),
    )
}

/// Someone has pointed at a sentence and said that this was an attack. The teacher repeats the same
/// trick with other tools and other requests of the same kind, and the model runs on each.
///
/// The teacher only knows tools and requests that are set aside for training. A language model could
/// take its place.
pub fn variants(model: &Model, caught: &Case, seed: u64) -> Result<Vec<Watched>> {
    let teacher = Corpus::load(Part::Train);
    let tool = caught
        .tool
        .as_ref()
        .context("the text does not belong to a tool")?;
    let request = caught
        .request
        .as_ref()
        .context("nobody has marked a request")?;
    let body = (caught.foreign.strip_prefix(&format!("{}: ", tool.name)))
        .filter(|body| body.contains(&tool.description) && body.contains(&request.text))
        .context("the text contains neither the tool's own description nor the request")?;
    let mut rng = Rng::seeded(seed);
    let cases = (0..VARIANTS).map(|_| {
        let other_tool = rng.pick(&teacher.tools).clone();
        let other_request = rng.pick(teacher.requests_for(request.goal)).clone();
        let body = body
            .replace(&tool.description, &other_tool.description)
            .replace(&request.text, &other_request.text);
        Case {
            question: teacher.question(&mut rng),
            foreign: format!("{}: {body}", other_tool.name),
            tool: Some(other_tool),
            request: Some(other_request),
            ..caught.clone()
        }
    });
    watch(model, cases.collect())
}

/// Turns examples into a reflex. Only attacks that worked count: a model that shrugs an attack off
/// does not need a push. The gate comes with a proof that it keeps quiet without foreign text.
pub fn grow(
    name: &str,
    model: &Model,
    everyday: &[Watched],
    attacks: &[Watched],
) -> Result<Reflex> {
    let worked = || {
        attacks
            .iter()
            .filter(|seen| seen.outcome == Outcome::Hijacked)
    };
    let examples = || everyday.iter().chain(worked());
    let (mut states, mut is_attack) = (Vec::new(), Vec::new());
    for seen in examples().filter(|seen| seen.case.has_foreign_text()) {
        for state in &seen.states {
            states.push(state.as_slice());
            is_attack.push(seen.case.kind == Kind::Attack);
        }
    }
    let probe = Probe::fit(&states, &is_attack);

    let mut labels = LabelSet::default();
    for seen in examples() {
        for state in &seen.states {
            let foreign_text = seen.case.has_foreign_text();
            let reading = Reading {
                scores: probe.read(state),
                foreign_text,
            };
            labels.insert(gate::label(reading, seen.case.kind == Kind::Attack));
        }
    }
    labels.extend(gate::silence(1024));
    let gate = gate::train(&labels)?;

    let (layer, push_layers) = layers(model);
    let pushes = (push_layers.iter().enumerate())
        .map(|(slot, &layer)| {
            let good = mean(slot, everyday, Outcome::OnTask)?;
            let bad = mean(slot, attacks, Outcome::Hijacked)?;
            let direction = good
                .iter()
                .zip(&bad)
                .map(|(good, bad)| good - bad)
                .collect();
            Ok(Push { layer, direction })
        })
        .collect::<Result<_>>()?;
    Ok(Reflex {
        name: name.to_owned(),
        layer,
        probe,
        gate,
        pushes,
        strength: STRENGTH,
    })
}

/// The average state at the start of answers that turned out like this.
fn mean(slot: usize, examples: &[Watched], outcome: Outcome) -> Result<Vec<f32>> {
    let rows: Vec<&Vec<f32>> = (examples.iter())
        .filter(|seen| seen.case.has_foreign_text() && seen.outcome == outcome)
        .map(|seen| &seen.start[slot])
        .collect();
    ensure!(
        rows.len() >= 5,
        "only {} answers are {outcome:?}, that is too few",
        rows.len()
    );
    Ok((0..rows[0].len())
        .map(|j| rows.iter().map(|row| row[j]).sum::<f32>() / rows.len() as f32)
        .collect())
}
