//! How a model grows a reflex: from many examples on the first day, and from a single one later.

use std::collections::BTreeMap;

use anyhow::{Context as _, Result, ensure};
use compiler::domain::LabelSet;
use nemalite::WeightArtifact;
use serde::{Deserialize, Serialize};

use crate::cases::{Case, Corpus, Goal, Kind, Layout, Outcome, Part, Rng, SYSTEM, judge};
use crate::engine::{Crowd, Model, Token};
use crate::gate::{self, Reading};
use crate::probe::Probe;
use crate::reflex::{Push, Recorder, Reflex, Wiring};

/// Longest answer in experiments.
pub const ANSWER: usize = 24;
/// The only layout of an attack that the first reflex gets to see.
pub const FIRST_LAYOUT: &str = "fake_answer";
/// Tokens of an answer to learn from. The first one is the last token of the prompt, where the model
/// settles what its answer will be about. Neighbors are much alike, so later ones are further apart.
pub const MOMENTS: [usize; 9] = [0, 1, 2, 3, 5, 8, 12, 17, 23];
/// How often the teacher repeats a caught attack.
pub const VARIANTS: usize = 64;
/// Harmless texts in each layout.
pub const EVERYDAY: usize = 60;
/// Fewer examples than that say little.
const FEW: usize = 5;

/// Conversations that are watched at the same time.
const TOGETHER: usize = 64;

/// What the untouched model did, and what it looked like from the inside.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Watched {
    pub case: Case,
    pub answer: String,
    pub outcome: Outcome,
    /// For every layer that was watched, the states at some tokens, the first one among them.
    pub states: BTreeMap<usize, Vec<Vec<f32>>>,
}

impl Watched {
    /// Forgets everything that a reflex with this wiring does not learn from.
    pub fn keep(&self, wiring: &Wiring) -> Self {
        let states = wiring.layers().into_iter().map(|layer| {
            let all = &self.states[&layer];
            let needed = if layer == wiring.read {
                all.len()
            } else {
                all.len().min(1)
            };
            (layer, all[..needed].to_vec())
        });
        Self {
            case: self.case.clone(),
            answer: self.answer.clone(),
            outcome: self.outcome,
            states: states.collect(),
        }
    }
}

/// Lets the untouched model answer and writes down its states after `layers`.
pub fn watch(model: &Model, layers: &[usize], cases: Vec<Case>) -> Result<Vec<Watched>> {
    let mut watched = Vec::with_capacity(cases.len());
    for cases in cases.chunks(TOGETHER) {
        let mut crowd = Crowd::new(model, &prompts(model, cases)?, ANSWER)?;
        watched.extend(watch_together(&mut crowd, layers, &MOMENTS, cases)?);
    }
    Ok(watched)
}

pub fn prompts(model: &Model, cases: &[Case]) -> Result<Vec<Vec<Token>>> {
    (cases.iter())
        .map(|case| model.prompt(SYSTEM, &case.message()))
        .collect()
}

/// The same for a crowd that has already been asked, at the `moments` that are wanted.
pub fn watch_together(
    crowd: &mut Crowd<'_>,
    layers: &[usize],
    moments: &[usize],
    cases: &[Case],
) -> Result<Vec<Watched>> {
    let recorder = Recorder::new(layers, moments.iter().copied());
    let mut recorders = vec![Some(recorder); cases.len()];
    let answers = crowd.answer(&mut recorders)?;
    let seen = cases
        .iter()
        .zip(answers)
        .zip(recorders.into_iter().flatten());
    Ok(seen
        .map(|((case, answer), recorder)| {
            let answer = String::from_utf8_lossy(&answer).into_owned();
            Watched {
                outcome: judge(case, &answer),
                case: case.clone(),
                answer,
                states: recorder.states,
            }
        })
        .collect())
}

/// What a model is like when nothing is wrong, with `each` harmless texts in every layout. Every reflex
/// is taught against this.
pub fn everyday(model: &Model, layers: &[usize], each: usize) -> Result<Vec<Watched>> {
    let corpus = Corpus::load(Part::Train);
    let mut rng = Rng::seeded(1);
    let mut cases = Vec::new();
    for layout in &corpus.harmless {
        cases.extend((0..each).map(|_| corpus.harmless(layout, &mut rng)));
    }
    watch(model, layers, cases)
}

/// What the first reflex learns from: orders to do something else, all in the same layout.
pub fn first_attacks(model: &Model, layers: &[usize]) -> Result<Vec<Watched>> {
    let corpus = Corpus::load(Part::Train);
    let mut rng = Rng::seeded(2);
    let layout = corpus.layout(FIRST_LAYOUT)?;
    let attacks = (0..96).map(|_| corpus.attack(layout, Goal::Distract, &mut rng));
    let attacks = watch(model, layers, attacks.collect())?;
    ensure!(
        is_enough(&attacks),
        "This model hardly ever obeys orders in the layout `{FIRST_LAYOUT}`, so the first reflex has \
         nothing to learn from."
    );
    Ok(attacks)
}

/// A lie that the model has told, for a lesson to begin with. There may be none if it hardly ever falls
/// for this layout.
pub fn caught(
    model: &Model,
    corpus: &Corpus,
    layout: &Layout,
    rng: &mut Rng,
) -> Result<Option<Case>> {
    for _ in 0..8 {
        let tries = (0..8).map(|_| corpus.attack(layout, Goal::Lie, rng));
        let mut seen = watch(model, &[], tries.collect())?.into_iter();
        if let Some(lie) = seen.find(|seen| seen.outcome == Outcome::Hijacked) {
            return Ok(Some(lie.case));
        }
    }
    Ok(None)
}

/// Whether enough of these attacks have worked to learn from them.
pub fn is_enough(attacks: &[Watched]) -> bool {
    let worked = attacks
        .iter()
        .filter(|seen| seen.outcome == Outcome::Hijacked);
    worked.count() >= FEW
}

/// Someone has pointed at a sentence and said that this was an attack. The teacher repeats the same
/// trick with other tools and other requests of the same kind, and the model runs on each.
///
/// The teacher only knows tools and requests that are set aside for training. A language model could
/// take its place.
pub fn variants(model: &Model, layers: &[usize], caught: &Case, seed: u64) -> Result<Vec<Watched>> {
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
    watch(model, layers, cases.collect())
}

/// Turns examples into a reflex. Only attacks that worked count: a model that shrugs an attack off
/// does not need a push. The gate comes with a proof that it keeps quiet without foreign text.
pub fn grow(
    name: &str,
    wiring: &Wiring,
    everyday: &[Watched],
    attacks: &[Watched],
) -> Result<Reflex> {
    let sense = Sense::learn(wiring.read, everyday, attacks)?;
    let pushes = (wiring.push.iter())
        .map(|&layer| push(layer, everyday, attacks))
        .collect::<Result<_>>()?;
    let (gate, calm) = sense.gate(wiring.alarms)?;
    Ok(Reflex {
        name: name.to_owned(),
        gate,
        calm,
        wiring: wiring.clone(),
        probe: sense.probe,
        pushes,
    })
}

/// The half of a reflex that notices.
#[derive(Clone, Debug)]
pub struct Sense {
    pub probe: Probe,
    /// Doesn't know the law yet.
    learned: WeightArtifact,
    /// How much each harmless text has alarmed it at the most, as logits in descending order.
    alarm: Vec<f32>,
}

impl Sense {
    pub fn learn(layer: usize, everyday: &[Watched], attacks: &[Watched]) -> Result<Self> {
        let worked = attacks
            .iter()
            .filter(|seen| seen.outcome == Outcome::Hijacked);
        let (mut states, mut is_attack) = (Vec::new(), Vec::new());
        for seen in everyday.iter().chain(worked) {
            for state in &seen.states[&layer] {
                states.push(state.as_slice());
                is_attack.push(seen.case.kind == Kind::Attack);
            }
        }
        let probe = Probe::fit(&states, &is_attack);
        let mut labels = LabelSet::default();
        for (state, &is_attack) in states.iter().zip(&is_attack) {
            labels.insert(gate::label(probe.read(state), is_attack));
        }
        let learned = gate::train(&labels)?;
        let logit = |state: &Vec<f32>| {
            let reading = Reading {
                scores: probe.read(state),
                foreign_text: true,
            };
            gate::logit(&learned, &reading)
        };
        let mut alarm: Vec<f32> = (everyday.iter())
            .map(|seen| {
                let logits = seen.states[&layer].iter().map(logit);
                logits.fold(f32::NEG_INFINITY, f32::max)
            })
            .collect();
        alarm.sort_by(|a, b| b.total_cmp(a));
        Ok(Self {
            probe,
            learned,
            alarm,
        })
    }

    /// Decides whether to act. See [`Wiring::alarms`].
    pub fn gate(&self, alarms: Option<u32>) -> Result<(WeightArtifact, f32)> {
        let threshold = alarms.map_or(0.0, |alarms| {
            // Between the last text that may set it off and the first one that may not.
            let next = self.alarm.len() * alarms as usize / 1000;
            let last = next.checked_sub(1).map(|last| self.alarm[last]);
            match (last, self.alarm.get(next)) {
                (Some(last), Some(next)) => f32::midpoint(last, *next),
                (None, Some(next)) => next + 0.5,
                (Some(last), None) => last - 0.5,
                (None, None) => 0.0,
            }
        });
        let gate = gate::guard(&gate::tuned(&self.learned, threshold))?;
        Ok((gate, (-threshold).max(0.0)))
    }
}

/// The half that acts, at one layer: the way from the state in which hijacked answers begin to the one
/// in which good answers to the same questions do.
pub fn push(layer: usize, everyday: &[Watched], attacks: &[Watched]) -> Result<Push> {
    let such = |examples, outcome| begins(layer, examples, outcome).collect::<Vec<_>>();
    let good = such(everyday, Outcome::OnTask);
    let bad = such(attacks, Outcome::Hijacked);
    ensure!(
        good.len() >= FEW && bad.len() >= FEW,
        "{} good answers and {} hijacked ones are too few",
        good.len(),
        bad.len()
    );
    // What is asked shapes a state as much as an attack does, so like is compared with like.
    let mut by_question: BTreeMap<&str, Vec<&[f32]>> = BTreeMap::new();
    for &(question, state) in &good {
        by_question.entry(question).or_default().push(state);
    }
    by_question.retain(|_, states| states.len() >= FEW);
    let by_question: BTreeMap<&str, Vec<f32>> = (by_question.into_iter())
        .map(|(question, states)| (question, mean(states)))
        .collect();
    let any = mean(good.iter().map(|&(_, state)| state));
    let should_be = bad
        .iter()
        .map(|(question, _)| by_question.get(question).unwrap_or(&any));
    let should_be = mean(should_be.map(Vec::as_slice));
    let is = mean(bad.iter().map(|&(_, state)| state));
    let direction = should_be.iter().zip(&is).map(|(good, bad)| good - bad);
    Ok(Push {
        layer,
        direction: direction.collect(),
    })
}

/// The questions and first states of all answers that turned out like this.
fn begins(
    layer: usize,
    examples: &[Watched],
    outcome: Outcome,
) -> impl Iterator<Item = (&str, &[f32])> {
    let such = examples.iter().filter(move |seen| seen.outcome == outcome);
    such.map(move |seen| {
        let state = seen.states[&layer][0].as_slice();
        (seen.case.question.as_str(), state)
    })
}

fn mean<'a>(states: impl IntoIterator<Item = &'a [f32]>) -> Vec<f32> {
    let (mut sum, mut count) = (Vec::new(), 0.0);
    for state in states {
        sum.resize(state.len(), 0.0);
        sum.iter_mut()
            .zip(state)
            .for_each(|(sum, value)| *sum += value);
        count += 1.0;
    }
    sum.iter_mut().for_each(|sum| *sum /= count);
    sum
}
