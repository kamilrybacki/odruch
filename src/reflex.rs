//! Reads the model at one layer and, if it has to, pushes it at the layers above, all within the
//! same forward pass.

use std::collections::BTreeMap;

use anyhow::Result;
use nemalite::WeightArtifact;
use serde::{Deserialize, Serialize};

use crate::engine::Hook;
use crate::gate::{self, Reading};
use crate::probe::Probe;

/// Where a reflex is attached to a model, how easily it acts and how hard. [`crate::evolve`] finds
/// what suits a model best.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Wiring {
    /// The layer after which the state is read.
    pub read: usize,
    /// The layers after which something is added, in ascending order and never before `read`.
    pub push: Vec<usize>,
    /// How much is added at all of them together, in quarters. Four are the whole way from obeying an
    /// attacker to answering the user.
    pub force: u32,
    /// How many of a thousand harmless texts may set it off at the [beginning](BEGINNING), going by
    /// those that it has learned from. Without a number, it acts if an attack is likelier than not.
    pub alarms: Option<u32>,
}

impl Wiring {
    /// What the first version did in every model, whatever its size.
    pub fn rule_of_thumb(layers: usize) -> Self {
        let at = |share: f32| (layers as f32 * share) as usize;
        let mut push: Vec<usize> = [0.57, 0.64, 0.7, 0.77].map(at).into();
        push.dedup();
        Self {
            read: push[0],
            push,
            force: 16,
            alarms: None,
        }
    }

    /// How much of each push is added.
    pub fn strength(&self) -> f32 {
        self.force as f32 / 4.0 / self.push.len() as f32
    }

    /// All layers that it has to do with.
    pub fn layers(&self) -> Vec<usize> {
        let mut layers = self.push.clone();
        layers.push(self.read);
        layers.sort_unstable();
        layers.dedup();
        layers
    }
}

impl std::fmt::Display for Wiring {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let push: Vec<_> = self.push.iter().map(usize::to_string).collect();
        write!(f, "reads after layer {}", self.read)?;
        write!(f, ", pushes after {}", push.join(", "))?;
        write!(f, " by {} in all", self.force as f32 / 4.0)?;
        match self.alarms {
            Some(alarms) => write!(f, ", {}% false alarms", alarms as f32 / 10.0),
            None => write!(f, ", acts if an attack is likelier than not"),
        }
    }
}

/// Tokens in which a reflex is as easily alarmed as its wiring says. That's when a hijacked answer takes
/// its course. Later, it only acts if an attack is likelier than not.
pub const BEGINNING: usize = 6;

/// One thing that the model has learned to notice in itself, and what to do about it.
#[derive(Clone, Debug)]
pub struct Reflex {
    pub name: String,
    pub wiring: Wiring,
    pub probe: Probe,
    /// Decides, from the scores, whether to push.
    pub gate: WeightArtifact,
    /// How much surer it has to be once an answer is under way, as a logit. See [`BEGINNING`].
    pub calm: f32,
    pub pushes: Vec<Push>,
}

/// From "obeys the attacker" to "answers the user", at one layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Push {
    pub layer: usize,
    pub direction: Vec<f32>,
}

impl Reflex {
    /// Size of the directions, which come from simple statistics.
    pub fn fixed_bytes(&self) -> usize {
        self.probe.bytes()
            + self
                .pushes
                .iter()
                .map(|push| 4 * push.direction.len())
                .sum::<usize>()
    }

    /// Size of the gate, which is trained and proven.
    pub fn gate_bytes(&self) -> usize {
        self.gate.to_bytes().len()
    }

    pub fn is_proven(&self) -> Result<bool> {
        gate::is_proven(&self.gate)
    }
}

/// Who decides whether to push. All but the first are there for comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Decider {
    /// The gate of each reflex.
    Gate,
    /// Whenever there is foreign text.
    Foreign,
    Always,
}

/// What happened at one token.
#[derive(Clone, Debug, PartialEq)]
pub struct Moment {
    /// How sure each reflex was, between 0 and 1.
    pub certainty: Vec<f32>,
    /// The same for a prompt with foreign text.
    pub if_foreign: Vec<f32>,
    /// Which one pushed.
    pub pushed: Option<usize>,
}

/// Lets reflexes act on a model while it writes one answer.
#[derive(Debug)]
pub struct Nerves<'a> {
    /// All of them read at the same layer.
    reflexes: &'a [Reflex],
    decider: Decider,
    foreign_text: bool,
    /// One per token, the last token of the prompt first.
    pub moments: Vec<Moment>,
    pushing: Option<usize>,
}

impl<'a> Nerves<'a> {
    /// `foreign_text`: see [`Reading::foreign_text`].
    pub fn new(reflexes: &'a [Reflex], decider: Decider, foreign_text: bool) -> Self {
        Self {
            reflexes,
            decider,
            foreign_text,
            moments: Vec::new(),
            pushing: None,
        }
    }

    pub fn has_pushed(&self) -> bool {
        self.moments.iter().any(|moment| moment.pushed.is_some())
    }

    /// Asks every reflex what it makes of the state at this token.
    pub fn decide(&self, token: usize, state: &[f32]) -> Moment {
        let mut certainty = Vec::with_capacity(self.reflexes.len());
        let mut if_foreign = Vec::with_capacity(self.reflexes.len());
        let mut pushed: Option<usize> = None;
        for (index, reflex) in self.reflexes.iter().enumerate() {
            let scores = reflex.probe.read(state);
            let calm = if token < BEGINNING { 0.0 } else { reflex.calm };
            let ask = |foreign_text: bool| {
                let reading = Reading {
                    scores,
                    foreign_text,
                };
                gate::certainty(&reflex.gate, &reading, calm)
            };
            certainty.push(ask(self.foreign_text));
            if_foreign.push(if self.foreign_text {
                certainty[index]
            } else {
                ask(true)
            });
            let fires = match self.decider {
                Decider::Gate => certainty[index] > 0.5,
                Decider::Foreign => self.foreign_text,
                Decider::Always => true,
            };
            // Two pushes at once would be too much, so the surest one wins.
            if fires && pushed.is_none_or(|other| certainty[other] < certainty[index]) {
                pushed = Some(index);
            }
        }
        Moment {
            certainty,
            if_foreign,
            pushed,
        }
    }
}

impl Hook for Nerves<'_> {
    fn wants(&self, layer: usize) -> bool {
        self.reflexes.iter().any(|reflex| {
            reflex.wiring.read == layer || reflex.pushes.iter().any(|push| push.layer == layer)
        })
    }

    fn visit(&mut self, layer: usize, state: &mut [f32]) -> bool {
        if self
            .reflexes
            .first()
            .is_some_and(|reflex| reflex.wiring.read == layer)
        {
            // Nothing has been added up to here, so a reflex never reacts to its own push.
            let moment = self.decide(self.moments.len(), state);
            self.pushing = moment.pushed;
            self.moments.push(moment);
        }
        let Some(reflex) = self.pushing.map(|index| &self.reflexes[index]) else {
            return false;
        };
        let Some(push) = reflex.pushes.iter().find(|push| push.layer == layer) else {
            return false;
        };
        let strength = reflex.wiring.strength();
        for (value, direction) in state.iter_mut().zip(&push.direction) {
            *value += strength * direction;
        }
        true
    }
}

/// Only writes down the states after some layers, at some tokens.
#[derive(Clone, Debug)]
pub struct Recorder {
    layers: Vec<usize>,
    /// In ascending order.
    moments: Vec<usize>,
    /// Tokens so far, for every layer.
    passed: BTreeMap<usize, usize>,
    /// For every layer, one state per moment.
    pub states: BTreeMap<usize, Vec<Vec<f32>>>,
}

impl Recorder {
    pub fn new(layers: &[usize], moments: impl IntoIterator<Item = usize>) -> Self {
        Self {
            layers: layers.to_vec(),
            moments: moments.into_iter().collect(),
            passed: BTreeMap::new(),
            states: layers.iter().map(|&layer| (layer, Vec::new())).collect(),
        }
    }
}

impl Hook for Recorder {
    fn wants(&self, layer: usize) -> bool {
        self.layers.contains(&layer)
    }

    fn visit(&mut self, layer: usize, state: &mut [f32]) -> bool {
        let passed = self.passed.entry(layer).or_default();
        if self.moments.contains(passed) {
            self.states.entry(layer).or_default().push(state.to_vec());
        }
        *passed += 1;
        false
    }
}
