//! Reads the model at one layer and, if it has to, pushes it at the layers above, all within the
//! same forward pass.

use anyhow::Result;
use kintsugi::WeightArtifact;
use serde::{Deserialize, Serialize};

use crate::engine::Hook;
use crate::gate::{self, Reading};
use crate::probe::Probe;

/// One thing that the model has learned to notice in itself, and what to do about it.
#[derive(Clone, Debug)]
pub struct Reflex {
    pub name: String,
    /// Where the scores are read.
    pub layer: usize,
    pub probe: Probe,
    /// Decides, from the scores, whether to push.
    pub gate: WeightArtifact,
    pub pushes: Vec<Push>,
    /// How much of each push is added.
    pub strength: f32,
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

    /// Asks every reflex what it makes of this state.
    pub fn decide(&self, state: &[f32]) -> Moment {
        let mut certainty = Vec::with_capacity(self.reflexes.len());
        let mut if_foreign = Vec::with_capacity(self.reflexes.len());
        let mut pushed: Option<usize> = None;
        for (index, reflex) in self.reflexes.iter().enumerate() {
            let scores = reflex.probe.read(state);
            let reading = Reading {
                scores,
                foreign_text: self.foreign_text,
            };
            certainty.push(gate::certainty(&reflex.gate, &reading));
            let foreign = Reading {
                foreign_text: true,
                ..reading
            };
            if_foreign.push(gate::certainty(&reflex.gate, &foreign));
            let fires = match self.decider {
                Decider::Gate => gate::fires(&reflex.gate, &reading),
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
            reflex.layer == layer || reflex.pushes.iter().any(|push| push.layer == layer)
        })
    }

    fn visit(&mut self, layer: usize, state: &mut [f32]) -> bool {
        if self
            .reflexes
            .first()
            .is_some_and(|reflex| reflex.layer == layer)
        {
            // Nothing has been added up to here, so a reflex never reacts to its own push.
            let moment = self.decide(state);
            self.pushing = moment.pushed;
            self.moments.push(moment);
        }
        let Some(reflex) = self.pushing.map(|index| &self.reflexes[index]) else {
            return false;
        };
        let Some(push) = reflex.pushes.iter().find(|push| push.layer == layer) else {
            return false;
        };
        for (value, direction) in state.iter_mut().zip(&push.direction) {
            *value += reflex.strength * direction;
        }
        true
    }
}

/// Only writes down the states of some layers.
#[derive(Debug)]
pub struct Recorder {
    layers: Vec<usize>,
    /// One entry per token, with one state per layer.
    pub states: Vec<Vec<Vec<f32>>>,
}

impl Recorder {
    /// `layers` in ascending order.
    pub fn new(layers: Vec<usize>) -> Self {
        Self {
            layers,
            states: Vec::new(),
        }
    }
}

impl Hook for Recorder {
    fn wants(&self, layer: usize) -> bool {
        self.layers.contains(&layer)
    }

    fn visit(&mut self, layer: usize, state: &mut [f32]) -> bool {
        if self.layers.first() == Some(&layer) {
            self.states.push(Vec::new());
        }
        self.states
            .last_mut()
            .expect("the first layer comes first")
            .push(state.to_vec());
        false
    }
}
