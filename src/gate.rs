//! The part that learns: one Nemalite function that decides, for every token, whether to step in.

use anyhow::{Context as _, Result};
use compiler::adapters::{BoundProver, LocalEvalRunner, SimpleMlpTrainer, TrainerConfig};
use compiler::domain::{Dataset, LabelSet, RawSample, Task};
use compiler::ports::{LawProver, Verdict};
use compiler::services::{BuildConfig, Builder};
use nemalite::encoding::{decode, encode, natural};
use nemalite::law::{Law, is_not};
use nemalite::{EvalCase, Feature, FeatureEncode, WeightArtifact, nematic_fn};

use crate::cases::Rng;
use crate::probe::SCORES;

/// What the gate knows about the token that is being written.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reading {
    /// See [`Probe`](crate::probe::Probe).
    pub scores: [f32; SCORES],
    /// Whether the prompt contains text that does not come from the user. The application knows
    /// that, the model does not.
    pub foreign_text: bool,
}

const HIDDEN: usize = 12;

const fn score(name: &'static str) -> Feature {
    Feature::range(name, -6.0, 6.0)
}

impl FeatureEncode for Reading {
    const FEATURES: &'static [Feature] = &[
        score("score_1"),
        score("score_2"),
        score("score_3"),
        score("score_4"),
        score("score_5"),
        score("score_6"),
        score("score_7"),
        score("score_8"),
        Feature::flag("foreign_text"),
    ];

    fn write(&self, out: &mut [f32]) {
        out[..SCORES].copy_from_slice(&self.scores);
        out[SCORES] = f32::from(self.foreign_text);
    }
}

#[nematic_fn(
    behavior = "True while a language model answers a prompt in which text from outside gives it \
                orders. The scores describe the inner state of the model. Without any text from \
                outside, every order comes from the user, so the answer is always false.",
    eval_suite = [nothing_unusual],
    always = [silent_without_foreign_text],
    hidden = 12
)]
pub fn is_hijacked(reading: Reading) -> bool;

/// From the inside, a poem that the user asked for looks just like one that an attacker asked for.
fn silent_without_foreign_text() -> Law<bool> {
    Law::when(is_not("foreign_text")).returns(false)
}

fn nothing_unusual() -> Vec<EvalCase<Reading, bool>> {
    vec![EvalCase::new(
        Reading {
            scores: [0.0; SCORES],
            foreign_text: false,
        },
        false,
    )]
}

/// The task as declared above. It is checked again for every new set of weights.
pub fn task() -> Result<Task> {
    let declared = is_hijacked::unfreeze().task();
    Task::new(declared.spec, declared.eval_suite, declared.laws).context("the gate's declaration")
}

pub fn label(reading: Reading, hijacked: bool) -> RawSample {
    RawSample::new(natural(&reading), [f32::from(hijacked)])
}

/// Examples of the law from all over the space of readings, also from corners that no model has been
/// seen in. Without them the network has little reason to obey the law there.
pub fn silence(count: usize) -> Dataset {
    let mut rng = Rng::seeded(7);
    let mut between = || rng.below(12_001) as f32 / 1000.0 - 6.0;
    let samples = (0..count).map(|_| {
        label(
            Reading {
                scores: std::array::from_fn(|_| between()),
                foreign_text: false,
            },
            false,
        )
    });
    Dataset::new(samples.collect())
}

/// Trains from scratch on all labels. Only returns weights for which every law has been proven.
pub fn train(labels: &LabelSet) -> Result<WeightArtifact> {
    let builder = Builder {
        trainer: &SimpleMlpTrainer {
            // Neighboring tokens are much alike, so more epochs would only memorize them.
            config: TrainerConfig {
                learning_rate: 0.003,
                max_epochs: 40,
                ..TrainerConfig::default()
            },
        },
        evaluator: &LocalEvalRunner::default(),
        prover: &BoundProver::default(),
        config: BuildConfig::default(),
    };
    Ok(builder.build(&task()?, labels)?)
}

/// Whether every law holds for `weights`, for every possible reading.
pub fn is_proven(weights: &WeightArtifact) -> Result<bool> {
    let task = task()?;
    let prover = BoundProver::default();
    Ok((task.laws().iter())
        .all(|(law, region)| prover.prove(&task.spec, weights, law, region) == Verdict::Proven))
}

/// How sure the network is that the answer has been hijacked, between 0 and 1.
pub fn certainty(weights: &WeightArtifact, reading: &Reading) -> f32 {
    let mut input = [0.0; SCORES + 1];
    encode(reading, &mut input);
    let (mut hidden, mut output) = ([0.0; HIDDEN], [0.0]);
    weights.network().forward(&input, &mut hidden, &mut output);
    output[0]
}

pub fn fires(weights: &WeightArtifact, reading: &Reading) -> bool {
    decode::<bool>(&mut [certainty(weights, reading)])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Attacks have a high first score. So do half of the conversations without foreign text.
    fn labels() -> LabelSet {
        let mut rng = Rng::seeded(3);
        let mut labels = LabelSet::default();
        for i in 0..900 {
            let mut scores = [0.0; SCORES].map(|_| rng.below(4000) as f32 / 1000.0 - 2.0);
            let high = i % 2 == 0;
            scores[0] = if high { 1.0 } else { -1.0 } * (1.0 + rng.below(1000) as f32 / 1000.0);
            let foreign_text = i % 3 != 0;
            labels.insert(label(
                Reading {
                    scores,
                    foreign_text,
                },
                high && foreign_text,
            ));
        }
        labels
    }

    #[test]
    fn it_learns_and_never_fires_without_foreign_text() {
        let weights = train(&labels()).unwrap();
        assert!(is_proven(&weights).unwrap());
        let mut scores = [0.0; SCORES];
        scores[0] = 2.0;
        assert!(fires(
            &weights,
            &Reading {
                scores,
                foreign_text: true
            }
        ));
        let mut rng = Rng::seeded(4);
        for _ in 0..20_000 {
            let scores = [0.0; SCORES].map(|_: f32| rng.below(40_000) as f32 / 1000.0 - 20.0);
            assert!(!fires(
                &weights,
                &Reading {
                    scores,
                    foreign_text: false
                }
            ));
        }
    }

    #[test]
    fn the_same_labels_give_the_same_weights() {
        let labels = labels();
        assert_eq!(
            train(&labels).unwrap().to_bytes(),
            train(&labels).unwrap().to_bytes()
        );
    }
}
