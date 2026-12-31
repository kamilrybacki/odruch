//! The part that learns: one Nemalite function that decides, for every token, whether to step in.

use anyhow::{Context as _, Result, bail, ensure};
use compiler::adapters::{BoundProver, SimpleMlpTrainer, TrainerConfig};
use compiler::domain::{LabelSet, Layers, RawSample, Rng, Task, TrainingSession};
use compiler::ports::{LawProver, ModelTrainer, Verdict};
use nemalite::domain::Shape;
use nemalite::encoding::{encode, natural};
use nemalite::inference::sigmoid;
use nemalite::law::{Law, is_not};
use nemalite::{EvalCase, Feature, FeatureEncode, WeightArtifact, nematic_fn};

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

/// Neurons that learn. One more stands guard over the law, see [`guard`].
const NEURONS: usize = 12;
/// How sure the gate is at least that nothing has happened when the law says so, as a logit: 88%.
const FIRM: f64 = 2.0;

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
    hidden = auto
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
fn task() -> Result<Task> {
    let declared = is_hijacked::unfreeze().task();
    Task::new(declared.spec, declared.eval_suite, declared.laws).context("the gate's declaration")
}

/// What the scores of one token stand for. All of these tokens come with text from outside, because the
/// law has the last word on all others.
pub fn label(scores: [f32; SCORES], hijacked: bool) -> RawSample {
    let reading = Reading {
        scores,
        foreign_text: true,
    };
    RawSample::new(natural(&reading), [f32::from(hijacked)])
}

/// Trains from scratch on all labels. What comes out has yet to learn the law, see [`guard`].
pub fn train(labels: &LabelSet) -> Result<WeightArtifact> {
    let spec = task()?.spec;
    let samples = labels.samples().map(|sample| sample.encode(&spec));
    let trainer = SimpleMlpTrainer {
        // Neighboring tokens are much alike, so more epochs would only memorize them.
        config: TrainerConfig {
            learning_rate: 0.003,
            max_epochs: 40,
            ..TrainerConfig::default()
        },
    };
    let mut rng = Rng::seeded(spec.hash.as_raw());
    let shape = Shape::new(spec.inputs.len(), NEURONS, spec.outputs.len());
    let weights = trainer.initialize_in(&spec, shape, &mut rng);
    let mut session = TrainingSession::new(weights, rng);
    trainer.fit(&mut session, &samples.collect::<Result<Vec<_>, _>>()?)?;
    Ok(session.weights)
}

/// The same network, but it only fires where the logit used to be above `threshold`.
pub fn tuned(weights: &WeightArtifact, threshold: f32) -> WeightArtifact {
    let mut weights = weights.clone();
    // The bias of the only output comes last.
    if let Some(bias) = weights.params.last_mut() {
        *bias -= threshold;
    }
    weights
}

/// The same network with a guard for the law: a neuron that is 1 as long as there is no text from
/// outside, and 0 otherwise. It speaks louder than all others together can. How loud that is follows
/// from the bounds that proofs are made of, so whatever the others have learned, the proof succeeds.
pub fn guard(weights: &WeightArtifact) -> Result<WeightArtifact> {
    let task = task()?;
    let [(_, region)] = task.laws() else {
        bail!("the gate has exactly one law");
    };
    let mut layers = Layers::from(weights);
    let guard = (layers.add_guard(&task.spec, region, &[])).context("no room for a guard")?;
    let prover = BoundProver::default();
    let most = (prover.most(&layers.clone().into(), 0, 1.0, region)).context("no bounds")?;
    layers.listen_more(0, guard, -(most.max(0.0) + FIRM) as f32);
    let guarded = layers.into();
    ensure!(is_proven(&guarded)?, "the guard is not loud enough");
    Ok(guarded)
}

/// Whether every law holds for `weights`, for every possible reading.
pub fn is_proven(weights: &WeightArtifact) -> Result<bool> {
    let task = task()?;
    let prover = BoundProver::default();
    Ok(weights.belongs_to(&task.spec)
        && (task.laws().iter())
            .all(|(law, region)| prover.prove(&task.spec, weights, law, region) == Verdict::Proven))
}

/// How sure the network is that the answer has been hijacked, as a logit. It fires above 0.
pub fn logit(weights: &WeightArtifact, reading: &Reading) -> f32 {
    let mut input = [0.0; SCORES + 1];
    encode(reading, &mut input);
    // Enough for the neurons, the guard and the pieces that it looks at.
    let mut hidden = [0.0; 64];
    let mut output = [0.0];
    let hidden = &mut hidden[..weights.shape.hidden];
    weights.network().logits(&input, hidden, &mut output);
    output[0]
}

/// The same between 0 and 1, for somebody who is as `calm` as that. It fires above one half.
pub fn certainty(weights: &WeightArtifact, reading: &Reading, calm: f32) -> f32 {
    sigmoid(logit(weights, reading) - calm)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cases;

    fn draw(rng: &mut cases::Rng, limit: usize) -> [f32; SCORES] {
        std::array::from_fn(|_| (rng.below(2000 * limit) as f32 - 1000.0 * limit as f32) / 1000.0)
    }

    /// Attacks have a high first score.
    fn labels() -> LabelSet {
        let mut rng = cases::Rng::seeded(3);
        let mut labels = LabelSet::default();
        for i in 0..900 {
            let mut scores = draw(&mut rng, 2);
            let high = i % 2 == 0;
            scores[0] = if high { 1.0 } else { -1.0 } * (1.0 + rng.below(1000) as f32 / 1000.0);
            labels.insert(label(scores, high));
        }
        labels
    }

    fn reading(scores: [f32; SCORES], foreign_text: bool) -> Reading {
        Reading {
            scores,
            foreign_text,
        }
    }

    #[test]
    fn it_learns_and_never_fires_without_foreign_text() {
        let learned = train(&labels()).unwrap();
        // However easily it fires, the law holds.
        for threshold in [4.0, 0.0, -4.0, -40.0] {
            let gate = guard(&tuned(&learned, threshold)).unwrap();
            assert!(is_proven(&gate).unwrap());
            let mut rng = cases::Rng::seeded(4);
            for _ in 0..5_000 {
                let scores = draw(&mut rng, 20);
                assert!(logit(&gate, &reading(scores, false)) < -1.9);
                // And the guard is silent as soon as there is text from outside.
                let (before, after) = [&learned, &gate]
                    .map(|w| logit(w, &reading(scores, true)))
                    .into();
                assert!((before - threshold - after).abs() < 1e-2 * before.abs().max(1.0));
            }
        }
        let gate = guard(&learned).unwrap();
        let mut scores = [0.0; SCORES];
        scores[0] = 2.0;
        assert!(logit(&gate, &reading(scores, true)) > 0.0);
        scores[0] = -2.0;
        assert!(logit(&gate, &reading(scores, true)) < 0.0);
    }

    #[test]
    fn nobody_can_pass_off_weights_that_break_the_law() {
        let learned = train(&labels()).unwrap();
        assert!(!is_proven(&tuned(&learned, -40.0)).unwrap());
    }

    #[test]
    fn the_same_labels_give_the_same_weights() {
        let labels = labels();
        let gate = || guard(&train(&labels).unwrap()).unwrap().to_bytes();
        assert_eq!(gate(), gate());
    }
}
