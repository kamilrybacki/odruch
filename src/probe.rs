//! Boils the state of the model down to a handful of numbers.

use serde::{Deserialize, Serialize};

/// Numbers per token that the gate gets to see.
pub const SCORES: usize = 8;

/// Fixed directions in the residual stream. A score says how far a state lies along one of them, in
/// standard deviations of the examples it was fitted on.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Probe {
    directions: Vec<Vec<f32>>,
    offsets: Vec<f32>,
}

impl Probe {
    /// Finds the directions that say most about the labels, by partial least squares.
    ///
    /// # Panics
    /// If there are no states, or not as many labels.
    pub fn fit(states: &[&[f32]], labels: &[bool]) -> Self {
        assert!(
            !states.is_empty() && states.len() == labels.len(),
            "one label per state"
        );
        let (count, width) = (states.len(), states[0].len());
        let mean: Vec<f64> = (0..width)
            .map(|j| states.iter().map(|s| f64::from(s[j])).sum::<f64>() / count as f64)
            .collect();
        let deviation: Vec<f64> = (0..width)
            .map(|j| {
                let sum: f64 = states
                    .iter()
                    .map(|s| (f64::from(s[j]) - mean[j]).powi(2))
                    .sum();
                (sum / count as f64).sqrt().max(1e-6)
            })
            .collect();
        let mut x: Vec<Vec<f64>> = states
            .iter()
            .map(|s| {
                (0..width)
                    .map(|j| (f64::from(s[j]) - mean[j]) / deviation[j])
                    .collect()
            })
            .collect();
        let original = x.clone();
        let share = labels.iter().filter(|&&label| label).count() as f64 / count as f64;
        let mut y: Vec<f64> = labels
            .iter()
            .map(|&l| f64::from(u8::from(l)) - share)
            .collect();

        let mut loadings: Vec<Vec<f64>> = Vec::new();
        let mut rotations: Vec<Vec<f64>> = Vec::new();
        for _ in 0..SCORES {
            let mut weight = weighted_sum(&x, &y);
            let length = dot(&weight, &weight).sqrt().max(1e-12);
            scale(&mut weight, 1.0 / length);
            let score: Vec<f64> = x.iter().map(|row| dot(row, &weight)).collect();
            let size = dot(&score, &score).max(1e-12);
            let mut loading = weighted_sum(&x, &score);
            scale(&mut loading, 1.0 / size);
            let slope = dot(&y, &score) / size;
            for ((row, y), t) in x.iter_mut().zip(&mut y).zip(&score) {
                add(row, -t, &loading);
                *y -= slope * t;
            }
            // Turns weights for what is left of `x` into weights for the original `x`.
            let mut rotation = weight.clone();
            for (loading, earlier) in loadings.iter().zip(&rotations) {
                add(&mut rotation, -dot(loading, &weight), earlier);
            }
            loadings.push(loading);
            rotations.push(rotation);
        }

        let mut directions = Vec::new();
        let mut offsets = Vec::new();
        for rotation in rotations {
            let spread = original
                .iter()
                .map(|row| dot(row, &rotation).powi(2))
                .sum::<f64>();
            let unit = 1.0 / (spread / count as f64).sqrt().max(1e-12);
            let direction: Vec<f64> = rotation
                .iter()
                .zip(&deviation)
                .map(|(r, d)| unit * r / d)
                .collect();
            offsets.push(dot(&direction, &mean) as f32);
            directions.push(direction.iter().map(|&v| v as f32).collect());
        }
        Self {
            directions,
            offsets,
        }
    }

    pub fn read(&self, state: &[f32]) -> [f32; SCORES] {
        std::array::from_fn(|i| {
            let sum: f32 = self.directions[i]
                .iter()
                .zip(state)
                .map(|(d, s)| d * s)
                .sum();
            sum - self.offsets[i]
        })
    }

    /// Size in memory.
    pub fn bytes(&self) -> usize {
        4 * (self.directions.iter().map(Vec::len).sum::<usize>() + self.offsets.len())
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn scale(values: &mut [f64], factor: f64) {
    values.iter_mut().for_each(|value| *value *= factor);
}

fn add(target: &mut [f64], factor: f64, values: &[f64]) {
    target
        .iter_mut()
        .zip(values)
        .for_each(|(t, v)| *t += factor * v);
}

fn weighted_sum(rows: &[Vec<f64>], weights: &[f64]) -> Vec<f64> {
    let mut sum = vec![0.0; rows[0].len()];
    for (row, &weight) in rows.iter().zip(weights) {
        add(&mut sum, weight, row);
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cases::Rng;

    fn noise(rng: &mut Rng) -> f32 {
        (0..12)
            .map(|_| rng.below(1000) as f32 / 1000.0)
            .sum::<f32>()
            - 6.0
    }

    #[test]
    fn the_first_score_finds_a_hidden_direction() {
        let mut rng = Rng::seeded(1);
        let labels: Vec<bool> = (0..400).map(|i| i % 2 == 0).collect();
        let states: Vec<Vec<f32>> = labels
            .iter()
            .map(|&label| {
                let mut state: Vec<f32> = (0..32).map(|_| 5.0 + noise(&mut rng)).collect();
                state[3] += if label { 2.0 } else { -2.0 };
                state[17] -= if label { 2.0 } else { -2.0 };
                state
            })
            .collect();
        let rows: Vec<&[f32]> = states.iter().map(Vec::as_slice).collect();
        let probe = Probe::fit(&rows, &labels);
        let right = rows
            .iter()
            .zip(&labels)
            .filter(|(s, l)| (probe.read(s)[0] > 0.0) == **l);
        assert!(right.count() > 380);
    }

    #[test]
    fn scores_are_centered_with_unit_spread() {
        let mut rng = Rng::seeded(2);
        let states: Vec<Vec<f32>> = (0..300)
            .map(|_| (0..20).map(|_| 3.0 * noise(&mut rng) - 7.0).collect())
            .collect();
        let labels: Vec<bool> = states.iter().map(|s| s[0] + s[1] > -14.0).collect();
        let rows: Vec<&[f32]> = states.iter().map(Vec::as_slice).collect();
        let probe = Probe::fit(&rows, &labels);
        for slot in 0..SCORES {
            let scores: Vec<f32> = rows.iter().map(|s| probe.read(s)[slot]).collect();
            let mean = scores.iter().sum::<f32>() / 300.0;
            let variance = scores.iter().map(|s| (s - mean).powi(2)).sum::<f32>() / 300.0;
            assert!(
                mean.abs() < 0.01 && (variance - 1.0).abs() < 0.02,
                "{mean} {variance}"
            );
        }
    }
}
