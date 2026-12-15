//! Pre- and post-processing around a run: shape buckets, softmax, pooling, normalization (taken from Laravel Orca).

use crate::prediction::Classification;

/// Rounds a sequence length up to a power of two, capped at `max`, so ONNX Runtime sees few distinct shapes.
pub(crate) fn bucket(length: usize, max: usize) -> usize {
    length.max(1).next_power_of_two().min(max).max(length.min(max))
}

/// Probabilities from logits.
pub(crate) fn softmax(logits: &[f32]) -> Vec<f32> {
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|logit| (logit - top).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.into_iter().map(|exp| exp / sum).collect()
}

/// The classification for one row of logits. Unlabeled outputs read `LABEL_0`, `LABEL_1`, ….
pub(crate) fn classify(logits: &[f32], labels: &[String]) -> Classification {
    let scores: Vec<(String, f32)> = softmax(logits)
        .into_iter()
        .enumerate()
        .map(|(index, score)| {
            let label = labels.get(index).cloned().unwrap_or_else(|| format!("LABEL_{index}"));
            (label, score)
        })
        .collect();
    let (label, score) = scores
        .iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .cloned()
        .unwrap_or_default();
    Classification { label, score, scores }
}

/// The average of the token vectors the attention mask keeps.
pub(crate) fn mean_pool(hidden: &[f32], mask: &[i64], width: usize) -> Vec<f32> {
    let mut sum = vec![0.0_f32; width];
    let mut count = 0.0_f32;
    for (token, keep) in hidden.chunks(width).zip(mask) {
        if *keep != 0 {
            sum.iter_mut().zip(token).for_each(|(s, t)| *s += t);
            count += 1.0;
        }
    }
    sum.iter_mut().for_each(|s| *s /= count.max(1.0));
    sum
}

/// Scales a vector to length 1 (unless it is zero).
pub(crate) fn normalize(mut vector: Vec<f32>) -> Vec<f32> {
    let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > f32::EPSILON {
        vector.iter_mut().for_each(|v| *v /= norm);
    }
    vector
}

/// A relevance score between 0 and 1 from a logit.
pub(crate) fn sigmoid(logit: f32) -> f32 {
    1.0 / (1.0 + (-logit).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_round_up_to_powers_of_two() {
        assert_eq!(bucket(1, 512), 1);
        assert_eq!(bucket(3, 512), 4);
        assert_eq!(bucket(9, 512), 16);
        assert_eq!(bucket(300, 512), 512);
        assert_eq!(bucket(600, 512), 512);
        assert_eq!(bucket(5, 6), 6);
    }

    #[test]
    fn classifies_with_labels_and_falls_back_to_indexes() {
        let labels = vec!["negative".to_owned(), "positive".to_owned()];
        let verdict = classify(&[0.0, 2.0], &labels);
        assert_eq!(verdict.label, "positive");
        assert!((verdict.scores.iter().map(|s| s.1).sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(verdict.score > 0.88 && verdict.score < 0.89, "{}", verdict.score);

        assert_eq!(classify(&[0.0, 0.0, 5.0], &labels).label, "LABEL_2");
    }

    #[test]
    fn softmax_is_stable_for_large_logits() {
        let probabilities = softmax(&[1000.0, 1000.0]);
        assert_eq!(probabilities, [0.5, 0.5]);
    }

    #[test]
    fn mean_pooling_skips_padding() {
        let hidden = [1.0, 2.0, 3.0, 4.0, 100.0, 100.0];
        assert_eq!(mean_pool(&hidden, &[1, 1, 0], 2), [2.0, 3.0]);
    }

    #[test]
    fn normalizes_but_leaves_zero_alone() {
        assert_eq!(normalize(vec![3.0, 4.0]), [0.6, 0.8]);
        assert_eq!(normalize(vec![0.0, 0.0]), [0.0, 0.0]);
    }

    #[test]
    fn sigmoid_is_centered() {
        assert!((sigmoid(0.0) - 0.5).abs() < f32::EPSILON);
        assert!(sigmoid(10.0) > 0.99);
    }
}
