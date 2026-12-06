## Viva questions and answers

**What is the research contribution?**

XAI-Sentinel evaluates existing explanations with five explicit tests and records the conditions and evidence behind each score. It makes explanation generation and explanation evaluation separate steps.

**How do SHAP and LIME differ?**

Permutation SHAP estimates additive contributions from feature coalitions relative to a training background. LIME fits a weighted linear surrogate around one observation and reports local slopes and weighted fit quality.

**What makes the comparison fair?**

Every perturbation for an assessment uses the anchor's target class and feature order. Batch comparisons match test rows and targets across variants. SHAP and LIME retain their own attribution units and settings.

**How does Fidelity work?**

For each feature the engine substitutes its training median, measures the absolute probability change and correlates the resulting feature ranking with absolute attribution ranks. Seeded random permutations provide a baseline. A constant ranking has undefined Spearman correlation.

**How do Stability and Robustness differ?**

Stability averages very small local changes at one bound. Robustness uses successive larger bounds, reports a curve and tracks whether the prediction itself changed.

**Why do you need Consistency?**

Consistency asks whether nearby, comparably predicted cases receive similar attribution profiles. The training pool is filtered by standardized distance, predicted class and target probability.

**What does Manipulation Resistance measure?**

It is one minus the frequency of large attribution changes among sampled perturbations that preserved the model's predicted class and stayed within the target probability tolerance. The denominator and the trial budget matter.

**Why shuffle attributions?**

Shuffling preserves the signed values but changes their assigned features. It controls whether the evaluation reacts to a deliberately degraded attribution process under identical model and sample settings.

**How do you compute and interpret EIS?**

Take the nonnegative weighted mean of all five normalized components and multiply by 100. Any required undefined component yields an incomplete assessment. The experimental category summarizes this protocol's test evidence.

**How do you avoid test leakage?**

Fit transformations and establish reference data using training rows. Explore cutoffs on a separate calibration partition. Apply fixed cutoffs to held-out research results.

**Why report classifier accuracy separately?**

Accuracy compares predicted labels with observed labels. Explanation integrity tests behavior of attributions to the model, even if that model makes the wrong decision.

**How would you strengthen the evidence?**

Use more data and repeated partitions, preserve correlated feature structure during perturbations, include multiple degraded controls, report uncertainty and evaluate explanations with domain users.
