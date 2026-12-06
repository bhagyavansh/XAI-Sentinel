## Scope and interpretation

- Wisconsin Breast Cancer and Wine are small public benchmarks. The Wisconsin benchmark is intended for research demonstrations and is unsuitable for medical diagnosis.
- The application supports 2–40 numerical features and 2–10 discrete classes. Missing predictors use training medians. Grouped, longitudinal and time-dependent datasets need split designs specific to their sampling structure.
- Marginal SHAP masking, independent LIME sampling, training-median replacement and uniform noise can create implausible feature combinations even when every feature remains in range. Class probabilities can be poorly calibrated.
- SHAP permutation estimates and LIME surrogates depend on backgrounds, seeds and computational budgets. Spearman is rank-based. Signed normalized similarity discards total attribution magnitude. Neighbor quality depends on the distance metric and feature correlations.
- Manipulation resistance depends on the sampled directions, trial count and eligibility rules. Three eligible trials suffice to compute the experimental score, but yield a noisy rate. A rate of zero means that the sampled eligible trials contained zero suspicious changes.
- EIS is conditional on its operational definitions. A high score describes behavior observed under those tests. Correctness, fairness, security, human comprehension and general reliability require separate evidence.
- Synthetic shuffling deliberately alters attribution consistency. It represents one strong corruption family and can affect several correlated components simultaneously. The calibration study is exploratory, with repeated observations across models and methods over a small shared sample set.
- Complete-case EIS means can mask coverage differences across models. Check counts and inspect individual components before drawing comparisons. Runtime depends on hardware, library versions and caching.

## Future research

Use larger external cohorts, repeated splits with sample-level uncertainty intervals, data-aware perturbation constraints, group-aware partitioning, alternative controls and user studies. Investigate a minimum eligible-trial requirement derived from interval width and compare against fidelity designs that model feature dependence.
