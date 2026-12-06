## Research problem

Feature attributions describe an aspect of a model's output. XAI-Sentinel investigates how those attributions respond to feature masking, local perturbations, similar cases, increasing noise and bounded prediction-preserving perturbations. The contribution is a reproducible post-hoc evaluation workflow with explicit component diagnostics and an experimental aggregate score. Both Phase I reports supplied with the repository specify this research scope.

## Partitions and model performance

Dataset preparation removes duplicate modeled rows and rejects identical feature rows with conflicting labels. Stratified partitions default to approximately 60% training, 20% calibration and 20% held-out test, with seed 42. Median imputation and z-score standardization are fitted on the training partition. The SHAP background, LIME background distribution, masking reference, neighbor pool and perturbation bounds also use training rows.

Held-out accuracy, macro precision, macro recall, macro F1, confusion matrix and ROC-AUC quantify prediction performance separately. Binary AUC uses the second class in the stored class order. Multiclass AUC uses macro one-vs-rest. Reported fit time includes preprocessing. Test prediction time measures the complete pipeline across the test partition.

## Attribution representations

Write $p_t(x)$ for target class $t$'s probability and $a(x)$ for the feature-aligned, signed attribution vector. The engine fixes $t$ for the anchor and all perturbations and neighbors, even when their predicted classes change. Exploratory single-row assessments default to the anchor's predicted class. Batch comparisons use the observed class as the common target across models.

- SHAP uses the official permutation explainer with an independent masker, 16 seeded training background rows and three antithetic passes by default. Contributions are additive in probability units. The expected value is the average target probability over the background. The waterfall groups smaller contributions by summation.
- LIME fits the official locally weighted surrogate with 512 seeded samples by default, centered on the instance and with continuous features, all features retained and no discretization. Its slopes represent local changes in modeled probability per unit in the surrogate's standardized inputs. The intercept, local prediction and weighted surrogate $R^2$ are reported separately. LIME slopes and SHAP contributions have different meanings and scales. The project compares protocol results across methods and uses signed vector similarity within one method.
- Global SHAP displays mean absolute attribution over a seeded sample of test rows for a fixed class. It describes the chosen sample and background.

## Common signed similarity

For finite vectors with non-negligible absolute mass, define $u(a)=a/\lVert a\rVert_1$ and

$$
s(a,b) = 1 - \frac{1}{2}\lVert u(a)-u(b)\rVert_1.
$$

The triangle inequality gives a range from 0 to 1. Equal nonzero vectors score 1 and opposite nonzero vectors score 0. Positive rescaling leaves the score invariant. A zero or near-zero mass ($\le10^{-12}$), incompatible shape or nonfinite vector makes similarity undefined.

## Five component measurements

| Component | Raw measurement and normalization | Eligibility and diagnostics |
|---|---|---|
| Fidelity | Replace feature $j$ with its training median and compute $d_j=\lvert p_t(x)-p_t(x_{j\gets m_j})\rvert$. Compute Spearman $\rho$ of $\lvert a_j\rvert$ and $d_j$, then set $F=(1+\rho)/2$. | Ties use average ranks. Constant vectors make correlation undefined. The reference baseline averages 32 seeded random permutations of the importance ordering against the same masking effects. |
| Stability | $S$ is mean signed similarity over local perturbations with per-feature bounds of 0.03 training SD, using five trials by default. | Excludes unchanged inputs and undefined similarities. Reports class changes and absolute target probability differences alongside similarity. |
| Consistency | $C$ is mean signed similarity for the nearest eligible training rows by root-mean-square distance in standardized feature space. | Defaults require the same predicted class, target probability distance at most 0.12 and RMS distance in $(0,1.25]$. Select up to four rows and require at least two valid explanations. |
| Robustness | For each of 0.06, 0.15 and 0.30 training SD, average valid signed similarities over four shared directions. $R$ is the mean of the three level means. | Every level needs a defined mean. The main curve includes prediction changes, and diagnostics also show the class-preserving subset and target probability differences. |
| Manipulation resistance | With default scale 0.25 training SD, run 16 trials and call an eligible trial suspicious when $s<0.75$. The raw frequency is $k/n$ and $M=1-k/n$. | Eligible trials change the input, preserve the predicted class, move target probability by at most 0.03 and have a defined similarity. A score requires at least three valid trials. |

Perturbation directions draw independently and uniformly from $[-1,1]$ per feature and trial. A scale $\epsilon$ gives a coordinate change bounded by $\epsilon$ in training-standardized units. Each coordinate stays within the observed training range extended to include the anchor when the anchor lies outside that range. Constant training features do not move. Stability and robustness have different scales and summaries. The checks can correlate.

## Explanation Integrity Score

$$
\mathrm{EIS}=100\sum_{i=1}^{5}w_i s_i,\quad w_i\ge0,\quad \sum_i w_i=1.
$$

The default weights are 0.20 each. An undefined component withholds EIS and returns INCOMPLETE, including when the chosen weight of that component is zero. The default experimental boundaries are TRUST at 80 and above, VERIFY from 60 inclusive to 80 exclusive, and UNRELIABLE below 60. The component results, valid trial counts, warnings and test conditions remain visible for every category.

## Synthetic controls and calibration

A synthetic control uses a seeded feature permutation specific to each distinct preprocessed input. It retains the original attribution mass and leaves the input and model unchanged at the moment of corruption. Changes under this control show how a deliberately degraded attribution process interacts with the chosen tests. This does not supply a general reliability label.

The runner draws class-balanced samples within each partition when the available rows allow it. It runs genuine and shuffled explanations on identical rows, targets, trained models and metric settings. It fits no threshold on the test rows. Using only complete paired calibration results, it selects a lower candidate cutoff by maximizing balanced genuine-versus-shuffle classification accuracy. Ties favor the provisional lower cutoff of 60. It selects the smallest distinct upper candidate above that cutoff with an empirical shuffle pass rate at or below 10% and a positive genuine pass rate. Candidate cutoffs are observed-score midpoints plus 0 and 100. If neither objective yields a valid pair, the report states the evidence gap. The test sensitivity report applies available frozen cutoffs and pre-specified alternatives without refitting.

## References

- Ribeiro, M. T., Singh, S., and Guestrin, C. (2016). “Why Should I Trust You?” Explaining the Predictions of Any Classifier. Proceedings of ACM SIGKDD, 1135–1144. [ACM publication](https://doi.org/10.1145/2939672.2939778)
- Lundberg, S. M., and Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. Advances in Neural Information Processing Systems 30. [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)
- Miller, T. (2019). Explanation in Artificial Intelligence: Insights from the Social Sciences. Artificial Intelligence 267, 1–38. [Publisher DOI](https://doi.org/10.1016/j.artint.2018.07.007)
- Kim, J., Maathuis, H., and Sent, D. (2024). Human-Centered Evaluation of Explainable AI Applications: A Systematic Review. Frontiers in Artificial Intelligence 7, 1456486. [Publisher DOI](https://doi.org/10.3389/frai.2024.1456486)
- Baniecki, H., and Biecek, P. (2024). Adversarial Attacks and Defenses in Explainable Artificial Intelligence: A Survey. Information Fusion 107, 102303. [Publisher DOI](https://doi.org/10.1016/j.inffus.2024.102303)
