## Data and evaluation flow

~~~text
 Offline benchmark / UTF-8 CSV
              │
      Validate and split
              │
              ├─ Train ── fit preprocessing and model ── Joblib
              │                    │
              │                    ├─ probability-based SHAP and LIME
              │                    └─ training references and neighbors
              │
              ├─ Calibration ── genuine/control assessments ── explore cutoffs
              │
              └─ Test ── prediction metrics + five integrity measurements
                                       │
                             EIS and supporting evidence
                                       │
                             SQLite / CSV / JSON / plots
~~~

The nine Streamlit views call the same core model and integrity functions as the experiment runner. Streamlit caches benchmark and CSV loading and keeps models and bounded explanation caches in session state. An explanation cache belongs to a trained model and a set of explainer settings. Within that cache, target class, method and preprocessed input bytes identify the computation. Generation time records the actual uncached computation for the stored result. A fresh server session can retrain the same deterministic configuration or use its own trusted Joblib artifacts in Python.

The Joblib pipeline contains preprocessing and classifier in one artifact. Persistence writes a temporary file in the target directory and replaces the final file as a single operation. The dashboard accepts CSV data. SQLite saves a completed multi-method submission in a single transaction and exposes full diagnostics in JSON exports.

Comparison groups records by protocol version, split, dataset fingerprint, trial configuration, weights, category bounds and seed. Model and method-specific settings identify variants. The comparison view intersects shared samples, inputs and target classes and reports the number of complete scores.
