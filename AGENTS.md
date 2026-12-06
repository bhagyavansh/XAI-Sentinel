# XAI-Sentinel development

Use Python 3.12 and run `python -m pytest -q` before delivering code changes. Keep model performance and explanation integrity as separate measurements. Fit all preprocessing and explanation reference data on training rows. Use the calibration partition for threshold investigation and keep the final test partition out of threshold selection.

Version changes to metric semantics in `config/settings.py`. Record settings and undefined metric outcomes in experiment exports. Use actual runs for reported numbers.
