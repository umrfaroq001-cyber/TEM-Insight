# TEM-Insight

## Dose-Adaptive and Bias-Corrected Physics-Informed
## Analysis of TEM Images and Electron Diffraction Patterns

### Overview

TEM-Insight is a physics-informed computational framework
developed for the TEM-view Hackathon 2026.

### Features

- Robust median defocus bias correction
- Automatic diffraction peak detection
- Subpixel peak localization
- Crystal identification: Au, Si and SrTiO3
- Multi-peak lattice parameter estimation
- Interactive Streamlit interface
- Batch predictions for 92 challenge cases

### Methodology

Part A: Contrast transfer function estimation, systematic
bias characterization and robust median correction.

Part B: Reciprocal-space calibration, crystallographic
reflection matching and robust lattice optimization.

### Results

| Metric | Baseline | Bias corrected |
|---|---:|---:|
| Calibration defocus MAE (nm) | 1.2625 | 0.5352 |
| Validation defocus MAE (nm) | 2.4878 | 1.8966 |
| Validation benchmark score | 77.5173 | 79.7110 |

Held-out simulation defocus MAE reduction: 23.8%.

### Limitations

Gaussian dose-adaptive refitting did not provide additional
improvement over bias correction alone.

The application corrects existing CTF estimates but does
not yet perform live CTF fitting from raw TEM images.

Diffraction predictions are limited to the three candidate
materials. Official ground-truth scores remain unknown.

### Run locally

pip install -r requirements.txt

streamlit run app.py

### Acknowledgments

Advanced-EM TEM-view Hackathon 2026.

Challenge 03: Analysis Ground Truth.

https://github.com/Advanced-EM/TEM-view-hackathon-2026
