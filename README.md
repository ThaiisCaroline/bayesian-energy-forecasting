# Bayesian Energy Forecasting - Anti-Hallucination Framework

> **Probabilistic electricity consumption forecasting with calibrated credibility intervals and the Anti-Hallucination Index (AHI)**  
> Submitted to SEMISH 2026 — 53rd Seminário Integrado de Software e Hardware, CSBC, Gramado/RS

---

## Overview

This repository contains the full source code for the paper:

> **Quantificação de Incerteza na Demanda Elétrica sob Extremos Climáticos: Um Framework Bayesiano Calibrado**  
> Gabriel Vinicius da Maia, Camila Sixel Cordeiro, Vanilda Maschke, Thaís Caroline Vieira, Hugo Menezes Barra, Aline Cristina Antoneli, Eric Tomas Zancanaro  
> SENAI-SC / UDESC / UniSENAI-SC — 2026

The project proposes a methodological framework for probabilistic electricity forecasting using **Bayesian Ridge Regression**, with an original metric called the **Anti-Hallucination Index (AHI)** to verify whether declared credibility intervals (CI) empirically achieve their nominal coverage.

---

## Key Results

| Metric | Value | Threshold | Result |
|--------|-------|-----------|--------|
| MAE | 8.020 kWh | < 15 kWh | ✅ PASS |
| RMSE | 10.016 kWh | < 20 kWh | ✅ PASS |
| R² | 0.8175 | > 0.75 | ✅ PASS |
| Coverage CI 80% | 78.9% | 75–85% | ✅ PASS |
| Coverage CI 90% | 88.4% | 85–95% | ✅ PASS |
| Coverage CI 95% | 95.4% | 90–100% | ✅ PASS |
| Calibration Error | 0.0100 | < 0.05 | ✅ PASS |
| **Anti-Hallucination Index** | **0.8669** | **> 0.80** | ✅ **PASS** |

30 automated unit tests across 5 suites: **100% pass rate**

---

## Project Structure

```
├── data_generator.py   # Deterministic synthetic climate + energy data generator (seed=42)
├── energy_model.py     # Bayesian Ridge Regression model with AHI computation
├── test_model.py       # 30 unit tests across 5 suites (pytest)
├── app.py              # Interactive Streamlit dashboard
└── requirements.txt    # Python dependencies
```

---

## Reproducibility

All experiments use **fixed seed 42** for full reproducibility. The synthetic dataset covers 90 days of hourly observations (2,160 total) with:

- Seasonal temperature pattern with Gaussian noise (σ = 1.5 °C)
- Solar irradiance modeled as sinusoidal (active 6h–18h only)
- Negative humidity–temperature correlation
- 5 injected heat wave events (72h) and 3 cold wave events (48h)
- Causal energy consumption equation with 6 explicit physical components

---

## Installation

```bash
# Clone the repository
git clone https://github.com/ThaiisCaroline/bayesian-energy-forecasting.git
cd bayesian-energy-forecasting

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Run the interactive dashboard
```bash
streamlit run app.py
```

### Train the model and view metrics
```bash
python energy_model.py
```

### Run all unit tests
```bash
python -m pytest test_model.py -v
# or
python test_model.py
```

### Generate the dataset only
```bash
python data_generator.py
```

---

## Anti-Hallucination Index (AHI)

The AHI is an original composite metric proposed in this work:

```
AHI = 0.40 × calibration + 0.40 × R² + 0.20 × RMSE_norm
```

Where:
- **calibration** = 1 − |empirical_coverage − nominal_coverage| / 0.20
- **RMSE_norm** = max(0, 1 − RMSE/50)
- Approval threshold: **AHI ≥ 0.85**
- Tolerance per CI level: **±5 percentage points** (violations trigger automatic test failure)

A model that "hallucinates" statistically would declare a confidence it cannot empirically sustain — the AHI quantifies this gap directly.

---

## Requirements

```
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0
scipy>=1.11.0
streamlit>=1.28.0
plotly>=5.17.0
```

Python 3.9+ recommended.

---

## Citation

If you use this code or methodology in your research, please cite:

```bibtex
@inproceedings{maia2026bayesian,
  author    = {da Maia, Gabriel Vinicius and Cordeiro, Camila Sixel and
               Maschke, Vanilda and Vieira, Thaís Caroline and
               Barra, Hugo Menezes and Antoneli, Aline Cristina and
               Zancanaro, Eric Tomas},
  title     = {Quantificação de Incerteza na Demanda Elétrica sob Extremos
               Climáticos: Um Framework Bayesiano Calibrado},
  booktitle = {Anais do 53º Seminário Integrado de Software e Hardware (SEMISH)},
  publisher = {SBC},
  address   = {Gramado, RS, Brasil},
  year      = {2026}
}
```

---

## License

MIT License — free to use, modify and distribute with attribution.

---

## Contact

Questions or suggestions: open an [Issue](../../issues) or contact the authors via the institutional emails listed in the paper.
