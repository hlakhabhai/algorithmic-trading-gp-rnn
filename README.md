# Algorithmic Trading with Gaussian Processes and RNNs

MSci Computer Science Final Year Project - University of Birmingham, 2025–26.

## Overview
Investigates whether machine learning can outperform classical rule-based trading 
strategies on the S&P 500 index (2000–2025). Four Gaussian Process variants and an 
LSTM are implemented and evaluated within a shared backtesting framework against 
classical technical indicators and a buy-and-hold benchmark.

## Models
- **GP Regression**: RBF and Matérn kernels, predicting return magnitudes
- **GP Classification**: RBF and Matérn kernels, predicting market direction
- **LSTM**: sequence-based regression and classification

## Key Results
| Model | Result |
|---|---|
| GP Regression | R² ≈ −0.016 (consistent with Efficient Market Hypothesis) |
| GP Classification | 53.6% directional accuracy; 80.12% return vs 80.30% buy-and-hold |
| LSTM | Overfits on regression; fails to exceed random chance on classification |

GP classification closely tracked buy-and-hold performance over the 2020–2025 test 
period. Kernel choice (RBF vs Matérn) had minimal practical effect. GP uncertainty 
estimates provide a meaningful advantage in risk management over point-prediction models.

## Conclusions
- Predicting market direction is more tractable than predicting exact return magnitudes
- Deep learning (LSTM) requires larger datasets or external features for this problem
- GP uncertainty quantification offers practical value beyond raw predictive accuracy

## Stack
Python, GPyTorch, PyTorch, scikit-learn, pandas, numpy, matplotlib

## Structure
```
├── backtesting/     # Backtesting engine (portfolio simulation)
├── data/            # Data loading (using Yahoo Finance via yfinance)
├── evaluation/      # Performance metrics, statistical tests, benchmarking
├── features/        # Feature engineering for GP and LSTM models
├── models/          # Machine learning models (GP, LSTM)
├── plots/           # Output charts and visualisation utilities
├── strategies/      # Classical Trading strategies and ML strategy pipelines
└── visualisation/   # Plotting and comparison visualisations
```


## Data
S&P 500 historical data (2000–2025) sourced from Yahoo Finance.


## Running the Project
```bash
pip install -r requirements.txt
python main.py
```
