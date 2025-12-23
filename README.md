# Thesis Code: Python Experiments & Jupyter Analyses

This repository contains the full Python implementation and analysis pipeline for the bachelor thesis.  
It includes (1) experiment scripts that generate trial-level data and (2) Jupyter notebooks that analyze the results and export thesis-ready LaTeX tables.

---

## What’s in here?

### 1) Experiments (data generation)
The experiments are implemented as Python scripts that run autonomously (as described in the thesis methodology).  
Each run produces structured outputs (e.g., CSV logs) that are written to `batch_runs/` and later consumed by the analysis notebooks.

### 2) Analysis (estimation, inference, LaTeX export)
The analysis is performed in Jupyter notebooks. These notebooks load the raw run outputs from `batch_runs/`, compute the reported statistics/tests, generate figures, and export LaTeX tables into `analysis/latex_tables/` for inclusion in the thesis.
The notebooks are also exported as .HTML to view without Jupyter Notebook.

---

## Repository structure

```text
thesis_code/
├── model_registry.py
├── large_experiment.py
├── .env.example
├── experiments/
│   ├── CoinToss.py
│   ├── StatisticianSalesRep.py
│   ├── RealisticSalesRep.py
│   ├── env_utils.py
│   └── csv_utils.py
├── batch_runs/
│   └── ... (saved experiment outputs; e.g., CSV/JSON logs per run)
└── analysis/
    ├── CoinToss_Estimation_Inference.ipynb
    ├── Sales_Estimation_Inference.ipynb
    └── latex_tables/
        └── ... (exported .tex tables included in the thesis)
