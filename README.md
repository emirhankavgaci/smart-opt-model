# Leukemia Biomarker Discovery via Meta-Heuristic Optimization

This repository contains a from-scratch Python implementation of two binary swarm intelligence algorithms—**V-Shaped BPSO** and **Shifted-Sigmoid BGWO**—designed for feature selection on high-dimensional microarray data. 

Developed to address the "Curse of Dimensionality" in the Golub Leukemia dataset (7129 genes, 72 samples), the system identifies a highly accurate consensus panel of 133 "Golden Biomarkers" while maintaining a strict, leakage-free 10-Fold Cross-Validation pipeline.

## Key Features
- **Custom Optimizers:** BPSO and BGWO implemented purely in NumPy, utilizing V-Shaped and Shifted-Sigmoid transfer functions to overcome the zero-velocity trap and early stagnation.
- **Leakage-Free Validation:** Z-score standardization and zero-variance filtering are applied *strictly inside* the 10-Fold CV loops to prevent data leakage.
- **Advanced Metrics:** Evaluates feature subsets using a multi-objective fitness function that balances dimensionality reduction with classification performance (Accuracy, F1-Score, and Matthews Correlation Coefficient).

## Installation
Clone the repository and install the required dependencies:
```bash
git clone [https://github.com/emirhankavgaci/smart-opt-model.git](https://github.com/emirhankavgaci/smart-opt-model.git)
cd smart-opt-model
pip install -r requirements.txt
```

## Usage
To execute the full pipeline—including Exploratory Data Analysis (EDA), baseline model evaluation, BPSO & BGWO optimization, and result visualization—simply run:
```bash
python main.py
```
*Note: All generated high-resolution plots (PCA projections, convergence curves, execution times, and Venn diagrams) are saved automatically in the `results/figures/` directory.*

## Performance Summary
Tested using a K-Nearest Neighbors (k=3) wrapper under stratified 10-Fold CV:
- **Baseline (7129 Genes):** 0.8482 Accuracy | 0.7233 F1-Score
- **V-Shaped BPSO (985 Genes):** 0.9714 Accuracy | 0.9500 F1-Score
- **Shifted-Sigmoid BGWO (732 Genes):** 0.9857 Accuracy | 0.9800 F1-Score
- **Consensus Panel (133 Genes):** A 98.1% dimensionality reduction that isolates statistically significant leukemia markers (e.g., *TCF3*, *FAH*, *LTB*) verified via Welch's t-test.
