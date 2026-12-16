# House Price Prediction

An end-to-end machine learning project for predicting residential house prices using the Ames Housing dataset.

**Tech Stack:** Python · Pandas · NumPy · Scikit-learn

**Project Status:** In Progress — Phase 2 Completed

## Project Overview

The objective is to develop a reproducible machine learning workflow that predicts house sale prices from property characteristics, including size, location, construction quality, and available amenities.

Beyond prediction accuracy, this project focuses on understanding the data, evaluating preprocessing decisions, preventing data leakage, and building reusable machine learning components.

**Dataset:** [House Prices — Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)

The labeled dataset contains 1,460 observations, 79 input features, an identifier (`Id`), and the target variable (`SalePrice`).

## Development Progress

- [x] Phase 1 — Exploratory Data Analysis
- [x] Phase 2 — Data Preprocessing (initial workflow)
- [ ] Phase 3 — Model Training and Evaluation

## Phase 1 — Exploratory Data Analysis

The first phase investigates the dataset and identifies characteristics that inform preprocessing decisions.

- Dataset inspection and training/validation split (80/20).
- Missing value analysis and descriptive statistics.
- Target and feature distribution analysis.
- Pearson correlation analysis.
- Outlier detection using IQR, Z-score, and regression residuals.

[View the EDA notebook](notebooks/01_data_exploration.ipynb)

## Phase 2 — Data Preprocessing

The second phase converts raw data into numerical, consistently structured inputs for machine learning.

| Step | Approach |
| --- | --- |
| Missing values | Domain-informed replacement, median and mode imputation |
| Outlier detection | Refined detection using IQR, Z-score, and regression residuals |
| Categorical encoding | Ordinal encoding and One-Hot Encoding |
| Feature transformation | Log transformation of selected positively skewed numerical features |
| Feature scaling | Standardization using `StandardScaler` |
| Preprocessing pipeline | Reusable scikit-learn-compatible preprocessing component |
| Final preparation | Feature/target separation and dataset consistency checks |

### Final Dataset Dimensions

| Dataset | Samples | Input features |
| --- | ---: | ---: |
| Training | 1,168 | 285 |
| Validation | 292 | 285 |

The feature count increases from 79 to 285 primarily through One-Hot Encoding. Preprocessing parameters are learned from training data and applied consistently to validation data.

Outlier detection is used to identify suspicious observations; a final treatment policy has not yet been established. Feature selection is deferred to Phase 3 so its effect can be evaluated against baseline model performance.

[View the preprocessing notebook](notebooks/02_data_preprocessing.ipynb) · [View the preprocessing implementation](src/preprocessing.py)

## Repository Structure

```text
House-Price-Prediction/
├── data/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_data_preprocessing.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── outlier_detection.py
│   └── preprocessing.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Source Modules

| Module | Description |
|---|---|
| [`__init__.py`](src/__init__.py) | Initializes the source directory as a Python package. |
| [`data_loader.py`](src/data_loader.py) | Loads the dataset and splits it into training and validation sets. |
| [`outlier_detection.py`](src/outlier_detection.py) | Detects potential outliers using IQR, Z-score, and regression-based methods. |
| [`preprocessing.py`](src/preprocessing.py) | Provides a reusable pipeline for missing value handling, categorical encoding, feature transformation, and scaling. |

## Getting Started

Clone the repository:

```bash
git clone https://github.com/yahya-mz/House-Price-Prediction.git
cd House-Price-Prediction
```

Create a virtual environment and install dependencies (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Download `train.csv` from the linked dataset page if it is not already available locally, and place it in `data/` (adjust notebook paths if needed).

Launch Jupyter:

```bash
jupyter notebook
```

Run the notebooks in numerical order.

## Current Status

Exploratory analysis and the initial preprocessing workflow are implemented. Model training, feature selection, hyperparameter tuning, and predictive performance evaluation will be documented as development progresses.
