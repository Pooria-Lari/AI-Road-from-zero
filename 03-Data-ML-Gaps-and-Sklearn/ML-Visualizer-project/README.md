# Multi-Model Visualizer

A desktop application for learning and demonstrating machine learning. Load or generate data, clean it, train models, watch them learn, and compare the results, all from a graphical interface built with Tkinter and Matplotlib.

Most algorithms are implemented from scratch with NumPy. scikit-learn is available as an optional, faster backend.

## Features

- **50 built-in synthetic datasets** for regression, classification and clustering
- **Animated training** with GD, Momentum, RMSProp and Adam, plus adaptive animation speed
- **Data Cleaner**: a graphical front end for common pandas operations
- **Preprocessing**: missing values, IQR outlier removal, scaling, PCA and train/test split
- **Model Lab**: cross-validated comparison of models, feature importance and single-sample prediction
- **Auto Recommend**: tries model and parameter combinations and suggests one
- **Playground**: live parameter sliders, click-to-add points and an optimizer race
- **Presets**: Simple, Balanced and Complex parameter sets
- **Full metrics** with ROC, precision-recall and residual plots

## Installation

Requires Python 3 with Tkinter.

```bash
git clone https://github.com/Pooria-Lari/ML-Visualizer.git
cd ML-Visualizer
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install scikit-learn         # optional backend
python main.py
```

On Debian or Ubuntu, Tkinter may need to be installed separately: `sudo apt install python3-tk`.

## Quick start

1. Choose a dataset, for example `cls_circle`.
2. Choose a model, such as **SVM**, or a preset.
3. Press **Start / Resume**.
4. Press **All Metrics** to inspect the results.

To use your own data, press **Load CSV**, clean the data, select the target column and press **Use for training**.

## Models

| Model | Task | Manual implementation |
|---|---|---|
| Linear / Ridge Regression | Regression | Gradient-based (animated); closed form in Model Lab |
| Polynomial Regression | Regression | Gradient-based (animated) |
| Lasso | Regression | Coordinate descent |
| Logistic Regression | Classification | Gradient-based |
| Neural Network (MLP) | Classification | One tanh hidden layer |
| Naive Bayes | Classification | Gaussian |
| KNN | Both | Euclidean distance |
| Decision Tree | Both | CART |
| Random Forest | Both | Bootstrap with random feature selection |
| Gradient Boosting | Both | Shallow trees fitted to residuals |
| SVM / SVR | Both | RBF kernel, dual coordinate descent |
| K-Means | Clustering | Gradient updates of centroids |

The **Backend** option (`Manual` or `scikit-learn`) affects Model Lab, Auto Recommend and the non-animated models. Animated models always use the manual code.

## Datasets

| Group | Examples |
|---|---|
| Original set (12) | `linear_noisy`, `quadratic`, `moons`, `blobs` |
| `reg_*` (18) | `reg_house_price`, `reg_damped_wave` |
| `cls_*` (14) | `cls_xor`, `cls_spiral` |
| `clu_*` (6) | `clu_four_corners`, `clu_overlapping` |

All of them are synthetic. Names such as `house_price` describe the shape of the data, not a real source.

## Metrics

- **Classification:** accuracy, balanced accuracy, precision, recall, F1, specificity, MCC, Cohen’s kappa, ROC AUC, mean average precision, log loss, Brier score
- **Regression:** R², adjusted R², explained variance, MAE, MSE, RMSE, median absolute error, max error, MAPE
- **Clustering:** silhouette, Davies-Bouldin, Calinski-Harabasz, inertia

Some metrics appear only when they are defined for the model and data.

## Project structure

```
├── main.py
├── requirements.txt
├── data/            datasets, dataset library, CSV loader
├── preprocessing/   scalers and leakage-safe pipeline
├── models/          algorithms, backends, evaluation toolkit, metrics
├── training/        optimizers, trainer, animation speed
└── ui/              main window, plots, cleaner, lab, playground,
                     recommender, presets, metrics view
```

## Limitations

- Main-screen classification is binary (labels 0 and 1). Model Lab accepts up to 10 numeric classes.
- Decision regions are drawn for two features; use PCA for higher dimensions.
- Operations in Data Cleaner apply to the whole dataset, so statistics computed there can leak into the test set. The main-screen pipeline fits on the training set only.
- Model Lab does not apply outlier removal.
- Manual implementations are educational: slower than scikit-learn, and their results can differ. Manual SVM trains on at most 1500 samples.
- Auto Recommend picks from a limited list of candidates on at most 400 samples.
- There are no automated tests yet.
