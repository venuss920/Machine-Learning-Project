# FPS Machine Learning Benchmark

A reproducible machine-learning project for predicting **Frames Per Second (FPS)** using regression models and evaluating a second approach in which the continuous FPS target is discretized into classes.

## Project objectives

1. Train and compare regression algorithms.
2. Convert the continuous target into discrete classes with `KBinsDiscretizer`.
3. Compare classification algorithms using accuracy and weighted F1-score.
4. Map predicted classes back to representative FPS values and evaluate the reconstructed predictions with RMSE, MAE, and R².
5. Save experiment metrics and diagnostic plots for reproducibility.

## Datasets

The study evaluates three regression datasets. The main research dataset is the FPS benchmark; California Housing and Diabetes are used as additional numerical regression datasets.

| ID | Dataset | Source | Target variable |
|---|---|---|---|
| 1 | FPS hardware/game benchmark (ARFF) | [https://www.openml.org/search?type=data&status=active&id=42737&sort=runs](https://www.openml.org/search?type=data&id=44992&sort=runs&status=active)](https://www.openml.org/search?type=data&id=44992&sort=runs&status=active)) | `FPS` (presentation describes a range of approximately 0–1000) |
| 2 | California Housing | [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html) | Median house value (presentation describes approximately 0.15–5) |
| 3 | Diabetes | [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html) | Disease progression one year after baseline (presentation describes target values of approximately 25–346) |

### Dataset 1: FPS hardware and game features

The first dataset describes computer hardware and game settings. The presentation lists the following input attributes:

**CPU features**
- Number of CPU cores
- Number of CPU threads
- CPU base clock
- L1 cache
- L2 cache
- CPU frequency
- CPU multiplier
- CPU manufacturing process size
- CPU TDP (thermal design power)
- CPU turbo clock

**GPU features**
- GPU base clock
- GPU turbo clock
- GPU boost clock
- GPU pixel rate
- GPU manufacturing process size
- Number of GPU ROPs (render output units)
- Number of GPU TMUs (texture mapping units)
- GPU texture rate

**Game feature**
- Game resolution

**Target:** Frames per second (`FPS`). The ARFF loader expects a numeric target column named `FPS` by default. The exact feature columns used by the experiment are the numeric, complete columns retained by the loader after preprocessing; non-numeric columns and columns containing missing values are excluded.

Download the ARFF dataset from OpenML and place it in `data/fps_benchmark.arff`, or pass a different path using `--data-path`.

### Dataset 2: California Housing

The presentation identifies these eight input features:

- `MedInc` – median income
- `HouseAge` – median house age
- `AveRooms` – average rooms per household
- `AveBedrms` – average bedrooms per household
- `Population` – block-group population
- `AveOccup` – average household occupancy
- `Latitude` – geographic latitude
- `Longitude` – geographic longitude

**Target:** Median house value.

### Dataset 3: Diabetes

The presentation identifies ten input features:

- `age` – age
- `sex` – sex
- `bmi` – body mass index
- `bp` – average blood pressure
- `s1`, `s2`, `s3`, `s4`, `s5`, `s6` – six blood-serum measurements

**Target:** A quantitative measure of disease progression one year after baseline.

### How the three datasets are used

The FPS dataset is the main application of the research question: whether a continuous regression target can be converted into classes and then used to train classification models. California Housing and Diabetes are additional regression datasets used to examine the approach on other numerical prediction tasks. Their target values have different meanings and units, so their absolute regression errors should not be compared directly with FPS errors or with each other.

## Algorithms

### Regression
- Linear Regression
- Random Forest Regressor
- Decision Tree Regressor
- XGBoost Regressor
- Gradient Boosting Regressor
- K-Nearest Neighbours Regressor

### Classification
- Random Forest Classifier
- Decision Tree Classifier
- XGBoost Classifier
- Gradient Boosting Classifier
- K-Nearest Neighbours Classifier

### Target discretization

The research converts the continuous target variable into discrete classes using scikit-learn's `KBinsDiscretizer`. The three strategies examined in the presentation are:
- `kmeans` – bins are formed using a clustering approach around bin centres.
- `uniform` – bins have equal widths.
- `quantile` – bins are formed to contain approximately equal numbers of observations.

The current implementation runs 3, 5, and 7 bins by default. The presentation also discusses larger bin counts (for example, 9 and above). The current code uses ordinal encoding (`encode="ordinal"`); one-hot and one-hot-dense encodings are mentioned in the presentation but are not implemented as selectable options in this version.

## Installation

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/<YOUR_USERNAME>/fps-ml-benchmark.git
cd fps-ml-benchmark

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Usage

### Dataset 1: FPS benchmark

```bash
fps-benchmark --dataset fps --data-path data/fps_benchmark.arff --target FPS
```

### Dataset 2: California Housing

```bash
fps-benchmark --dataset california
```

### Dataset 3: Diabetes

```bash
fps-benchmark --dataset diabetes
```

### Select only one experiment type

```bash
fps-benchmark --dataset fps --data-path data/fps_benchmark.arff --mode regression
fps-benchmark --dataset fps --data-path data/fps_benchmark.arff --mode classification
```

### Change output directory or test split

```bash
fps-benchmark --dataset fps --data-path data/fps_benchmark.arff --output-dir outputs/experiment_01 --test-size 0.25
```

## Output structure

```text
outputs/
├── regression_metrics.csv
├── classification_metrics.csv
└── plots/
    ├── regression/
    └── classification/
```

The classification metrics include both classification metrics and reconstructed-regression metrics. Reconstructed FPS values are the representative bin values returned by `KBinsDiscretizer.inverse_transform`; they are not continuous-valued regression predictions.

## Research motivation

The research question is whether treating a regression task as a classification task can provide useful alternative predictive behaviour. The continuous target is discretized into classes, classifiers are trained to predict those classes, and the predicted classes are inverse-transformed into representative continuous values for comparison with the original regression task.

The presentation motivates domain conversion as a way to make continuous target values more interpretable and to investigate whether discretization can reduce the influence of noise. These are research motivations to be evaluated experimentally, not guaranteed improvements: classification accuracy or F1-score alone does not establish better regression performance. The reconstructed values must also be assessed using regression metrics.

## Methodological notes

- The train/test split is performed before fitting preprocessing or discretization.
- Numeric feature preprocessing is fitted on training data only.
- The fitted scaler is reused to transform the test set. It is not independently fitted on test data.
- The target discretizer is fitted on `y_train` only, avoiding information leakage from the test target distribution.
- Hyperparameter tuning uses cross-validation on the training data only.
- The test set is reserved for final evaluation.
- R² is reported as-is. It can legitimately be negative; taking its absolute value would be misleading.
- Tree-based models do not require feature scaling, but the common preprocessing pipeline keeps model evaluation consistent. For a strict algorithm-specific comparison, scaling can be restricted to linear and distance-based estimators.

## Validation status and limitations

- The repository contains a modular implementation, dataset-loading utilities, experiment orchestration, metric export, plotting utilities, and unit tests.
- The complete experiment should be run with the actual FPS ARFF file before reporting final numerical findings. Results are not included as precomputed claims in this repository.
- The FPS loader retains numeric columns and drops columns containing missing values. Review the retained feature list for the downloaded ARFF file to confirm that the resulting inputs match the intended hardware/game attributes.
- The target discretizer is currently configured with ordinal encoding and is fitted on the training target only. The one-hot encoding variants shown in the presentation are not currently exposed by the implementation.
- California Housing and Diabetes are separate regression benchmarks; their target scales and meanings differ from FPS.

Suggested validation sequence:
1. Place the FPS ARFF file in `data/fps_benchmark.arff`.
2. Run the FPS regression and classification experiments.
3. Run the California Housing and Diabetes experiments separately.
4. Inspect the exported CSV metrics and generated plots.
5. Run `pytest` and record the software versions and experiment configuration alongside any reported results.

## Reproducibility

The default random seed is `42`. Change it with `--random-state`.

## Tests

```bash
pytest
```

## References

- [OpenML](https://www.openml.org/)
- [scikit-learn](https://scikit-learn.org/stable/)
- [SciPy](https://scipy.org/)
- [Matplotlib](https://matplotlib.org/)
- [Seaborn](https://seaborn.pydata.org/)
- [XGBoost](https://xgboost.readthedocs.io/en/stable/)

## License

This project is distributed under the MIT License. Add the appropriate copyright holder details before publishing.
