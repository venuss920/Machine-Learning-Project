# Title: Treating a Regression Problem as a Classification Problem to Boost Performance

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


## Project Structure

```text
fps-ml-benchmark/
│
├── src/
│   └── fps_ml_benchmark/
│       ├── __init__.py
│       ├── cli.py             # Command-line interface
│       ├── data.py            # Dataset loading and preprocessing
│       ├── models.py          # Regression and classification models
│       ├── plots.py           # Result visualization
│       └── experiment.py      # Experiment execution and evaluation
│
├── tests/
│   ├── test_data.py           # Dataset processing tests
│   └── test_models.py         # Model functionality tests
│
├── .gitignore
├── LICENSE
├── README.md
├── pyproject.toml             # Project configuration
└── requirements.txt           # Python dependencies
```


## Installation

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/venuss920/fps-ml-benchmark.git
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

[1] H. Liu, F. Hussain, C. L. Tan, and M. Dash, “Discretization: An enabling technique,” Data mining and knowledge discovery, vol. 6, pp. 393–423, 2002. [Online]. Available: https://doi.org/10.1023/A:1016304305535

[2] I. Sarker, “Machine learning: Algorithms, real-world applications and research direc- tions,” SN Computer Science, vol. 2, 03 2021.

[3] P. Ranganathan and N. J. Gogtay, “An introduction to statistics–data types, distributions and summarizing data,” Indian journal of critical care medicine: peer-reviewed, official publication of Indian Society of Critical Care Medicine, vol. 23, no. Suppl 2, p. S169, 2019.

[4] S. Mat Roni, M. K. Merga, and J. E. Morris, Data Types and Samples. Singapore: Springer Singapore, 2020, pp. 39–45. [Online]. Available: https: //doi.org/10.1007/978-981-13-9132-3_4

[5] S. García, J. Luengo, and F. Herrera, Data Preprocessing in Data Mining, ser. Intelligent Systems Reference Library. Springer International Publishing, 2014. [Online]. Available: https://books.google.de/books?id=SbFkBAAAQBAJ

[6] G. Rebala, A. Ravi, and S. Churiwala, Machine Learning Definition and Basics. Cham: Springer International Publishing, 2019, pp. 1–17. [Online]. Available: https://doi.org/10.1007/978-3-030-15729-6_1

[7] M. Mohammed, M. B. Khan, and E. B. M. Bashier, Machine learning: algorithms and applications. Crc Press, 2016.

[8] J. Dougherty, R. Kohavi, and M. Sahami, “Supervised and unsupervised discretization of continuous features,” in Machine learning proceedings 1995. Elsevier, 1995, pp. 194–202.

[9] L. Torgo and J. Gama, “Regression by classification,” in Advances in Artificial Intelli- gence: 13th Brazilian Symposium on Artificial Intelligence, SBIA’96 Curitiba, Brazil, October 23–25, 1996 Proceedings 13. Springer, 1996, pp. 51–60.

[10] R. Salman and V. Kecman, “Regression as classification,” in 2012 Proceedings of IEEE Southeastcon. IEEE, 2012, pp. 1–6. 32

[11] J. Vanschoren, J. N. van Rijn, B. Bischl, and L. Torgo, “Openml: networked science in machine learning,” SIGKDD Explorations, vol. 15, no. 2, pp. 49–60, 2013. [Online]. Available: http://doi.acm.org/10.1145/2641190.264119

[12] F. Pedregosa, G. Varoquaux, A. Gramfort, V. Michel, B. Thirion, O. Grisel, M. Blon- del, P. Prettenhofer, R. Weiss, V. Dubourg, J. Vanderplas, A. Passos, D. Cournapeau, M. Brucher, M. Perrot, and E. Duchesnay, “Scikit-learn: Machine learning in Python,” Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.

[13] J. D. Hunter, “Matplotlib: A 2d graphics environment,” Computing in Science & Engi- neering, vol. 9, no. 3, pp. 90–95, 2007.

[14] M. L. Waskom, “seaborn: statistical data visualization,” Journal of Open Source Software, vol. 6, no. 60, p. 3021, 2021. [Online]. Available: https://doi.org/10.21105/joss.03021

[15] Wes McKinney, “Data Structures for Statistical Computing in Python,” in Proceedings of the 9th Python in Science Conference, Stéfan van der Walt and Jarrod Millman, Eds., 2010, pp. 56 – 61.

[16] T. pandas development team, “pandas-dev/pandas: Pandas,” Feb. 2020. [Online]. Available: https://doi.org/10.5281/zenodo.3509134

[17] P. Virtanen, R. Gommers, T. E. Oliphant, M. Haberland, T. Reddy, D. Cournapeau, E. Burovski, P. Peterson, W. Weckesser, J. Bright, S. J. van der Walt, M. Brett, J. Wil- son, K. J. Millman, N. Mayorov, A. R. J. Nelson, E. Jones, R. Kern, E. Larson, C. J. Carey, ̇I. Polat, Y. Feng, E. W. Moore, J. VanderPlas, D. Laxalde, J. Perktold, R. Cimrman, I. Henriksen, E. A. Quintero, C. R. Harris, A. M. Archibald, A. H. Ribeiro, F. Pedregosa, P. van Mulbregt, and SciPy 1.0 Contributors, “SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python,” Nature Methods, vol. 17, pp. 261–272, 2020.

[18] L. Breiman, “Random forests,” Machine learning, vol. 45, pp. 5–32, 2001.

[19] T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, ser. KDD ’16. New York, NY, USA: ACM, 2016, pp. 785–794. [Online]. Available: http://doi.acm.org/10.1145/2939672.2939785

[20] I. Muraina, O. Adesanya, and S. Abam, “Data analytics evaluation metrics essentials: Measuring model performance in classification and regression,” 08 2023.

## License

This project is distributed under the MIT License. Add the appropriate copyright holder details before publishing.
