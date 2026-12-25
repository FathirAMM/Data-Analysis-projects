# Data Analysis projects

Statistics and data analysis notebooks (2023): exploratory data analysis and multiple
linear regression with diagnostics.

| Notebook | Data | What it does |
|---|---|---|
| `EDA.ipynb` | `Placement_Data_Full_Class.csv` (student placements at an Indian management school) | Exploratory analysis: bar and pie charts, grouped bars, histograms, box and violin plots, scatter plots, with written interpretation |
| `Multiple Linear Regression Analysis( boston house price).ipynb` | Boston house prices (506 towns) | Fits median home value on 13 features with scikit-learn and statsmodels, interprets each coefficient, checks goodness of fit (R² ≈ 0.74) and runs regression diagnostics |
| `Multiple Linear Regression Analysis(Body fat data set).ipynb` | `bodyfat.csv` | Regression of body fat percentage on body measurements with scikit-learn and statsmodels: coefficients, R², correlation heatmap, pair plots and residual diagnostics (residuals vs fitted, residuals over time, Q-Q plot) |
| `A01.ipynb` | `bodyfat.csv` | Assignment version: linear regression, correlation heatmap, residuals vs fitted and Q-Q plot |

## Run them

```bash
pip install -r requirements.txt
jupyter notebook
```

### Boston data

scikit-learn removed `datasets.load_boston()` in version 1.2, so the Boston notebook now
uses `boston_data.py`, which loads the same data from the original CMU StatLib copy (the
first run needs internet) and saves it as `boston.csv`. scikit-learn dropped the dataset
partly because the `B` feature was built from the share of Black residents per town, so
keep that in mind when you read the results.

## Tests

```bash
python -m unittest discover -s tests -v
```
