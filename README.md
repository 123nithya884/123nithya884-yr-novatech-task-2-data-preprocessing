# UCI Adult Income: Data Collection & Preprocessing

## Objective
Collect and prepare the public UCI Adult Census Income dataset for analysis. The source contains 48,842 records and 14 original input fields plus the income label. This project combines the official train and test files, cleans the data, documents decisions, and saves a reproducible processed CSV.

## Dataset source
- UCI Machine Learning Repository, [Adult dataset](https://archive.ics.uci.edu/dataset/2/adult)
- Official source archive: `data/raw/adult.zip` (includes `adult.data`, `adult.test`, and accompanying dataset files)
- License: see the UCI dataset page for current terms and citation guidance.

## Cleaning and preprocessing
- Trim whitespace and normalize the income label (including the period in test labels).
- Interpret `?` as missing. Impute numeric fields with the median and categorical fields with the mode.
- Remove exact duplicate records.
- Convert numeric fields to numeric data types.
- Engineer `capital_net`, `has_capital_gain`, `age_group`, and `hours_category`.
- Count IQR outliers for review but keep them because extreme values may be valid.
- Save `data/processed/adult_income_clean.csv`, `reports/processing_summary.json`, and `reports/run_output.txt`.

## Run it
Python 3.10+ and pandas are required.

```bash
python -m pip install -r requirements.txt
python preprocess.py
```

## Project contents
- `preprocess.py`: complete repeatable preprocessing pipeline.
- `data/raw/adult.zip`: downloaded source archive.
- `data/processed/adult_income_clean.csv`: cleaned dataset.
- `reports/`: summary metrics and captured run output.
- `notebooks/adult_income_preprocessing.ipynb`: notebook walkthrough.

## Notes and limitations
This dataset describes U.S. Census records from 1994. It includes demographic attributes and an income label; handle it responsibly and do not treat patterns as causal or as a current estimate of income. Outlier treatment is transparent and conservative: records are flagged in the report rather than discarded.

## Citation
Becker, B. and Kohavi, R. (1996). Adult. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20
