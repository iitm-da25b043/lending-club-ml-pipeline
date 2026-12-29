# Lending Club ML Pipeline

A pipeline that cleans about 200,000 loan records, groups similar loans, predicts defaults and estimates interest rates. The models are written with NumPy and pandas, without scikit-learn.

## How it works

1. **Clean:** simple validity rules remove corrupted records.
2. **Cluster:** DBSCAN groups loans by term and purpose.
3. **Classify:** gradient boosted trees predict default.
4. **Regress:** gradient boosted trees estimate the interest rate of non-default loans.

## Results

Average over two test batches:

| Stage | Metric | Score |
|---|---|---|
| Anomaly detection | F1 | 1.00 |
| Clustering | Silhouette | 0.83 |
| Default prediction | Macro F1 | 0.62 |
| Interest rate | RMSE | 1.07 percentage points |

The anomaly score is perfect because the corrupted rows follow clear rules. Default is much harder to predict: loan grade alone gets about 0.61. See [report.txt](report.txt) for the full analysis.

## Run it

```bash
pip install -r requirements.txt
python -m unittest discover
```

The tests train the full pipeline and take about two minutes.

## Credits

Coursework for the DA2401 Machine Learning Lab at IIT Madras. The course provided the starter code, tests and data; I completed the implementations.
