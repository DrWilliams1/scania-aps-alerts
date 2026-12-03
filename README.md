# Scania APS Failure Alerts

Joe B. Williams, PhD

**How many inspections are worth the extra failures caught?** This independent project compares alert policies on operational records from Scania heavy trucks. It uses the air pressure system (APS) failure task to show how an inspection budget changes the practical value of a classifier.

![Validation curves showing APS failures detected as false alerts increase, with the two selected policy thresholds marked](results/validation_tradeoff.png)

## Results

The official held-out set contains 16,000 records and 375 APS positives. Every model and threshold was fixed using the supplied training partition before evaluating the supplied test partition.

| Model | Policy selected on validation | Alerts | Failures caught | False alerts | Missed | Benchmark cost |
|---|---|---:|---:|---:|---:|---:|
| No alerts | Reference | 0 | 0 | 0 | 375 | 187,500 |
| Logistic regression | Lowest benchmark cost | 931 | 352 | 579 | 23 | 17,290 |
| Logistic regression | 2% alert budget | 394 | 307 | 87 | 68 | 34,870 |
| Gradient boosting | Lowest benchmark cost | 787 | 363 | 424 | 12 | 10,240 |
| Gradient boosting | 2% alert budget | 375 | 318 | 57 | 57 | 29,070 |

For gradient boosting, the tighter policy reduced the test queue by **412 alerts** and avoided **367 false alerts**, but caught **45 fewer** labeled failures. The 2% limit held on validation only. The same threshold generated a **2.34%** test alert rate. A threshold does not guarantee a fixed workload when the mix of records changes.

The challenge defines a false alert as 10 cost units and a missed failure as 500. These are benchmark weights, **not observed expenses or dollar savings**. The 2% budget is an illustrative scenario, not a fleet staffing recommendation.

## Explore or reproduce

- Open the [notebook](Scania_APS_Alert_Tradeoffs.ipynb) for the methods and the saved results.
- Download and open [dashboard.html](dashboard.html) in a browser to switch among fixed policies offline. It displays aggregate metrics only and does not score vehicles.
- Run the Python workflow with Python 3.12. It downloads the official dataset to the ignored cache if not already present. No raw data or fitted model is bundled.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py
python make_demo.py
```

Use `python benchmark.py --data path/to/official.zip` if separately downloaded. The [results manifest](results/metrics.json) records the archive SHA-256, versions, counts, thresholds, validation and test metrics. The original archive download is about 54 MB; this repository stores only compact summaries and a plot.

## Method and limits

- The 60,000-row training split is divided once into 48,000 fit and 12,000 stratified validation rows (seed 42). The 16,000-row official test partition stays intact. No exact feature-vector overlaps were found across official partitions by row hash; that does not establish distinct trucks.
- Logistic regression uses median imputation and missingness indicators fit only on fit rows, with scaling. Histogram gradient boosting handles missing values natively. Both use the 170 supplied anonymized features. Scores are not asserted to be calibrated probabilities.
- Each model gets two policies. The first minimizes the challenge cost on validation. The second does the same under a maximum alert rate of 2% on validation. Identical scores always move together. The plotted validation curve is zoomed to the first 750 false alerts to make the operating points readable; the threshold search uses the full curve.
- An APS-negative record can represent a failure unrelated to the APS. This is a record classification benchmark, not a time-to-failure study: the public features do not establish advance warning, per-truck generalization or field reliability. No maintenance decisions or equipment control are automated.

## Data attribution

Scania CV AB, *APS Failure at Scania Trucks*, donated by Tony Lindgren and Jonas Biteus. UCI Machine Learning Repository (2016). [Official dataset and terms](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks), [DOI](https://doi.org/10.24432/C51S51). UCI's page lists CC BY 4.0 and the original files carry their own GPL notice; the project does not redistribute those files.
