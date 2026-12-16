# Bankruptcy prediction

**Source-based adaptation.** Derived from [bankruptcy_financial_ratios.ipynb](https://github.com/Rinarinna/codes/blob/67ccd0b6ed0e8fe78fd72b03b7b93121fe882c50/bankruptcy_financial_ratios.ipynb). The local notebook matched the GitHub blob. All results below come from a fresh run of this refactor.

Source notebook SHA-256 `a5796e73d6a9df3b6f5a94eaef20e8c5983ad669da13e706c26082defbc53373`.

## Study design

Which model catches more rare events at a threshold chosen before testing?

The input contains all 6,819 observations from [Taiwanese Bankruptcy Prediction, UCI](https://doi.org/10.24432/C5004D), credited to the Taiwan Economic Journal and distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The notebook's CSV mirror matched the UCI CSV byte for byte. The bundled extract keeps the target and the notebook's 14 ratios in order, strips header whitespace and drops all other columns. The last feature is binary. Positive means bankruptcy.

Split 30% off for testing and reserve 25% of the remainder for validation, stratifying both times with seed 42. Clip continuous features to training percentiles 1 and 99. Compare the notebook's weighted ratio index, balanced scaled logistic regression and balanced histogram boosting. For each, use the highest validation cutoff retaining at least 80% recall. This moves threshold selection off the original test set. The index is a heuristic on normalized ratios. Scores are uncalibrated.

Logistic regression caught 53 of 66 events with 203 false alarms. Boosting caught four more with 59 additional false alarms. Only 39 positives informed each validation threshold. A random split cannot establish future performance or support lending decisions.

## Reproduce locally

Use Python 3.13 from the repository root. The following commands target macOS and Linux. On Windows activate with `.venv\Scripts\activate`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m study
python -m unittest discover -s tests -v
```

The analysis runs offline after installation. GitHub Actions repeats the run and compares report files within the same environment. Floating-point details can vary across platforms.

## Recorded run

| model | auc | ap | recall | precision | fp | fn |
|---|---|---|---|---|---|---|
| Ratio index | 0.915136 | 0.286221 | 0.727273 | 0.172662 | 230 | 18 |
| Logistic | 0.935407 | 0.367485 | 0.80303 | 0.207031 | 203 | 13 |
| Boosting | 0.930249 | 0.351547 | 0.863636 | 0.178683 | 262 | 9 |

AUC denotes ROC area. AP is average precision. Gini equals twice AUC minus one. FP and FN count false positives and false negatives.

![Average precision on held-out firms](reports/comparison.svg)

[Full CSV](reports/summary.csv) · [JSON](reports/metrics.json) · [Analysis notebook](notebooks/analysis.ipynb) · [Implementation](study/study.py)

The notebook uses the same environment in an optional Jupyter frontend. Run all cells in order. The CLI regenerates all three report files. README values are a snapshot.
