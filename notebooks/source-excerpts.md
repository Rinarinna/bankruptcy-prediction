# Selected original cells

**Source-based adaptation.** Derived from [bankruptcy_financial_ratios.ipynb](https://github.com/Rinarinna/codes/blob/67ccd0b6ed0e8fe78fd72b03b7b93121fe882c50/bankruptcy_financial_ratios.ipynb). The local notebook matched the GitHub blob. All results below come from a fresh run of this refactor.

Source notebook SHA-256 `a5796e73d6a9df3b6f5a94eaef20e8c5983ad669da13e706c26082defbc53373`.

Historical excerpts for comparison. These depend on the original notebook context. Use analysis.ipynb for the executable workflow.

## Cell 7 (zero-based)

```python
FEATURES = {
    # Рентабельность
    "ROA(C) before interest and depreciation before interest": "Рентабельность активов (ROA)",
    "Net Income to Total Assets": "Чистая прибыль / Активы",
    "Operating Gross Margin": "Валовая маржа",
    # Ликвидность
    "Current Ratio": "Текущая ликвидность",
    "Quick Ratio": "Быстрая ликвидность",
    "Cash/Total Assets": "Денежные средства / Активы",
    "Working Capital to Total Assets": "Оборотный капитал / Активы",
    # Долговая нагрузка
    "Debt ratio %": "Долг / Активы",
    "Net worth/Assets": "Собственный капитал / Активы",
    "Borrowing dependency": "Зависимость от заёмных средств",
    # Оборачиваемость и денежный поток
    "Total Asset Turnover": "Оборачиваемость активов",
    "Cash Flow to Total Assets": "Денежный поток / Активы",
    "Retained Earnings to Total Assets": "Нераспределённая прибыль / Активы",
    "Liability-Assets Flag": "Обязательства больше активов (флаг)",
}
X_all = df[list(FEATURES)].rename(columns=FEATURES)
X_all.describe().T[["min", "50%", "max"]].round(3)
```

## Cell 13 (zero-based)

```python
FLAG = "Обязательства больше активов (флаг)"   # бинарный признак: 0/1, его не обрезаем
cont = [c for c in X_train.columns if c != FLAG]
low, high = X_train[cont].quantile(0.01), X_train[cont].quantile(0.99)
X_train_w, X_test_w = X_train.copy(), X_test.copy()
X_train_w[cont] = X_train[cont].clip(low, high, axis=1)
X_test_w[cont] = X_test[cont].clip(low, high, axis=1)
print("Компаний с флагом в train:", int(X_train_w[FLAG].sum()))
X_train_w[["Текущая ликвидность", "Быстрая ликвидность"]].describe().round(4)
```

## Cell 19 (zero-based)

```python
z = (1.2 * X_test_w["Оборотный капитал / Активы"]
     + 1.4 * X_test_w["Нераспределённая прибыль / Активы"]
     + 3.3 * X_test_w["Рентабельность активов (ROA)"]
     + 0.6 * X_test_w["Собственный капитал / Активы"]
     + 1.0 * X_test_w["Оборачиваемость активов"])
p_z = -z   # чем ниже Z, тем выше риск
gini = lambda yt, p: 2 * roc_auc_score(yt, p) - 1
print(f"Z-индекс:  Gini {gini(y_test, p_z):.3f} | PR-AUC {average_precision_score(y_test, p_z):.3f}")
```

## Cell 21 (zero-based)

```python
logreg = Pipeline([
    ("scale", StandardScaler()),
    ("model", LogisticRegression(class_weight="balanced", C=0.5, max_iter=2000)),
])
logreg.fit(X_train_w, y_train)
p_lr = logreg.predict_proba(X_test_w)[:, 1]
print(f"Логрегрессия train: Gini {gini(y_train, logreg.predict_proba(X_train_w)[:, 1]):.3f}")
print(f"Логрегрессия test:  Gini {gini(y_test, p_lr):.3f} | PR-AUC {average_precision_score(y_test, p_lr):.3f}")

cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
cv_auc = cross_val_score(logreg, X_train_w, y_train, cv=cv, scoring="roc_auc")
print(f"Gini на кросс-валидации: {np.mean(2*cv_auc-1):.3f} ± {np.std(2*cv_auc-1):.3f}")
```

## Cell 26 (zero-based)

```python
boost = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=3,
                                       class_weight="balanced", random_state=SEED)
boost.fit(X_train_w, y_train)
p_gb = boost.predict_proba(X_test_w)[:, 1]

res = pd.DataFrame({
    "Gini": [gini(y_test, p) for p in (p_z, p_lr, p_gb)],
    "PR-AUC": [average_precision_score(y_test, p) for p in (p_z, p_lr, p_gb)],
}, index=["Z-индекс", "Логрегрессия", "Бустинг"]).round(3)
res
```
