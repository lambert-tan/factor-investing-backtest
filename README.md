# Can a quarterly stock ranking earn its trading costs?

The random forest picked 30 stocks each quarter. Over 67 quarters, those stocks returned 15.3% a year before costs, against 13.0% for an equal-weight portfolio of every eligible stock. That looked promising until I counted the winners. Of the 30 names selected, an average of 6.19 actually finished in the top 30. A random draw from the same pool would have found 5.79.

That gap between portfolio performance and forecasting skill is why I would defer a product launch. This is my portfolio edition of a team research project at Queen’s University, Smith School of Business. My work focused on the rolling model comparison, feature analysis and historical portfolio backtest. I worked with a teammate to reconcile our modelling notebooks and results. The team also tested a smaller model using public filings and prices.

## What an investor could have known

At each quarter-end, the team ranked eligible US stocks in energy, industrials and information technology by their forecast return over the next three months. The historical panel contains 12,439 stock-quarter observations across 189 stocks, from 2003 to 2022. Each forecast used the preceding 12 formation quarters for training. The highest and lowest 30 forecasts determined two equally weighted baskets before their subsequent returns were evaluated.

I compared ridge regression, random forest and gradient boosting on the same test dates. Each training window supplied its own missing-value estimates and redundant-feature screen. A model could miss the level of future returns and still help an investor if it ranked stocks well. I therefore examined both forecast errors and the quarterly rank correlation between forecasts and outcomes.

## How the three models compared

Each model ranked the same stocks on the same dates. Across 67 test quarters, all three top baskets beat the equal-weight benchmark before trading costs. Their ability to rank individual stocks was weak. A quarterly rank correlation of one would mean getting the entire order right.

| Model | Mean quarterly rank correlation | Top 30 annualized gross return |
|---|---:|---:|
| Ridge regression | 0.0209 | 14.63% |
| Random forest | 0.0273 | 15.33% |
| Gradient boosting | 0.0253 | 14.77% |

The saved run rebuilt all 201 model-quarter portfolios from the stock-level results and checked their holdings and returns. The [model comparison](results/historical/model_comparison.csv) uses the precision shown in the executed notebook. The other historical CSVs and the final report document the original run.

## What it cost to hold the top 30

| Historical backtest, 67 quarters | Top 30 | Eligible stocks, equal weight | Bottom 30 |
|---|---:|---:|---:|
| Annualized gross return | 15.33% | 13.03% | 10.97% |
| Annualized volatility | 24.40% | 23.09% | 28.49% |
| Maximum drawdown at quarter-end | −53.36% | −40.28% | −43.75% |

The forest forecast an average quarterly gap of 8.16 percentage points between its top and bottom baskets. The realized gap was 0.76 points. Its mean rank correlation was 0.027, with a Newey–West t-statistic of 1.33. Trading volume showed the strongest evidence in the permutation analysis, though its adjusted q-value of 0.089 leaves a fair amount of uncertainty. Average quarterly one-way turnover was 51.5% for the top basket and 5.7% for the benchmark, excluding the initial purchase. At assumed one-way costs of 25 and 50 basis points per dollar traded, the annualized advantage over equal weight fell to 1.29 and 0.29 percentage points.

![Historical growth of a dollar across the quarterly portfolios](reports/historical-nav.png)

## A second test using public filings and prices

The original WRDS/CRSP inputs ended in 2022. The team rebuilt ten numeric predictors from adjusted prices, volume and SEC filings, retained industry indicators and continued to refit the forest quarterly. A check on the original historical sample found similar annualized returns for the full and reduced specifications, but the two portfolios shared only about 13 names out of 30 in an average quarter. The two studies therefore have separate performance records.

In December 2023 the public model chose 19 energy stocks, seven technology stocks and four industrials. They gained 9.43% in the following quarter. The S&P 500 Total Return Index gained 10.56%, while the model’s bottom basket gained 10.90%.

| Cumulative gross return | Model Top 30 | S&P 500 Total Return | Largest 30 eligible stocks, equal weight |
|---|---:|---:|---:|
| 2025 Q1 through 2026 Q3 | 73.38% | 32.90% | 68.18% |
| 2024 Q1 through 2026 Q3 | 75.89% | 66.16% | 90.51% |

Over the seven quarters from 2025 Q1 through 2026 Q3, the public model beat the S&P 500 in four quarters. The strongest quarter was 2026 Q2, when the portfolio gained 46.43%. Technology holdings contributed 38.34 percentage points. Across the other ten quarters combined, the portfolio gained about 20.1% against 44.2% for the index. An investor who had simply held the 30 largest eligible names also finished ahead over the full eleven quarters. These comparisons make a stronger case for prospective testing than for charging clients for stock selection.

The extension retained 130 of the 139 stocks in the December 2022 cohort after source and identity checks. Current data availability, fixed sector labels and incomplete delisting coverage limit how well that universe represents the choices investors actually faced. The cutoff was November 26, 2026. Q4 forecasts have no completed holding-period return.

## Explore the work

- [Research notebook](research.ipynb) — panel construction, rolling models, basket formation, robustness checks and public-data follow-up.
- [Historical results](results/historical) and [public-data results](results/public) — quarterly returns, model comparisons, cost scenarios and December 2023 holdings.
- [Final Report](reports/final-report.docx) — methods, portfolio results and the product recommendation.
- [Extension code](aim_extension) — point-in-time filing selection, portfolio evaluation and data checks.

## Reproduce the headline numbers

From the repository root, run the following with Python 3. The script reads the published quarterly results and uses only the standard library.

```sh
python verify_results.py
```

To retrain the models, install the packages in `requirements.txt` and open `research.ipynb` from the repository root. For the historical sections, supply the original stock returns workbook, financial ratios CSV, sector workbook, market-cap workbook and variable reference workbook named in the setup cell. These course-supplied inputs are distributed separately. For an exact rerun of the extension, restore the original `aim_extension/raw_prices/` and `aim_extension/raw_sec/` caches from the project archive next to the included manifest. A fresh vendor download may produce different adjusted prices or identifiers. The published tables can be checked without either data source.
