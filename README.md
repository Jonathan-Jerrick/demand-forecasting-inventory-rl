# Demand forecasting and per-item inventory RL on M5

This project takes a probabilistic demand forecast and pushes it all the way to a per-item ordering
decision: what to reorder and how much of each individual item, on the public
[M5 dataset](https://www.kaggle.com/competitions/m5-forecasting-accuracy) (Walmart daily sales,
2011 to 2016). A forecaster predicts demand. A reinforcement-learning agent then decides the orders,
inside a digital twin of the entire California distribution centre where items compete for limited
shelf space.

On the full 659-item CA DC, a residual PPO agent beats a strong per-item base-stock heuristic by
**3.7%** on the operating objective (cost plus a service penalty), while serving slightly more
(fill 0.917 vs 0.906). The 95% confidence interval on that gap runs from 3.4% to 4.0% over 40
paired out-of-sample demand draws, and the agent wins all 40. It gets there by filling the scarce
shelf more fully than the analytical rule does, since plain base-stock leaves usable space idle.

![Policy comparison on all 659 California items](figures/policy_comparison.png)

## The idea

A forecaster and an agent are two different models. The forecaster (LightGBM-quantile) is trained on
real history and only predicts per-item demand. The agent decides: given the forecast and the
current state, how much of each item to order. Per-item RL is only worth doing if the items compete
for something shared. Otherwise the analytical per-item formula is already optimal and a network just
relearns it. So the twin gives them something real to compete for: finite warehouse space.

```
real M5  ->  forecaster (LightGBM-quantile, per item)  ->  per-item forecast in the agent's state
                                                                     |
                                          +--------------------------+--------------------------+
                                          v                                                     v
                                RL agent trained in the twin                every policy scored in the twin
                                (decides per-item orders)                   (cost, fill, room vs the bound)
```

## Pipeline

Seven notebooks, run in order `00` to `06`.

```
00_data_preprocessing        M5 to a long panel with calendar/price/lag features (leak-safe, shifted)
01_baseline_forecasting      FVA ladder from naive to tuned LightGBM/XGBoost, plus rolling-origin CV
02_lightgbm_quantile         the production per-item quantile forecaster with CQR calibration
03_inventory_segmentation    per-item value, service target, and intermittency (K-means, 4 segments)
04_inventory_digital_twin    the full-CA per-item twin, and the per-item forecast it builds and caches
05_rl_inventory_agent        residual per-item PPO, paired-CI evaluation, ablations, sensitivity sweeps
06_order_policy_and_results  the per-item replenishment sheet and the cost/fill frontier
```

There is no `src/`. Every notebook is self-contained, and the twin engine plus its policies are inlined
byte-for-byte into notebooks 04, 05 and 06 (04 is the canonical copy and the one that trains the
forecast). Notebooks 05 and 06 load the cache and use PyTorch only, never LightGBM, and they run in
separate kernels so the two never share a process (an OpenMP clash segfaults on macOS otherwise).

## Forecasting results

Notebook 01 climbs a forecast-value-added ladder on a 1,500-series subset (1.86M daily rows), scored by
WRMSSE on a 28-day holdout:

| Model | WRMSSE |
|---|---|
| Naive | 1.319 |
| Seasonal naive | 0.889 |
| Croston/SBA | 0.907 |
| Ridge | 0.649 |
| XGBoost (tuned) | 0.517 |
| LightGBM (tuned) | **0.513** |

The tuned LightGBM wins. A rolling-origin check retrains it at three forecast origins and scores
0.5130, 0.5137 and 0.5477 (mean 0.525). Only the LightGBM was re-scored at each origin; all three
scores sit well below seasonal naive's single-holdout 0.889. Notebook 02 turns it into a per-item quantile forecaster at the 0.1, 0.25,
0.5, 0.75 and 0.9 quantiles. Its 80% prediction interval covers 85.1% of actual demand with no crossing
quantiles and a mean pinball loss of 0.623. Conformal calibration (CQR) on 42,000 held-out rows confirmed
the interval needed no widening.

## What the twin is

One distribution centre holding all 659 California items. Each simulated day the agent sets an order
per item, and then the twin applies:

A hard shared space cap, which is the binding constraint and is active every single day. Each item
takes a category-grounded volume per unit, and the shelf physically cannot overflow. So when
everyone's ideal stock does not fit, the space has to be allocated across items. That allocation is the
decision a per-item formula cannot make on its own.

A daily truck (receiving) limit and a flat shipping cost, which together reward batching. Per-item lead
times as a supplier proxy. And an emergency cross-DC reserve, so an item in shortage can be borrowed
from a sister DC at a cost.

Demand is real M5 replayed per item, and the state carries the item's out-of-sample quantile forecast.
Item size and lead time come from the product category (a real M5 field) and the item's price-rank
within that category. They are fully deterministic, with no random numbers.

## Inventory results (full CA DC, 659 items)

| Policy | Objective (90-day) | Fill |
|---|---|---|
| Clairvoyant bound (greedy, foresight) | 199,206 | 0.983 |
| PPO-Residual (ours) | **311,665** | **0.917** |
| Base-stock (strong heuristic) | 323,727 | 0.906 |
| Value-priority (weak heuristic) | 1,238,943 | 0.624 |

The RL agent beats base-stock by 3.7% (95% CI 3.4% to 4.0%, winning 40 of 40 paired seeds). The
clairvoyant bound is a perfect-foresight heuristic that still allocates greedily, so it is an
optimistic reference, not a proven optimum.

### Where the edge comes from

The edge needs a shelf that binds, and it does not depend on any single chosen constant:

Warehouse tightness. Sweeping the cap shows the edge stays positive across settings and gets larger as
the shelf binds harder. It only fades toward zero once the warehouse is loose enough that items stop
competing.

Item size. Because sizes are synthetic, the sweep re-derives them under different assumptions (all
equal, and a random-noise variant). The edge survives all of them, so it does not hinge on how sizes
were fabricated. Lead time stays at its category-based value in every variant, so the sweep does not
test lead-time sensitivity.

Cost weights. The edge holds across service-penalty settings rather than living at one calibration.

Forecast and reserve ablations. The edge survives flattening the forecast, and it grows when the
emergency reserve is switched off, so the agent's advantage matters more under harder conditions, not
less.

## Figures

Every chart below comes from the notebooks' own outputs or from the results they cache in `data/`.

### Forecasting

| | |
|---|---|
| ![Forecast ladder](figures/forecast_ladder.png) | ![Forecast value added per step](figures/forecast_value_added.png) |
| WRMSSE for every model on the 28-day holdout. The tuned LightGBM is the most accurate. | Forecast value added: how much each step up the ladder improves on the one before it. Notebook 01. |
| ![Rolling-origin check](figures/rolling_origin.png) | ![80% interval coverage](figures/interval_coverage.png) |
| The tuned LightGBM at three forecast origins (0.513 to 0.548). Seasonal naive was scored only on the single holdout, shown as the dashed line. | The 80% prediction interval covers 85.1% of actual demand, and it holds across all three product categories. |
| ![Quantile calibration](figures/quantile_calibration.png) | ![Forecast band against real demand](figures/forecast_vs_demand_example.png) |
| Calibration of each quantile. The low quantiles over-cover because 28% of item-days sell nothing and the 0.1 quantile is zero on 59% of them. Notebook 02. | One item's real daily demand against its out-of-sample daily median and p90 forecast. The agent's state uses these summed over the review window. Notebook 04. |

### Inventory

| | |
|---|---|
| ![Cost against fill rate](figures/cost_vs_fill.png) | ![Edge sensitivity](figures/edge_sensitivity.png) |
| Operating cost against fill rate. The agent is cheaper than base-stock and serves more demand. | The edge under every setting tested: shelf tightness, item size (lead time held fixed), the service-penalty weight, and two ablations. The sweeps use 100 training iterations and the ablations 140, below the 200 of the headline run. |
| ![Training curve](figures/training_curve.png) | ![Inventory segments](figures/inventory_segments.png) |
| The objective during PPO training, 200 iterations on CPU. | The four inventory segments by value and forecastability, which set each item's service target. Notebook 03. |

### What the agent decided

| | |
|---|---|
| ![Distribution of the agent's adjustments](figures/adjustment_distribution.png) | ![Adjustment against forecast uncertainty](figures/adjustment_vs_uncertainty.png) |
| The agent raises the order-up-to level for 98% of items, by 2.7% on average. | The larger raises go to items whose demand is harder to forecast (r = 0.26). |
| ![Adjustment by segment](figures/adjustment_by_segment.png) | |
| Mean adjustment by segment. Strategic items get the most. Notebook 06. | |

## Honest scope and known limitations

This is a methodology demonstration on M5, and the write-up names its limits directly.

The physical attributes are synthetic. M5 has no size, lead-time, or supplier data, so those come from
category and price-rank. The size sweep measures how sensitive the edge is to item size (lead time is not varied), but the honest
claim is that the method generalizes, not that these are production numbers.

The costs and the cap are chosen. The service penalty, holding and stockout costs, and the shelf
tightness are all design constants. The sweeps are there to show the edge is positive across ranges
rather than at one convenient point.

The clairvoyant bound is not a true optimum. It has perfect foresight but allocates greedily, so "room"
is an optimistic reference rather than a rigorous lower bound. A real bound needs an offline LP or MIP.

WRMSSE is subset-only. The forecasting metrics are computed on a 1500-series development subset (top by
volume), so WRMSSE is a relative ranking here, not an M5-leaderboard figure.

Reproducibility. Seeds are fixed and the results reproduce on this stack (the RL trains on CPU).
Roughly 1e-14 drift can show up across library builds or thread counts. Dependencies are pinned in
`requirements.txt`.

## Repository layout

```
.
├── README.md
├── LICENSE                              MIT
├── requirements.txt                     the pinned versions these results were produced on
├── .gitignore                           keeps data/ out of the repo
├── figures/                             the charts shown above (PNG)
└── notebooks/
    ├── 00_data_preprocessing.ipynb        writes data/panel.parquet and data/series_meta.parquet
    ├── 01_baseline_forecasting.ipynb      writes data/series_scores.parquet
    ├── 02_lightgbm_quantile.ipynb         writes data/lgbm_forecast.parquet
    ├── 03_inventory_segmentation.ipynb    writes data/segments.parquet
    ├── 04_inventory_digital_twin.ipynb    writes data/item_forecast_q.npz
    ├── 05_rl_inventory_agent.ipynb        writes data/ppo_peritem.pt, rl_results, ablations and wh_cap_sweep (.parquet)
    └── 06_order_policy_and_results.ipynb  writes data/replenishment_decisions.parquet
```

`data/` is not tracked. Put the three M5 CSVs (`calendar.csv`, `sell_prices.csv`,
`sales_train_evaluation.csv`) in `data/raw_m5/`; the notebooks rebuild everything else in `data/`.

## Reproduce

```bash
pip install -r requirements.txt
# Put the M5 CSVs in data/raw_m5/, then run the notebooks in order 00 to 06.
```

Notebook 04 builds and caches the full-CA per-item forecast to `data/item_forecast_q.npz`. The first
build takes roughly 40 to 90 minutes on CPU with LightGBM, depending on the machine. Notebooks 05 and 06 load that cache and train the
RL agent on CPU with a fixed seed, so the headline reproduces exactly on a re-run. Every number is
computed live in the notebooks, never hardcoded.
