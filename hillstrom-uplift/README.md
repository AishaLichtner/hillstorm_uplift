# Email campaign uplift: who should we actually email?

Portfolio project. The goal: decide which customers to target with an email campaign, using a randomized test to measure the **incremental** effect (uplift), not just who is likely to buy anyway.

## Data
Kevin Hillstrom's MineThatData e-mail challenge (2008): 64,000 customers who bought in the last 12 months, randomly split into three groups of about 21,300:

- Mens E-Mail
- Womens E-Mail
- No E-Mail (control)

Outcomes over the following two weeks: `visit`, `conversion`, `spend`.
Features: `recency`, `history`, `history_segment`, `mens`, `womens`, `zip_code`, `newbie`, `channel`.

Because treatment was randomized, the uplift can be estimated without confounding.

## Questions this project answers
1. Did the Womens e-mail increase visits overall, and by how much (with a confidence interval)?
2. How large would a holdout need to be to detect a lift of that size?
3. Does targeting by **uplift** beat targeting by **propensity** (who's likely to visit anyway)?
4. Who are the persuadables, and what drives the uplift?
5. If we can email only 30% of customers, how many extra visits do we get compared with random targeting?
6. (Stretch) Can a neural network with a shared representation and two outcome heads (TARNet / DragonNet style) match the tree-based learners?

## Plan
| Step | Notebook section | Covers interview topic |
| --- | --- | --- |
| 1 | Framing and randomization check | Experiment design |
| 2 | Average treatment effect + CI | Holdout measurement |
| 3 | Power analysis | Power, MDE, holdout size |
| 4 | Propensity baseline | "Why not target top scores?" |
| 5 | Uplift models: S-, T-, X-learner | Uplift modeling |
| 6 | Qini / uplift curves, uplift@30% | Uplift evaluation |
| 7 | Segments + SHAP on uplift | Model analysis |
| 8 | Targeting simulation and recommendation | Business translation |
| 9 | Stretch: TARNet/DragonNet in PyTorch | Deep learning, custom loss |
| 10 | Model card + customer write-up | Trust / documentation |

Track every model run in MLflow (params, metrics, Qini plot as artifact).

## Honest limitations (write these up, interviewers will ask)
- One static snapshot, so there's no point-in-time feature engineering. Say how you'd do it on event data.
- Two-week outcome window; long-term effects unknown.
- 2008 data, US retailer.

## Setup
```bash
pip install scikit-uplift scikit-learn xgboost lightgbm shap mlflow pandas matplotlib statsmodels torch
```
Runs locally or on Databricks Free Edition (the latter matches the Hilbert stack).
