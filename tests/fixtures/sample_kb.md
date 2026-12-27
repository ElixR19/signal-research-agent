# Sample Knowledge File (synthetic, for tests only)

## DATASET 1: Example Price Data (pvx)
*synthetic*

| Field ID | Description | Coverage | Alpha Count |
|---|---|---|---|
| close | Closing price | 100% | — |
| volume | Share volume | 100% | — |
| adv20 [PRIORITY] | Average dollar volume, 20 days | 100% | 1,234 |

### 1A — Sub-section keeps the dataset

| Field ID | Description | Coverage | Alpha Count |
|---|---|---|---|
| vwap | Volume-weighted price | 99% | 12 |

## DATASET 2: Example Analyst Data (anx)

| Field ID | Description | Coverage | Alpha Count |
|---|---|---|---|
| anl_example_value | Example estimate | 80% | 5 |
| Not A Field | Should be skipped | 1% | 1 |

**2. Operators**

| **Forbidden** | **Use instead** |
| --- | --- |
| ts_min(x, d) | Use ts_arg_min or ts_mean |
| ? : (ternary) | Use if_else(cond, a, b) |
| old_op(x) | Use new_op(x) |

| **Operator** | **Description** |
| --- | --- |
| ts_rank(x, d) | Rank over time. |
| rank(x) | Cross-sectional rank. |
| custom_op(x, y, z) | Synthetic operator from the file. |

**3.1 Second Format (pvy) — 50% coverage**

| **Field ID** | **Description** | **Alpha Count** |
| --- | --- | --- |
| close | Closing price, adjusted for splits | 999 |
| sharesout | Shares outstanding | 7 |
