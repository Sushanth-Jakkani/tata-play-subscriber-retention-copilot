# Tata Play Subscriber Retention & Support Copilot

## Overview

The **Tata Play Subscriber Retention & Support Copilot** is an end-to-end data science and AI project designed to support subscriber retention and customer support operations.

The project addresses four connected business problems:

1. **Data Foundation:** Clean inconsistent subscriber and recharge data, audit data quality, and store trusted datasets in SQLite.
2. **Churn Prediction:** Predict subscribers who may cancel, evaluate models using business costs, and identify high-risk subscribers.
3. **Customer Segmentation and Spend Prediction:** Group subscribers into meaningful segments, predict next-cycle recharge amounts, and calculate revenue at risk.
4. **Support Copilot:** Classify support tickets, extract structured information, retrieve relevant policy documents, answer policy questions, and generate retention briefs.

### Technology Stack

- Python 3.11
- Pandas and NumPy
- SQLite
- Scikit-learn
- Joblib
- LangChain Core
- Pydantic
- ChromaDB
- Sentence Transformers (`all-MiniLM-L6-v2`)
- Mock LLM supplied with the assignment

**Data disclaimer:** All datasets, subscriber records, policies and prices used in this project are synthetic and fictional. The Tata Play brand is used only to frame the assignment scenario. This project does not use actual Tata Play customer data or official company policies. All monetary values are in Indian Rupees (INR).

---

## Reproduce

### Requirements

- Python 3.11 or 3.12
- SQLite 3.25 or newer
- Internet access for the initial download of the embedding model
- Dependencies listed in `requirements.txt`

### Environment setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Generate the synthetic datasets

```powershell
python generate_data.py
```

Expected final output:

```text
generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
```

### Run the project

Run the scripts in dependency order. The Part A commands below must be replaced with the exact cleaning and database script filenames in the repository before submission.

```powershell
# Part A: Data Foundation
python src/data/audit.py
python src/data/clean_data.py
python src/data/create_database.py
python src/data/run_queries.py

# Part B: Churn Prediction
python src/models/build_features.py
python src/models/split_data.py
python src/models/preprocessing.py
python src/models/train_models.py
python src/models/threshold_optimization.py
python src/models/evaluate_test.py
python src/models/finalize_model.py



# Part C: Customer Segmentation, Spend Prediction and Priority List
python src/models/customer_segmentation.py
python src/models/spend_prediction.py
python src/models/retention_priority.py


# Part D: LLM Client, Ticket Classification and Extraction
python test_llm_client.py
python classify_tickets.py
python extract_ticket.py

# Part D: RAG Evaluation and Policy Assistant
python evaluate_rag.py
python evaluate_rag_answers.py
python chunk_experiment.py

# Part D: Retention Copilot
python copilot.py

**Reproducibility note:** The exact Part A command names and the complete execution order must be verified against the final repository. The supplied `generate_data.py` and `mock_llm.py` files are retained unmodified. The default LLM mode uses the offline mock and does not require an API key.

---

## Part A — Data Foundation: Audit, Clean, Store and Query

### 1. Raw data audit

The supplied data-generation script produced:

| Dataset | Rows |
|---|---:|
| Subscribers | 2,415 |
| Recharges | 13,055 |
| Tickets | 150 |
| Policy files | 5 |

#### Subscriber data quality findings

| Issue | Count |
|---|---:|
| Exact duplicate rows | 15 |
| Distinct subscriber IDs | 2,400 |
| Blank age values | 99 |
| Age values outside the valid 10–100 range | 6 |
| Blank payment modes | 116 |
| Distinct raw city spellings | 22 |
| Distinct raw auto-renew spellings | 6 |
| Blank next-cycle recharge values | 516 |

#### Recharge data quality findings

| Issue | Count |
|---|---:|
| Raw recharge rows | 13,055 |
| Exact duplicate rows | 60 |
| Distinct recharge IDs | 12,995 |
| Amount values not stored as plain numbers | 366 |
| Distinct raw status spellings | 6 |
| Rows referencing unknown subscribers | 10 |

The raw-data audit also records the shape, data types, missing-value counts and missing-value percentages of every column. The complete per-column audit table should be included here.

### 2. Subscriber cleaning

The subscriber cleaning process included:

- Removing exact duplicate rows.
- Standardising city names by trimming spaces and ignoring case.
- Mapping alternative city names to the seven standard city names.
- Standardising `auto_renew` to `Yes` and `No`.
- Converting ages outside 10–100 into missing values.
- Retaining genuine missing values rather than filling them during Part A.

Final subscriber dataset:

| Metric | Result |
|---|---:|
| Clean subscriber rows | 2,400 |
| Missing age values | 104 |
| Missing payment modes | 114 |
| Churned subscribers | 514 |
| Churn rate | 21.42% |

#### City distribution

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

#### Auto-renew distribution

| Auto-renew | Subscribers |
|---|---:|
| No | 1,355 |
| Yes | 1,045 |

### 3. Recharge cleaning

The recharge cleaning process included:

- Removing exact duplicate rows.
- Removing recharge records belonging to unknown subscribers.
- Standardising recharge statuses to lowercase.
- Converting recharge amounts into numeric values.
- Rebuilding amounts that could not be converted using the subscriber's monthly recharge amount.
- Parsing recharge dates as dates.

Final recharge dataset:

| Metric | Result |
|---|---:|
| Clean recharge records | 12,985 |
| Amounts rebuilt | 364 |
| Successful recharges | 11,442 |
| Failed recharges | 1,422 |
| Pending recharges | 121 |
| Total successful recharge amount | ₹6,457,573 |

Missing subscriber values were not imputed in Part A. Imputation was performed later inside the Part B preprocessing pipeline to prevent information from validation and test data from influencing training.

### 4. SQLite database

The cleaned datasets were stored in:

`data/tataplay.db`

The database contains three tables:

- `subscribers`
- `recharges`
- `plans`

The database was used for the SQL analysis and later consumed by the Retention Copilot.

### 5. SQL analysis

All four SQL queries are stored in `sql/queries.sql`.

#### Q1. Revenue by plan

Only successful recharges were included.

| Plan | Revenue (INR) | Average recharge (INR) | Unique subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

A pandas groupby calculation was also used to verify a row from the SQL result.

#### Q2. Subscribers without a successful recharge

- Total subscribers without a successful recharge: **76**
- Subscribers among them with zero tenure months: **68**

A LEFT JOIN was used to retain subscribers even when they had no successful recharge records. An INNER JOIN would remove those subscribers because there would be no matching recharge row.

#### Q3. Subscriber ranking within each city

The query used `RANK()`, `DENSE_RANK()` and `ROW_NUMBER()` with city-wise partitioning.

| City | Subscribers with RANK() = 1 |
|---|---:|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

Kolkata's first four rows:

| Subscriber | Successful recharge total | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For selecting a single top spender per city, `ROW_NUMBER()` is appropriate because it assigns exactly one first row. `RANK()` and `DENSE_RANK()` preserve ties and can return multiple first-ranked subscribers.

#### Q4. Running recharge total

For subscriber `TP00010`, the query used:

`SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id)`

The subscriber had five successful recharge records, and the final running total was **₹2,490**.

---

## Part B — Churn Prediction You Can Trust

### 1. Problem framing

The objective is to predict which subscribers are likely to cancel in April 2026 so that the retention team can take preventive action.

| Question | Answer |
|---|---|
| Decision supported | Which subscribers should receive retention attention? |
| Who acts? | Retention team |
| Action | Contact high-risk subscribers and consider appropriate retention offers |
| Target column | `churned` |
| Target type | Binary categorical variable |
| False Negative cost | ₹1,200 |
| False Positive cost | ₹300 |

The dataset contains 514 churned subscribers out of 2,400, giving a churn rate of **21.42%**.

### 2. Feature engineering

The observation cutoff was **31 March 2026**.

Three recharge-based features were calculated using the clean recharge data:

- `n_success_6m`
- `n_failed_6m`
- `recency_days`

Subscribers with no recharge records received zero for both recharge counts. Recency remained missing when there was no successful recharge. There were 76 subscribers with missing recency.

#### Numerical features

1. `tenure_months`
2. `age`
3. `add_on_count`
4. `monthly_recharge_inr`
5. `hours_watched_per_week`
6. `hd_hours_per_week`
7. `sports_hours_per_week`
8. `channels_watched`
9. `support_calls_90d`
10. `n_success_6m`
11. `n_failed_6m`
12. `recency_days`

#### Categorical features

1. `city`
2. `plan_id`
3. `payment_mode`
4. `auto_renew`

#### Leakage prevention

The following features were excluded:

- `closure_request_logged`
- `next_cycle_recharge_inr`

They contain information that would not legitimately be available at prediction time.

The leakage experiment showed:

| Feature setup | Validation accuracy | Validation F1 |
|---|---:|---:|
| Correct features | 0.8229 | 0.5143 |
| With leakage features | 0.9833 | 0.9612 |

The very high leakage result demonstrates why these two columns must not be included in the predictive model.

### 3. Data splitting

A stratified three-way split was used with `random_state=42`.

| Dataset | Rows | Churned subscribers |
|---|---:|---:|
| Training | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

The test set was held out before validation splitting.

### 4. Preprocessing

Numerical features:

- Median imputation.
- StandardScaler.

Categorical features:

- Most-frequent-value imputation.
- OneHotEncoder with `handle_unknown="ignore"`.

The preprocessor was fitted using training data only.

| Preprocessing check | Result |
|---|---:|
| Transformed features | 31 |
| Median age used | 38 |
| Scaler mean for tenure | 22.6528 |
| Missing values after transformation | 0 |

### 5. Initial model comparison

| Model | Training accuracy | Validation accuracy | Validation precision | Validation recall | Validation F1 |
|---|---:|---:|---:|---:|---:|
| Majority baseline | 0.7861 | 0.7854 | — | — | 0 |
| Logistic Regression | — | 0.8333 | 0.6456 | 0.4951 | 0.5604 |
| Decision Tree | 1.0000 | 0.7500 | 0.4286 | 0.4951 | 0.4595 |
| Random Forest | 1.0000 | 0.8229 | 0.6250 | 0.4369 | 0.5143 |

The unrestricted Decision Tree and Random Forest achieved perfect training accuracy, indicating overfitting. Restricting tree depth improved generalisation; a depth of 6 produced a validation F1 of approximately 0.5446, compared with approximately 0.4595 for the unrestricted tree.

### 6. Cross-validation and hyperparameter tuning

A five-fold `StratifiedKFold` strategy was used with shuffling and `random_state=42`. GridSearchCV optimised F1 on training data only.

#### Logistic Regression

- C values tested: 0.01, 0.1, 1, 10 and 100.
- Best C: **100**
- Mean CV F1: **0.5073**
- CV standard deviation: **0.0352**

#### Random Forest

- `n_estimators`: 50, 100, 150
- `max_depth`: 3, 4, 5, 6, 8
- `max_features`: 3, 4, 5
- Total combinations: 45
- Total fits: 225
- Best parameters: `n_estimators=100`, `max_depth=8`, `max_features=5`
- Mean CV F1: **0.4385**
- CV standard deviation: **0.0614**

Logistic Regression had the higher mean cross-validation F1 and lower variation across folds.

### 7. Business-cost threshold optimisation

The cost function was:

`Total Cost = (False Negatives × ₹1,200) + (False Positives × ₹300)`

Thresholds from 0.10 to 0.90 were evaluated in increments of 0.05 using validation data.

| Model | Selected threshold | TN | FP | FN | TP | Validation cost |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.20 | 265 | 112 | 19 | 84 | ₹56,400 |
| Random Forest | 0.30 | 308 | 69 | 27 | 76 | ₹53,100 |

Random Forest was selected based on the lower validation business cost, not on test-set results.

### 8. Final test evaluation

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Threshold | 0.20 | 0.30 |
| Accuracy | 0.7521 | 0.8000 |
| Precision | 0.4574 | 0.5248 |
| Recall | 0.8350 | 0.7184 |
| F1 | 0.5911 | 0.6066 |
| True Negatives | 275 | 310 |
| False Positives | 102 | 67 |
| False Negatives | 17 | 29 |
| True Positives | 86 | 74 |
| Test cost | ₹51,000 | ₹54,900 |

Baseline business costs:

| Baseline | Cost |
|---|---:|
| No-action baseline | ₹123,600 |
| Offer-all baseline | ₹113,100 |

The selected Random Forest satisfies the acceptance criteria:

- Test cost is below ₹74,160.
- Recall is above 0.55.
- F1 is above 0.50.

Although Logistic Regression produced a lower test cost, the Random Forest selection was retained because model selection was based on validation results. The test set was not used to change the selection.

### 9. Feature importance and interpretation

Top five Random Forest feature importances:

| Feature | Importance |
|---|---:|
| support_calls_90d | 0.196122 |
| recency_days | 0.090646 |
| tenure_months | 0.081846 |
| n_success_6m | 0.078591 |
| hd_hours_per_week | 0.066802 |

Logistic Regression coefficients:

| Feature | Coefficient |
|---|---:|
| tenure_months | -0.511159 |
| age | 0.026720 |
| add_on_count | -0.017000 |
| monthly_recharge_inr | -0.222693 |
| hours_watched_per_week | -0.043057 |
| hd_hours_per_week | -0.083342 |
| sports_hours_per_week | -0.058430 |
| channels_watched | -0.044140 |
| support_calls_90d | 1.074682 |
| n_success_6m | -0.218256 |
| n_failed_6m | 0.211074 |
| recency_days | 0.272692 |

These coefficients represent conditional model associations and should not be interpreted as proof of causation.

### 10. Model persistence

The final Random Forest model was saved to:

`outputs/churn_model.joblib`

The saved model was reloaded and checked against the original model. Predictions and probabilities were identical after reloading.

The test predictions were saved to:

`outputs/test_scores.csv`

The file contains 480 rows and three columns:

- `subscriber_id`
- `churn_probability`
- `churned`

---

## Part C — Segmentation, Spend Prediction and Revenue at Risk

### 1. Customer segmentation

K-Means clustering was performed using three features:

- `tenure_months`
- `hours_watched_per_week`
- `monthly_recharge_inr`

The features were standardised using StandardScaler. K-Means was evaluated for K values from 2 to 8 using `random_state=42` and `n_init=10`.

#### K-Means evaluation

| K | Inertia | Silhouette score |
|---:|---:|---:|
| 2 | 3728.218940 | 0.419924 |
| 3 | 2812.958403 | 0.346376 |
| 4 | 2193.933175 | 0.340011 |
| 5 | 1781.092128 | 0.343365 |
| 6 | 1502.475819 | 0.344029 |
| 7 | 1292.830431 | 0.363811 |
| 8 | 1191.416878 | 0.335532 |

K=2 achieved the highest silhouette score. However, K=4 was selected for business actionability because it provided four distinct subscriber profiles that could support different retention strategies. K=4 was not selected because it had the highest mathematical clustering score.

#### K=4 segment profiles

| Segment | Subscribers | Avg tenure (months) | Weekly viewing hours | Avg monthly recharge (INR) | Churn rate |
|---|---:|---:|---:|---:|---:|
| Low-Engagement Established | 593 | 23.58 | 7.08 | 301.33 | 22% |
| Stable Regular Subscribers | 543 | 34.16 | 22.24 | 559.73 | 13% |
| Premium Engaged Subscribers | 480 | 34.20 | 33.64 | 942.32 | 11% |
| Newer At-Risk Subscribers | 784 | 6.32 | 14.85 | 513.51 | 33% |

#### Recommended business actions

| Segment | Suggested action |
|---|---|
| Low-Engagement Established | Re-engagement campaigns and relevant content recommendations |
| Stable Regular Subscribers | Loyalty benefits and satisfaction monitoring |
| Premium Engaged Subscribers | Protect service quality and offer loyalty rewards |
| Newer At-Risk Subscribers | Improve onboarding, early engagement and payment support |

#### New-subscriber assignment

Example subscriber:

- Tenure: 4 months
- Weekly viewing: 15 hours
- Monthly recharge: ₹520

Centroid distances:

| Segment | Distance |
|---|---:|
| Segment 0 | 1.7083 |
| Segment 1 | 2.0937 |
| Segment 2 | 3.1170 |
| Segment 3 | 0.1529 |

The nearest centroid was Segment 3, `Newer At-Risk Subscribers`. The manual nearest-centroid calculation agreed with `KMeans.predict()`.

The final segment output was saved to `outputs/segments.csv` with 2,400 subscriber records and the columns `subscriber_id`, `segment_id` and `segment_name`.

### 2. Spend prediction

Spend prediction was performed using subscribers who had not churned.

The target was `next_cycle_recharge_inr`, and the seven input features were:

- `monthly_recharge_inr`
- `tenure_months`
- `hours_watched_per_week`
- `hd_hours_per_week`
- `sports_hours_per_week`
- `channels_watched`
- `support_calls_90d`

The modelling dataset contained 1,886 rows.

| Split | Rows |
|---|---:|
| Training | 1,508 |
| Test | 378 |

#### Correlation analysis

Feature pairs with correlation above 0.90:

| Feature pair | Correlation |
|---|---:|
| hours_watched_per_week and hd_hours_per_week | 0.979 |
| hours_watched_per_week and sports_hours_per_week | 0.947 |
| hours_watched_per_week and channels_watched | 0.938 |
| hd_hours_per_week and sports_hours_per_week | 0.927 |
| hd_hours_per_week and channels_watched | 0.921 |

#### Model comparison

| Model | Best alpha | CV R² | Test R² | MAE | RMSE |
|---|---:|---:|---:|---:|---:|
| Linear Regression | — | 0.9941 | 0.993 | 20.1567 | 24.7015 |
| Ridge | 0.01 | 0.9941 | 0.993 | 20.1564 | 24.7010 |
| Lasso | 0.1 | 0.9941 | 0.993 | 20.1135 | 24.6488 |

Lasso had marginally lower MAE and RMSE among the three models.

#### Lasso coefficients

| Feature | Coefficient |
|---|---:|
| monthly_recharge_inr | 269.599989 |
| tenure_months | 0 |
| hours_watched_per_week | 0 |
| hd_hours_per_week | 30.980261 |
| sports_hours_per_week | 23.867188 |
| channels_watched | 0 |
| support_calls_90d | -0.930926 |

Lasso reduced the coefficients of `tenure_months`, `hours_watched_per_week` and `channels_watched` to exactly zero. These features contain information that overlaps with other correlated predictors, so Lasso can retain a smaller set of useful predictors while removing redundant coefficients.

#### Coefficient stability experiment

Five random 80% subsamples of the training data were used.

| Model | Population standard deviation of the viewing-hours coefficient |
|---|---:|
| Linear Regression | 1.9451 |
| Ridge (alpha=30) | 0.8955 |

Ridge showed lower coefficient variation. This demonstrates that regularisation can improve coefficient stability when predictors are strongly correlated.

The selected Ridge spend model was saved to `outputs/best_ridge_spend_model.joblib`.

### 3. Revenue at risk

The churn probabilities from Part B were combined with predicted next-cycle recharge amounts from the Ridge spend model.

The calculation was:

`revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr`

The 15 subscribers with the highest predicted revenue at risk were saved to `outputs/retention_priority.csv`.

| Metric | Result |
|---|---:|
| Test subscribers evaluated | 480 |
| Priority subscribers selected | 15 |
| Actual churners among top 15 | 12 |
| Actual churner percentage in top 15 | 80% |
| Total predicted revenue at risk | ₹8,716.53 |

The top-15 list contains at least nine actual churners, meeting the assignment's acceptance criterion.

**Evaluation note:** This priority list is built from test-set subscribers whose churn outcomes are already known. It demonstrates the ranking method and is not a forward-looking evaluation of future subscribers.

---

## Part D — Support Copilot: Prompts, Validation, Retrieval and Retention Briefs

### 1. Reliable LLM client

A reusable `call_llm()` function was implemented in `llm_client.py`.

The client:

- Builds the required Authorization and Content-Type headers.
- Sends the model, messages, temperature and maximum token count.
- Uses `mock_llm.post()` by default.
- Retries HTTP 429 responses up to three times.
- Uses exponential backoff with a base delay of 0.05 seconds.
- Raises clear errors for HTTP 400, 401 and 404.
- Detects a response with `finish_reason="length"`.

The configured model name is:

`openai/gpt-4o-mini`

#### Client demonstrations

| Test | Result |
|---|---|
| Missing Authorization header | HTTP 401 |
| Incorrect endpoint URL | HTTP 404 |
| `max_tokens=3` | Response truncated with finish reason `length` |
| Asking for a name without conversation history | `I do not know your name.` |
| Asking with the earlier message `My name is Asha.` included in history | `Your name is Asha.` |
| 30 simple calls after resetting the mock | 3 rate limits recovered |
| Total POST calls for the 30 successful requests | 33 |

The default project mode is offline mock mode. Optional live mode can be enabled using `LLM_MODE=live`, with the API key read from the `OPENROUTER_API_KEY` environment variable. No API key is stored in the source code or repository, and live mode is not required for grading.

### 2. Ticket classification

The ticket classifier used LangChain's `ChatPromptTemplate`, the pipe operator and `StrOutputParser`.

Four unreadable tickets containing only `...` were excluded, leaving 146 readable tickets.

Three prompt strategies were evaluated:

1. Weak prompt
2. Strong zero-shot prompt
3. Strong few-shot prompt using the 13 supplied examples

#### Classification results

| Prompt | Valid labels | Correct predictions | Accuracy | Recovered rate limits |
|---|---:|---:|---:|---:|
| Weak | 0/146 | 0 | 0% | 18 |
| Strong zero-shot | 146/146 | 123 | 84.25% | 18 |
| Few-shot | 146/146 | 142 | 97.26% | 18 |

The few-shot prompt improved accuracy by providing examples of the expected labels and ticket formats.

The results were saved to `outputs/ticket_classification.csv`.

#### Remaining few-shot errors

| Ticket | Actual category | Predicted category |
|---|---|---|
| T0041 | plan_change | billing |
| T0094 | cancellation | signal |
| T0110 | signal | cancellation |
| T0136 | signal | cancellation |

The four misclassified tickets mention two different intents or issues. The classifier can be improved by explicitly instructing it to prioritise the customer's primary requested action over secondary context, and by adding more examples of tickets containing mixed intents.

Chain-of-thought prompting may be useful for tasks requiring multi-step reasoning or an auditable explanation. It is unnecessary for this task because the required output is one of four labels, and the few-shot prompt already achieves high accuracy with a simpler response format.

### 3. Validated structured ticket extraction

A Pydantic `TicketRecord` model was implemented with:

- `subscriber_id`: optional string
- `category`: one of `billing`, `signal`, `plan_change`, `cancellation`, `other`
- `urgency`: integer from 1 to 5
- `wants_refund`: boolean

#### Pydantic validation demonstrations

| Input | Result |
|---|---|
| Urgency supplied as string `"3"` | Converted to integer 3 |
| Urgency supplied as 9 | ValidationError |
| Category supplied as `refund` | ValidationError |

The extraction chain used `PydanticOutputParser`. When a response failed parsing or validation, the previous response and a `VALIDATION ERROR:` message were sent back for correction. The process retried up to two times and recorded persistent failures for manual review.

#### Extraction results

| Result | Count |
|---|---:|
| Total tickets processed | 150 |
| Valid on first attempt | 118 |
| Valid after one retry | 28 |
| Manual review | 4 |
| First-attempt failures | 32 |
| Recovered rate limits | 23 |
| Valid records with `wants_refund=true` | 31 |
| Valid records with null subscriber ID | 75 |

First-attempt failures:

| Failure type | Count |
|---|---:|
| Invalid JSON wrapped in chatty prose | 12 |
| Unreadable tickets | 4 |
| Valid JSON with urgency outside the permitted range | 6 |
| Valid JSON with category outside the permitted list | 10 |
| Total | 32 |

The four unreadable tickets remained in `manual_review` after retries.

In production, manual-review tickets should be sent to a human support agent instead of being silently discarded or treated as valid structured records.

The extraction output was saved as JSONL, with one record per input ticket.

### 4. Retrieval-augmented policy assistant

The policy assistant uses the five supplied policy files in `data/policies/`.

#### Chunking and embedding

The implementation uses:

- Embedding model: `all-MiniLM-L6-v2`
- Vector store: ChromaDB in-memory collection
- Distance metric: cosine
- Similarity: `1 - cosine distance`
- Chunk size: 400 characters
- Overlap: 60 characters
- Retrieval: top 3 chunks

#### Policy chunk counts

| Policy file | Chunks |
|---|---:|
| cancellation_policy.txt | 2 |
| plan_change_policy.txt | 3 |
| recharge_and_refund_policy.txt | 3 |
| retention_offers_policy.txt | 3 |
| technical_support_policy.txt | 2 |
| **Total** | **13** |

#### Retrieval evaluation

The retrieval system was evaluated on 16 questions: 12 answerable and 4 unanswerable.

| Metric | Result |
|---|---:|
| Answerable questions with correct file in top 3 | 12/12 |
| Answerable questions with correct top-1 file | 12/12 |
| Keyword baseline top-1 correct | 8/12 |

Top-1 similarity for answerable questions:

- Minimum: approximately 0.334
- Maximum: approximately 0.637
- Mean: approximately 0.5135

Top-1 similarity for unanswerable questions:

| Question | Similarity |
|---|---:|
| Cricket World Cup | 0.069392 |
| Paneer butter masala | -0.046615 |
| Student discount | 0.295445 |
| International roaming | 0.303702 |

International roaming was the closest unanswerable question to the answerable range because it shares some general subscription and service terminology with the policy documents.

Semantic search performed better than the keyword baseline because it can identify related meaning even when a question uses different wording from the policy. Keyword matching depends more heavily on literal word overlap and can miss paraphrased questions.

#### Similarity threshold and grounded answers

A rejection threshold of **0.32** was selected.

When the best similarity is below this threshold, the assistant returns exactly:

`I don't have enough information to answer that.`

The threshold margin is narrow: the lowest answerable similarity is approximately 0.334, while the highest unanswerable similarity is approximately 0.304. This leaves only about 0.03 between the two ranges, so borderline results may be sensitive to embedding or library differences.

#### Grounded versus ungrounded evaluation

| Evaluation | Result |
|---|---:|
| Grounded answerable questions containing the expected fact | 12/12 |
| Unanswerable questions receiving the exact fallback | 4/4 |
| Ungrounded questions receiving the expected fact | 0/12 |
| Ungrounded unanswerable questions receiving the correct fallback | 0/4 |

The ungrounded prompt repeatedly returned a confident invented response rather than respecting the available policy information. This demonstrates why retrieved context and explicit grounding instructions are important.

Results were saved to `outputs/rag_eval.csv`.

#### Chunk-size experiment

| Chunk size / overlap | Total chunks | Correct facts in top 3 | Grounded answers correct |
|---|---:|---:|---:|
| 400 / 60 | 13 | 12/12 | 12/12 |
| 200 / 30 | 25 | 12/12 | 8/12 |

The smaller chunks increased the number of stored chunks but sometimes separated conditions and supporting details from the main policy statement. This reduced the amount of useful context available to the answer-generation step, even when the correct policy information was retrieved among the top three chunks.

### 5. Retention Copilot

The Retention Copilot combines:

- SQLite subscriber and recharge data from Part A.
- The saved churn model from Part B.
- The top-15 priority subscriber list and segment information from Part C.
- Retrieved policy context from Part D.

The implementation provides `build_brief(subscriber_id)` and processes the 15 subscribers in `outputs/retention_priority.csv`.

For every subscriber, it:

1. Retrieves tenure and six-month failed recharge counts.
2. Reconstructs the churn-model feature row using the observation cutoff of 31 March 2026.
3. Converts missing SQLite values to `NaN` before model prediction.
4. Re-scores the subscriber and checks that the probability agrees with the saved priority-list probability to four decimal places.
5. Assigns a risk band.
6. Retrieves the top three retention policy chunks.
7. Generates a structured retention brief.
8. Validates the result using Pydantic and consistency checks.

#### Risk band rules

| Churn probability | Risk band |
|---|---|
| At least 0.40 | High |
| At least 0.20 and below 0.40 | Medium |
| Below 0.20 | Low |

#### Actual Retention Copilot results

| Metric | Result |
|---|---:|
| Subscribers processed | 15 |
| Valid briefs | 15 |
| Manual-review briefs | 0 |
| High-risk subscribers | 14 |
| Medium-risk subscribers | 1 |
| Low-risk subscribers | 0 |

#### Recommended action counts

| Recommended action | Count |
|---|---:|
| Auto-renew setup call and 7-day grace extension | 4 |
| 15% loyalty discount on the next three recharges | 4 |
| Free add-on pack for 2 months | 6 |
| No retention offer; continue monitoring | 1 |

#### Retention policy rules

| Condition | Recommended action |
|---|---|
| High risk and at least 3 failed recharges | Auto-renew setup call and grace extension |
| High risk, fewer than 3 failed recharges and tenure of at least 12 months | 15% loyalty discount |
| Other High-risk subscribers | Free add-on pack for 2 months |
| Medium- or Low-risk subscribers | No retention offer |

All 15 briefs passed Pydantic validation. The returned subscriber ID and risk band matched the supplied facts, and every policy source was checked against the actual policy filenames.

The final output was saved to:

`outputs/retention_briefs.jsonl`

The High/Medium split can vary slightly when a subscriber is close to the 0.40 cutoff. The results reported here are from the actual execution of this project.

---

## Limitations and Next Steps

### Limitations

1. **Synthetic data:** The dataset is generated for the assignment and does not represent real subscriber behaviour. Model performance may differ significantly on real customer data.

2. **Single observation window:** Churn prediction is based on one observation cutoff and a single following churn-label period. Performance across different months and seasons has not been evaluated.

3. **Deterministic mock LLM:** The ticket classification, extraction, policy assistant and retention brief generation use the supplied deterministic mock LLM. Their results do not establish how a production language model would perform.

4. **Test-set-based retention priority list:** The top-15 revenue-at-risk list is generated from test subscribers whose actual outcomes are already known. It demonstrates the prioritisation method but is not a prospective retention evaluation.

5. **Narrow RAG threshold margin:** The similarity gap between the lowest answerable and highest unanswerable question is small. Borderline questions may be classified differently after embedding or library changes.

6. **Spend-model generalisation:** The spend models achieve very high test R² on synthetic data. This result may not generalise to real-world recharge behaviour.

7. **Limited policy knowledge base:** The RAG assistant uses only five policy documents. Questions outside those documents must be escalated or receive the fallback response.

### Next Steps

- Evaluate the churn model on new time periods and real anonymised subscriber data.
- Monitor prediction quality, recall and business cost over time.
- Test the spend model against real next-cycle recharge outcomes.
- Introduce human review for borderline churn probabilities and retention offers.
- Expand the policy knowledge base and evaluate retrieval on a larger set of questions.
- Evaluate a real language model while retaining structured validation and policy grounding.
- Monitor retention-offer effectiveness through controlled experiments.

---

## Required Repository Outputs

The repository should contain the following required files after the reproduction commands have been run:

| Path | Purpose |
|---|---|
| `generate_data.py` | Supplied synthetic data generator |
| `mock_llm.py` | Supplied offline LLM mock, unchanged |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Excludes environment and secret files |
| `README.md` | Project documentation |
| `data/clean/subscribers.csv` | Clean subscriber dataset |
| `data/clean/recharges.csv` | Clean recharge dataset |
| `data/clean/plans.csv` | Clean plans dataset |
| `data/tataplay.db` | SQLite database |
| `sql/queries.sql` | Four SQL analysis queries |
| `outputs/churn_model.joblib` | Saved churn model |
| `outputs/test_scores.csv` | Test-set churn probabilities |
| `outputs/segments.csv` | Subscriber segment assignments |
| `outputs/retention_priority.csv` | Top-15 revenue-at-risk subscribers |
| `outputs/ticket_classification.csv` | Ticket classification results |
| `outputs/ticket_extractions.jsonl` | Structured ticket extraction results |
| `outputs/rag_eval.csv` | RAG evaluation results |
| `outputs/retention_briefs.jsonl` | Validated retention briefs |

