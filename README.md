# Customer Churn Prediction

Predicting which telecom customers are likely to leave, and choosing a decision threshold based on business cost.

**Tools:** Python, pandas, scikit-learn, matplotlib/seaborn, Google Colab

## 1. Problem

Customer churn is when a customer stops doing business with a company. Keeping an existing customer is usually cheaper than finding a new one, so a company wants to identify at-risk customers early and offer them a retention deal.

**Goal:** build a model that predicts whether a customer will churn, and decide how to use its predictions in a way that makes business sense.

## 2. Data

- **Source:** [Telco Customer Churn dataset on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Size:** 7,043 customers, 21 columns (contract type, tenure, internet service, charges, and so on)
- **Target:** `Churn` (Yes/No)
- **Cleaning:**
  - `TotalCharges` was stored as text because of blank values. I converted it to numbers and dropped the 11 rows with missing values, leaving **7,032 customers**.
  - Dropped `customerID`, since it is a unique label with no predictive value.
  - Converted `Churn` to 1/0 and one-hot encoded the categorical columns, giving **30 features**.
- **Class balance:** about 26.6% of customers churned (1,869 of 7,032), so the classes are imbalanced.

## 3. Key findings from exploration

| Factor | Churn rate |
|---|---|
| Month-to-month contract | 42.7% |
| One-year contract | 11.3% |
| Two-year contract | 2.8% |
| Fiber optic internet | 41.9% |
| DSL internet | 19.0% |
| No internet service | 7.4% |

- Customers who churned had an average tenure of **18.0 months**, compared with **37.7 months** for customers who stayed.
- Month-to-month customers were about 15 times more likely to churn than two-year customers.

These are associations in the data, not proof of cause.

## 4. Approach

1. Split the data 80/20 into training and test sets (stratified, `random_state=42`).
2. Scaled features with `StandardScaler`, fitted on the training data only to avoid data leakage.
3. Trained and compared three models:
   - Logistic regression
   - Logistic regression with `class_weight="balanced"`
   - Random forest (200 trees, balanced class weights)
4. Evaluated with precision, recall, F1, and ROC-AUC rather than accuracy alone, because always predicting "stays" already gives about 73% accuracy.
5. Tuned the decision threshold using a simple cost analysis.
6. Checked stability with 5-fold cross-validation.

## 5. Results

### Model comparison (test set, churners = class 1)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic regression | 0.80 | 0.65 | 0.57 | 0.61 | 0.836 |
| Logistic regression (balanced) | 0.73 | 0.49 | 0.80 | 0.61 | not computed |
| Random forest (balanced) | 0.79 | 0.63 | 0.50 | 0.56 | 0.818 |

The simple logistic regression outperformed the random forest on both ROC-AUC and F1, so I chose it for being both more accurate here and easier to interpret. I did not tune the random forest's hyperparameters, so this comparison is not exhaustive.

Balancing the classes raised churner recall from 57% to 80%, at the cost of lower precision. This is the precision/recall trade-off: the model catches more churners but also flags more customers who would have stayed.

### Choosing a decision threshold

Instead of the default 0.5 cutoff, I compared several thresholds using the balanced logistic regression.

| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.3 | 0.41 | 0.93 | 0.57 |
| 0.4 | 0.45 | 0.87 | 0.60 |
| 0.5 | 0.49 | 0.80 | 0.61 |
| 0.6 | 0.54 | 0.72 | 0.62 |
| 0.7 | 0.61 | 0.61 | 0.61 |

F1 barely changes across thresholds, so it cannot decide the choice. I used a simple cost analysis instead.

**Assumptions (illustrative, not from the dataset):** a retention offer costs \$20 per customer contacted, a retained customer is worth \$500, and 20% of contacted churners are saved.

| Threshold | Net benefit on test set |
|---|---|
| 0.3 | \$17,960 |
| 0.4 | **\$18,180** |
| 0.5 | \$17,660 |
| 0.6 | \$16,940 |
| 0.7 | \$15,440 |

A threshold of **0.4** gave the highest net benefit under these assumptions. Thresholds from 0.3 to 0.5 performed similarly, while 0.7 was noticeably worse. The best threshold would change with different costs or a different save rate.

### Cross-validation (5-fold, balanced logistic regression, training data)

| Metric | Average | Range across folds |
|---|---|---|
| ROC-AUC | 0.846 | 0.818 to 0.874 |
| Recall (threshold 0.5) | 0.803 | 0.732 to 0.849 |

These agree with the test-set results (ROC-AUC 0.836, recall 0.80), which suggests the model performs consistently and the test result was not a lucky split.

### What the model learned

Largest coefficients from the logistic regression (features were scaled, so sizes are comparable):

- **Lower churn risk:** longer `tenure` (-1.35), two-year contract (-0.60), one-year contract (-0.31)
- **Higher churn risk:** fiber optic internet (+0.73), streaming TV (+0.25), streaming movies (+0.24)

These match the exploratory findings. `MonthlyCharges` and `TotalCharges` have opposite signs, but they are correlated with each other and with tenure and service type, so I do not interpret their individual coefficients.

## 6. Limitations

- The model was trained and tested on a single dataset, and I did not test it on new data from another source.
- I used the test set to compare models and to choose the threshold. A stricter setup would select these using cross-validation and use the test set only once at the end.
- The cost analysis uses assumed numbers. Real offer costs, customer values, and save rates would change the best threshold.
- Hyperparameters were not tuned.
- Coefficients and feature importances show associations, not causes.

## 7. Possible next steps

- Hyperparameter tuning with `GridSearchCV`
- Gradient boosting (XGBoost or LightGBM) as a further comparison
- SHAP explanations for individual customers
- A small Streamlit app to enter customer details and see a churn probability

## 8. How to run

1. Download the dataset from the Kaggle link above and place the CSV in the same folder as the notebook.
2. Open `churn_prediction.ipynb` in Google Colab or Jupyter.
3. Install dependencies if needed: `pip install pandas scikit-learn matplotlib seaborn`
4. Run all cells in order (Runtime, then Run all).
5. ## Streamlit demo

A small app lets you enter a customer's details and see the estimated churn probability.

To run it locally:
1. Open a terminal in the `app` folder.
2. `pip install -r requirements.txt`
3. `streamlit run app.py`

The app uses a decision threshold of 0.4 and estimates TotalCharges as tenure x monthly charges. It is a demo model on a public dataset, not a tool for real customers.

## Author

Tauseef Shagir | [LinkedIn](https://www.linkedin.com/in/tauseef-shagir-90145b32a) | [GitHub](https://github.com/Tauseef-Shagir)
