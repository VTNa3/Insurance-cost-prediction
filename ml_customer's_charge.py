"""
Build a machine learning model that predicts insurance charges from customer information.
Install once:  pip install pandas numpy matplotlib scikit-learn joblib
Put insurance.csv in the same folder, then run section by section (split at "# %%").
"""

# %% STEP 1. Load and check the data -----------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

df = pd.read_csv("insurance.csv")
print(df.head())
print(df.isna().sum())                       # must be 0 (or handle missing values first)
df = df.drop_duplicates().reset_index(drop=True)
for col in ["sex", "smoker", "region"]:      # consistent text values
    df[col] = df[col].str.strip().str.lower()

# %% STEP 2. Define inputs (X) and the target (y) -----------------------------
# X = what we know about a customer, y = what we want to predict
features = ["age", "sex", "bmi", "children", "smoker", "region"]
X = df[features]
y = df["charges"]

# %% STEP 3. Split into train and test sets -----------------------------------
# The model learns on train (80%). Test (20%) is hidden until the end to give an honest score.
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=df["smoker"])

# %% STEP 4. Preprocessing: turn text into numbers ----------------------------
# Models only understand numbers. One-hot encoding turns 'smoker = yes/no' into 0/1 columns.
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

preprocess = ColumnTransformer([
    ("num", StandardScaler(), ["age", "bmi", "children"]),
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), ["sex", "smoker", "region"]),
])

# %% STEP 5. Compare several models -------------------------------------------
# A Pipeline bundles preprocessing + model, so new customers get the same treatment.
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

candidates = {
    "Linear regression": LinearRegression(),
    "Decision tree": DecisionTreeRegressor(max_depth=4, random_state=42),
    "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=42),
    "Gradient boosting": GradientBoostingRegressor(random_state=42),
}

rows = []
for name, est in candidates.items():
    pipe = Pipeline([("prep", preprocess), ("model", est)])
    cv_r2 = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2")   # 5-fold cross-validation
    rows.append({"model": name, "cv_R2_mean": cv_r2.mean(), "cv_R2_std": cv_r2.std()})
print(pd.DataFrame(rows).sort_values("cv_R2_mean", ascending=False).round(3))
# Choose using cross-validation on TRAIN data only. Do not pick using the test set.

# %% STEP 6. Tune the best model ----------------------------------------------
# Hyperparameters are settings you choose (tree depth, learning rate...). GridSearchCV tries combinations.
from sklearn.model_selection import GridSearchCV

pipe = Pipeline([("prep", preprocess), ("model", GradientBoostingRegressor(random_state=42))])
grid = {
    "model__n_estimators": [100, 200, 300],
    "model__learning_rate": [0.03, 0.05, 0.1],
    "model__max_depth": [2, 3, 4],
    "model__min_samples_leaf": [5, 10],
}
search = GridSearchCV(pipe, grid, cv=5, scoring="neg_mean_absolute_error", n_jobs=-1)
search.fit(X_train, y_train)
best = search.best_estimator_
print("Best settings:", search.best_params_)

# %% STEP 7. Evaluate on the untouched test set -------------------------------
pred = best.predict(X_test)
mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)
print(f"MAE  = ${mae:,.0f}   (average error in dollars)")
print(f"RMSE = ${rmse:,.0f}  (penalises big misses)")
print(f"R2   = {r2:.3f}      (share of variation explained; 1 = perfect)")

# Baseline: always guess the average charge. Your model must beat this clearly.
baseline = np.full(len(y_test), y_train.mean())
print(f"Baseline MAE = ${mean_absolute_error(y_test, baseline):,.0f}")

# %% STEP 8. Diagnose the model visually --------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].scatter(y_test, pred, alpha=0.5)
lims = [y_test.min(), y_test.max()]
ax[0].plot(lims, lims, "r--")
ax[0].set(xlabel="Actual charges", ylabel="Predicted charges", title="Actual vs predicted")
ax[1].scatter(pred, y_test - pred, alpha=0.5)
ax[1].axhline(0, color="r", linestyle="--")
ax[1].set(xlabel="Predicted", ylabel="Error (actual - predicted)", title="Residuals")
plt.tight_layout(); plt.show()

# Which inputs matter most?
from sklearn.inspection import permutation_importance
imp = permutation_importance(best, X_test, y_test, n_repeats=10, random_state=42, scoring="r2")
pd.Series(imp.importances_mean, index=features).sort_values().plot(
    kind="barh", title="Permutation importance (drop in R2 when shuffled)")
plt.tight_layout(); plt.show()

# %% STEP 9. Save the model ---------------------------------------------------
# Retrain on ALL data for the final version, then save the whole pipeline to a file.
final_model = search.best_estimator_.fit(X, y)
joblib.dump(final_model, "charges_model.joblib")

# %% STEP 10. Predict for a new customer --------------------------------------
model = joblib.load("charges_model.joblib")

def predict_charges(age, sex, bmi, children, smoker, region):
    """Return the predicted charge for one customer."""
    customer = pd.DataFrame([{
        "age": age, "sex": sex.lower(), "bmi": bmi,
        "children": children, "smoker": smoker.lower(), "region": region.lower(),
    }])
    return float(model.predict(customer)[0])

print(predict_charges(age=35, sex="male", bmi=28.5, children=2, smoker="no", region="southwest"))
print(predict_charges(age=35, sex="male", bmi=28.5, children=2, smoker="yes", region="southwest"))

# Many customers at once: load a CSV with the same 6 columns
# new_customers = pd.read_csv("new_customers.csv")
# new_customers["predicted_charges"] = model.predict(new_customers[features])
# new_customers.to_csv("predictions.csv", index=False)