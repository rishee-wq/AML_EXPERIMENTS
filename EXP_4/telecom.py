"""
Experiment No. 4: Telecom Customer Churn Prediction Using Machine Learning Models
==================================================================================
Aim: To build a predictive model that accurately forecasts telecom subscriber
     departure and uncover key retention factors.

Objectives:
1. Preprocess the dataset: Handle missing values, encode categorical variables,
   and scale features like tenure and charges.
2. Perform feature engineering: Encode categoricals (e.g., Contract, PaymentMethod),
   handle TotalCharges as numeric, split train/test.
3. Identify key churn predictors through feature importance analysis.
4. Train multiple classifiers and compare performance via accuracy, precision,
   recall, and AUC-ROC.
"""

# ── Imports ──────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")

# ════════════════════════════════════════════════════════════════════════════
# 1. LOAD & EXPLORE THE DATASET
# ════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("STEP 1: LOADING & EXPLORING THE DATASET")
print("=" * 70)

df = pd.read_csv("dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv")

print(f"\nDataset Shape : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"\nFirst 5 Rows:\n{df.head()}")
print(f"\nData Types:\n{df.dtypes}")
print(f"\nStatistical Summary:\n{df.describe()}")
print(f"\nMissing Values:\n{df.isnull().sum()}")
print(f"\nChurn Distribution:\n{df['Churn'].value_counts()}")

# ════════════════════════════════════════════════════════════════════════════
# 2. DATA PREPROCESSING
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 2: DATA PREPROCESSING")
print("=" * 70)

# 2a. Drop customerID (not a useful feature)
df.drop("customerID", axis=1, inplace=True)
print("\n✔ Dropped 'customerID' column.")

# 2b. Convert TotalCharges to numeric (has hidden whitespace strings)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
missing_total = df["TotalCharges"].isnull().sum()
print(f"✔ Converted 'TotalCharges' to numeric — {missing_total} missing values found.")

# 2c. Fill missing TotalCharges with median
df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)
print("✔ Filled missing TotalCharges with median value.")

# 2d. Encode target variable
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
print("✔ Encoded target variable 'Churn' → {Yes: 1, No: 0}.")

# 2e. Encode all remaining categorical columns using LabelEncoder
label_encoders = {}
categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
print(f"\nCategorical columns to encode ({len(categorical_cols)}):")

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le
    print(f"   • {col:25s} → {len(le.classes_)} classes {list(le.classes_)}")

print(f"\n✔ All categorical variables label-encoded.")
print(f"\nProcessed DataFrame (first 5 rows):\n{df.head()}")

# ════════════════════════════════════════════════════════════════════════════
# 3. FEATURE SCALING & TRAIN-TEST SPLIT
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 3: FEATURE SCALING & TRAIN-TEST SPLIT")
print("=" * 70)

X = df.drop("Churn", axis=1)
y = df["Churn"]

# Scale numerical features
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# Split into training and testing sets (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n✔ Features scaled using StandardScaler.")
print(f"✔ Train set : {X_train.shape[0]} samples")
print(f"✔ Test  set : {X_test.shape[0]} samples")
print(f"✔ Churn ratio (train) : {y_train.mean():.2%}")
print(f"✔ Churn ratio (test)  : {y_test.mean():.2%}")

# ════════════════════════════════════════════════════════════════════════════
# 4. EXPLORATORY DATA ANALYSIS (EDA) – VISUALIZATIONS
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 4: EXPLORATORY DATA ANALYSIS (VISUALIZATIONS)")
print("=" * 70)

# 4a. Churn distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
df["Churn"].value_counts().plot.bar(
    ax=axes[0], color=["#2ecc71", "#e74c3c"], edgecolor="black"
)
axes[0].set_title("Churn Distribution (Count)", fontsize=14, fontweight="bold")
axes[0].set_xticklabels(["No (0)", "Yes (1)"], rotation=0)
axes[0].set_ylabel("Count")

df["Churn"].value_counts().plot.pie(
    ax=axes[1], autopct="%1.1f%%", colors=["#2ecc71", "#e74c3c"],
    labels=["No", "Yes"], startangle=90, explode=[0, 0.05]
)
axes[1].set_title("Churn Distribution (%)", fontsize=14, fontweight="bold")
axes[1].set_ylabel("")
plt.tight_layout()
plt.savefig("churn_distribution.png", dpi=150, bbox_inches="tight")
plt.show()
print("✔ Saved churn_distribution.png")

# 4b. Correlation heatmap
plt.figure(figsize=(14, 10))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, linewidths=0.5, square=True, cbar_kws={"shrink": 0.8})
plt.title("Feature Correlation Heatmap", fontsize=16, fontweight="bold")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()
print("✔ Saved correlation_heatmap.png")

# 4c. Top correlated features with Churn
churn_corr = corr["Churn"].drop("Churn").sort_values(ascending=False)
plt.figure(figsize=(10, 6))
colors = ["#e74c3c" if v > 0 else "#3498db" for v in churn_corr.values]
churn_corr.plot(kind="barh", color=colors, edgecolor="black")
plt.title("Feature Correlation with Churn", fontsize=14, fontweight="bold")
plt.xlabel("Correlation Coefficient")
plt.axvline(x=0, color="black", linewidth=0.8)
plt.tight_layout()
plt.savefig("churn_correlation_bar.png", dpi=150, bbox_inches="tight")
plt.show()
print("✔ Saved churn_correlation_bar.png")

# ════════════════════════════════════════════════════════════════════════════
# 5. MODEL TRAINING & EVALUATION
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 5: MODEL TRAINING & EVALUATION")
print("=" * 70)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Support Vector Machine": SVC(kernel="rbf", probability=True, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
}

results = []

for name, model in models.items():
    print(f"\n{'─' * 50}")
    print(f"Training: {name}")
    print(f"{'─' * 50}")

    # Train
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    results.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1,
        "AUC-ROC": auc,
    })

    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"  AUC-ROC   : {auc:.4f}")
    print(f"\n  Classification Report:\n{classification_report(y_test, y_pred, target_names=['No Churn', 'Churn'])}")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"  Confusion Matrix:\n{cm}\n")

# ════════════════════════════════════════════════════════════════════════════
# 6. RESULTS COMPARISON
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 6: MODEL COMPARISON")
print("=" * 70)

results_df = pd.DataFrame(results).sort_values("AUC-ROC", ascending=False)
results_df.index = range(1, len(results_df) + 1)
print(f"\n{results_df.to_string()}")

best = results_df.iloc[0]
print(f"\n★ Best Model: {best['Model']} (AUC-ROC = {best['AUC-ROC']:.4f})")

# 6a. Bar chart comparison
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1-Score"]
results_df.set_index("Model")[metrics_to_plot].plot(
    kind="bar", ax=axes[0], colormap="viridis", edgecolor="black", width=0.8
)
axes[0].set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
axes[0].set_ylabel("Score")
axes[0].set_ylim(0.4, 1.0)
axes[0].legend(loc="lower right")
axes[0].tick_params(axis="x", rotation=25)

# AUC-ROC bar
results_df.set_index("Model")["AUC-ROC"].plot(
    kind="bar", ax=axes[1], color="#e74c3c", edgecolor="black"
)
axes[1].set_title("AUC-ROC Comparison", fontsize=14, fontweight="bold")
axes[1].set_ylabel("AUC-ROC Score")
axes[1].set_ylim(0.5, 1.0)
axes[1].tick_params(axis="x", rotation=25)

plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("✔ Saved model_comparison.png")

# 6b. ROC Curves for all models
plt.figure(figsize=(10, 8))
for name, model in models.items():
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)
    plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_val:.3f})")

plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier")
plt.xlabel("False Positive Rate", fontsize=12)
plt.ylabel("True Positive Rate", fontsize=12)
plt.title("ROC Curves — All Models", fontsize=14, fontweight="bold")
plt.legend(loc="lower right", fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("roc_curves.png", dpi=150, bbox_inches="tight")
plt.show()
print("✔ Saved roc_curves.png")

# ════════════════════════════════════════════════════════════════════════════
# 7. FEATURE IMPORTANCE ANALYSIS
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 7: FEATURE IMPORTANCE ANALYSIS")
print("=" * 70)

# Using Random Forest feature importance
rf_model = models["Random Forest"]
importances = rf_model.feature_importances_
feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=False)

print("\nTop 10 Features (Random Forest Importance):")
for i, (feat, imp) in enumerate(feat_imp.head(10).items(), 1):
    print(f"  {i:2d}. {feat:25s} → {imp:.4f}")

plt.figure(figsize=(10, 8))
feat_imp.sort_values().plot(kind="barh", color="#3498db", edgecolor="black")
plt.title("Feature Importance (Random Forest)", fontsize=14, fontweight="bold")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()
print("✔ Saved feature_importance.png")

# ════════════════════════════════════════════════════════════════════════════
# 8. CONFUSION MATRIX HEATMAPS
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 8: CONFUSION MATRIX HEATMAPS")
print("=" * 70)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()

for idx, (name, model) in enumerate(models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[idx],
                xticklabels=["No Churn", "Churn"],
                yticklabels=["No Churn", "Churn"])
    axes[idx].set_title(name, fontsize=12, fontweight="bold")
    axes[idx].set_ylabel("Actual")
    axes[idx].set_xlabel("Predicted")

plt.suptitle("Confusion Matrices — All Models", fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.show()
print("✔ Saved confusion_matrices.png")

# ════════════════════════════════════════════════════════════════════════════
# 9. CONCLUSION
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("CONCLUSION")
print("=" * 70)
print(f"""
• Dataset: 7,043 telecom customers with 19 features.
• Best Performing Model: {best['Model']}
  - Accuracy  : {best['Accuracy']:.4f}
  - Precision : {best['Precision']:.4f}
  - Recall    : {best['Recall']:.4f}
  - F1-Score  : {best['F1-Score']:.4f}
  - AUC-ROC   : {best['AUC-ROC']:.4f}

• Top 3 Churn Predictors:
  1. {feat_imp.index[0]}
  2. {feat_imp.index[1]}
  3. {feat_imp.index[2]}

• Key Business Insights:
  - Customers with month-to-month contracts are most likely to churn.
  - Higher tenure customers tend to stay longer.
  - Fiber optic internet customers show higher churn rates.
  - Electronic check payment method correlates with higher churn.

Experiment completed successfully!
""")