"""
==============================================================================
  IRIS FLOWER CLASSIFICATION USING MACHINE LEARNING
==============================================================================
  Aim : Classify iris flowers into species based on morphological features.
  Dataset : Iris.csv (150 samples, 4 features, 3 classes)
  Models  : Logistic Regression, K-Nearest Neighbors, Decision Tree,
            Random Forest, Support Vector Machine, Naive Bayes
==============================================================================
"""

# ── 1. IMPORT LIBRARIES ─────────────────────────────────────────────────────
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

import warnings
warnings.filterwarnings("ignore")

# Configure Matplotlib / Seaborn
plt.rcParams.update({
    "figure.dpi": 120,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "font.size": 10,
})
sns.set_style("whitegrid")

# Paths
DATASET_PATH = os.path.join(os.path.dirname(__file__), "dataset", "Iris.csv")
OUTPUT_DIR   = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("   IRIS FLOWER CLASSIFICATION USING MACHINE LEARNING")
print("=" * 70)


# ── 2. LOAD & EXPLORE THE DATASET ───────────────────────────────────────────
print("\n── 2. LOADING & EXPLORING THE DATASET ─────────────────────────────\n")

df = pd.read_csv(DATASET_PATH)

# Drop 'Id' column as it is not a feature
df.drop("Id", axis=1, inplace=True)

print("First 5 rows of the dataset:")
print(df.head(), "\n")

print(f"Shape of dataset : {df.shape}  ({df.shape[0]} samples, {df.shape[1]} columns)")
print(f"\nColumn names     : {list(df.columns)}")
print(f"\nData types:\n{df.dtypes}\n")

print("Statistical Summary:")
print(df.describe(), "\n")

print("Class distribution:")
print(df["Species"].value_counts(), "\n")

print("Missing values per column:")
print(df.isnull().sum(), "\n")

print("Duplicate rows:", df.duplicated().sum())


# ── 3. EXPLORATORY DATA ANALYSIS (EDA) ──────────────────────────────────────
print("\n── 3. EXPLORATORY DATA ANALYSIS ────────────────────────────────────\n")

feature_cols = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]

# 3a. Histograms for each feature
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for ax, col in zip(axes.ravel(), feature_cols):
    for species in df["Species"].unique():
        subset = df[df["Species"] == species]
        ax.hist(subset[col], alpha=0.6, label=species, bins=15, edgecolor="black")
    ax.set_title(f"Distribution of {col}")
    ax.set_xlabel(col)
    ax.set_ylabel("Frequency")
    ax.legend(fontsize=8)
fig.suptitle("Feature Distributions by Species", fontsize=15, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "01_feature_histograms.png"), bbox_inches="tight")
plt.show()
print("  ✓ Saved  01_feature_histograms.png")

# 3b. Box‑plots
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for ax, col in zip(axes.ravel(), feature_cols):
    sns.boxplot(x="Species", y=col, data=df, ax=ax, palette="Set2")
    ax.set_title(f"Boxplot of {col}")
plt.suptitle("Feature Boxplots by Species", fontsize=15, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "02_feature_boxplots.png"), bbox_inches="tight")
plt.show()
print("  ✓ Saved  02_feature_boxplots.png")

# 3c. Pair‑plot
pair = sns.pairplot(df, hue="Species", palette="Set1", diag_kind="kde",
                    plot_kws={"alpha": 0.7, "s": 40})
pair.figure.suptitle("Pair Plot of Iris Features", y=1.02, fontsize=15)
plt.savefig(os.path.join(OUTPUT_DIR, "03_pairplot.png"), bbox_inches="tight")
plt.show()
print("  ✓ Saved  03_pairplot.png")

# 3d. Correlation Heatmap
plt.figure(figsize=(8, 6))
corr = df[feature_cols].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f",
            linewidths=0.5, square=True)
plt.title("Correlation Heatmap of Features")
plt.savefig(os.path.join(OUTPUT_DIR, "04_correlation_heatmap.png"), bbox_inches="tight")
plt.show()
print("  ✓ Saved  04_correlation_heatmap.png")

# 3e. Violin plots
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for ax, col in zip(axes.ravel(), feature_cols):
    sns.violinplot(x="Species", y=col, data=df, ax=ax, palette="muted", inner="quart")
    ax.set_title(f"Violin Plot of {col}")
plt.suptitle("Feature Violin Plots by Species", fontsize=15, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "05_violin_plots.png"), bbox_inches="tight")
plt.show()
print("  ✓ Saved  05_violin_plots.png")


# ── 4. DATA PREPROCESSING ───────────────────────────────────────────────────
print("\n── 4. DATA PREPROCESSING ──────────────────────────────────────────\n")

# Encode target labels
le = LabelEncoder()
df["Species_Encoded"] = le.fit_transform(df["Species"])
print("Label Encoding Mapping:")
for cls, idx in zip(le.classes_, range(len(le.classes_))):
    print(f"   {cls}  →  {idx}")

# Separate features (X) and target (y)
X = df[feature_cols].values
y = df["Species_Encoded"].values

# Train-Test Split (80 : 20, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTraining set size : {X_train.shape[0]}")
print(f"Testing  set size : {X_test.shape[0]}")

# Feature Scaling (StandardScaler)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
print("\nFeature scaling applied (StandardScaler).")


# ── 5. MODEL TRAINING & EVALUATION ──────────────────────────────────────────
print("\n── 5. MODEL TRAINING & EVALUATION ─────────────────────────────────\n")

# Define models
models = {
    "Logistic Regression"  : LogisticRegression(max_iter=200, random_state=42),
    "K-Nearest Neighbors"  : KNeighborsClassifier(n_neighbors=5),
    "Decision Tree"        : DecisionTreeClassifier(random_state=42),
    "Random Forest"        : RandomForestClassifier(n_estimators=100, random_state=42),
    "Support Vector Machine": SVC(kernel="rbf", random_state=42),
    "Naive Bayes"          : GaussianNB(),
}

results = []  # Collect accuracy for comparison

fig_cm, axes_cm = plt.subplots(2, 3, figsize=(18, 10))
axes_cm = axes_cm.ravel()

for idx, (name, model) in enumerate(models.items()):
    print(f"{'─' * 60}")
    print(f"  Model: {name}")
    print(f"{'─' * 60}")

    # Train
    model.fit(X_train_scaled, y_train)

    # Predict
    y_pred = model.predict(X_test_scaled)

    # Accuracy
    acc = accuracy_score(y_test, y_pred)
    results.append({"Model": name, "Accuracy (%)": round(acc * 100, 2)})
    print(f"  Accuracy : {acc * 100:.2f}%\n")

    # Classification Report
    print("  Classification Report:")
    report = classification_report(y_test, y_pred,
                                   target_names=le.classes_, zero_division=0)
    print(report)

    # Confusion Matrix subplot
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=le.classes_)
    disp.plot(ax=axes_cm[idx], cmap="Blues", colorbar=False)
    axes_cm[idx].set_title(f"{name}\nAccuracy: {acc*100:.2f}%", fontsize=11)

fig_cm.suptitle("Confusion Matrices – All Models", fontsize=16, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "06_confusion_matrices.png"), bbox_inches="tight")
plt.show()
print("  ✓ Saved  06_confusion_matrices.png")


# ── 6. MODEL COMPARISON ─────────────────────────────────────────────────────
print("\n── 6. MODEL COMPARISON ────────────────────────────────────────────\n")

results_df = pd.DataFrame(results).sort_values("Accuracy (%)", ascending=False)
results_df.index = range(1, len(results_df) + 1)
results_df.index.name = "Rank"
print(results_df.to_string())

# Bar chart
plt.figure(figsize=(10, 6))
colors = sns.color_palette("viridis", n_colors=len(results_df))
bars = plt.barh(results_df["Model"], results_df["Accuracy (%)"],
                color=colors, edgecolor="black")
plt.xlabel("Accuracy (%)")
plt.title("Model Accuracy Comparison")
plt.xlim(0, 105)
for bar, acc in zip(bars, results_df["Accuracy (%)"]):
    plt.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
             f"{acc}%", va="center", fontsize=10, fontweight="bold")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "07_model_comparison.png"), bbox_inches="tight")
plt.show()
print("  ✓ Saved  07_model_comparison.png")

# Final best model
best = results_df.iloc[0]
print(f"\n★ Best Model: {best['Model']}  ({best['Accuracy (%)']}% accuracy)")

print("\n" + "=" * 70)
print("   EXPERIMENT COMPLETE")
print("=" * 70)
