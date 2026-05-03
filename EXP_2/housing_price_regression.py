import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    data_path = project_dir / "dataset" / "data.csv"
    output_path = project_dir / "dataset" / "output.csv"
    viz_dir = project_dir / "dataset" / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)

    if "price" not in df.columns:
        raise ValueError("Target column 'price' not found in dataset.")

    # Parse date to extract periodic information.
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["sale_year"] = df["date"].dt.year
        df["sale_month"] = df["date"].dt.month

    target = "price"

    numeric_features = [
        "bedrooms",
        "bathrooms",
        "sqft_living",
        "sqft_lot",
        "floors",
        "waterfront",
        "view",
        "condition",
        "sqft_above",
        "sqft_basement",
        "yr_built",
        "yr_renovated",
        "sale_year",
        "sale_month",
    ]

    categorical_features = ["city", "statezip", "country"]

    available_numeric = [c for c in numeric_features if c in df.columns]
    available_categorical = [c for c in categorical_features if c in df.columns]

    selected_features = available_numeric + available_categorical
    if not selected_features:
        raise ValueError("No usable feature columns found in dataset.")

    X = df[selected_features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, available_numeric),
            ("cat", categorical_pipeline, available_categorical),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("Model Performance on Test Set")
    print(f"MAE : {mae:,.2f}")
    print(f"RMSE: {rmse:,.2f}")
    print(f"R2  : {r2:.4f}")

    prediction_df = X_test.copy()
    prediction_df["actual_price"] = y_test.values
    prediction_df["predicted_price"] = y_pred
    prediction_df["residual"] = prediction_df["actual_price"] - prediction_df["predicted_price"]
    prediction_df.to_csv(output_path, index=False)

    # Visualization 1: Actual vs Predicted
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.6)
    line_min = min(y_test.min(), y_pred.min())
    line_max = max(y_test.max(), y_pred.max())
    plt.plot([line_min, line_max], [line_min, line_max], color="red", linestyle="--")
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title("Actual vs Predicted House Prices")
    plt.tight_layout()
    plt.savefig(viz_dir / "actual_vs_predicted.png", dpi=300)
    plt.close()

    # Visualization 2: Residual distribution
    plt.figure(figsize=(8, 6))
    sns.histplot(prediction_df["residual"], kde=True, bins=40)
    plt.axvline(0, color="red", linestyle="--")
    plt.xlabel("Residual (Actual - Predicted)")
    plt.title("Residual Distribution")
    plt.tight_layout()
    plt.savefig(viz_dir / "residual_distribution.png", dpi=300)
    plt.close()

    # Visualization 3: Top feature importances
    transformed_feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_
    fi = pd.DataFrame({"feature": transformed_feature_names, "importance": importances})
    fi = fi.sort_values("importance", ascending=False).head(15)

    plt.figure(figsize=(10, 7))
    sns.barplot(data=fi, y="feature", x="importance")
    plt.title("Top 15 Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(viz_dir / "feature_importance_top15.png", dpi=300)
    plt.close()

    # Visualization 4: Correlation heatmap for numeric features
    corr_cols = [c for c in available_numeric if c in df.columns] + [target]
    corr = df[corr_cols].corr(numeric_only=True)
    plt.figure(figsize=(12, 8))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap (Numeric Features)")
    plt.tight_layout()
    plt.savefig(viz_dir / "correlation_heatmap.png", dpi=300)
    plt.close()

    print(f"\nPredictions saved to: {output_path}")
    print(f"Visualizations saved in: {viz_dir}")


if __name__ == "__main__":
    main()
