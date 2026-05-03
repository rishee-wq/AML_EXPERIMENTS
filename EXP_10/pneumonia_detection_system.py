import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import SVC
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, recall_score
from imblearn.over_sampling import SMOTE

# --- CONFIGURATION ---
BASE_PATH = 'dataset/'
PLOTS_DIR = 'plots/'
os.makedirs(PLOTS_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")

def get_label(filename):
    return 0 if 'NORMAL' in str(filename).upper() else 1

def run_pneumonia_diagnosis_system():
    print("--- Initializing Pneumonia Detection System ---")
    
    # 1. DATA LOADING
    print("\n[1/5] Loading and labeling data...")
    train_df = pd.read_csv(os.path.join(BASE_PATH, 'train_features.csv'))
    test_df = pd.read_csv(os.path.join(BASE_PATH, 'test_features.csv'))
    
    train_df['label'] = train_df['image'].apply(get_label)
    test_df['label'] = test_df['image'].apply(get_label)
    
    features = [c for c in train_df.columns if c not in ['image', 'label']]
    X_train, y_train = train_df[features], train_df['label']
    X_test, y_test = test_df[features], test_df['label']
    
    # 2. PREPROCESSING
    print("[2/5] Preprocessing (Scaling & SMOTE)...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Handle Class Imbalance
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train_scaled, y_train)
    
    # 3. DIMENSIONALITY REDUCTION (PCA)
    print("[3/6] Performing Dimensionality Reduction (PCA)...")
    from sklearn.decomposition import PCA
    pca = PCA(n_components=0.95) # Keep 95% of variance
    X_train_pca = pca.fit_transform(X_res)
    X_test_pca = pca.transform(X_test_scaled)
    print(f"PCA reduced features from {len(features)} to {X_train_pca.shape[1]}")

    # 4. FEATURE SELECTION (Refined)
    print("[4/6] Selecting top discriminative features...")
    selector = SelectKBest(mutual_info_classif, k=20)
    X_train_sel = selector.fit_transform(X_res, y_res)
    X_test_sel = selector.transform(X_test_scaled)
    selected_feat_names = [features[i] for i in selector.get_support(indices=True)]
    
    # 5. MODEL TRAINING & COMPARISON
    print("[5/6] Training Logistic Regression Model...")
    from sklearn.linear_model import LogisticRegression
    # Logistic Regression with L2 regularization and balanced class weights
    model = LogisticRegression(C=10, solver='liblinear', max_iter=1000, 
                               random_state=42, class_weight='balanced')
    model.fit(X_train_sel, y_res)
    
    # 6. EVALUATION
    print("[6/6] Generating Comprehensive Report...")
    y_pred = model.predict(X_test_sel)
    y_prob = model.predict_proba(X_test_sel)[:, 1]
    
    # Metrics
    print("\n" + "="*40)
    print("      DIAGNOSIS SYSTEM PERFORMANCE      ")
    print("="*40)
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Pneumonia']))
    
    # Feature Group Analysis
    print("\nTop 10 Selected Features (Ranked by MI):")
    mi_scores = selector.scores_[selector.get_support()]
    top_indices = np.argsort(mi_scores)[::-1][:10]
    for i in top_indices:
        print(f"- {selected_feat_names[i]}")

    # --- PLOTTING ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Confusion Matrix Plot
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='RdPu', 
                xticklabels=['Normal', 'Pneumonia'], yticklabels=['Normal', 'Pneumonia'], ax=axes[0])
    axes[0].set_title('Confusion Matrix: Clinical Prediction')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')
    
    # ROC Curve Plot
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    axes[1].plot(fpr, tpr, color='crimson', lw=2, label=f'ROC-AUC: {auc(fpr, tpr):.2f}')
    axes[1].plot([0,1],[0,1], 'k--', alpha=0.5)
    axes[1].set_title('ROC Curve: Model Discrimination')
    axes[1].legend(loc='lower right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'final_diagnostic_report.png'))
    
    # PCA Visualization (In 2D)
    plt.figure(figsize=(10, 7))
    plt.scatter(X_train_pca[:, 0], X_train_pca[:, 1], c=y_res, cmap='coolwarm', alpha=0.6)
    plt.title('2D PCA Projection of Numerical Radiomics Features')
    plt.xlabel('PC 1')
    plt.ylabel('PC 2')
    plt.colorbar(label='Class (0:Normal, 1:Pneumonia)')
    plt.savefig(os.path.join(PLOTS_DIR, 'pca_projection.png'))

    # SAVING ASSETS
    joblib.dump(model, 'pneumonia_model_final.pkl')
    joblib.dump(selector, 'final_selector.pkl')
    joblib.dump(scaler, 'final_scaler.pkl')
    
    print("\n" + "="*40)
    print("ANALYSIS COMPLETE")
    print(f"- Diagnostic Report: {os.path.join(PLOTS_DIR, 'final_diagnostic_report.png')}")
    print(f"- PCA Projection: {os.path.join(PLOTS_DIR, 'pca_projection.png')}")
    print("- Final Model: pneumonia_model_final.pkl")
    print("="*40)

if __name__ == "__main__":
    run_pneumonia_diagnosis_system()

from sklearn.metrics import accuracy_score
if __name__ == "__main__":
    run_pneumonia_diagnosis_system()
