import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

def run_qa_model(df):
    """
    Executes feature engineering and trains the LightGBM anomaly detection model.
    """
    print("[Model] 1. Executing Physics-Informed Feature Engineering...")

    # Core physical features: Water flow resistance and anomaly risk index
    df['Water_Flow_Resistance'] = df['Elevation_m'] * np.log1p(df['Dist_to_River_m'])
    df['Anomaly_Risk_Index'] = df['Model_Flood_Depth_m'] / (df['Water_Flow_Resistance'] + 1)

    features = ['Elevation_m', 'Dist_to_River_m', 'Model_Flood_Depth_m',
                'Water_Flow_Resistance', 'Anomaly_Risk_Index']

    X = df[features]
    y = df['Is_Artifact']

    print("[Model] 2. Splitting data into train and test sets (Stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print("[Model] 3. Training LightGBM Automated QA Classifier...")
    # Utilizing class_weight='balanced' for highly imbalanced anomaly data
    clf = LGBMClassifier(class_weight='balanced', random_state=42, n_estimators=100)
    clf.fit(X_train, y_train)

    # Model Evaluation
    y_pred = clf.predict(X_test)
    print("\n" + "="*50)
    print(" Flood Map QA Automation Report (Test Set)")
    print("="*50)
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Artifact (Anomaly)']))

    # ========================================================
    # NEW: Feature Importance Extraction & Visualization
    # ========================================================
    print("\n[Model] 4. Extracting Feature Importance...")

    # 1. Print Importance Table to Terminal
    importance_df = pd.DataFrame({
        'Feature': features,
        'Importance (Splits)': clf.feature_importances_
    }).sort_values(by='Importance (Splits)', ascending=False)

    print("\n--- Feature Importance Ranking ---")
    print(importance_df.to_string(index=False))
    print("----------------------------------\n")

    # Merge predictions back to the test set for spatial visualization
    df_results = df.loc[X_test.index].copy()
    df_results['Predicted_Anomaly'] = y_pred

    return clf, df_results
