import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# =============================
# Create results directory
# =============================
os.makedirs("results", exist_ok=True)

# =============================
# LOAD DATASET
# =============================
DATA_PATH = "heart.csv"    # change if needed
TARGET_COL = "target"       # change if your column name is different

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL]
feature_names = X.columns.tolist()

# =============================
# TRAIN / TEST SPLIT
# =============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =============================
# 1. BASELINE DECISION TREE
# =============================
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

y_train_pred = dt.predict(X_train)
y_test_pred = dt.predict(X_test)

with open("results/baseline_decision_tree.txt", "w") as f:
    f.write("=== BASELINE DECISION TREE ===\n")
    f.write(f"Train Accuracy: {accuracy_score(y_train, y_train_pred):.4f}\n")
    f.write(f"Test Accuracy:  {accuracy_score(y_test, y_test_pred):.4f}\n\n")
    f.write("Classification Report (Test):\n")
    f.write(classification_report(y_test, y_test_pred))

# =============================
# 2. DEPTH ANALYSIS
# =============================
depth_values = [None, 3, 5, 7, 10]
depth_results = []

with open("results/depth_analysis.txt", "w") as f:
    f.write("=== DECISION TREE DEPTH ANALYSIS ===\n")
    for d in depth_values:
        model = DecisionTreeClassifier(max_depth=d, random_state=42)
        model.fit(X_train, y_train)

        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)

        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)

        depth_results.append((d, train_acc, test_acc))

        f.write(f"max_depth={d} -> Train Acc={train_acc:.4f}, Test Acc={test_acc:.4f}\n")

# Best depth based on test accuracy
best_depth = max(depth_results, key=lambda x: x[2])[0]

# =============================
# 3. RANDOM FOREST
# =============================
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

y_train_rf = rf.predict(X_train)
y_test_rf = rf.predict(X_test)

with open("results/random_forest_results.txt", "w") as f:
    f.write("=== RANDOM FOREST ===\n")
    f.write(f"Train Accuracy: {accuracy_score(y_train, y_train_rf):.4f}\n")
    f.write(f"Test Accuracy:  {accuracy_score(y_test, y_test_rf):.4f}\n\n")
    f.write("Classification Report (Test):\n")
    f.write(classification_report(y_test, y_test_rf))

# =============================
# 4. FEATURE IMPORTANCE (DT)
# =============================
dt_best = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
dt_best.fit(X_train, y_train)

dt_importances = dt_best.feature_importances_
sorted_idx_dt = np.argsort(dt_importances)[::-1]

with open("results/feature_importance_dt.txt", "w") as f:
    f.write("=== FEATURE IMPORTANCE (Decision Tree) ===\n")
    for idx in sorted_idx_dt:
        f.write(f"{feature_names[idx]}: {dt_importances[idx]:.4f}\n")

# =============================
# 5. FEATURE IMPORTANCE (RF)
# =============================
rf_importances = rf.feature_importances_
sorted_idx_rf = np.argsort(rf_importances)[::-1]

with open("results/feature_importance_rf.txt", "w") as f:
    f.write("=== FEATURE IMPORTANCE (Random Forest) ===\n")
    for idx in sorted_idx_rf:
        f.write(f"{feature_names[idx]}: {rf_importances[idx]:.4f}\n")

# =============================
# 6. CROSS VALIDATION
# =============================
cv_dt = cross_val_score(dt_best, X, y, cv=5, scoring="accuracy")
cv_rf = cross_val_score(rf, X, y, cv=5, scoring="accuracy")

with open("results/cross_validation.txt", "w") as f:
    f.write("=== CROSS VALIDATION RESULTS ===\n")
    f.write(f"Decision Tree (max_depth={best_depth}) -> Mean={cv_dt.mean():.4f}, Std={cv_dt.std():.4f}\n")
    f.write(f"Random Forest -> Mean={cv_rf.mean():.4f}, Std={cv_rf.std():.4f}\n")

print("All result files created in /results folder!")
