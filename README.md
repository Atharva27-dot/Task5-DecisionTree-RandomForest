# Task 5 – Decision Tree & Random Forest Classification

This repository contains the complete implementation and analysis for **Task 5**, which involves building, evaluating, and comparing **Decision Tree** and **Random Forest** models on a classification dataset.

All required outputs are generated as **separate text files** inside the `results/` folder, as per task instructions.

---

## 🔹 1. Objective

The goal of this task is to:

- Train a **Decision Tree classifier**
- Visualize the tree (textual results saved)
- Analyze **overfitting** by varying `max_depth`
- Train and compare against a **Random Forest**
- Compare both models using:
  - Train/Test accuracy  
  - Feature importance  
  - Cross-validation performance  

---

## 🔹 2. Files in This Repository

```
Task5-DecisionTree-RandomForest/
│
├── heart.csv                               # Dataset
├── task5_decision_tree_random_forest.py    # Main Python script
│
└── results/                                 # All required textual outputs
    ├── baseline_decision_tree.txt
    ├── depth_analysis.txt
    ├── random_forest_results.txt
    ├── feature_importance_dt.txt
    ├── feature_importance_rf.txt
    └── cross_validation.txt
```

---

## 🔹 3. How to Run the Script

1. Install required libraries:
   ```bash
   pip install pandas numpy scikit-learn
   ```
2. Ensure `heart.csv` is in the same folder.
3. Run the script:
   ```bash
   python task5_decision_tree_random_forest.py
   ```
4. All output text files will be generated in:

```
/results
```

---

## 🔹 4. Summary of Results

### ✅ A. Baseline Decision Tree
Stored in: `results/baseline_decision_tree.txt`

Includes:
- Training accuracy  
- Testing accuracy  
- Classification report  

---

### ✅ B. Overfitting Analysis (Depth Tuning)
Stored in: `results/depth_analysis.txt`

The script trains trees with depths:

```
None, 3, 5, 7, 10
```

For each depth, both **train** and **test** accuracy are recorded.

The best depth is automatically selected based on **highest test accuracy**.

---

### ✅ C. Random Forest Performance
Stored in: `results/random_forest_results.txt`

Includes:
- Train accuracy  
- Test accuracy  
- Full classification report  

---

### ✅ D. Feature Importance

Stored in:
- `feature_importance_dt.txt` (Decision Tree)
- `feature_importance_rf.txt` (Random Forest)

Lists features in descending importance.

---

### ✅ E. Cross-Validation Comparison
Stored in: `results/cross_validation.txt`

5-fold cross-validation scores:
- Mean accuracy  
- Standard deviation  

---

## 🔹 5. Observations

- **Decision Trees** tend to overfit, especially with no depth limit.  
- **Random Forest** performs better and is more stable.  
- Feature importances highlight key predictors.  
- Cross-validation confirms better generalization with Random Forest.

---

## 🔹 6. Final Notes

This repository fulfills all requirements:

✔ Code  
✔ Dataset  
✔ Decision Tree  
✔ Overfitting analysis  
✔ Random Forest  
✔ Feature importance  
✔ Cross-validation  
✔ Separate text outputs  

