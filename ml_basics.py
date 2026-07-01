import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error,
    r2_score,
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ================================
# DATA LOAD
# ================================

df = pd.read_csv("data/processed/students_clean.csv")

print("="*50)
print("   DATA LOADED")
print("="*50)
print(f"Total Students : {len(df)}")


# ================================
# LINEAR REGRESSION
# ================================

print("\n" + "="*50)
print("   LINEAR REGRESSION — MARKS PREDICT")
print("="*50)

X_lin = df[["math", "english", "science", "urdu", "attendance"]]
y_lin = df["average"]

X_train, X_test, y_train, y_test = train_test_split(
    X_lin, y_lin,
    test_size=0.2,
    random_state=42
)

lin_model = LinearRegression()
lin_model.fit(X_train, y_train)

y_pred_lin = lin_model.predict(X_test)

mse = mean_squared_error(y_test, y_pred_lin)
r2  = r2_score(y_test, y_pred_lin)

print(f"\nSlopes        : {lin_model.coef_}")
print(f"Intercept     : {lin_model.intercept_:.4f}")
print(f"MSE           : {mse:.4f}")
print(f"R2 Score      : {r2:.4f}")

if r2 >= 0.8:
    print("Model         : Excellent ✅")
elif r2 >= 0.6:
    print("Model         : Good ✅")
elif r2 >= 0.4:
    print("Model         : Average ⚠️")
else:
    print("Model         : Weak ❌")

print("\n--- Predictions ---")
test_students_lin = [
    {"math": 85, "english": 80, "science": 78, "urdu": 82, "attendance": 90},
    {"math": 50, "english": 55, "science": 48, "urdu": 52, "attendance": 65},
    {"math": 70, "english": 72, "science": 68, "urdu": 75, "attendance": 80},
]

for student in test_students_lin:
    input_df = pd.DataFrame([student])
    pred     = lin_model.predict(input_df)[0]
    print(f"  Average → Predicted: {pred:.1f}")

# Linear Regression Graph
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred_lin, color="blue", alpha=0.4, s=20, label="Predicted vs Actual")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="red", linewidth=2, label="Perfect Line")
plt.title("Actual vs Predicted Marks — Linear Regression", fontsize=14)
plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("reports/figures/linear_regression.png", dpi=150)
plt.close()
print("\nGraph saved → linear_regression.png")


# ================================
# LOGISTIC REGRESSION
# ================================

print("\n" + "="*50)
print("   LOGISTIC REGRESSION — PASS/FAIL PREDICT")
print("="*50)

X_log = df[["math", "english", "science", "urdu", "attendance"]]
y_log = df["status"]

print(f"\nPass count : {(y_log == 'Pass').sum()}")
print(f"Fail count : {(y_log == 'Fail').sum()}")

X_train, X_test, y_train, y_test = train_test_split(
    X_log, y_log,
    test_size=0.2,
    random_state=42,
    stratify=y_log
)

log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)

y_pred_log = log_model.predict(X_test)
y_prob     = log_model.predict_proba(X_test)

accuracy = accuracy_score(y_test, y_pred_log)

print(f"\nAccuracy : {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_log))

cm = confusion_matrix(y_test, y_pred_log, labels=["Pass", "Fail"])
print("Confusion Matrix:")
print(f"                  Predicted Pass  Predicted Fail")
print(f"  Actual Pass  :       {cm[0][0]:4}              {cm[0][1]:4}")
print(f"  Actual Fail  :       {cm[1][0]:4}              {cm[1][1]:4}")

print("\n--- Predictions ---")
test_students_log = [
    {"math": 85, "english": 80, "science": 78, "urdu": 82, "attendance": 90},
    {"math": 25, "english": 30, "science": 28, "urdu": 22, "attendance": 40},
    {"math": 45, "english": 50, "science": 42, "urdu": 48, "attendance": 60},
]

for i, student in enumerate(test_students_log, 1):
    input_df    = pd.DataFrame([student])
    prediction  = log_model.predict(input_df)[0]
    probability = log_model.predict_proba(input_df)[0]
    classes     = log_model.classes_
    avg         = sum([student["math"], student["english"],
                       student["science"], student["urdu"]]) / 4

    print(f"\nStudent {i}:")
    print(f"  Average    : {avg:.1f}")
    print(f"  Prediction : {prediction}")
    for cls, prob in zip(classes, probability):
        print(f"  {cls:5} probability : {prob*100:.1f}%")

# Logistic Regression Graph
pass_probs = y_prob[:, list(log_model.classes_).index("Pass")]

plt.figure(figsize=(10, 6))
plt.hist(pass_probs, bins=30, color="#2E86AB", edgecolor="white", alpha=0.8)
plt.axvline(x=0.5, color="red", linestyle="--", linewidth=2, label="Decision Boundary (0.5)")
plt.title("Pass Probability Distribution", fontsize=14, fontweight="bold")
plt.xlabel("Probability of Passing")
plt.ylabel("Number of Students")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("reports/figures/logistic_regression.png", dpi=150)
plt.close()
print("\nGraph saved → logistic_regression.png")

print("\n" + "="*50)
print("   ML BASICS COMPLETE ✅")
print("="*50)

from sklearn.tree import DecisionTreeClassifier
from sklearn import tree

print("\n" + "="*50)
print("   DECISION TREE")
print("="*50)

X_tree = df[["math", "english", "science", "urdu", "attendance"]]
y_tree = df["status"]

X_train, X_test, y_train, y_test = train_test_split(
    X_tree, y_tree,
    test_size=0.2,
    random_state=42,
    stratify=y_tree
)

# ================================
# MODEL — max_depth zaroori hai
# ================================

tree_model = DecisionTreeClassifier(
    max_depth    = 4,    # Zyada sawaal nahi — 4 tak
    random_state = 42
)

tree_model.fit(X_train, y_train)

y_pred_tree = tree_model.predict(X_test)
accuracy    = accuracy_score(y_test, y_pred_tree)

print(f"\nAccuracy     : {accuracy * 100:.2f}%")
print(f"Tree Depth   : {tree_model.get_depth()}")
print(f"Total Leaves : {tree_model.get_n_leaves()}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_tree))

# ================================
# FEATURE IMPORTANCE
# ================================

print("Feature Importance:")
importance = pd.Series(
    tree_model.feature_importances_,
    index=X_tree.columns
).sort_values(ascending=False)

for feature, imp in importance.items():
    bar = "█" * int(imp * 40)
    print(f"  {feature:<12} {imp:.4f}  {bar}")

# ================================
# GRAPH — Tree Visualize karo
# ================================

plt.figure(figsize=(20, 8))
tree.plot_tree(
    tree_model,
    feature_names = X_tree.columns.tolist(),
    class_names   = tree_model.classes_.tolist(),
    filled        = True,
    rounded       = True,
    fontsize      = 10
)
plt.title("Decision Tree — Pass/Fail", fontsize=16, fontweight="bold")
plt.tight_layout()
plt.savefig("reports/figures/decision_tree.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nGraph saved → decision_tree.png")

# ================================
# OVERFITTING DEMO
# ================================

print("\n--- Overfitting Demo ---")
print("max_depth | Train Acc | Test Acc")
print("-" * 35)

for depth in [1, 2, 3, 4, 5, 10, None]:
    t = DecisionTreeClassifier(max_depth=depth, random_state=42)
    t.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, t.predict(X_train))
    test_acc  = accuracy_score(y_test,  t.predict(X_test))

    depth_str = str(depth) if depth else "None"
    print(f"  {depth_str:<8}  {train_acc*100:.1f}%      {test_acc*100:.1f}%")