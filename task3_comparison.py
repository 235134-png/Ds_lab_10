import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score
)

df = pd.read_csv("bank.csv", sep=";")
numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]

X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# First separate the final 20% test set.
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Split the remaining 80% into 60% train and 20% validation.
# 25% of 80% = 20% of the full dataset.
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25,
    random_state=42, stratify=y_train_val
)

def make_pipeline(classifier):
    preprocessing = ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])
    return Pipeline([
        ("prepare", preprocessing),
        ("classifier", classifier)
    ])

candidates = []
for k in [3, 5, 9]:
    candidates.append((f"KNN (n_neighbors={k})",
                       make_pipeline(KNeighborsClassifier(n_neighbors=k))))
for depth in [3, 5, 8]:
    candidates.append((f"Decision Tree (max_depth={depth})",
                       make_pipeline(DecisionTreeClassifier(
                           max_depth=depth, random_state=42
                       ))))

validation_results = []
lines = [
    f"Dataset rows: {len(df)}",
    f"Train/validation/test rows: {len(X_train)} / {len(X_val)} / {len(X_test)}",
    "",
    "Validation results (six candidates):"
]

for name, candidate in candidates:
    candidate.fit(X_train, y_train)
    val_predicted = candidate.predict(X_val)
    val_f1 = f1_score(y_val, val_predicted, zero_division=0)
    validation_results.append((val_f1, name, candidate))
    lines.append(f"{name}: validation F1-score = {val_f1:.3f}")

best_f1, best_name, best_model = max(validation_results, key=lambda item: item[0])
lines.extend([
    "",
    f"Selected classifier: {best_name}",
    f"Selected validation F1-score: {best_f1:.3f}"
])

# Evaluate the selected model on the test set that was not used for selection.
test_predicted = best_model.predict(X_test)
test_probability = best_model.predict_proba(X_test)[:, 1]

precision = precision_score(y_test, test_predicted, zero_division=0)
recall = recall_score(y_test, test_predicted, zero_division=0)
f1 = f1_score(y_test, test_predicted, zero_division=0)
auc = roc_auc_score(y_test, test_probability)

lines.extend([
    "",
    "Final test results:",
    "Confusion matrix:",
    str(confusion_matrix(y_test, test_predicted)),
    f"Precision: {precision:.3f}",
    f"Recall: {recall:.3f}",
    f"F1-score: {f1:.3f}",
    f"ROC-AUC: {auc:.3f}",
    "",
    "Conclusion:",
    f"The selected model has a test recall of {recall:.3f}. Recall measures the proportion",
    "of actual subscribers correctly identified by the model. A false negative is an actual",
    "subscriber predicted as 'no'; higher recall generally means fewer actual subscribers",
    "are missed, so recall is important for this bank subscription problem."
])

print("\n".join(lines))
with open("task3_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
