import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score
)

df = pd.read_csv("bank.csv", sep=";")
numeric = ["balance", "campaign"]
categorical = ["education", "marital"]

X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

def make_preprocessor():
    return ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])

results = []
lines = [f"Dataset rows: {len(df)}", f"Train/test rows: {len(X_train)} / {len(X_test)}"]

for depth in [4, 8]:
    model = Pipeline([
        ("prepare", make_preprocessor()),
        ("classifier", DecisionTreeClassifier(max_depth=depth, random_state=42))
    ])
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    probability = model.predict_proba(X_test)[:, 1]

    precision = precision_score(y_test, predicted, zero_division=0)
    recall = recall_score(y_test, predicted, zero_division=0)
    f1 = f1_score(y_test, predicted, zero_division=0)
    auc = roc_auc_score(y_test, probability)
    results.append((depth, f1, auc))

    lines.extend([
        "",
        f"Decision Tree — max_depth={depth}",
        "Confusion matrix:",
        str(confusion_matrix(y_test, predicted)),
        f"Precision: {precision:.3f}",
        f"Recall: {recall:.3f}",
        f"F1-score: {f1:.3f}",
        f"ROC-AUC: {auc:.3f}"
    ])

lines.extend([
    "",
    "Comparison: depth | F1-score | ROC-AUC",
    *[f"{depth:>5} | {f1:.3f} | {auc:.3f}" for depth, f1, auc in results]
])

best_depth = max(results, key=lambda item: item[1])[0]
lines.append(f"Depth {best_depth} has the better test F1-score.")

print("\n".join(lines))
with open("task2_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
