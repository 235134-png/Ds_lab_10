import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score
)

df = pd.read_csv("bank.csv", sep=";")
numeric = ["age", "balance"]
categorical = ["job", "housing"]

X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

preprocessor = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
])

model = Pipeline([
    ("prepare", preprocessor),
    ("classifier", KNeighborsClassifier(n_neighbors=3))
])

model.fit(X_train, y_train)
predicted = model.predict(X_test)
probability = model.predict_proba(X_test)[:, 1]

lines = []
lines.append(f"Dataset rows: {len(df)}")
lines.append(f"Train/test rows: {len(X_train)} / {len(X_test)}")
lines.append("KNN (n_neighbors=3)")
lines.append("Confusion matrix:")
lines.append(str(confusion_matrix(y_test, predicted)))
lines.append(f"Precision: {precision_score(y_test, predicted, zero_division=0):.3f}")
lines.append(f"Recall: {recall_score(y_test, predicted, zero_division=0):.3f}")
lines.append(f"F1-score: {f1_score(y_test, predicted, zero_division=0):.3f}")
lines.append(f"ROC-AUC: {roc_auc_score(y_test, probability):.3f}")
lines.append("")
lines.append("False positive (FP): The model predicts that a customer will subscribe (yes),")
lines.append("but the customer actually does not subscribe (no).")
lines.append("False negative (FN): The model predicts that a customer will not subscribe (no),")
lines.append("but the customer actually subscribes (yes).")

print("\n".join(lines))
with open("task1_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
