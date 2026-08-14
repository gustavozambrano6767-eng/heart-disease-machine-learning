import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
os.makedirs("results", exist_ok=True)

print("=" * 60)
print("CLASIFICACIÓN DE ENFERMEDADES CARDÍACAS")
print("=" * 60)

heart_disease = fetch_ucirepo(id=45)
X = heart_disease.data.features.copy()
y = heart_disease.data.targets.copy()

X = X.replace("?", np.nan).apply(pd.to_numeric, errors="coerce")
y = y.iloc[:, 0].apply(lambda value: 0 if value == 0 else 1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
    "MLP Neural Network": MLPClassifier(hidden_layer_sizes=(30,), max_iter=1000, random_state=RANDOM_STATE)
}

results = []
predictions = {}

for name, model in models.items():
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model)
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    predictions[name] = y_pred

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, zero_division=0)
    })

results_df = pd.DataFrame(results).sort_values("Accuracy", ascending=False)
results_df.to_csv("results/model_comparison.csv", index=False)

plt.figure(figsize=(10, 6))
plt.bar(results_df["Model"], results_df["Accuracy"])
plt.title("Comparación de Accuracy entre modelos")
plt.xlabel("Modelo")
plt.ylabel("Accuracy")
plt.xticks(rotation=30)
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("results/model_comparison.png", dpi=300)
plt.close()

best_model_name = results_df.iloc[0]["Model"]
best_predictions = predictions[best_model_name]
cm = confusion_matrix(y_test, best_predictions)

plt.figure(figsize=(6, 5))
plt.imshow(cm)
plt.title(f"Matriz de Confusión - {best_model_name}")
plt.xlabel("Predicción")
plt.ylabel("Valor real")
plt.xticks([0, 1], ["Sin enfermedad", "Con enfermedad"])
plt.yticks([0, 1], ["Sin enfermedad", "Con enfermedad"])
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.tight_layout()
plt.savefig("results/confusion_matrix.png", dpi=300)
plt.close()

neurons = [10, 20, 30, 40, 50]
mlp_results = []

for n in neurons:
    mlp = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", MLPClassifier(hidden_layer_sizes=(n,), max_iter=1000, random_state=RANDOM_STATE))
    ])
    mlp.fit(X_train, y_train)
    prediction = mlp.predict(X_test)

    mlp_results.append({
        "Neurons": n,
        "Accuracy": accuracy_score(y_test, prediction),
        "F1-Score": f1_score(y_test, prediction, zero_division=0)
    })

mlp_df = pd.DataFrame(mlp_results)
mlp_df.to_csv("results/mlp_neurons.csv", index=False)

plt.figure(figsize=(8, 5))
plt.plot(mlp_df["Neurons"], mlp_df["Accuracy"], marker="o")
plt.title("Rendimiento del MLP según número de neuronas")
plt.xlabel("Número de neuronas")
plt.ylabel("Accuracy")
plt.grid(True)
plt.tight_layout()
plt.savefig("results/mlp_neurons.png", dpi=300)
plt.close()

print("\nRESULTADOS")
print(results_df.to_string(index=False))
print(f"\nMejor modelo: {best_model_name}")
print("\nReporte de clasificación:")
print(classification_report(y_test, best_predictions,
                            target_names=["Sin enfermedad", "Con enfermedad"]))
print("\nProyecto ejecutado correctamente. Revisa la carpeta results/.")
