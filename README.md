# Clasificación de Enfermedades Cardíacas mediante Machine Learning

Proyecto de Machine Learning para clasificar la presencia o ausencia de enfermedad cardíaca utilizando el dataset **Cleveland Heart Disease** de la UCI Machine Learning Repository.

## Objetivo

Desarrollar y comparar diferentes algoritmos de aprendizaje automático para determinar si un paciente presenta indicios de enfermedad cardíaca a partir de características clínicas.

## Tecnologías

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- UCI Machine Learning Repository
- Jupyter Notebook

## Modelos

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Multi-Layer Perceptron (MLP)

## Evaluación

Los modelos se evalúan utilizando:

- Accuracy
- Precision
- Recall
- F1-Score
- Matriz de confusión

También se analiza el comportamiento del MLP utilizando 10, 20, 30, 40 y 50 neuronas en su capa oculta.

## Preprocesamiento

1. Carga del dataset.
2. Tratamiento de valores faltantes.
3. Conversión de variables a formato numérico.
4. Imputación mediante la mediana.
5. Normalización con `StandardScaler`.
6. División en entrenamiento y prueba.
7. Conversión del objetivo a clasificación binaria.

> **Nota:** Este proyecto tiene fines académicos y de demostración de Machine Learning. No es una herramienta médica ni debe utilizarse para diagnóstico clínico.

## Estructura

```text
heart-disease-machine-learning/
├── data/
│   └── README.md
├── notebooks/
│   └── heart_disease_classification.ipynb
├── src/
│   └── train.py
├── results/
│   └── (generados al ejecutar el proyecto)
├── .gitignore
├── requirements.txt
└── README.md
```

## Instalación

```bash
git clone https://github.com/TU-USUARIO/heart-disease-machine-learning.git
cd heart-disease-machine-learning
python -m venv venv
```

### Windows

```bash
venv\Scripts\activate
pip install -r requirements.txt
python src/train.py
```

## Resultados

Al ejecutar el proyecto se generan automáticamente:

- `results/model_comparison.csv`
- `results/model_comparison.png`
- `results/confusion_matrix.png`
- `results/mlp_neurons.csv`
- `results/mlp_neurons.png`

## Autor

**Gustavo Zambrano**  
Ingeniería de Sistemas — Universidad Simón Bolívar
