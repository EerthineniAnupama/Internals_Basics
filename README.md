# TestGenAI Coverage Prediction (MLOps Lab)

This project implements an end-to-end MLOps pipeline to predict **code coverage (%)** for automated test generation using machine learning.

---

## 📂 Repository Structure

```
Internals_Basics/
└── MLOPs_Lab_CIE/
    ├── data/
    │   ├── training_data.csv
    │   └── new_data.csv
    │
    ├── src/
    │   ├── train.py
    │   ├── tune.py
    │   ├── register_model.py
    │   └── promote_model.py
    │
    ├── models/
    ├── results/
    │   ├── step1_s1.json
    │   ├── step2_s2.json
    │   ├── step3_s6.json
    │   └── step4_s7.json
    │
    ├── requirements.txt
    └── .gitignore
```

---

## ⚙️ Problem Statement

Predict `coverage_pct` based on:

* codebase_size_kloc
* function_count
* cyclomatic_complexity
* is_legacy

---

## 🚀 Tasks Implemented

### ✅ Task 1: Experiment Tracking & Model Comparison

* Models: **Lasso, RandomForest**
* Metrics: MAE, RMSE, R2
* MLflow tracking enabled
* Best model selected using RMSE

📄 Output: `results/step1_s1.json`

---

### ✅ Task 2: Hyperparameter Tuning

* Model: RandomForest
* Method: Random Search
* CV: 5-fold cross-validation
* Nested MLflow runs

📄 Output: `results/step2_s2.json`

---

### ✅ Task 3: Model Versioning

* Model registered in MLflow Registry
* Version tracking enabled
* Linked to best run

📄 Output: `results/step3_s6.json`

---

### ✅ Task 4: Model Promotion

* Challenger model trained (`random_state=99`)
* Compared with current model
* Alias **"champion"** assigned dynamically

📄 Output: `results/step4_s7.json`

---

## 📊 MLflow Usage

### Start MLflow UI

```bash
mlflow ui
```

### Open in browser

```
http://127.0.0.1:5000
```

---

## ▶️ How to Run

```bash
python src/train.py
python src/tune.py
python src/register_model.py
python src/promote_model.py
```

---

## 📦 Requirements

```bash
pip install -r requirements.txt
```

---

## 🧠 Key Concepts Used

* Experiment Tracking (MLflow)
* Hyperparameter Tuning
* Model Registry & Versioning
* Model Promotion Strategy
* Reproducibility (`random_state=42`)

---

## ✅ Notes

* Dataset files are **not modified**
* Outputs are stored as **machine-readable JSON**
* Models are saved in `models/`
* Results are stored in `results/`

---

## 👩‍💻 Author

Anupama
