# 🫀 Heart Disease Classification with Scikit-Learn

A complete end-to-end machine learning pipeline for predicting heart disease using clinical patient data. This notebook covers data loading, model training, multi-model comparison, hyperparameter tuning, and evaluation metrics — built as part of a supervised ML assignment.

---

## 📁 File

| File | Description |
|------|-------------|
| `heart_disease_classification_sklearn.ipynb` | Main notebook with full ML workflow |

---

## 📊 Dataset

- **Source:** [Zero to Mastery ML GitHub](https://raw.githubusercontent.com/mrdbourke/zero-to-mastery-ml/master/data/heart-disease.csv)
- **Rows:** 303 patient records
- **Features:** 13 clinical attributes (age, sex, chest pain type, cholesterol, blood pressure, etc.)
- **Target:** `1` = Heart disease present, `0` = No heart disease

### Feature Overview

| Feature | Description |
|---------|-------------|
| `age` | Age of patient |
| `sex` | Sex (1 = male, 0 = female) |
| `cp` | Chest pain type (0–3) |
| `trestbps` | Resting blood pressure |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl |
| `restecg` | Resting ECG results |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of peak exercise ST segment |
| `ca` | Number of major vessels colored by fluoroscopy |
| `thal` | Thalassemia type |
| `target` | **Label** (1 = disease, 0 = no disease) |

---

## 🔧 Tech Stack

- **Python 3**
- **pandas** — data loading and manipulation
- **NumPy** — numerical operations and random seed control
- **Matplotlib** — visualizations and bar charts
- **scikit-learn** — ML models, train/test split, evaluation metrics

---

## 🚀 Workflow

### 1. Setup & Data Loading
- Import libraries: `pandas`, `numpy`, `matplotlib`, `sklearn`
- Load heart disease CSV directly from URL using `pd.read_csv()`

### 2. Data Preparation
- Split data into features `X` (all columns except `target`) and labels `y` (`target`)
- Use `train_test_split()` with a 75/25 split (training/test)

### 3. Baseline Model — Random Forest
- Instantiate and fit a `RandomForestClassifier`
- Evaluate accuracy on both training and test sets using `.score()`

### 4. Multi-Model Comparison
Compare 5 classifiers side-by-side:

| Model | Module |
|-------|--------|
| `RandomForestClassifier` | `sklearn.ensemble` |
| `LinearSVC` | `sklearn.svm` |
| `KNeighborsClassifier` | `sklearn.neighbors` |
| `SVC` | `sklearn.svm` |
| `LogisticRegression` | `sklearn.linear_model` |

- Loop through all models, fit on training data, score on test data
- Use `np.random.seed(42)` for reproducible results
- Visualize results with a pandas bar chart

### 5. Hyperparameter Tuning
- Define a hyperparameter grid for `LogisticRegression` (`C`, `solver`)
- Use `RandomizedSearchCV` with 5-fold cross-validation and 5 iterations
- Extract best parameters using `.best_params_`

### 6. Model Evaluation Metrics
Evaluate the tuned `LogisticRegression` model using:
- **Confusion Matrix**
- **Classification Report** (precision, recall, F1-score)
- **Precision Score**
- **Recall Score**
- **F1 Score**
- **ROC Curve**

---

## 📝 Notes

- Several cells contain `###` placeholder comments — these are **student exercise slots** to fill in missing code
- Results may vary slightly between runs unless `np.random.seed(42)` is set
- The notebook is structured as a guided assignment with markdown explanations between code cells

---

## ▶️ Getting Started

```bash
# Clone the repo
git clone https://github.com/your-username/heart-disease-classification.git
cd heart-disease-classification

# Install dependencies
pip install pandas numpy matplotlib scikit-learn jupyter

# Launch the notebook
jupyter notebook heart_disease_classification_sklearn.ipynb
```

---

## 📚 References

- [Scikit-Learn Machine Learning Map](https://scikit-learn.org/stable/tutorial/machine_learning_map/index.html)
- [Zero to Mastery ML Course](https://github.com/mrdbourke/zero-to-mastery-ml)
- [Heart Disease UCI Dataset](https://archive.ics.uci.edu/ml/datasets/heart+Disease)
