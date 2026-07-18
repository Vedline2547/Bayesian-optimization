# 🧠 Bayesian Optimization vs Grid Search for Hyperparameter Tuning

## 📌 Overview

Hyperparameter tuning is an essential step in building high-performing machine learning models. The performance of a model can significantly depend on the values chosen for its hyperparameters.

In this project, I explored and compared two hyperparameter optimization techniques:

* 🔲 **Grid Search**
* 🧠 **Bayesian Optimization**

Using the **Breast Cancer Wisconsin dataset**, I tuned an **XGBoost Classifier** and compared both approaches based on their ability to efficiently discover high-performing hyperparameter combinations.

The goal was to understand the difference between:

> **Exhaustive search** vs **Intelligent sequential search**

---

## 🎯 Objectives

The main objectives of this project were to:

* Understand the importance of hyperparameter optimization.
* Implement Grid Search for exhaustive hyperparameter tuning.
* Implement Bayesian Optimization using **Optuna**.
* Optimize an XGBoost classification model.
* Compare the search strategies based on:

  * Model performance
  * Best hyperparameters
  * Search efficiency
* Evaluate the final optimized models on unseen test data.

---

# 🧬 Dataset: Breast Cancer Wisconsin Dataset

The project uses the built-in Breast Cancer dataset from `scikit-learn`.

```python
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()

X = data.data
y = data.target
```

The dataset contains diagnostic measurements calculated from digitized images of breast mass samples.

### Dataset Characteristics

* **569 samples**
* **30 numerical features**
* **2 target classes**

The two classes represent:

* `0` → Malignant
* `1` → Benign

The objective is to predict whether a tumor is malignant or benign based on the provided features.

---

# 🔧 Machine Learning Model

For this project, I used the:

## 🚀 XGBoost Classifier

XGBoost is a powerful gradient boosting algorithm that builds an ensemble of decision trees sequentially.

Each new tree attempts to correct the errors made by the previous trees.

The model can be controlled using hyperparameters such as:

* `n_estimators`
* `max_depth`
* `learning_rate`
* `subsample`
* `colsample_bytree`
* `reg_alpha`
* `reg_lambda`

These hyperparameters were optimized using both Grid Search and Bayesian Optimization.

---

# 🔲 Grid Search

Grid Search performs an exhaustive search over a predefined set of hyperparameter combinations.

For example:

```python
param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.01, 0.1, 0.2]
}
```

Grid Search evaluates every possible combination.

If the parameter grid contains:

```text
3 × 3 × 3 = 27 combinations
```

then the model must be trained 27 times.

### Example

```python
from sklearn.model_selection import GridSearchCV

grid_search = GridSearchCV(
    estimator=XGBClassifier(
        eval_metric="logloss",
        random_state=42
    ),
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)
```

### Advantages

✅ Simple to understand
✅ Systematic and exhaustive
✅ Can find the best combination within the defined grid

### Disadvantages

❌ Computationally expensive
❌ Requires manually defining parameter values
❌ Can waste time evaluating poor combinations
❌ Performs poorly with large search spaces

---

# 🧠 Bayesian Optimization

Bayesian Optimization takes a more intelligent approach to hyperparameter tuning.

Instead of blindly evaluating every possible combination, it uses the results of previous trials to determine which hyperparameter combinations are likely to perform better.

The process can be summarized as:

```text
1. Try a set of hyperparameters
        ↓
2. Evaluate model performance
        ↓
3. Build a probabilistic model of the search space
        ↓
4. Select promising hyperparameters
        ↓
5. Evaluate the new configuration
        ↓
6. Update the optimization model
        ↓
7. Repeat
```

This allows Bayesian Optimization to learn from previous experiments.

---

## 🔬 Optuna Implementation

In this project, Bayesian Optimization was implemented using **Optuna**.

```python
import optuna
```

The hyperparameter search space was defined inside an objective function:

```python
def objective(trial):

    params = {
        "n_estimators": trial.suggest_int(
            "n_estimators", 50, 300
        ),

        "max_depth": trial.suggest_int(
            "max_depth", 3, 15
        ),

        "learning_rate": trial.suggest_float(
            "learning_rate",
            0.01,
            0.3,
            log=True
        ),

        "subsample": trial.suggest_float(
            "subsample",
            0.6,
            1.0
        ),

        "colsample_bytree": trial.suggest_float(
            "colsample_bytree",
            0.6,
            1.0
        ),

        "reg_alpha": trial.suggest_float(
            "reg_alpha",
            1e-8,
            10.0,
            log=True
        ),

        "reg_lambda": trial.suggest_float(
            "reg_lambda",
            1e-8,
            10.0,
            log=True
        )
    }

    model = XGBClassifier(
        eval_metric="logloss",
        random_state=42,
        **params
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    return accuracy_score(
        y_test,
        predictions
    )
```

The optimization study was then created:

```python
study = optuna.create_study(
    direction="maximize"
)

study.optimize(
    objective,
    n_trials=50
)
```

The best parameters can be accessed using:

```python
study.best_params
```

and the best objective value using:

```python
study.best_value
```

---

# ⚖️ Grid Search vs Bayesian Optimization

| Feature                  | Grid Search              | Bayesian Optimization          |
| ------------------------ | ------------------------ | ------------------------------ |
| Search strategy          | Exhaustive               | Sequential and intelligent     |
| Uses previous results    | ❌ No                     | ✅ Yes                          |
| Search space             | Usually predefined lists | Continuous and flexible        |
| Computational efficiency | Lower                    | Higher                         |
| Large search spaces      | Expensive                | More suitable                  |
| Implementation           | Simple                   | More advanced                  |
| Hyperparameter selection | Blind combinations       | Guided by previous results     |
| Best use case            | Small search spaces      | Large or complex search spaces |

---

# 🔄 Experimental Workflow

```text
Load Breast Cancer Dataset
        ↓
Separate Features and Target
        ↓
Train-Test Split
        ↓
Define XGBoost Classifier
        ↓
        ┌──────────────────┐
        │                  │
        ▼                  ▼
   Grid Search      Bayesian Optimization
        │                  │
        ▼                  ▼
Best Parameters     Best Parameters
        │                  │
        └──────────┬───────┘
                   ▼
          Compare Performance
                   ↓
          Evaluate on Test Data
```

---

# 📊 Model Evaluation

The optimized models were evaluated using classification metrics such as:

* Accuracy
* Precision
* Recall
* F1-Score
* Confusion Matrix

### Accuracy

[
Accuracy =
\frac{Correct\ Predictions}
{Total\ Predictions}
]

For a binary classification problem, additional metrics are especially important.

### Precision

Measures how many predicted positive cases were actually positive.

### Recall

Measures how many actual positive cases were correctly identified.

### F1-Score

The harmonic mean of precision and recall:

[
F1 =
2 \times
\frac{Precision \times Recall}
{Precision + Recall}
]

---

# 🧪 Comparison Results

The performance of both optimization approaches was compared based on:

| Metric            | Grid Search      | Bayesian Optimization |
| ----------------- | ---------------- | --------------------- |
| Best Parameters   | Compared         | Compared              |
| Accuracy          | Compared         | Compared              |
| Precision         | Compared         | Compared              |
| Recall            | Compared         | Compared              |
| F1-Score          | Compared         | Compared              |
| Number of Trials  | All combinations | Defined trials        |
| Search Efficiency | Compared         | Compared              |

The results helped demonstrate how different optimization strategies can reach high-performing models using different search strategies.

---

# 💡 Key Insights

Through this project, I learned that:

* Grid Search systematically evaluates every combination in the defined search space.
* Bayesian Optimization learns from previous trials.
* Bayesian Optimization can be more computationally efficient for large search spaces.
* Grid Search is easier to understand and implement.
* The best optimization technique depends on the size of the search space and available computational resources.
* Hyperparameter tuning can improve model performance compared to using default parameters.
* A high accuracy score alone does not provide a complete picture of classification performance.
* Cross-validation provides a more reliable estimate of model performance during hyperparameter tuning.

---

# 🚀 Conclusion

This project provided a practical comparison between two different approaches to hyperparameter optimization.

**Grid Search** performs an exhaustive search and evaluates every combination within a predefined parameter grid. While reliable, it can become computationally expensive as the search space grows.

**Bayesian Optimization** uses previous evaluation results to intelligently select promising hyperparameter configurations. This makes it a more efficient approach for exploring large and complex search spaces.

Using the **Breast Cancer Wisconsin dataset** and an **XGBoost Classifier**, I compared both methods and gained practical experience with modern hyperparameter optimization techniques.

The key takeaway is:

> **Grid Search explores systematically, while Bayesian Optimization learns and searches intelligently.**

---

## 🛠️ Technologies Used

* Python
* NumPy
* Pandas
* Scikit-learn
* XGBoost
* Optuna
* Matplotlib
* Seaborn

---

## 📚 Concepts Covered

* Hyperparameter Optimization
* Grid Search
* Bayesian Optimization
* Optuna
* XGBoost
* Classification
* Cross-Validation
* Model Evaluation
* Search Space Exploration
* Sequential Optimization
* Model Comparison

---


