# Simple ML Library

An installable, customized Python Machine Learning library built for the Advanced Programming Course Project. It demonstrates core software engineering principles and fundamental data science operations.

## 1. How to Install

You can easily install this package in editable mode. Navigate to the project root directory and run:

```bash
pip install -e .
```

## 2. Quick Start & Usage

Here is a quick example of how to import and use the library to load data and train a K-Nearest Neighbors model:

```python
from simple_ml import DataLoaderFactory, KNNClassifier, EuclideanDistance
from simple_ml import parallel_predict

# 1. Load Data
loader = DataLoaderFactory.get_loader("mac_gecmisi.csv")
data = loader.load("mac_gecmisi.csv")
X_train, y_train = data[:, :-1], data[:, -1]

# 2. Initialize Model
model = KNNClassifier(k=3, distance_strategy=EuclideanDistance())
model.fit(X_train, y_train)

# 3. Make Concurrent Predictions
new_matches = [[11, 3, 6], [1, 9, 2]]
predictions = parallel_predict(model, new_matches)
print(predictions)
```

## 3. How the 6 Core Learning Outcomes Are Met

This project was built strictly adhering to the 6 core course learning outcomes. Here is exactly where and how they are implemented in the codebase:

### 1. Object-Oriented Programming (OOP)
* **Where:** `core.py` -> `KNNClassifier` class.
* **How:** The model is built as a class encapsulating its internal state. It exposes public methods like `fit()` and `predict()`.

### 2. Functional Programming
* **Where:** `utils.py` -> `min_max_scaler()` function.
* **How:** This acts as a pure function. It utilizes the `map()` function and a `lambda` expression to transform data without modifying the original state.

### 3. Concurrency
* **Where:** `utils.py` -> `parallel_predict()` function.
* **How:** Uses Python's `concurrent.futures.ThreadPoolExecutor` to evaluate multiple test points in parallel, speeding up the prediction process.

### 4. Recursion / Dynamic Programming
* **Where:** `utils.py` -> `flatten_data()` function.
* **How:** This function uses recursion to traverse and flatten deeply nested lists by calling itself iteratively.

### 5. SOLID Principles
* **Where:** `data.py` and `core.py`.
* **How:** The Single Responsibility Principle (SRP) is applied. The `CSVLoader` is only responsible for reading files, while the `KNNClassifier` only handles mathematical modeling.

### 6. Architectural & Design Patterns
* **Where:** `data.py` and `core.py`.
* **How:** * **Factory Pattern:** `DataLoaderFactory` dynamically creates the correct file loader based on the file extension.
  * **Strategy Pattern:** `EuclideanDistance` and `ManhattanDistance` act as interchangeable strategies injected into the `KNNClassifier`.