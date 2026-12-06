# Data Preparation and Baseline Model

## Project goal
Prepare a public dataset, split it into training and test sets, and compare a trivial baseline with a simple machine-learning model.

## Dataset
The project uses the public Iris flower dataset provided by scikit-learn. It contains 150 samples, four numeric features, and three flower classes. The dataset is loaded directly in the notebook, so no separate CSV download is required.

## What the notebook does
1. Loads the Iris dataset.
2. Splits the data immediately into training (80%) and test (20%) sets, using `random_state=42` and stratification.
3. Fits a `DummyClassifier` baseline that always predicts the most frequent training class.
4. Fits a `StandardScaler` + `LogisticRegression` pipeline using only the training data.
5. Reports accuracy on the held-out test set and compares the model with the baseline.

## Expected results
With the settings in the notebook, the baseline test accuracy is **33.33%** and the Logistic Regression test accuracy is **93.33%**. Small differences may occur if you change the split, model, or library versions.

## How to run
1. Open [Google Colab](https://colab.research.google.com/) or Jupyter Notebook.
2. Upload and open `data_preparation_baseline.ipynb`.
3. Run all cells from top to bottom.

Required packages: `scikit-learn`. In Google Colab, it is usually already installed. If needed, run `!pip install scikit-learn` in a notebook cell.

## Notes
The test set is held out from model training. Scaling is performed inside a pipeline, so the scaler learns from training data only. The fixed random seed makes the split reproducible.
