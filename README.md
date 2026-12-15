# Machine Learning Project: Cars, Flowers and SMS Spam

This repository contains the three machine-learning parts of the course project and a
Streamlit GUI that loads the saved models.

- **Part A:** regression on used-car listings (predict `price`)
- **Part B:** classification of flower images into 5 classes
- **Part C:** SMS spam vs. ham classification
- **Part D:** Streamlit GUI for all three models (no retraining inside the GUI)

## Repository structure

```text
Numerical_Regression/
  Part A full.ipynb
  used_cars.csv
  car_price_model.joblib
  car_price_model_meta.json
image_classification/
  Flower_Classification.ipynb
  dataset/flowers/{daisy,dandelion,rose,sunflower,tulip}/
  models/*.pkl
part_c_text/
  text_classification.ipynb
  SMSSpamCollection
  spam_model.joblib
gui/
  app.py
  requirements.txt
requirements.txt
README.md
```

## Datasets

- **Part A:** used-car listings in `Numerical_Regression/used_cars.csv`. The target is the
  car price (USD). Rows priced above $100,000 are treated as out of scope for this model.
- **Part B:** Flowers Recognition dataset (Kaggle), 5 classes:
  `daisy`, `dandelion`, `rose`, `sunflower`, `tulip`. The copy used is in
  `image_classification/dataset/flowers/`.
- **Part C:** SMS Spam Collection (UCI Machine Learning Repository),
  <https://archive.ics.uci.edu/dataset/228/sms+spam+collection>, stored as
  `part_c_text/SMSSpamCollection` (tab-separated, 5,573 messages).

The CSV and image files are included in the repository, so no download step is required.

## Setup

Python 3.10+ is recommended (the project was last run on Python 3.15).

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
```

The saved models were produced with scikit-learn 1.9.1. Install the versions from
`requirements.txt` to avoid unpickling warnings.

## Running the notebooks

Start Jupyter from the repository root:

```bash
jupyter lab
```

Then:

1. **Part A:** open `Numerical_Regression/Part A full.ipynb` and run it with the working
   directory set to `Numerical_Regression/`. It reads `used_cars.csv` and writes
   `car_price_model.joblib` and `car_price_model_meta.json`.
2. **Part B:** open `image_classification/Flower_Classification.ipynb`. The dataset path
   logic works from the repository root or from `image_classification/`. It writes the
   artifacts in `image_classification/models/`.
3. **Part C:** open `part_c_text/text_classification.ipynb` and run it from
   `part_c_text/`. It defines the cleaner inline and writes `spam_model.joblib`.

Each notebook uses fixed random seeds. Hyperparameters are chosen with cross-validation
on the training set; the test set is used only for the final evaluation.

## Running the GUI

From the repository root:

```bash
streamlit run gui/app.py
```

The GUI loads the saved artifacts and never retrains:

- image models from `image_classification/models/`
- text pipeline from `part_c_text/spam_model.joblib`
- car pipeline and metadata from `Numerical_Regression/car_price_model.joblib` and
  `car_price_model_meta.json`

If an artifact is missing, run the corresponding notebook first.

## Models and saved artifacts

- **Part A:** preprocessing pipeline (imputation, scaling, one-hot encoding) plus a
  stacking regressor (Linear Regression + Random Forest). The metadata file stores the
  input ranges, categorical options, row counts and test metrics used by the GUI.
  KNN's `k` is tuned with `GridSearchCV` and reported with the other models.
- **Part B:** Logistic Regression, KNN and K-Means (with PCA and a cluster-to-label
  mapping), plus the fitted scaler.
- **Part C:** an end-to-end pipeline defined in the notebook (cleaning -> TF-IDF ->
  Linear SVC). The cleaner is defined in the notebook and saved with `cloudpickle`, so
  the artifact is self-contained. Cleaning uses scikit-learn's English stopword list, so
  NLTK data is not required.

## Reproducibility notes

- Random states are fixed in splits and models.
- Statistical preprocessing is fitted inside pipelines on the training split only.
- Part C reports the TF-IDF vocabulary size and selects the model by cross-validation.
- The Part C pipeline is saved with `cloudpickle`, so the notebook-defined cleaner is
  stored inside the model and the GUI can load it without a helper module.
- If a saved model emits a scikit-learn version warning, install the pinned version from
  `requirements.txt` rather than retraining.

Team member details are on the project cover sheet.
