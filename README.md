# Machine Learning Project: Cars, Flowers and SMS Spam

Three machine-learning parts plus a Streamlit GUI that loads the saved models:

- **Part A:** used-car price regression
- **Part B:** flower image classification (5 classes)
- **Part C:** SMS spam classification
- **Part D:** Streamlit GUI

## Setup (fresh machine)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The saved models were built with scikit-learn 1.9.1.

## Run the GUI

From the project root (`D:\Flowers_Classification`):

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run gui/app.py
```

Or without activating the environment:

```powershell
.\.venv\Scripts\python.exe -m streamlit run gui/app.py
```

Open the local URL printed by Streamlit. The GUI loads the saved models and does not
retrain them.

## Run the notebooks

```powershell
.\.venv\Scripts\python.exe -m jupyter lab
```

Then open and run:

| Notebook | Run from | Reads | Writes |
|---|---|---|---|
| `Numerical_Regression/Part A full.ipynb` | `Numerical_Regression/` | `used_cars.csv` | `car_price_model.joblib`, `car_price_model_meta.json` |
| `image_classification/Flower_Classification.ipynb` | project root or `image_classification/` | `dataset/flowers/` | `models/*.pkl` |
| `part_c_text/text_classification.ipynb` | `part_c_text/` | `SMSSpamCollection` | `spam_model.joblib` |

Each notebook uses fixed seeds, selects hyperparameters with cross-validation, and uses
the test set only for the final score.

## Data

- **Part A:** `Numerical_Regression/used_cars.csv` (target: `price`).
- **Part B:** Flowers Recognition dataset (Kaggle), 5 classes: daisy, dandelion, rose,
  sunflower, tulip; stored in `image_classification/dataset/flowers/`.
- **Part C:** SMS Spam Collection (UCI Machine Learning Repository),
  <https://archive.ics.uci.edu/dataset/228/sms+spam+collection>, stored in
  `part_c_text/SMSSpamCollection`.

The data is included in the repository, so no download step is required.

## Saved models

- **Part A:** preprocessing + stacking regressor; metadata in
  `car_price_model_meta.json`. The model is trained on cars priced up to $100,000.
- **Part B:** Logistic Regression, KNN, K-Means, PCA and scaler in
  `image_classification/models/`.
- **Part C:** cleaning + TF-IDF + Linear SVC pipeline in `spam_model.joblib`. The cleaner
  is defined in the notebook and saved with `cloudpickle`, so no extra module is needed.

## Project layout

```text
Numerical_Regression/   Part A notebook, data, model, metadata
image_classification/   Part B notebook, dataset, models
part_c_text/            Part C notebook, data, model
gui/                    Streamlit app
requirements.txt
README.md
```

Team member details are on the project cover sheet.
