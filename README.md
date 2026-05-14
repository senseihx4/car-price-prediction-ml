# 🚗 Car Price Prediction — ML Project

A machine learning project that predicts the resale price of used cars in India using the CarDekho dataset. Built from scratch, progressively improving from a custom Linear Regression to Random Forest and XGBoost.

🔗 **[Live Demo — MotorVault Predict Page](https://motor-volt.onrender.com/predict/)**

---

## 📈 Model Progression

| Model | R² Score | Notes |
|---|---|---|
| Linear Regression (custom, NumPy only) | 0.71 | Built from scratch with gradient descent, no sklearn |
| Random Forest | **0.94** | Deployed on MotorVault |
| Random Forest (pruned, max_depth=7) | 0.91 | Reduced overfitting experiment |
| XGBoost | 0.92 | Slight overfitting (train R²=0.99) |
| XGBoost (pruned, max_depth=3) | **0.94** | Matches Random Forest with less overfitting |

> The jump from 0.71 → 0.94 came from switching to tree-based models that handle non-linear relationships between car features and price.

---

## 📂 Project Structure

```
car-price-prediction-ml/
│
├── data/
│   └── cardekho_dataset.csv        # 15,411 real car listings from CarDekho
│
├── notebooks/
│   ├── linear_regressionmodel.ipynb   # Custom linear regression (NumPy only)
│   ├── randomforestmodel.ipynb        # Random Forest — deployed model
│   └── xgboost.ipynb                  # XGBoost comparison
│
├── models/
│   └── .gitkeep    # pkl files go here (gitignored — run notebook to generate)
│
├── .gitignore
└── README.md
```

---

## 📊 Dataset

- **Source:** [CarDekho](https://www.cardekho.com/)
- **Rows:** 15,411 car listings
- **Features:** 13 (brand, model, vehicle age, km driven, fuel type, seller type, transmission, mileage, engine, max power, seats)
- **Target:** `selling_price` (in ₹)
- **No missing values**

---

## ⚙️ Feature Engineering

- `log_km_driven` — log transform of km driven to reduce skew
- One-hot encoding for: `fuel_type`, `seller_type`, `transmission_type`, `brand`, `model`
- Final feature matrix: **168 columns** after encoding

---

## 🧠 Models

### 1. Linear Regression (NumPy from scratch)
- Implemented gradient descent manually — no sklearn
- Added feature engineering: `car_age²`, `kms_per_age`
- Normalized features using mean/std
- **R² = 0.71**

### 2. Random Forest
- `RandomForestRegressor(random_state=42)`
- No hyperparameter tuning — default settings
- Also tested pruned version (`max_depth=7`) to reduce overfitting
- **R² = 0.94** ← deployed on MotorVault

### 3. XGBoost
- `XGBRegressor(random_state=42)`
- Default model overfits (train R²=0.99, test R²=0.92)
- Pruned version (`max_depth=3`) fixes overfitting: **R² = 0.94**

---

## 🚀 Run Locally

```bash
# Clone the repo
git clone https://github.com/senseihx4/car-price-prediction-ml.git
cd car-price-prediction-ml

# Install dependencies
pip install pandas numpy scikit-learn xgboost jupyter

# Open notebooks
jupyter notebook
```

> Run any notebook inside `notebooks/` — make sure `cardekho_dataset.csv` is in the `data/` folder and update the path in the notebook accordingly.

---

## 🌐 Deployment

The Random Forest model is deployed as part of **MotorVault**, a Django-based car marketplace.

- The trained model is saved as a `.pkl` file using Python's `pickle`
- A Django view loads the model at startup and serves predictions via a form
- Feature vector is built using `pd.get_dummies()` + `reindex()` to match training columns exactly

🔗 [Try it live](https://motor-volt.onrender.com/predict/)

---

## 🛠️ Tech Stack

- Python, NumPy, Pandas
- scikit-learn, XGBoost
- Jupyter Notebook
- Deployed via Django on Render
