# 🏠 House Price Prediction using Machine Learning

This project predicts **house prices** using various **machine learning models**.
It involves data exploration, preprocessing, encoding categorical variables, and training regression models such as **Random Forest**, **Linear Regression**, and **Support Vector Regressor (SVR)**.

## 📦 Requirements

```bash
pip install pandas numpy seaborn matplotlib scikit-learn openpyxl
```

## 📁 Dataset

The dataset used in this project is:

```
HousePricePrediction.xlsx
```

It should contain both **numerical** and **categorical** features related to housing data (e.g., lot size, number of rooms, location, sale price, etc.).

## ⚙️ Workflow

### 1. Importing Libraries

* **pandas** for data handling
* **matplotlib** and **seaborn** for visualization
* **scikit-learn** for preprocessing, encoding, and modeling

### 2. Loading the Dataset

```python
data_set = pd.read_excel('HousePricePrediction.xlsx')
```

The first few rows and dimensions are printed to understand the structure of the data.

### 3. Feature Categorization

Features are categorized into:

* Categorical (`object`)
* Integer (`int64`)
* Float (`float64`)

### 4. Exploratory Data Analysis (EDA)

* **Correlation Heatmap**: Visualizes relationships between numerical features.
* **Bar Plots**: Shows unique value counts and distribution of categorical variables.

### 5. Data Cleaning

* Drops unnecessary columns (`Id`)
* Replaces missing `SalePrice` values with mean
* Removes any remaining null records

### 6. Encoding Categorical Variables

Applies **One-Hot Encoding** using:

```python
OneHotEncoder(sparse_output=False, handle_unknown='ignore')
```

This converts categorical variables into numeric columns for model compatibility.

### 7. Data Splitting

Splits data into:

* **80% Training set**
* **20% Testing set**

```python
train_test_split(X, Y, train_size=0.8, random_state=0)
```

### 8. Model Training & Evaluation

Three regression models are trained and evaluated using **Mean Absolute Percentage Error (MAPE)**:

| Model                          | Library                | Description                                           | Metric                        |
| ------------------------------ | ---------------------- | ----------------------------------------------------- | ----------------------------- |
| Random Forest Regressor        | `sklearn.ensemble`     | Ensemble model combining multiple decision trees      | ✅ Mean Absolute Error printed |
| Linear Regression              | `sklearn.linear_model` | Basic linear model for predicting continuous outcomes | ✅ Mean Absolute Error printed |
| Support Vector Regressor (SVR) | `sklearn.svm`          | Uses kernel methods to model complex relationships    | ✅ Mean Absolute Error printed |

## 📊 Output

The script prints:

* Total number of categorical, integer, and float features
* Correlation heatmap and categorical distributions
* Mean Absolute Errors for each trained model

Example output:

```
Mean Absolute Error For RandomForest: 0.0823
Mean Absolute Error For Linear Regression: 0.1157
Mean Absolute Error For SVR: 0.1924
```

## 🧠 Key Concepts Used

* Exploratory Data Analysis (EDA)
* Data Cleaning and Handling Missing Values
* One-Hot Encoding
* Train-Test Split
* Regression Modeling
* Model Evaluation using MAPE

## 📌 Future Improvements

* Hyperparameter tuning for better model performance
* Feature importance analysis
* Cross-validation
* Incorporation of advanced models like **XGBoost** or **LightGBM**

## 👨‍💻 Author

**Aviral Utkarsh**
*Metallurgical Engineering | Machine Learning Enthusiast*
