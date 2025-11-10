import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#Load the dataset
data_set = pd.read_excel('HousePricePrediction.xlsx')

# Display the first few rows of the dataset
print(data_set.head())

#Dimension of the dataset
print(data_set.shape)

#Categorizing features
obj = (data_set.dtypes == 'object')
object_cols = list(obj[obj].index)
print("Categorical features:", len(object_cols))

int_ = (data_set.dtypes == 'int64')
int_cols = list(int_[int_].index)
print("Integer features:", len(int_cols))

float= (data_set.dtypes == 'float')
float_cols = list(float[float].index)
print("Float features:", len(float_cols))

#EXPLORATORY DATA ANALYSIS (EDA)
#Correlation Heatmap
numerical_data = (data_set.select_dtypes(include=['number']))

plt.figure(figsize=(10,6))
sns.heatmap(numerical_data.corr(), annot=True, cmap='coolwarm')

#Barplot
unique_values = []
for col in object_cols:
    unique_values.append(data_set[col].unique().size)
plt.figure(figsize=(12,6))
sns.barplot(x=object_cols, y=unique_values)


#plotting catergorical features
plt.figure(figsize=(18, 36))
plt.title('Categorical Features: Distribution')
plt.xticks(rotation=90)
index = 1

for col in object_cols:
    y = data_set[col].value_counts()
    plt.subplot(11, 4, index)
    plt.xticks(rotation=90)
    sns.barplot(x=list(y.index), y=y)
    index += 1

#plt.show()

#Data Cleaning
#Dropping ID column
data_set = data_set.drop(['Id'], axis=1)

#check : print(data_set.head())

#Replacing missing values with mean to make data symmetric
data_set['SalePrice'] = data_set['SalePrice'].fillna(data_set['SalePrice'].mean())

#Drop records with null values
data_set = data_set.dropna()

#OHE for categorical features
from sklearn.preprocessing import OneHotEncoder

ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
OH_cols = pd.DataFrame(ohe.fit_transform(data_set[object_cols]))
OH_cols.index = data_set.index
OH_cols.columns = ohe.get_feature_names_out(object_cols)
df_final = pd.concat([data_set.drop(object_cols, axis=1), OH_cols], axis=1)

#Splitting the dataset: Train and Test
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

X = df_final.drop('SalePrice', axis = 1)
Y = df_final['SalePrice']

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, train_size =0.8, test_size=0.2, random_state=0)

#Model Training
#Random Forest Regressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error

model_RFR = RandomForestRegressor(n_estimators=10)
model_RFR.fit(X_train, Y_train)
Y_pred = model_RFR.predict(X_test)
mae = mean_absolute_percentage_error(Y_test, Y_pred)
print("Mean Absolute Error For RandomForest:", mae)

#Linear Regression
from sklearn.linear_model import LinearRegression
model_LR = LinearRegression()
model_LR.fit(X_train, Y_train)
Y_pred = model_LR.predict(X_test)
mae = mean_absolute_percentage_error(Y_test, Y_pred)
print("Mean Absolute Error For Linear Regression:", mae)

#Support Vector Regressor
from sklearn.svm import SVR
model_SVR = SVR()
model_SVR.fit(X_train, Y_train)
Y_pred = model_SVR.predict(X_test)
mae = mean_absolute_percentage_error(Y_test, Y_pred)
print("Mean Absolute Error For SVR:", mae)



