import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder

# Read the CSV file
companies = pd.read_csv('1000_Companies.csv')

# Extract values from the dataframe
X = companies.iloc[:, :-1].values
y = companies.iloc[:, 4].values

# Apply OneHotEncoder to the categorical column (assuming the categorical column is the first one)
ct = ColumnTransformer(
    transformers=[
        ('encoder', OneHotEncoder(), [3])
    ],
    remainder='passthrough'
)
X = np.array(ct.fit_transform(X))

# Display the first few rows of the dataframe
print(companies.head())
print(X)

#
# print(sns.heatmap(companies.corr()))
#
# from sklearn.preprocessing import LabelEncoder,OneHotEncoder
# labelencoder = LabelEncoder()
# X[:,3] = labelencoder.fit_transform(X[:,3])
#
# onehotencoder = OneHotEncoder(categorical_features=[3])
# X = onehotencoder.fit_transform(X).toarray()
# print(X)



# Split dataset
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.linear_model import LinearRegression
regressor= LinearRegression()
regressor.fit(X_train,y_train)

#predicting the test result
y_pred = regressor.predict(X_test)
print(y_pred)

#calculating the intercept
print(regressor.intercept_)

# calculating the coeffecient
print(regressor.coef_)

# claculating the R squared value
from sklearn.metrics import r2_score
print(r2_score(y_test,y_pred))

# 0.91 is the means the model is a good model







