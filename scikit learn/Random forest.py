from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
import numpy as np
import pandas as pd

# setting random seed
np.random.seed(0)

# loading the iris data
iris = load_iris()

# creating a DataFrame
df = pd.DataFrame(iris.data, columns=iris.feature_names)
# print(df.head())

# Adding a new column for the species name
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
# print(df.head())

# Creating and testing and training the data
df['is_train'] = np.random.uniform(0,1,len(df)) <= .75
# print(df.head())

#creating dataframes with test rows and training rows
train,test = df[df['is_train']==True], df[df['is_train']==False]

#show no of observations for the test and training data
print('Number of observations in trainig data', len(train))
print('Number of observations in testing data', len(test))


# Features and target
features = iris.feature_names


# making species as 0 and 1 and 2 (as three different species)
y = pd.factorize(train['species'])[0]
print(y)

clf = RandomForestClassifier(n_jobs=2,random_state=0)
clf.fit(train[features],y)

# Applying the trained classifier to test
predictions = clf.predict(test[features])

# Ensure predictions are integers
print("Predictions:", predictions)
print("Type of predictions:", type(predictions))

# Mapping names for plants for each predicted plant class
preds = iris.target_names[predictions]
print("Predicted species names:", preds)


 # Ensure predictions are integers
print("Predictions:", preds)
print("Type of predictions:", type(preds))
print(test['species'].head())

#creating confusion matrix
print(pd.crosstab(test['species'],preds,rownames=['Actual Species'],colnames=['Predicted Species']))

preds = iris.target_names[clf.predict([[5.0,3.6,1.4,2.0],[5.0,3.6,1.4,2.0]])]
print(preds)
























