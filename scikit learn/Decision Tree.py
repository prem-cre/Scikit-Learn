from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn import tree
import numpy as np
import pandas as pd

supermarket = pd.read_excel('supermarket_sales.xlsx')
print(supermarket.head())

print(len(supermarket))
print(supermarket.shape)

# separarting the target value
X = supermarket.values[:,6:8]
Y = supermarket.values[:,3]

X_train,X_test,y_train,y_test = train_test_split(X,Y,test_size=0.3,random_state=100)

# fn to perform entropy
clf_entropy = DecisionTreeClassifier(criterion='entropy',random_state=100,max_depth=10,min_samples_leaf=7)
clf_entropy.fit(X_train,y_train)

y_pred = clf_entropy.predict(X_test)
print(y_pred)

print('accuracy is:',accuracy_score(y_test,y_pred)*100)

# it is just a sample data and has  a lot of data so overfiiting occurs and accuracy is low
# just an explanation purpose






































































