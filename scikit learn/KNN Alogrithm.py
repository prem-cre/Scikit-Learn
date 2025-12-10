import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score

supermarket = pd.read_excel('supermarket_sales.xlsx')
print(supermarket.head())

X = supermarket.values[:,6:8]
Y = supermarket.values[:,3]

X_train,X_test,y_train,y_test = train_test_split(X,Y,random_state=0,test_size=0.2)

#feature scaling
sc_X = StandardScaler()
X_train = sc_X.fit_transform(X_train)
X_test = sc_X.transform(X_test)

# import math                         #this is done to check nearest neighbour
# print(math.sqrt(len(y_test)))

classifier = KNeighborsClassifier(n_neighbors=7,p=2,metric='euclidean')
classifier.fit(X_train,y_train)
print()

# predict the test set results
y_pred = classifier.predict(X_test)
print(y_pred)

cm = confusion_matrix(y_test,y_pred)
print(cm)

print(f1_score(y_test,y_pred))          #not supported for this supermarket sales data

print(accuracy_score(y_test,y_pred))













