from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import metrics

digits = load_digits()

print('image data shape', digits.data.shape)
print('label data shape', digits.target.shape)

plt.figure(figsize=(10,4))
for index,(image,label) in enumerate(zip(digits.data[0:5],digits.target[0:5])):
    plt.subplot(1,5,index +1)
    plt.imshow(np.reshape(image,(8,8)),cmap=plt.cm.gray)
    plt.title('trainig : %i\n' % label,fontsize=20)
    plt.show()


from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(digits.data,digits.target,test_size=0.23,random_state=2)

print(x_train.shape)
print(x_test.shape)
print(y_train.shape)
print(y_test.shape)

from sklearn.linear_model import LogisticRegression
logisticregression = LogisticRegression()
logisticregression.fit(x_train,y_train)

# returns a numpy array
#predict for one observation
print(logisticregression.predict(x_test[0].reshape(1,-1)))

print(logisticregression.predict(x_test[0:10]))

score = logisticregression.score(x_test,y_test)
print(score)

predictions = logisticregression.predict(x_test)
cm = metrics.confusion_matrix(y_test,predictions)
print(cm)

plt.figure(figsize=(9,9))
sns.heatmap(cm,annot=True,fmt='.3f',linewidths=.5,square=True,cmap='Blues_r');
plt.ylabel('actual label');
plt.xlabel('predicted labels');
all_sample_title = 'accuracy score : {0}'.format(score)
plt.title(all_sample_title,size=15);
plt.show()


index = 0
classifiedindex = []
for predict,actual in zip(predictions,y_test):
    if predict==actual:
        classifiedindex.append(index)
    index += 1
plt.figure(figsize=(20,3))
for plotIndex,wrong in enumerate(classifiedindex[0:4]):
    plt.subplot(1,4,plotIndex+1)
    plt.imshow(np.reshape(x_test[wrong],(8,8)),cmap=plt.cm.gray)
    plt.title('predicted:{}, actual : {}'.format(predictions[wrong],y_test[wrong]),fontsize=20)
    plt.show()









