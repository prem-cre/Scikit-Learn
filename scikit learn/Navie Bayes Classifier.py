import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
import seaborn as sns; sns.set()
from sklearn.datasets import fetch_20newsgroups
data = fetch_20newsgroups()
print(data.target_names)

#definig the categories
categories = ['alt.atheism', 'comp.graphics', 'comp.os.ms-windows.misc', 'comp.sys.ibm.pc.hardware', 'comp.sys.mac.hardware', 'comp.windows.x', 'misc.forsale', 'rec.autos', 'rec.motorcycles',
              'rec.sport.baseball', 'rec.sport.hockey', 'sci.crypt', 'sci.electronics', 'sci.med', 'sci.space',
              'soc.religion.christian', 'talk.politics.guns', 'talk.politics.mideast', 'talk.politics.misc', 'talk.religion.misc']

# trainig the data on these categories
train  = fetch_20newsgroups(subset='train',categories=categories)
# testing  the data on these categories
test = fetch_20newsgroups(subset='train',categories=categories)

# Printing the trainig data
# print(train.data[5])
print(len(train.data))

# creating a model based on MultinomialNavie Bayes
model = make_pipeline(TfidfVectorizer(),MultinomialNB())

# Trainig the model with train data
model.fit(train.data,train.target)

# creating labels for test data
labels = model.predict(test.data)

# creating a con fusion matrics
mat= confusion_matrix(test.target,labels)
sns.heatmap(mat.T,square=True,annot=True,cbar=False,fmt = 'd',yticklabels=train.target_names,xticklabels=train.target_names)

# plotting heatmap of confusion matrix
plt.xlabel('true label')
plt.ylabel('predicted label')
plt.show()

# predicting category on new data based on trained data
def predict_categry(s,train=train,model=model):
    pred=model.predict([s])
    return train.target_names[pred[0]]

print(predict_categry('Jesus Christ'))
print(predict_categry('Sending load to international space station'))
















