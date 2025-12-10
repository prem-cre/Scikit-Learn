# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.cluster import DBSCAN

df = pd.read_csv('Mall_customers.csv')
print(df.head())
df = df.iloc[:,[3,4]].values
print(df)

plt.scatter(df[:,0],df[:,1],s=10,c='black')
plt.show()

wcss=[]
for i in range(1,11):
    kmeans=KMeans(n_clusters=i,init='k-means++',max_iter=300,n_init=10)
    kmeans.fit(df)
    wcss.append(kmeans.inertia_)
plt.plot(range(1,11),wcss)
plt.title('the elbow method')
plt.xlabel('no of clusters')
plt.ylabel('wcss')
plt.show()

dbscan = DBSCAN(eps=5,min_samples=5)
labels=dbscan.fit_predict(df)
print(np.unique(labels))

plt.scatter(df[labels==-1,0],df[labels==-1,1],s=10,c='black')
plt.scatter(df[labels==0,0],df[labels==0,1],s=10,c='red')
plt.scatter(df[labels==1,0],df[labels==1,1],s=10,c='yellow')
plt.scatter(df[labels==2,0],df[labels==2,1],s=10,c='green')
plt.scatter(df[labels==3,0],df[labels==3,1],s=10,c='pink')
plt.scatter(df[labels==4,0],df[labels==4,1],s=10,c='silver')
plt.scatter(df[labels==5,0],df[labels==5,1],s=10,c='silver')
plt.scatter(df[labels==6,0],df[labels==6,1],s=10,c='silver')

plt.xlabel('Annual income')
plt.ylabel('spending score')
plt.show()                                                  #yellow pts are more denser

# we can see where pts are scaterred belonging to the same category




