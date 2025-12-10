import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns; sns.set()
from sklearn.datasets import load_breast_cancer

cancer = load_breast_cancer()
print(cancer.keys())

# print(cancer['DESCR'])                              # DESCRIPTION
# print(cancer['target_names'])

df = pd.DataFrame(cancer['data'],columns=cancer['feature_names'])
#dict_keys(['data', 'target', 'frame', 'target_names', 'DESCR', 'feature_names', 'filename', 'data_module'])
print(df.head())

#  PCA VISUALIZATION
from sklearn.preprocessing import StandardScaler
scaler=StandardScaler()
scaler.fit(df)
scaled_data=scaler.transform(df)

from sklearn.decomposition import PCA
pca=PCA(n_components=2)
pca.fit(df)

x_pca= pca.transform(scaled_data)
print(scaled_data.shape)
print(x_pca.shape)          # pca shifts the 30 features collumns to to 2 features with same data elements

plt.figure(figsize=(8,6))
plt.scatter(x_pca[:,0],x_pca[:,1],c=cancer['target'],cmap='plasma')
plt.xlabel('first comp')
plt.ylabel('sec comp')
plt.show()

df_comp= pd.DataFrame(pca.components_,columns=cancer['feature_names'])
plt.figure(figsize=(12,6))
sns.heatmap(df_comp,cmap='plasma')
plt.show()



















