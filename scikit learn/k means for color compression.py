# for compressing color from 16 million colors to 16 colors
from sklearn.datasets import load_sample_image
import matplotlib.pyplot as plt
import numpy as np

china = load_sample_image('china.jpg')                                      # use flower.jpg
ax = plt.axes(xticks=[],yticks=[])
ax.imshow(china)
# plt.show()

# returns the dimension
print(china.shape)

# reshape the data to[n_samples x n_features] and rescale the colors so that they lie bw 0 and 1
data = china/255.0      # use 0.......1 scale
data = data.reshape(427* 640 ,3)
print(data.shape)

# visualize these pixels in color space , using a subset of 10,000 pixels of effiency
def plot_pixels(data,title,colors=None,N =10000):
    if colors is None:
        colors = data

# choose a random subset
    rng = np.random.RandomState(0)
    i = rng.permutation(data.shape[0])[:N]
    colors = colors[i]
    R,G,B = data[i].T

    fig, ax = plt.subplots(1,2,figsize=(16,6))
    ax[0].scatter(R,G,color=colors, marker='.')
    ax[0].set(xlabel='Red', ylabel='Blue', xlim=(0,1),ylim=(0,1))

    ax[1].scatter(R,B,color=colors,marker='.')
    ax[1].set(xlabel='Red',ylabel='Green', xlim=(0,1),ylim=(0,1))

    fig.suptitle(title,size=20)

plot_pixels(data,title='Input color space : 16 million possible colors')                # recolor of original pixels,pixel assigned to color of its closest color cluster pixels
# plt.show()

# china_recolored = new_colors.reshape(china.shape)
# fig,ax = plt.subplots(1,2,figsize=(16,6),subplot_kw=dict(xticks=[],yticks=[]))
# fig.subplots_adjust(wspace=0.05)
# ax[0].imshow(china)
# ax[0].set_title('original image', size=16)
# ax[1].imshow(china)
# ax[1].set_title('16 color  image', size=16)

# fix numpy issues
import warnings; warnings.simplefilter('ignore')

# reducing these 16 million colors to just 16 colors
from sklearn.cluster import MiniBatchKMeans
kmeans = MiniBatchKMeans(16)
kmeans.fit(data)
new_colors= kmeans.cluster_centers_[kmeans.predict(data)]

plot_pixels(data,colors=new_colors,title='reduced color space : 16 colors')
# plt.show()

china_recolored = new_colors.reshape(china.shape)
fig,ax = plt.subplots(1,2,figsize=(16,6),subplot_kw=dict(xticks=[],yticks=[]))
fig.subplots_adjust(wspace=0.05)
ax[0].imshow(china)
ax[0].set_title('original image', size=16)
ax[1].imshow(china)
ax[1].set_title('16 color  image', size=16)
plt.show()

















