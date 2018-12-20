# Unsupervised Learning

3 types in Machine Learning 
* Supervised Learning: Labeled, direct feedback, predict outcome/future
* Unsupervised Learning: no labels, no feedback, find hidden feature
* Reinforcement Learning: decision process, reward system, learn sequence of actions


**There are 2 types in Unsupervised Learning : Clustering & Compression(Dimensionality Reduction)**

## Clustering
### 1. K-Means Clustering
* cluster data points into k groups (k should be given)
```
1. Define the k centroids. Randomly initialized at first.

2. Find the closest centroid & update cluster assignments.
   Assign each data point to the nearest centroid’s cluster.

3. Move the centroids to the center of their clusters. 
   The new position of each centroid is calculated as the average position of all the points in its cluster.

Keep repeating steps 2 and 3 until the centroid stop moving a lot at each iteration (i.e., until the algorithm converges).
```

![kmean algo](https://cdn-images-1.medium.com/max/1600/0*i8ErSXipZpjNWjk4.)

### 2. Hierarchical Clustering
* \# of groups doesn't have to be fixed
```
1. Start with N clusters, one for each data point.

2. Merge the two clusters that are closest to each other. Now you have N-1 clusters.

3. Recompute the distances between the clusters.

4. Repeat steps 2 and 3 until you get one cluster of N data points. You get a tree (also known as a dendrogram) like the one below.

5. Pick a number of clusters and draw a horizontal line in the dendrogram. For example, if you want k=2 clusters, you should draw a horizontal line around “distance=20000.” You’ll get one cluster with data points 8, 9, 11, 16 and one cluster with the rest of the data points. In general, the number of clusters you get is the number of intersection points of your horizontal line with the vertical lines in the dendrogram.
```

![hiearchical](https://cdn-images-1.medium.com/max/800/1*DSrma_nUW4w9NLSccMAeYQ.png)

### 3. DBSCAN(Density-Based Spatial Clustering of Applications with Noise)
* Cluster the points if there are enough many(minPts) points nearby(epsilon) from core point.


<img width="325" alt="dbscan1" src="https://user-images.githubusercontent.com/21074396/50206998-8a3ea700-03b0-11e9-884f-6d9b6cf3dc50.png">
<img width="320" alt="dbscan2" src="https://user-images.githubusercontent.com/21074396/50208163-d0e1d080-03b3-11e9-8a21-b6d817457e30.png">
<img width="300" alt="dbscan3" src="https://user-images.githubusercontent.com/21074396/50208190-e525cd80-03b3-11e9-8322-92e29404f49c.png">


<img width="296" alt="dbscan5" src="https://user-images.githubusercontent.com/21074396/50208661-19e65480-03b5-11e9-9ba5-83222233f06d.png">
<img width="315" alt="dbscan6" src="https://user-images.githubusercontent.com/21074396/50208716-48642f80-03b5-11e9-9687-f620d9d71495.png">
<img width="423" alt="dbscan7" src="https://user-images.githubusercontent.com/21074396/50208736-57e37880-03b5-11e9-9dc6-1250d023f59c.png">



## Compression (Dimensionality reduction)
* Reduce computation, storage cost
* Reduce # of features

### 1. PCA(Principal Component Analysis)
* Convert to new Basis
* Discard the basis with small variance --> dimension reduction
<img width="169" alt="pca1" src="https://user-images.githubusercontent.com/21074396/50230077-415a1300-03ef-11e9-8406-90adae682219.png">
<img width="196" alt="pca2" src="https://user-images.githubusercontent.com/21074396/50230084-4919b780-03ef-11e9-8287-3cb92829bf26.png">
<img width="204" alt="pca3" src="https://user-images.githubusercontent.com/21074396/50230094-4e770200-03ef-11e9-91d5-788080869179.png">


### 2. t-SNE
t-distributed stochastic neighbor embedding
<img width="538" alt="tsne" src="https://user-images.githubusercontent.com/21074396/50264406-eca1b100-045d-11e9-9abd-4272ca340522.png">

### 3. Matrix Factorization
* Singular Value Decomposition(SVD)
![svd](https://user-images.githubusercontent.com/21074396/50263850-2de49180-045b-11e9-92ac-6194cc809e86.png)

### 4. Auto-encoder
![autoencoder](https://user-images.githubusercontent.com/21074396/50237956-8edf7b80-0401-11e9-96ea-9821e11fbdc5.png)
* data-specific: meaningfully compress data similar to what they have been trained on
* more precisely, autoencoder is self-supervised because it generates own labels from the training data

![autoencoder2](https://user-images.githubusercontent.com/21074396/50238304-5db37b00-0402-11e9-9a8e-d7228e120975.png)

```python
    input_layer = features['inputs']
    dense1 = tf.layers.dense(inputs=input_layer,units=256,activation=tf.nn.relu)
    dense2 = tf.layers.dense(inputs=dense1,units=128,activation=tf.nn.relu)
    dense3 = tf.layers.dense(inputs=dense2,units=16,activation=tf.nn.relu)
    dense4 = tf.layers.dense(inputs=dense3,units=128,activation=tf.nn.relu)
    dense5 = tf.layers.dense(inputs=dense4,units=256,activation=tf.nn.relu)
    output_layer = tf.layers.dense(inputs=dense5,units=784,activation=tf.nn.sigmoid)
```
![autoencoder](https://user-images.githubusercontent.com/21074396/50239746-542c1200-0406-11e9-9775-3705071657c4.png)


_Clustering and Compression of Unsupervised learning are used for preprocessing of data._
