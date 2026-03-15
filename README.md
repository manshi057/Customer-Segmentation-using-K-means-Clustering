# 🛍️ Mall Customer Segmentation using K-Means Clustering

## 📌 Project Overview

Customer segmentation is an important technique used by businesses to divide customers into different groups based on their behavior and spending habits.

In this project, we use **K-Means Clustering**, an unsupervised machine learning algorithm, to segment mall customers based on:

* **Annual Income**
* **Spending Score**

This helps businesses understand customer behavior and create targeted marketing strategies.

---

## 📂 Dataset Information

The dataset contains information about mall customers.

| Feature                | Description                                                |
| ---------------------- | ---------------------------------------------------------- |
| CustomerID             | Unique ID of customer                                      |
| Gender                 | Male / Female                                              |
| Age                    | Age of the customer                                        |
| Annual Income (k$)     | Customer yearly income                                     |
| Spending Score (1–100) | Score assigned by mall based on customer spending behavior |

Dataset Shape:

100 rows × 5 columns

---

## 🎯 Project Objective

The goal of this project is to:

* Group customers into different segments
* Identify patterns in spending behavior
* Help businesses target the right customer group

---

## 🧠 Machine Learning Algorithm Used

### K-Means Clustering

K-Means is an **unsupervised learning algorithm** used to group similar data points together.

Steps of K-Means Algorithm:

1. Select number of clusters **K**
2. Initialize **K centroids**
3. Assign each data point to the nearest centroid
4. Recalculate centroids
5. Repeat until centroids stop changing

Distance used in K-Means:

Euclidean Distance

---

## 📊 Finding Optimal Number of Clusters (Elbow Method)

To determine the best value of **K**, we use the **Elbow Method**.

WCSS (Within Cluster Sum of Squares) is calculated for different cluster values.

WCSS formula:

WCSS = Σ (distance between data point and centroid)²

When we plot **Number of Clusters vs WCSS**, the point where the graph bends like an **elbow** represents the optimal number of clusters.

In this project:

Optimal clusters = **5**

---

## ⚙️ Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Scikit-Learn

---

## 🧪 Implementation Steps

### 1. Import Libraries

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
```

### 2. Load Dataset

```python
data = pd.read_csv("Mall_Customers.csv")
```

### 3. Select Important Features

```python
X = data.iloc[:, [3,4]].values
```

Features used:

* Annual Income
* Spending Score

---

### 4. Use Elbow Method

```python
wcss = []

for i in range(1,11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)
```

---

### 5. Train K-Means Model

```python
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=0)

Y = kmeans.fit_predict(X)
```

This step:

* trains the model
* assigns each customer to a cluster

---

### 6. Visualization

```python
plt.scatter(X[Y==0,0], X[Y==0,1], s=50, c='red', label='Cluster 1')
plt.scatter(X[Y==1,0], X[Y==1,1], s=50, c='blue', label='Cluster 2')
plt.scatter(X[Y==2,0], X[Y==2,1], s=50, c='green', label='Cluster 3')
plt.scatter(X[Y==3,0], X[Y==3,1], s=50, c='cyan', label='Cluster 4')
plt.scatter(X[Y==4,0], X[Y==4,1], s=50, c='magenta', label='Cluster 5')

plt.scatter(kmeans.cluster_centers_[:,0],
            kmeans.cluster_centers_[:,1],
            s=200, c='yellow', label='Centroids')

plt.title("Customer Segments")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.legend()
plt.show()
```

---

## 📈 Output

The final output is a visualization showing **5 different customer groups** based on income and spending score.

Each color represents a **different customer segment**.

Yellow points represent **cluster centroids**.

---

## 💡 Business Insights

Customer segmentation helps businesses:

* Identify high-spending customers
* Target marketing campaigns
* Improve customer experience
* Increase sales and profitability

---

## 🚀 Future Improvements

* Add more customer features (Age, Gender)
* Use **Hierarchical Clustering**
* Apply **DBSCAN clustering**
* Build a **customer recommendation system**

---

## 👩‍💻 Author

**Manshi Bachhan**

Computer Science Engineering Student
Interested in Machine Learning, Data Science, and Software Development.
