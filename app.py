import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram,linkage
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering



df=pd.read_csv("Mall_Customers.csv")

df.drop("CustomerID",axis=1,inplace=True)

df["Gender"]=df["Gender"].map({"Male":1,"Female":0})


x=df

scaler=StandardScaler()
x_transformed=scaler.fit_transform(df[["Age","Annual Income (k$)","Spending Score (1-100)"]])

new_df=pd.DataFrame(x_transformed)

x_df=pd.concat([df["Gender"],new_df],axis=1)


linked=linkage(x_transformed,method="ward")

plt.figure(figsize=(8,6))
dendrogram(linked)
plt.title("dendrogram")
plt.xlabel("samples")
plt.ylabel("distance")
# plt.show()

x_df.columns=x_df.columns.astype(str)

clustering=AgglomerativeClustering(n_clusters=2,metric="euclidean",linkage="ward")
cluster_labels=clustering.fit_predict(x_df)
x_df["cluster"]=cluster_labels

print(x_df.head())