import streamlit as st
import pandas as pd
import numpy as np
import os
import pickle

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score

import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR=os.path.dirname(os.path.abspath(__file__))

RAW_DIR=os.path.join(BASE_DIR,"data","raw")
CLEAN_DIR=os.path.join(BASE_DIR,"data","cleaned")
MODEL_DIR=os.path.join(BASE_DIR,"models")

os.makedirs(RAW_DIR,exist_ok=True)
os.makedirs(CLEAN_DIR,exist_ok=True)
os.makedirs(MODEL_DIR,exist_ok=True)

st.set_page_config(page_title="K-Means Customer Segmentation",layout="wide")

st.title("K-Means Clustering - Customer Personality Analysis")

st.header("1. Data Ingestion")

@st.cache_data
def load_data():
    return pd.read_csv(os.path.join(RAW_DIR,"marketing_campaign.csv"),sep="\t")

df=load_data()

st.success("Dataset Loaded Successfully")

st.dataframe(df,use_container_width=True)

st.header("2. Data Cleaning")

strategy=st.selectbox("Missing Value Strategy",["Mean","Median","Most Frequent","Drop Rows"])

df_clean=df.copy()

if strategy=="Drop Rows":
    df_clean=df_clean.dropna()
else:
    fill_map={"Mean":"mean","Median":"median","Most Frequent":"most_frequent"}
    imputer=SimpleImputer(strategy=fill_map[strategy])
    cols=df_clean.select_dtypes(include=np.number).columns
    df_clean[cols]=imputer.fit_transform(df_clean[cols])

df_clean["Age"]=2024-df_clean["Year_Birth"]
df_clean["Children"]=df_clean["Kidhome"]+df_clean["Teenhome"]

df_clean["Total_Spending"]=df_clean["MntWines"]+df_clean["MntFruits"]+df_clean["MntMeatProducts"]+df_clean["MntFishProducts"]+df_clean["MntSweetProducts"]+df_clean["MntGoldProds"]

df_clean["Total_Purchases"]=df_clean["NumWebPurchases"]+df_clean["NumCatalogPurchases"]+df_clean["NumStorePurchases"]

st.dataframe(df_clean,use_container_width=True)

if st.button("Save Cleaned Dataset"):
    path=os.path.join(CLEAN_DIR,"customer_cleaned.csv")
    df_clean.to_csv(path,index=False)
    st.success("Dataset Saved Successfully")

st.header("3. Load Cleaned Dataset")

files=[f for f in os.listdir(CLEAN_DIR) if f.endswith(".csv")]

if not files:
    st.warning("No cleaned dataset found")
    st.stop()

file=st.selectbox("Select Dataset",files)

data=pd.read_csv(os.path.join(CLEAN_DIR,file))

st.dataframe(data,use_container_width=True)

st.sidebar.header("Model Settings")

number_of_clusters=st.sidebar.slider("Number Of Clusters",2,10,4)

random_seed=st.sidebar.slider("Random Seed",1,100,42)

features=[
    "Income",
    "Age",
    "Recency",
    "Total_Spending",
    "Total_Purchases",
    "Children"
]

X=data[features]

scaler=StandardScaler()

X=scaler.fit_transform(X)

st.header("4. Elbow Method")

inertia=[]

for k in range(2,11):
    model=KMeans(n_clusters=k,random_state=random_seed,n_init=10)
    model.fit(X)
    inertia.append(model.inertia_)

fig,ax=plt.subplots(figsize=(8,5))

ax.plot(range(2,11),inertia,marker="o")

ax.set_xlabel("Number of Clusters")
ax.set_ylabel("Inertia")
ax.set_title("Elbow Method")

st.pyplot(fig)

st.header("5. K-Means Training")

kmeans=KMeans(
    n_clusters=number_of_clusters,
    random_state=random_seed,
    n_init=10
)

clusters=kmeans.fit_predict(X)

silhouette=silhouette_score(X,clusters)

st.success(f"Silhouette Score : {silhouette:.4f}")

data["Cluster"]=clusters

st.header("6. Model Information")

st.subheader("Model")

st.write(type(kmeans).__name__)

st.subheader("Cluster Centers")

cluster_centers=pd.DataFrame(
    kmeans.cluster_centers_,
    columns=features
)

st.dataframe(cluster_centers,use_container_width=True)

st.subheader("Model Parameters")

params_df=pd.DataFrame(
    list(kmeans.get_params().items()),
    columns=["Parameter","Value"]
)

st.dataframe(params_df,use_container_width=True)

st.header("7. Cluster Distribution")

cluster_counts=data["Cluster"].value_counts().sort_index()

distribution_df=pd.DataFrame({
    "Cluster":cluster_counts.index,
    "Count":cluster_counts.values
})

st.dataframe(distribution_df,use_container_width=True)

fig2,ax2=plt.subplots(figsize=(8,5))

sns.barplot(
    data=distribution_df,
    x="Cluster",
    y="Count",
    ax=ax2
)

ax2.set_title("Cluster Distribution")

st.pyplot(fig2)

st.header("8. Cluster Profile")

cluster_profile=data.groupby("Cluster")[features].mean()

st.dataframe(cluster_profile,use_container_width=True)

st.header("9. Save Model")

model_path=os.path.join(MODEL_DIR,"kmeans_model.pkl")

with open(model_path,"wb") as f:
    pickle.dump(kmeans,f)

st.success(f"Model Saved At : {model_path}")

st.header("10. Sample Cluster Assignments")

st.dataframe(
    data[features+["Cluster"]].head(20),
    use_container_width=True
)

st.header("11. Clustered Dataset")

clustered_path=os.path.join(
    CLEAN_DIR,
    "customer_clustered.csv"
)

data.to_csv(
    clustered_path,
    index=False
)

st.success(
    f"Clustered Dataset Saved At : {clustered_path}"
)

st.dataframe(
    data.head(),
    use_container_width=True
)