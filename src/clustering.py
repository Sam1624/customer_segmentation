from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
import numpy as np

def kmeans_cluster(X, k=4, random_state=42):
    km = KMeans(n_clusters=k, random_state=random_state)
    labels = km.fit_predict(X)
    score = silhouette_score(X, labels) if k > 1 and len(np.unique(labels))>1 else None
    return labels, km, score

def dbscan_cluster(X, eps=0.5, min_samples=5):
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X)
    try:
        score = silhouette_score(X, labels) if len(set(labels)) > 1 else None
    except:
        score = None
    return labels, db, score
