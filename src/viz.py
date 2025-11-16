import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import seaborn as sns
import pandas as pd

def plot_pca_scatter(X, labels, df_original=None, savepath=None, title="Clusters (PCA 2D)"):
    pca = PCA(n_components=2)
    proj = pca.fit_transform(X)
    plt.figure(figsize=(8,6))
    sns.scatterplot(x=proj[:,0], y=proj[:,1], hue=labels, palette='tab10', s=50, edgecolor='k')
    plt.title(title)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend(title='cluster', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=150)

def cluster_summary(df, labels, cols):
    dfc = df.copy()
    dfc['cluster'] = labels
    summary = dfc.groupby('cluster')[cols].agg(['mean','count']).round(2)
    return summary