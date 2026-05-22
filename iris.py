import sys
import matplotlib
matplotlib.use("QT5Agg")
import matplotlib.pyplot as plt
from importlib import reload
from sklearn.cluster import KMeans
import os
import glob
import numpy as np
import seaborn as sns
import dataloader
import spectra_prep
from sklearn.preprocessing import StandardScaler

import numpy as np
import dataloader
import spectra_prep
import pyir_spectralcollection as pir

# --- Load cube (.npy) ---
data_path = r"C:\WT\QCL\C001039T1PTa_CAF2_2.npy"
cube = np.load(data_path, allow_pickle=True)            # (H, W, K)
ydim, xdim, wav_dim = cube.shape

# --- Build real wavenumber axis (500→1900 cm⁻¹) and enforce ascending ---
wn_desc = np.linspace(1900, 900, wav_dim)          # create descending
order = np.argsort(wn_desc)                             # make ascending
wavenumber = wn_desc[order]
cube = cube[:, :, order]

# --- Populate Dataloader ---
dl = dataloader.Dataloader(None)
dl.data = cube
dl.wavn = wavenumber
dl.xpx = xdim
dl.ypx = ydim

# >>> THIS LINE FIXES YOUR ERROR <<<
# >>> 这一行修复你的报错 <<<
dl.tile = pir.PyIR_SpectralCollection()

# --- Create mask (uses dl.tile.area_between internally) ---
tissue_mask = dl.create_mask()

# --- Proceed with PrepLine ---
pl = spectra_prep.PrepLine(dl.data, dl.wavn, dl.xpx, dl.ypx, tissue_mask)
pl.apply_mask()


# pl.band_removing(ranges=[2275, 2405], visual=False)

func_list = [
    ('band_removing', {'ranges': [2275, 2405], 'visual': False}),
     ('spectral_min2zero', {}),
    # ('airpls_correction', {
    #     'lam':    100,
    #     'porder':   1,
    #     'max_iter': 300,
    #     'n_jobs':   -1,
    #     'visual':   True}),
    ('emsc', {}),
    ('band_keeping', {'ranges': [1000, 1800], 'visual': False}),
    ("fast_mnf_denoising", {"bands": 30, "visual": False}),
    ('normalisation', {'visual': False}),
    ('sg_deriv', {'n_deriv': 2, 'window_size': 21, 'polyorder': 5, 'visual': False}),
    ('band_removing', {'ranges': [1345, 1505], 'visual': False})
 ]

pl.customised_pipeline(func_list)

X_processed = pl.data
wavn_processed = pl.wavn

# # 使用肘部法则评估最佳K（elbow method）
# inertia = []
# k_range = range(1, 11)
#
# for k in k_range:
#     km = KMeans(n_clusters=k, random_state=42)
#     km.fit(pl.data)
#     inertia.append(km.inertia_)
#
# plt.figure(figsize=(8, 5))
# plt.plot(k_range, inertia, 'o-', linewidth=2)
# plt.title("Elbow Method for Optimal K")
# plt.xlabel("Number of clusters (k)")
# plt.ylabel("Inertia (Within-Cluster SSE)")
# plt.grid(True)
# plt.tight_layout()
# plt.show()

scaler = StandardScaler()
X_normalised = scaler.fit_transform(pl.data)

n_clusters = 7
kmeans = KMeans(n_clusters=n_clusters, max_iter=500, random_state=42)
kmeans.fit(X_normalised)
labels = kmeans.labels_ + 1




cmap = plt.get_cmap('tab10')
colors = [cmap(i) for i in range(n_clusters)]
mean_spectra = []
for cluster in range(n_clusters):
    cluster_data = pl.data[labels == cluster]
    mean_spectrum = np.mean(cluster_data, axis=0)
    mean_spectra.append(mean_spectrum)

mean_spectra = np.array(mean_spectra)

plt.figure(figsize=(12, 8))
for i in range(n_clusters):
    plt.plot(pl.wavn, mean_spectra[i], label=f"Cluster {i+1}")
plt.xlabel("Wavenumber (cm⁻¹)")
plt.ylabel("Absorbance")
plt.title("Mean Spectrum for K-Means Clusters")
plt.legend()
plt.show()

pl.rebuild_img_data(labels, dl.xpx, dl.ypx, tissue_mask)

pl.pca_plots()

# 在 pl.pca_plots() 之后添加以下代码

# 获取PCA结果（假设pl对象中有相应的PCA属性）
# 如果pl.pca_plots()方法没有返回PCA得分，您可能需要修改该方法或直接计算PCA

from sklearn.decomposition import PCA
import numpy as np

# 重新计算PCA以获得前两个主成分
pca = PCA(n_components=2)
pc_scores = pca.fit_transform(X_normalised)  # 使用标准化后的数据

# 提取PC1和PC2得分
pc1_scores = pc_scores[:, 0]
pc2_scores = pc_scores[:, 1]

# 重建图像数据用于可视化
pc1_image = pl.rebuild_img_data(pc1_scores, dl.xpx, dl.ypx, tissue_mask, fill_value=0)
pc2_image = pl.rebuild_img_data(pc2_scores, dl.xpx, dl.ypx, tissue_mask, fill_value=0)

# 绘制PC1 vs PC2积分图
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# PC1图像
im1 = axes[0].imshow(pc1_image, cmap='RdBu_r')
axes[0].set_title('PC1 Score Image')
axes[0].axis('off')
plt.colorbar(im1, ax=axes[0])

# PC2图像
im2 = axes[1].imshow(pc2_image, cmap='RdBu_r')
axes[1].set_title('PC2 Score Image')
axes[1].axis('off')
plt.colorbar(im2, ax=axes[1])

# PC1 vs PC2散点图
scatter = axes[2].scatter(pc1_scores, pc2_scores, c=labels, cmap='tab10', alpha=0.7)
axes[2].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
axes[2].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
axes[2].set_title('PC1 vs PC2 Score Plot')

# 添加颜色条和图例
legend_elements = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[i],
                             markersize=8, label=f'Cluster {i+1}') for i in range(n_clusters)]
axes[2].legend(handles=legend_elements, loc='upper right')

plt.tight_layout()
plt.show()


hyperspectral_data = pl.rebuild_spectra_data(pl.data, pl.wavn, pl.xpx, pl.ypx, tissue_mask)

address = 'C:\WT\QCL\C001039T1PTa_CAF2_2.npy'

data = np.load(address)
