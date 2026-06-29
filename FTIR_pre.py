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
import os


sys.path.append(r"C:\Users\y78626yw\PyCharmMiscProject\pythonProject2\misc_tools_19_2_2025-main")
sys.path.append(r"C:\Users\y78626yw\PyCharmMiscProject\pythonProject2\PyIR-main\src")

reload(spectra_prep)
reload(dataloader)

dl = dataloader.Dataloader(None)
data_path = r"C:\WT\FTIR\C000498T1PTb\c000498t1ptb.dmt"

dl.load_pyir_data(data_path)
tissue_mask = dl.create_mask()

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
    ('sg_deriv', {'n_deriv': 2, 'window_size': 17, 'polyorder': 5, 'visual': False}),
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
X_normalised = scaler.fit_transform(X_processed)

n_clusters = 4
kmeans = KMeans(n_clusters=n_clusters, max_iter=500, random_state=42)
kmeans.fit(X_normalised)
labels = kmeans.labels_ + 1

output_dir = r"C:\WT\K-means"
os.makedirs(output_dir, exist_ok=True)



cmap = plt.get_cmap('tab10')
colors = [cmap(i) for i in range(n_clusters)]
mean_spectra = []
for cluster in range(n_clusters + 1):
    cluster_data = X_processed[labels == cluster]
    if len(cluster_data) > 0:
        mean_spectrum = np.mean(cluster_data, axis=0)
        mean_spectra.append(mean_spectrum)
    else:
        print(f"Warning: Cluster {cluster} is empty!")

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

plt.savefig(os.path.join(output_dir, "pca_analysis_clustered.png"), dpi=300, bbox_inches='tight')

np.save(os.path.join(output_dir, "cluster_centers.npy"), kmeans.cluster_centers_)


# pl.pca_plots()
#
# # 在 pl.pca_plots() 之后添加以下代码
#
# # 获取PCA结果（假设pl对象中有相应的PCA属性）
# # 如果pl.pca_plots()方法没有返回PCA得分，您可能需要修改该方法或直接计算PCA
#
# from sklearn.decomposition import PCA
# import numpy as np
#
# # 重新计算PCA以获得前两个主成分
# pca = PCA(n_components=2)
# pc_scores = pca.fit_transform(X_normalised)  # 使用标准化后的数据
#
# # 提取PC1和PC2得分
# pc1_scores = pc_scores[:, 0]
# pc2_scores = pc_scores[:, 1]
#
# # 重建图像数据用于可视化
# pc1_image = pl.rebuild_img_data(pc1_scores, dl.xpx, dl.ypx, tissue_mask, fill_value=0)
# pc2_image = pl.rebuild_img_data(pc2_scores, dl.xpx, dl.ypx, tissue_mask, fill_value=0)
#
# # 绘制PC1 vs PC2积分图
# fig, axes = plt.subplots(1, 3, figsize=(18, 6))
#
# # PC1图像
# im1 = axes[0].imshow(pc1_image, cmap='RdBu_r')
# axes[0].set_title('PC1 Score Image')
# axes[0].axis('off')
# plt.colorbar(im1, ax=axes[0])
#
# # PC2图像
# im2 = axes[1].imshow(pc2_image, cmap='RdBu_r')
# axes[1].set_title('PC2 Score Image')
# axes[1].axis('off')
# plt.colorbar(im2, ax=axes[1])
#
# # PC1 vs PC2散点图
# scatter = axes[2].scatter(pc1_scores, pc2_scores, c=labels, cmap='tab10', alpha=0.7)
# axes[2].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
# axes[2].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
# axes[2].set_title('PC1 vs PC2 Score Plot')
#
# # 添加颜色条和图例
# legend_elements = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[i],
#                              markersize=8, label=f'Cluster {i+1}') for i in range(n_clusters)]
# axes[2].legend(handles=legend_elements, loc='upper right')
#
# plt.tight_layout()
# plt.show()
#
#
# hyperspectral_data = pl.rebuild_spectra_data(pl.data, pl.wavn, pl.xpx, pl.ypx, tissue_mask)

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pickle

# Step 1: Define custom labels for each K-means cluster
# Modify this dictionary according to your needs
cluster_label_mapping = {
    1: "Normal Stroma",  # Cluster 1 -> Normal Stroma
    2: "Normal Epithelium",  # Cluster 2 -> Normal Epithelium
    3: "Cancer Epithelium",  # Cluster 3 -> Cancer Epithelium
    4: "Cancer Associated Stroma"  # Cluster 4 -> Cancer Associated Stroma
}

print("Cluster to Label Mapping:")
for cluster_id, label_name in cluster_label_mapping.items():
    print(f"  Cluster {cluster_id}: {label_name}")

# Step 2: Create label array based on K-means results and custom mapping
custom_labels = np.array([cluster_label_mapping[cluster_id] for cluster_id in labels])

# Step 3: Prepare training data (X_processed) and labels (custom_labels)
X = X_processed
y = custom_labels

# Step 3.5: Stratified sampling to reduce dataset size (optional, for large datasets)
samples_per_class = 5000  # Maximum samples per class

print(f"\nOriginal dataset size: {X.shape[0]}")
print("Applying stratified sampling...")

from collections import defaultdict

X_sampled = []
y_sampled = []

unique_classes = np.unique(y)
for class_label in unique_classes:
    class_indices = np.where(y == class_label)[0]
    n_samples = len(class_indices)

    if n_samples > samples_per_class:
        sampled_indices = np.random.choice(class_indices, samples_per_class, replace=False)
        print(f"  {class_label}: {n_samples} -> {samples_per_class} samples")
    else:
        sampled_indices = class_indices
        print(f"  {class_label}: {n_samples} samples (no sampling needed)")

    X_sampled.append(X[sampled_indices])
    y_sampled.append(y[sampled_indices])

X = np.vstack(X_sampled)
y = np.concatenate(y_sampled)

print(f"Sampled dataset size: {X.shape[0]}\n")

# Step 4: Split data into training and testing sets
test_size = 0.2  # 30% for testing
random_state = 42

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=test_size,
    random_state=random_state,
    stratify=y  # Maintain class distribution
)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")
print(f"Number of features: {X_train.shape[1]}")

# Step 5: Create and train Random Forest Classifier
rf_classifier = RandomForestClassifier(
    n_estimators=100,  # Number of trees
    max_depth=None,  # Maximum depth of trees (None = unlimited)
    min_samples_split=2,  # Minimum samples required to split a node
    min_samples_leaf=1,  # Minimum samples required at a leaf node
    max_features='sqrt',  # Number of features to consider for best split
    random_state=random_state,
    n_jobs=-1,  # Use all CPU cores
    class_weight='balanced'  # Handle class imbalance
)

print("\nTraining Random Forest classifier...")
rf_classifier.fit(X_train, y_train)
print("Training completed!")

# Step 6: Make predictions on test set
y_pred = rf_classifier.predict(X_test)

# Step 7: Evaluate model performance
accuracy = accuracy_score(y_test, y_pred)
print(f"\n{'=' * 60}")
print(f"Model Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"{'=' * 60}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Step 8: Visualize confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=list(cluster_label_mapping.values()))
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

plt.figure(figsize=(10, 8))
sns.heatmap(cm_normalized, annot=True, fmt='.1f', cmap='Blues',
            xticklabels=list(cluster_label_mapping.values()),
            yticklabels=list(cluster_label_mapping.values()))
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.title('Confusion Matrix - Random Forest Classification (%)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "rf_confusion_matrix.png"), dpi=300, bbox_inches='tight')
plt.show()

# Step 9: Feature importance analysis
feature_importance = rf_classifier.feature_importances_
top_n_features = 20  # Show top 20 important features

# Get indices of top N important features
top_indices = np.argsort(feature_importance)[-top_n_features:]
top_features = wavn_processed[top_indices]
top_importances = feature_importance[top_indices]

# Plot feature importance
plt.figure(figsize=(12, 6))
plt.barh(range(len(top_features)), top_importances[::-1])
plt.yticks(range(len(top_features)), [f"{wn:.0f} cm⁻¹" for wn in top_features[::-1]])
plt.xlabel('Feature Importance')
plt.ylabel('Wavenumber')
plt.title(f'Top {top_n_features} Important Features (Wavenumbers)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "rf_feature_importance.png"), dpi=300, bbox_inches='tight')
plt.show()

# Step 10: Predict on entire dataset and visualize spatial distribution
print("\nPredicting on entire dataset...")
y_pred_full = rf_classifier.predict(X_processed)

# Rebuild image with predicted labels
pl.rebuild_img_data(y_pred_full, dl.xpx, dl.ypx, tissue_mask)

# Save prediction results
np.save(os.path.join(output_dir, "rf_predictions.npy"), y_pred_full)
np.save(os.path.join(output_dir, "rf_true_labels.npy"), custom_labels)

# Step 11: Save the trained model
model_path = os.path.join(output_dir, "random_forest_model.pkl")
with open(model_path, 'wb') as f:
    pickle.dump(rf_classifier, f)
print(f"\nModel saved to: {model_path}")

# Step 12: Save training summary
summary_path = os.path.join(output_dir, "rf_classification_summary.txt")
with open(summary_path, 'w') as f:
    f.write("Random Forest Classification Summary\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Dataset: {data_path}\n")
    f.write(f"Total samples: {X.shape[0]}\n")
    f.write(f"Training samples: {X_train.shape[0]}\n")
    f.write(f"Testing samples: {X_test.shape[0]}\n")
    f.write(f"Number of features: {X.shape[1]}\n")
    f.write(f"Wavenumber range: {wavn_processed[0]:.0f} - {wavn_processed[-1]:.0f} cm⁻¹\n\n")

    f.write("Cluster Label Mapping:\n")
    for cluster_id, label_name in cluster_label_mapping.items():
        f.write(f"  Cluster {cluster_id}: {label_name}\n")
    f.write("\n")

    f.write(f"Model Accuracy: {accuracy:.4f}\n\n")
    f.write("Classification Report:\n")
    f.write(classification_report(y_test, y_pred))
    f.write("\n")

    f.write("Model Parameters:\n")
    for param, value in rf_classifier.get_params().items():
        f.write(f"  {param}: {value}\n")

print(f"Summary saved to: {summary_path}")
print("\n" + "=" * 60)
print("Random Forest Classification Completed Successfully!")
print("=" * 60)

import shap

print("\n" + "=" * 60)
print("Starting SHAP Analysis...")
print("=" * 60)

# Step 1: Create SHAP explainer for Random Forest
print("\nCreating SHAP explainer...")
explainer = shap.TreeExplainer(rf_classifier)

# Step 2: Calculate SHAP values for test set (for detailed analysis)
# Use a subset if test set is too large to avoid memory issues
max_samples_for_shap = min(1000, X_test.shape[0])
X_test_subset = X_test[:max_samples_for_shap]
y_test_subset = y_test[:max_samples_for_shap]

print(f"Calculating SHAP values for {max_samples_for_shap} test samples...")
shap_values = explainer.shap_values(X_test_subset)

# Get class names from cluster_label_mapping for consistent labeling
class_names = list(cluster_label_mapping.values())
print(f"\nClass names used in SHAP analysis: {class_names}")

# Step 3: Summary plot - Global feature importance
print("\nGenerating SHAP summary plot...")
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_test_subset, feature_names=[f"{wn:.0f} cm⁻¹" for wn in wavn_processed],
                  show=False, max_display=30, class_names=class_names)
plt.title('SHAP Summary Plot - Global Feature Importance', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "shap_summary_plot.png"), dpi=300, bbox_inches='tight')
plt.show()

# Step 4: Bar plot - Mean absolute SHAP values
print("Generating SHAP bar plot...")
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_test_subset, feature_names=[f"{wn:.0f} cm⁻¹" for wn in wavn_processed],
                  plot_type="bar", show=False, max_display=30, class_names=class_names)
plt.title('Mean |SHAP Value| - Feature Importance Ranking', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "shap_bar_plot.png"), dpi=300, bbox_inches='tight')
plt.show()

# Step 5: Local explanation for individual samples
print("\nGenerating local explanations for sample predictions...")

# Select a few representative samples from different classes
unique_classes = np.unique(y_test_subset)
samples_to_explain = []
sample_indices = []

for cls in unique_classes:
    cls_indices = np.where(y_test_subset == cls)[0]
    if len(cls_indices) > 0:
        # Pick the first sample from each class
        samples_to_explain.append(cls_indices[0])
        sample_indices.append(cls_indices[0])

# Limit to 4 samples for visualization
samples_to_explain = samples_to_explain[:4]

for idx in samples_to_explain:
    true_label = y_test_subset[idx]
    pred_label = y_pred[idx]

    print(f"\nExplaining sample {idx}")
    print(f"  True label: {true_label}")
    print(f"  Predicted label: {pred_label}")

    # Force plot for individual sample - Updated for SHAP v0.20+
    plt.figure(figsize=(20, 4))

    # Handle multi-class SHAP values
    if shap_values.ndim == 3:
        # For multi-class, select the SHAP values for the predicted class
        pred_class_idx = list(cluster_label_mapping.values()).index(pred_label)
        shap_vals_for_plot = shap_values[idx, :, pred_class_idx]
        base_value = explainer.expected_value[pred_class_idx]
    else:
        # For binary classification
        shap_vals_for_plot = shap_values[idx]
        base_value = explainer.expected_value

    shap.plots.force(base_value,
                     shap_vals_for_plot,
                     X_test_subset[idx],
                     feature_names=[f"{wn:.0f}" for wn in wavn_processed],
                     matplotlib=True,
                     show=False)
    plt.title(f'SHAP Force Plot - Sample {idx}\nPredicted: {pred_label}, True: {true_label}',
              fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"shap_force_plot_sample_{idx}.png"),
                dpi=300, bbox_inches='tight')
    plt.show()

    # Waterfall plot for detailed view - Updated for SHAP v0.20+
    plt.figure(figsize=(12, 8))

    # Prepare explanation object with correct dimensions
    if shap_values.ndim == 3:
        explanation = shap.Explanation(values=shap_values[idx, :, pred_class_idx],
                                       base_values=explainer.expected_value[pred_class_idx],
                                       data=X_test_subset[idx],
                                       feature_names=[f"{wn:.0f} cm⁻¹" for wn in wavn_processed])
    else:
        explanation = shap.Explanation(values=shap_values[idx],
                                       base_values=explainer.expected_value,
                                       data=X_test_subset[idx],
                                       feature_names=[f"{wn:.0f} cm⁻¹" for wn in wavn_processed])

    shap.waterfall_plot(explanation,
                        max_display=20,
                        show=False)
    plt.title(f'SHAP Waterfall Plot - Sample {idx}\nTrue: {true_label}, Predicted: {pred_label}',
              fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"shap_waterfall_sample_{idx}.png"),
                dpi=300, bbox_inches='tight')
    plt.show()

    # Waterfall plot for detailed view
    plt.figure(figsize=(12, 8))
    shap.waterfall_plot(shap.Explanation(values=shap_values[idx],
                                         base_values=explainer.expected_value,
                                         data=X_test_subset[idx],
                                         feature_names=[f"{wn:.0f} cm⁻¹" for wn in wavn_processed]),
                        max_display=20,
                        show=False)
    plt.title(f'SHAP Waterfall Plot - Sample {idx}\nTrue: {true_label}, Predicted: {pred_label}',
              fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"shap_waterfall_sample_{idx}.png"),
                dpi=300, bbox_inches='tight')
    plt.show()

# Step 6: Dependence plots for top important features
print("\nGenerating dependence plots for top features...")

# Get top 5 most important features based on mean |SHAP value|
mean_abs_shap = np.abs(shap_values).mean(axis=0)
top_feature_indices = np.argsort(mean_abs_shap)[-5:][::-1]

for feat_idx in top_feature_indices:
    feat_name = f"{wavn_processed[feat_idx]:.0f} cm⁻¹"
    print(f"Creating dependence plot for {feat_name}...")

    plt.figure(figsize=(10, 6))
    shap.dependence_plot(feat_idx,
                         shap_values,
                         X_test_subset,
                         feature_names=[f"{wn:.0f} cm⁻¹" for wn in wavn_processed],
                         show=False)
    plt.title(f'SHAP Dependence Plot - {feat_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"shap_dependence_{feat_idx}.png"),
                dpi=300, bbox_inches='tight')
    plt.show()

# Step 7: Save SHAP values for future analysis
print("\nSaving SHAP values...")
np.save(os.path.join(output_dir, "shap_values_test_subset.npy"), shap_values)
np.save(os.path.join(output_dir, "shap_X_test_subset.npy"), X_test_subset)
np.save(os.path.join(output_dir, "shap_y_test_subset.npy"), y_test_subset)

# Step 8: Create SHAP analysis summary with consistent cluster naming
shap_summary_path = os.path.join(output_dir, "shap_analysis_summary.txt")
with open(shap_summary_path, 'w', encoding='utf-8') as f:
    f.write("SHAP Analysis Summary\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Analysis performed on {max_samples_for_shap} test samples\n")
    f.write(f"Total features analyzed: {X_test_subset.shape[1]}\n\n")

    f.write("Cluster Label Mapping (consistent with K-means):\n")
    f.write("-" * 60 + "\n")
    for cluster_id, label_name in cluster_label_mapping.items():
        f.write(f"  Cluster {cluster_id}: {label_name}\n")
    f.write("\n")

    f.write("Top 10 Most Important Features (by mean |SHAP value|):\n")
    f.write("-" * 60 + "\n")
    top_10_indices = np.argsort(mean_abs_shap)[-10:][::-1]
    for rank, idx in enumerate(top_10_indices, 1):
        f.write(f"{rank:2d}. {wavn_processed[idx]:7.0f} cm⁻¹ - Mean |SHAP|: {mean_abs_shap[idx]:.4f}\n")
    f.write("\n")

    f.write("Generated Visualizations:\n")
    f.write("-" * 60 + "\n")
    f.write("1. shap_summary_plot.png - Global feature importance (beeswarm)\n")
    f.write("2. shap_bar_plot.png - Mean |SHAP value| ranking\n")
    f.write("3. shap_force_plot_sample_*.png - Individual sample explanations\n")
    f.write("4. shap_waterfall_sample_*.png - Detailed waterfall plots\n")
    f.write("5. shap_dependence_*.png - Feature dependence plots\n\n")

    f.write("Key Insights:\n")
    f.write("-" * 60 + "\n")
    f.write("- Positive SHAP values indicate features that push prediction toward the class\n")
    f.write("- Negative SHAP values indicate features that push away from the class\n")
    f.write("- The magnitude indicates the strength of influence\n")
    f.write("- Red/blue colors in summary plot show high/low feature values\n")
    f.write("- Class names are consistent with K-means cluster labels:\n")
    for cluster_id, label_name in cluster_label_mapping.items():
        f.write(f"    • {label_name}\n")

print(f"SHAP summary saved to: {shap_summary_path}")

print("\n" + "=" * 60)
print("SHAP Analysis Completed Successfully!")
print("=" * 60)
print(f"\nAll SHAP visualizations saved to: {output_dir}")
print("Check the generated plots for detailed model interpretations.")