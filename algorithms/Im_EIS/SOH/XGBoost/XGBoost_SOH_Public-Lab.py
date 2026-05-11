import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb
from itertools import combinations

# 关闭所有可能存在的图形
plt.close('all')

# A: 读取两个不同体系的数据
# Step 1: 加载体系1数据
file_path_sys1 = r'C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\521_EIS_state_V_35C01\521_EIS_state_V_35C01_EIS_DRT_correlation_1.xlsx'
df_sys1 = pd.read_excel(file_path_sys1, sheet_name='Sheet1')

# 加载体系2数据
file_path_sys2 = r'C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\521_EIS_state_RA_35C01\521_EIS_state_RA_35C01_EIS_DRT_correlation_1.xlsx'
df_sys2 = pd.read_excel(file_path_sys2, sheet_name='Sheet1')

# Step 2: 数据预处理
# 检查缺失值
print("Missing values in System 1:")
print(df_sys1.isnull().sum())
print("\nMissing values in System 2:")
print(df_sys2.isnull().sum())

# Step 3: 检查两个体系的特征是否一致
sys1_features = set(df_sys1.columns)
sys2_features = set(df_sys2.columns)

common_features = list(sys1_features.intersection(sys2_features))
print(f"Number of common features: {len(common_features)}")

# 如果列名不完全相同，则只使用共同的特征
if len(common_features) < len(sys1_features) or len(common_features) < len(sys2_features):
    print("Warning: Features in System 1 and System 2 are not identical.")
    print(f"Only using {len(common_features)} common features.")

    # 只保留两个数据集中都有的特征
    df_sys1 = df_sys1[common_features]
    df_sys2 = df_sys2[common_features]

# Step 4: 准备目标变量和特征
target = 'SOH'  # 目标变量

# 移除RPT列，不再考虑为特征
if 'RPT' in df_sys1.columns:
    df_sys1 = df_sys1.drop('RPT', axis=1)
if 'RPT' in df_sys2.columns:
    df_sys2 = df_sys2.drop('RPT', axis=1)

# 准备训练集（体系1）和测试集（体系2）
X_train = df_sys1.drop(target, axis=1)
y_train = df_sys1[target]

X_test = df_sys2.drop(target, axis=1)
y_test = df_sys2[target]

print(f"Training data shape: {X_train.shape}")
print(f"Testing data shape: {X_test.shape}")

# B: 使用XGBoost模型
# Step 5: 创建DMatrix
dtrain = xgb.DMatrix(X_train, label=y_train)
dtest = xgb.DMatrix(X_test, label=y_test)

# Step 6: 设置XGBoost参数
params = {
    'objective': 'reg:squarederror',  # 回归任务，损失函数为平方误差
    'eval_metric': 'rmse',  # 评估指标为RMSE（均方根误差）
    'learning_rate': 0.1,  # 学习率（步长）
    'max_depth': 6,  # 单棵树的最大深度
    'subsample': 0.8,  # 每棵树随机采样的样本比例
    'colsample_bytree': 0.8,  # 每棵树随机采样的特征比例
    'alpha': 0,  # L1正则化系数（默认0）
    'lambda': 1  # L2正则化系数（默认1）
}

# Step 7: 设置保存目录
save_dir = r"C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\cross_system_validation"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# Step 8: 训练XGBoost模型
num_rounds = 500
watchlist = [(dtrain, 'train'), (dtest, 'test')]
model = xgb.train(
    params,
    dtrain,
    num_rounds,
    evals=watchlist,
    early_stopping_rounds=50,
    verbose_eval=50
)

# C: 评价及可视化
# Step 9: 评估模型
preds = model.predict(dtest)
rmse = mean_squared_error(y_test, preds) ** 0.5
r2 = r2_score(y_test, preds)
print(f"Cross-System Validation - RMSE: {rmse}")
print(f"Cross-System Validation - R²: {r2}")

# Step 10: 特征重要性可视化
feature_importances = model.get_score(importance_type='weight')
sorted_idx = np.argsort(list(feature_importances.values()))[::-1]
sorted_features = [list(feature_importances.keys())[i] for i in sorted_idx]
sorted_importance = [list(feature_importances.values())[i] for i in sorted_idx]

# 计算需要保留的前34.1%的特征数量
top_features_count = int(len(sorted_features) * 0.341)
top_features = sorted_features[:top_features_count]
top_importance = sorted_importance[:top_features_count]

plt.figure(figsize=(10, 6))
plt.bar(top_features, top_importance)
plt.xticks(rotation=90)
plt.title('Top 34.1% Feature Importances (Cross-System)', fontsize=12, fontname="Arial")
plt.tight_layout()
feature_importance_path = os.path.join(save_dir, "cross_system_top_FI.png")
plt.savefig(feature_importance_path, dpi=600, bbox_inches='tight')
print(f"Top feature importance plot saved to: {feature_importance_path}")
plt.close()

# Step 11: 只使用重要性前34.1%的特征重新训练模型
X_train_top = X_train[top_features]
X_test_top = X_test[top_features]

dtrain_top = xgb.DMatrix(X_train_top, label=y_train)
dtest_top = xgb.DMatrix(X_test_top, label=y_test)

# 重新训练模型
model_top = xgb.train(
    params,
    dtrain_top,
    num_rounds,
    evals=[(dtrain_top, 'train'), (dtest_top, 'test')],
    early_stopping_rounds=50,
    verbose_eval=50
)

# 评估新模型
preds_top = model_top.predict(dtest_top)
rmse_top = mean_squared_error(y_test, preds_top) ** 0.5
r2_top = r2_score(y_test, preds_top)
print(f"Cross-System Validation (Top Features) - RMSE: {rmse_top}")
print(f"Cross-System Validation (Top Features) - R²: {r2_top}")

# D: 特征交互分析
# Step 12: SHAP值分析
explainer = shap.TreeExplainer(model_top)
shap_values = explainer.shap_values(X_test_top)

# 绘制SHAP摘要图
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_test_top, show=False)
plt.tight_layout()
shap_summary_plot_path = os.path.join(save_dir, "cross_system_top_shap.png")
plt.savefig(shap_summary_plot_path, dpi=600, bbox_inches='tight')
print(f"SHAP summary plot saved to: {shap_summary_plot_path}")
plt.close()

# Step 13: 绘制SHAP瀑布图
plt.figure(figsize=(10, 8))
shap.plots._waterfall.waterfall_legacy(explainer.expected_value, shap_values[0],
                                       feature_names=X_test_top.columns, show=False)
plt.tight_layout()
shap_waterfall_plot_path = os.path.join(save_dir, "cross_system_top_shap_waterfall.png")
plt.savefig(shap_waterfall_plot_path, dpi=600, bbox_inches='tight')
print(f"SHAP waterfall plot saved to: {shap_waterfall_plot_path}")
plt.close()

# Step 14: 绘制模型性能比较图 (全特征 vs. 前34.1%特征)
performance = {
    'Model': ['All Features', 'Top 34.1% Features'],
    'RMSE': [rmse, rmse_top],
    'R²': [r2, r2_top]
}

df_perf = pd.DataFrame(performance)

# 绘制RMSE比较
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
sns.barplot(x='Model', y='RMSE', hue='Model', data=df_perf, palette=['#3361E1', '#D12B41'], legend=False)
plt.title('RMSE Comparison (Cross-System)', fontsize=12, fontname="Arial")
plt.ylabel('RMSE (lower is better)', fontsize=10, fontname="Arial")

# 绘制R²比较
plt.subplot(1, 2, 2)
sns.barplot(x='Model', y='R²', hue='Model', data=df_perf, palette=['#3361E1', '#D12B41'], legend=False)
plt.title('R² Comparison (Cross-System)', fontsize=12, fontname="Arial")
plt.ylabel('R² (higher is better)', fontsize=10, fontname="Arial")

plt.tight_layout()
model_comparison_path = os.path.join(save_dir, "cross_system_model_performance_comparison.png")
plt.savefig(model_comparison_path, dpi=600, bbox_inches='tight')
print(f"Model performance comparison saved to: {model_comparison_path}")
plt.close()

# Step 15: 绘制SOH预测效果图（使用前34.1%特征的模型）
sns.set(style="whitegrid")
plt.figure(figsize=(8, 6))
sns.scatterplot(x=y_test, y=preds_top, color='#3361E1', alpha=0.6, edgecolor=None, label='Observed vs Predicted')
sns.regplot(x=y_test, y=preds_top, scatter=False, color='#D12B41', label='regression line')
max_val = max(max(y_test), max(preds_top))
min_val = min(min(y_test), min(preds_top))
plt.plot([min_val, max_val], [min_val, max_val], color='#047E59', linestyle='--', label='ideal reference line (y=x)')
plt.title('Cross-System Validation: Observed vs Predicted SOH Values', fontsize=12, fontname="Arial")
plt.xlabel('Observed SOH values (System 2)', fontsize=10, fontname="Arial")
plt.ylabel('Predicted SOH values', fontsize=10, fontname="Arial")
plt.text(0.05, 0.95, f'RMSE: {rmse_top:.4f}\nR²: {r2_top:.4f}', transform=plt.gca().transAxes,
         verticalalignment='top', fontsize=10, fontname="Arial",
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
plt.legend()
plt.tight_layout()
observed_vs_predicted_path = os.path.join(save_dir, "cross_system_observed_vs_predicted_soh.png")
plt.savefig(observed_vs_predicted_path, dpi=600, bbox_inches='tight')
print(f"Observed vs Predicted plot saved to: {observed_vs_predicted_path}")
plt.close()

# Step 16: 系统间比较分析
plt.figure(figsize=(10, 6))
plt.title("System Comparison: SOH Distribution", fontsize=14, fontname="Arial")
sns.kdeplot(df_sys1[target], label="System 1 (Training)", color='#3361E1')
sns.kdeplot(df_sys2[target], label="System 2 (Testing)", color='#D12B41')
plt.xlabel("SOH", fontsize=12, fontname="Arial")
plt.ylabel("Density", fontsize=12, fontname="Arial")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
system_comparison_path = os.path.join(save_dir, "cross_system_soh_distribution.png")
plt.savefig(system_comparison_path, dpi=600, bbox_inches='tight')
print(f"System comparison plot saved to: {system_comparison_path}")
plt.close()

# Step 17: 特征分布比较
# 选择前5个重要特征进行比较
top5_features = top_features[:5] if len(top_features) >= 5 else top_features

# 为每个重要特征创建分布比较图
for feature in top5_features:
    plt.figure(figsize=(10, 6))
    plt.title(f"System Comparison: {feature} Distribution", fontsize=14, fontname="Arial")
    sns.kdeplot(df_sys1[feature], label="System 1 (Training)", color='#3361E1')
    sns.kdeplot(df_sys2[feature], label="System 2 (Testing)", color='#D12B41')
    plt.xlabel(feature, fontsize=12, fontname="Arial")
    plt.ylabel("Density", fontsize=12, fontname="Arial")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    feature_comparison_path = os.path.join(save_dir, f"cross_system_{feature}_distribution.png")
    plt.savefig(feature_comparison_path, dpi=600, bbox_inches='tight')
    print(f"Feature distribution comparison for {feature} saved to: {feature_comparison_path}")
    plt.close()

# Step 18: 相关性热图比较
# 体系1的相关性热图
plt.figure(figsize=(12, 10))
plt.title("System 1: Correlation Heatmap (Top Features)", fontsize=14, fontname="Arial")
top_feat_corr_sys1 = df_sys1[top_features].corr()
sns.heatmap(top_feat_corr_sys1, annot=True, fmt=".2f", cmap="coolwarm",
            square=True, linewidths=0.5, cbar_kws={"shrink": .8})
plt.tight_layout()
corr_sys1_path = os.path.join(save_dir, "cross_system_corr_heatmap_sys1.png")
plt.savefig(corr_sys1_path, dpi=600, bbox_inches='tight')
print(f"System 1 correlation heatmap saved to: {corr_sys1_path}")
plt.close()

# 体系2的相关性热图
plt.figure(figsize=(12, 10))
plt.title("System 2: Correlation Heatmap (Top Features)", fontsize=14, fontname="Arial")
top_feat_corr_sys2 = df_sys2[top_features].corr()
sns.heatmap(top_feat_corr_sys2, annot=True, fmt=".2f", cmap="coolwarm",
            square=True, linewidths=0.5, cbar_kws={"shrink": .8})
plt.tight_layout()
corr_sys2_path = os.path.join(save_dir, "cross_system_corr_heatmap_sys2.png")
plt.savefig(corr_sys2_path, dpi=600, bbox_inches='tight')
print(f"System 2 correlation heatmap saved to: {corr_sys2_path}")
plt.close()

# Step 19: 计算相关性差异
corr_diff = abs(top_feat_corr_sys1 - top_feat_corr_sys2)
plt.figure(figsize=(12, 10))
plt.title("Correlation Difference Between Systems", fontsize=14, fontname="Arial")
sns.heatmap(corr_diff, annot=True, fmt=".2f", cmap="YlOrRd",
            square=True, linewidths=0.5, cbar_kws={"shrink": .8})
plt.tight_layout()
corr_diff_path = os.path.join(save_dir, "cross_system_corr_diff_heatmap.png")
plt.savefig(corr_diff_path, dpi=600, bbox_inches='tight')
print(f"Correlation difference heatmap saved to: {corr_diff_path}")
plt.close()