import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.model_selection import train_test_split, ShuffleSplit
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb
from sklearn.inspection import permutation_importance
from matplotlib_venn import venn2
from math import sqrt
import matplotlib as mpl

plt.close('all')

# 设置统一的字体
mpl.rcParams['font.weight'] = 'bold'
mpl.rcParams['axes.labelweight'] = 'bold'
mpl.rcParams['axes.titleweight'] = 'bold'

plt.rcParams.update({
    'axes.titlesize': 14,  # 标题大小
    'axes.labelsize': 12,  # 坐标轴标签大小
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'font.family': 'Arial',
})

# A: 读取数据，划分数据集
# Step 1: Load Data
file_path = r'C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\531_EIS_state_V_45C01\531_EIS_state_V_45C01_EIS_DRT_correlation_DRT.xlsx'
df = pd.read_excel(file_path, sheet_name='Sheet1')

# 设置文件名前缀用于保存图片和表格
file_prefix = "531_V_45C01"

# Step 2: Handle Missing Values
print("Missing values:")
print(df.isnull().sum())

# Step 3: Prepare Features and Target
target = 'SOH'  # 目标变量

# 移除RPT列，不再考虑为特征
if 'RPT' in df.columns:
    df = df.drop('RPT', axis=1)

X = df.drop(target, axis=1)
y = df[target]

# Step 4: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=42)

# 创建保存目录
save_dir = r"C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\531_EIS_state_V_45C01\SOH_XGBoostShap\DRT"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# 定义颜色方案
colors = {
    'positive': '#D12B41',  # 红色，用于正向影响
    'negative': '#3361E1',  # 蓝色，用于负向影响
    'neutral': '#047E59',  # 绿色，用于中性/基准线
    'highlight': '#F7A614'  # 橙色，用于突出显示
}


# 创建训练和预测模型的函数
def train_xgb_model(X_train, y_train, X_test, y_test, params=None, num_rounds=500):
    if params is None:
        params = {
            'objective': 'reg:squarederror',
            'eval_metric': 'rmse',
            'learning_rate': 0.1,
            'max_depth': 6,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'alpha': 0,
            'lambda': 1
        }

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dtest = xgb.DMatrix(X_test, label=y_test)

    watchlist = [(dtrain, 'train'), (dtest, 'test')]
    model = xgb.train(
        params,
        dtrain,
        num_rounds,
        evals=watchlist,
        early_stopping_rounds=50,
        verbose_eval=50
    )

    preds = model.predict(dtest)
    rmse = sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    return model, preds, rmse, r2


# 改进的绘图及保存函数
def save_figure(fig, filename, tight=True, dpi=600):
    fig_path_base = os.path.join(save_dir, f"{file_prefix}_{filename}")
    if tight:
        plt.tight_layout()
    # fig_peise.savefig(fig_path_base + ".tif", dpi=dpi, bbox_inches='tight')
    fig.savefig(fig_path_base + ".png", dpi=dpi, bbox_inches='tight')
    print(f"Figure saved to: {fig_path_base}.tif")
    plt.close(fig)


# 保存表格数据的函数
def save_table(df, filename):
    table_path = os.path.join(save_dir, f"{file_prefix}_{filename}.xlsx")
    df.to_excel(table_path, index=True)
    print(f"Table saved to: {table_path}")


# B: 使用XGBoost模型训练和评估
params = {
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',
    'learning_rate': 0.1,
    'max_depth': 6,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'alpha': 0,
    'lambda': 1
}

print("Training XGBoost model with all features...")
model, preds, rmse, r2 = train_xgb_model(X_train, y_train, X_test, y_test, params)
print(f"All features - RMSE: {rmse:.4f}, R²: {r2:.4f}")

# Step 9: 特征重要性可视化 (改进版)
# 获取XGBoost模型中使用的特征及其重要性
feature_importances = model.get_score(importance_type='gain')

# 获取所有原始特征名
all_features = X_train.columns.tolist()

# 创建完整特征重要性字典，包括未使用特征（重要性设为0）
complete_importances = {feature: feature_importances.get(feature, 0) for feature in all_features}

# 按重要性排序
sorted_idx = np.argsort(list(complete_importances.values()))[::-1]
sorted_features = [list(complete_importances.keys())[i] for i in sorted_idx]
sorted_importance = [list(complete_importances.values())[i] for i in sorted_idx]

# 保存完整特征重要性表格
fi_df = pd.DataFrame({
    'Feature': sorted_features,
    'Importance': sorted_importance,
    'Used_in_Model': [importance > 0 for importance in sorted_importance]  # 添加标记指示特征是否被使用
})
save_table(fi_df, "feature_importance")

# 计算特征利用率
used_features_count = sum(1 for imp in sorted_importance if imp > 0)
print(f"特征利用率: {used_features_count}/{len(all_features)} ({used_features_count/len(all_features):.1%})")

# 计算需要保留的前20%的特征数量
top_features_count = int(len(sorted_features) * 0.2)
top_features = sorted_features[:top_features_count]
top_importance = sorted_importance[:top_features_count]

# 保存顶部特征表格
top_fi_df = pd.DataFrame({
    'Feature': top_features,
    'Importance': top_importance
})
save_table(top_fi_df, "top_feature_importance")

# 绘制特征重要性图
fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(top_features, top_importance, color=colors['negative'])
plt.xticks(rotation=90, fontname="Arial")
plt.title('Top 20% Feature Importances', fontsize=12, fontname="Arial")
plt.xlabel('Features', fontsize=10, fontname="Arial")
plt.ylabel('Importance', fontsize=10, fontname="Arial")
save_figure(fig, "top_FI")

# Step 9.5: Permutation Importance 分析
print("Computing permutation importance...")


# 创建XGBoost预测器包装类
class XGBWrapper:
    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        return self

    def predict(self, X):
        dtest = xgb.DMatrix(X)
        return self.model.predict(dtest)

    def score(self, X, y):
        dtest = xgb.DMatrix(X)
        preds = self.model.predict(dtest)
        return -mean_squared_error(y, preds)


# 包装XGBoost模型并计算Permutation Importance
wrapped_model = XGBWrapper(model)
result = permutation_importance(
    wrapped_model, X_test, y_test,
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

# 创建Permutation Importance数据框
perm_importance_df = pd.DataFrame({
    'Feature': X_test.columns,
    'Importance': result.importances_mean,
    'Std': result.importances_std
}).sort_values('Importance', ascending=False)

# # 首先过滤掉重要性为0的特征
# perm_importance_df = perm_importance_df[perm_importance_df['Importance'] > 0].copy()

# 保存Permutation Importance表格
save_table(perm_importance_df, "permutation_importance")

# 计算需要显示的前20%特征数量
perm_top_n_display = int(len(perm_importance_df) * 0.2)
print(f"Displaying top {perm_top_n_display} features ({perm_top_n_display/len(perm_importance_df):.1%}) by permutation importance")

fig, ax = plt.subplots(figsize=(10, 8))
y_pos = np.arange(perm_top_n_display)

# ax.barh(y_pos, perm_importance_df['Importance'].values[:perm_top_n_display],
#         xerr=perm_importance_df['Std'].values[:perm_top_n_display], align='center',
#         color=colors['negative'], ecolor='black', alpha=0.8)
# ax.set_yticks(y_pos)
# ax.set_yticklabels(perm_importance_df['Feature'].values[:perm_top_n_display], fontname="Arial")
# ax.set_xlabel('Permutation Importance (decrease in model score)', fontsize=12, fontname="Arial")
# ax.set_title(f'Top 20% Permutation Feature Importance', fontsize=14, fontname="Arial")
# save_figure(fig_peise, "permutation_importance")

# 比较两种特征重要性方法
common_features = set(sorted_features) & set(perm_importance_df['Feature'].values)
print(f"Number of common features between XGBoost and Permutation importance: {len(common_features)}")

# 创建比较数据框
compare_df = pd.DataFrame(index=list(common_features))
compare_df['XGBoost Importance'] = pd.Series({f: feature_importances.get(f, 0) for f in common_features})
compare_df['Permutation Importance'] = pd.Series(
    {f: perm_importance_df[perm_importance_df['Feature'] == f]['Importance'].values[0]
    if f in perm_importance_df['Feature'].values else 0
     for f in common_features})

# 标准化两个重要性度量
compare_df['XGBoost Importance'] = compare_df['XGBoost Importance'] / compare_df['XGBoost Importance'].max()
compare_df['Permutation Importance'] = compare_df['Permutation Importance'] / compare_df['Permutation Importance'].max()
compare_df = compare_df.sort_values('Permutation Importance', ascending=False).head(20)

# 保存特征重要性比较表格
save_table(compare_df, "importance_comparison")

# 可视化比较
fig, ax = plt.subplots(figsize=(7, 5.25))
compare_df.plot(kind='barh', figsize=(7, 5.25), ax=ax)
ax.set_xlabel('Normalized Importance', fontsize=12, fontname="Arial")
ax.set_title('XGBoost vs Permutation Feature Importance', fontsize=14, fontname="Arial")
ax.legend(loc='lower right', prop={'family': 'Arial'})
save_figure(fig, "importance_comparison")

# 基于Permutation Importance选择特征
perm_top_features_count = int(len(perm_importance_df) * 0.2)
perm_top_features = perm_importance_df['Feature'].values[:perm_top_features_count]
print(f"Number of features selected based on Permutation Importance: {len(perm_top_features)}")

# 保存Permutation top特征表格
perm_top_df = pd.DataFrame({
    'Feature': perm_top_features,
    'Importance': perm_importance_df['Importance'].values[:perm_top_features_count]
})
save_table(perm_top_df, "permutation_top_features")

# 训练基于Permutation Importance特征的模型
print("Training model with Permutation Importance selected features...")
X_train_perm = X_train[perm_top_features]
X_test_perm = X_test[perm_top_features]
model_perm, preds_perm, rmse_perm, r2_perm = train_xgb_model(X_train_perm, y_train, X_test_perm, y_test, params)
print(f"Permutation-based Feature Selection - RMSE: {rmse_perm:.4f}, R²: {r2_perm:.4f}")

# 训练使用XGBoost重要性选择的特征的模型
print("Training model with XGBoost selected features...")
X_train_top = X_train[top_features]
X_test_top = X_test[top_features]
model_top, preds_top, rmse_top, r2_top = train_xgb_model(X_train_top, y_train, X_test_top, y_test, params)
print(f"XGBoost Top features model - RMSE: {rmse_top:.4f}, R²: {r2_top:.4f}")

# 创建一个表格存储不同模型的性能
performance_df = pd.DataFrame({
    'Model': ['All Features', 'XGBoost Top 20%', 'Permutation Top 20%'],
    'RMSE': [rmse, rmse_top, rmse_perm],
    'R²': [r2, r2_top, r2_perm]
})
save_table(performance_df, "model_performance")

# D: 特征交互分析
# SHAP值分析
print("Creating SHAP values analysis...")
explainer = shap.TreeExplainer(model_top)
shap_values = explainer.shap_values(X_test_top)

# 保存SHAP值
shap_df = pd.DataFrame(
    shap_values,
    columns=X_test_top.columns
)
save_table(shap_df, "shap_values")

# 绘制SHAP摘要图
fig, ax = plt.subplots(figsize=(10, 8))
shap.summary_plot(shap_values, X_test_top, show=False)
ax.set_title("SHAP Summary Plot", fontsize=14, fontname="Arial")
for text in ax.get_xticklabels() + ax.get_yticklabels():
    text.set_fontname("Arial")
save_figure(fig, "top_shap")

# 绘制SHAP瀑布图
fig, ax = plt.subplots(figsize=(10, 8))
shap.plots._waterfall.waterfall_legacy(explainer.expected_value, shap_values[0],   #shap_values[0]为测试集第一个样本的各特征对预测结果的贡献
                                       feature_names=X_test_top.columns, show=False)
ax.set_title("SHAP Waterfall Plot", fontsize=14, fontname="Arial")
for text in ax.get_xticklabels() + ax.get_yticklabels():
    text.set_fontname("Arial")
save_figure(fig, "top_shap_waterfall_1")

# 特征交互分析
top5_features = top_features[:5] if len(top_features) >= 5 else top_features

# 初始化特征对的交互强度矩阵
interaction_values = np.zeros((len(top5_features), len(top5_features)))

# 计算交互效应
if len(top5_features) >= 2:
    # 选择样本用于计算交互
    sample_size = min(50, len(X_test_top))
    sample_indices = np.random.choice(len(X_test_top), sample_size, replace=False)
    X_sample = X_test_top.iloc[sample_indices]

    # 计算相关性矩阵
    for i, feat1 in enumerate(top5_features):
        for j, feat2 in enumerate(top5_features):
            if i < j:  # 仅计算上三角矩阵
                interaction_strength = np.abs(X_sample[feat1].corr(X_sample[feat2]))
                # 存储交互强度
                interaction_values[i, j] = interaction_strength
                interaction_values[j, i] = interaction_strength  # 对称

    # 保存特征交互强度矩阵
    interaction_df = pd.DataFrame(
        interaction_values,
        index=top5_features,
        columns=top5_features
    )
    save_table(interaction_df, "feature_interaction_matrix")

# 绘制交互热图
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(interaction_values, annot=True, fmt=".3f",
            xticklabels=top5_features, yticklabels=top5_features,
            cmap="YlGnBu", ax=ax)
ax.set_title("Feature Correlation Strength", fontsize=14, fontname="Arial")
save_figure(fig, "feature_interaction_heatmap")

# 为主要特征绘制SHAP依赖图
for feature in top5_features:
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.dependence_plot(feature, shap_values, X_test_top, show=False, ax=ax)
    ax.set_title(f"SHAP Dependence: {feature}", fontsize=14, fontname="Arial")
    ax.set_xlabel(feature, fontsize=12, fontname="Arial")
    ax.set_ylabel(f"SHAP value for {feature}", fontsize=12, fontname="Arial")
    save_figure(fig, f"top_shap_dependence_{feature}")

# 绘制特征交互效应图
if len(top5_features) >= 2:
    feature1, feature2 = top5_features[0], top5_features[1]

    # 交互效应散点图
    fig, ax = plt.subplots(figsize=(10, 8))
    # 计算总SHAP值
    shap_values_aggregated = np.sum(shap_values, axis=1)
    scatter = ax.scatter(X_test_top[feature1], X_test_top[feature2],
                         c=shap_values_aggregated, cmap='coolwarm', s=50, alpha=0.7)
    fig.colorbar(scatter, label='Total SHAP value')
    ax.set_xlabel(feature1, fontsize=12, fontname="Arial")
    ax.set_ylabel(feature2, fontsize=12, fontname="Arial")
    ax.set_title(f"Interaction Effect: {feature1} vs {feature2}", fontsize=14, fontname="Arial")
    ax.grid(True, linestyle='--', alpha=0.5)
    save_figure(fig, f"interaction_{feature1}_{feature2}")

    # SHAP交互分析
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.dependence_plot(
        feature1,
        shap_values,
        X_test_top,
        interaction_index=feature2,
        ax=ax,
        show=False
    )
    ax.set_title(f"SHAP Interaction: {feature1} with {feature2}", fontsize=14, fontname="Arial")
    save_figure(fig, f"shap_interaction_{feature1}_{feature2}")

# # 绘制特征对SOH的边际贡献图
# feature_importance_df = pd.DataFrame({
#     'Feature': top_features,
#     'Importance': top_importance
# })
#
# fig_peise, ax = plt.subplots(figsize=(10, 6))
# sns.barplot(x='Importance', y='Feature', data=feature_importance_df.sort_values('Importance', ascending=False), ax=ax)
# ax.set_title('Feature Contributions to SOH Prediction', fontsize=14, fontname="Arial")
# ax.set_xlabel('Feature Importance', fontsize=12, fontname="Arial")
# ax.set_ylabel('Feature', fontsize=12, fontname="Arial")
# save_figure(fig_peise, "feature_contributions")

# 创建特征对交互贡献的可视化
if len(top5_features) >= 2:
    interaction_data = []
    for i, feat1 in enumerate(top5_features):
        for j, feat2 in enumerate(top5_features):
            if i < j:  # 避免重复
                interaction_data.append({
                    'Feature Pair': f"{feat1} × {feat2}",
                    'Interaction Strength': interaction_values[i, j]
                })

    interaction_df = pd.DataFrame(interaction_data).sort_values('Interaction Strength', ascending=False)
    # 保存特征对交互强度
    save_table(interaction_df, "feature_pair_interaction")

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(x='Interaction Strength', y='Feature Pair', data=interaction_df, ax=ax)
    ax.set_title('Feature Pair Correlation Strength', fontsize=14, fontname="Arial")
    ax.set_xlabel('Correlation Strength', fontsize=12, fontname="Arial")
    ax.set_ylabel('Feature Pair', fontsize=12, fontname="Arial")
    save_figure(fig, "feature_pair_interaction")

# 模型性能比较
performance = {
    'Model': ['All Features', 'XGBoost Top 20%', 'Permutation Top 20%'],
    'RMSE': [rmse, rmse_top, rmse_perm],
    'R²': [r2, r2_top, r2_perm]
}

df_perf = pd.DataFrame(performance)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
# RMSE比较
sns.barplot(x='Model', y='RMSE', data=df_perf,
            hue='Model',  # 将x变量同时作为hue
            legend=False,  # 不显示图例（因为它会重复x轴标签）
            palette=[colors['negative'], colors['positive'], colors['neutral']], ax=ax1)
ax1.set_title('RMSE Comparison', fontsize=12, fontname="Arial")
ax1.set_ylabel('RMSE (lower is better)', fontsize=10, fontname="Arial")
ax1.tick_params(axis='x', rotation=45, labelsize=9)

# R²比较
sns.barplot(x='Model', y='R²', data=df_perf,
            hue='Model',  # 将x变量同时作为hue
            legend=False,  # 不显示图例（因为它会重复x轴标签）
            palette=[colors['negative'], colors['positive'], colors['neutral']], ax=ax2)
ax2.set_title('R² Comparison', fontsize=12, fontname="Arial")
ax2.set_ylabel('R² (higher is better)', fontsize=10, fontname="Arial")
ax2.tick_params(axis='x', rotation=45, labelsize=9)

save_figure(fig, "model_performance_comparison")

# 单独绘制每个模型的SOH预测效果图并保存表格
# 1. 全部特征
fig, ax = plt.subplots(figsize=(8, 6))
sns.scatterplot(x=y_test, y=preds, color=colors['negative'], alpha=0.6, edgecolor=None,
                label='Observed vs Predicted', ax=ax)
sns.regplot(x=y_test, y=preds, scatter=False, color=colors['positive'], label='regression line', ax=ax)
max_val = max(max(y_test), max(preds))
min_val = min(min(y_test), min(preds))
ax.plot([min_val, max_val], [min_val, max_val], color=colors['neutral'], linestyle='--',
        label='ideal reference line (y=x)')
ax.set_title('Observed vs Predicted SOH Values (All Features)', fontsize=12, fontname="Arial")
ax.set_xlabel('Observed SOH values', fontsize=10, fontname="Arial")
ax.set_ylabel('Predicted SOH values', fontsize=10, fontname="Arial")
ax.text(0.05, 0.95, f'RMSE: {rmse:.4f}\nR²: {r2:.4f}', transform=ax.transAxes,
        verticalalignment='top', fontsize=10, fontname="Arial",
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
ax.legend(prop={'family': 'Arial'})
save_figure(fig, "all_observed_vs_predicted_soh")

# 保存预测结果
pred_df_all = pd.DataFrame({
    'Observed': y_test,
    'Predicted': preds,
    'Error': y_test - preds
})
save_table(pred_df_all, "all_features_predictions")

# 2. XGBoost Top特征
fig, ax = plt.subplots(figsize=(8, 6))
sns.scatterplot(x=y_test, y=preds_top, color=colors['negative'], alpha=0.6, edgecolor=None,
                label='Observed vs Predicted', ax=ax)
sns.regplot(x=y_test, y=preds_top, scatter=False, color=colors['positive'], label='regression line', ax=ax)
max_val = max(max(y_test), max(preds_top))
min_val = min(min(y_test), min(preds_top))
ax.plot([min_val, max_val], [min_val, max_val], color=colors['neutral'], linestyle='--',
        label='ideal reference line (y=x)')
ax.set_title('Observed vs Predicted SOH Values (XGBoost Top Features)', fontsize=12, fontname="Arial")
ax.set_xlabel('Observed SOH values', fontsize=10, fontname="Arial")
ax.set_ylabel('Predicted SOH values', fontsize=10, fontname="Arial")
ax.text(0.05, 0.95, f'RMSE: {rmse_top:.4f}\nR²: {r2_top:.4f}', transform=ax.transAxes,
        verticalalignment='top', fontsize=10, fontname="Arial",
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
ax.legend(prop={'family': 'Arial'})
save_figure(fig, "top_observed_vs_predicted_soh")

# 保存预测结果
pred_df_top = pd.DataFrame({
    'Observed': y_test,
    'Predicted': preds_top,
    'Error': y_test - preds_top
})
save_table(pred_df_top, "xgboost_top_features_predictions")

# 3. Permutation Top特征
fig, ax = plt.subplots(figsize=(8, 6))
sns.scatterplot(x=y_test, y=preds_perm, color=colors['negative'], alpha=0.6, edgecolor=None,
                label='Observed vs Predicted', ax=ax)
sns.regplot(x=y_test, y=preds_perm, scatter=False, color=colors['positive'], label='regression line', ax=ax)
max_val = max(max(y_test), max(preds_perm))
min_val = min(min(y_test), min(preds_perm))
ax.plot([min_val, max_val], [min_val, max_val], color=colors['neutral'], linestyle='--',
        label='ideal reference line (y=x)')
ax.set_title('Observed vs Predicted SOH Values (Permutation Top Features)', fontsize=12, fontname="Arial")
ax.set_xlabel('Observed SOH values', fontsize=10, fontname="Arial")
ax.set_ylabel('Predicted SOH values', fontsize=10, fontname="Arial")
ax.text(0.05, 0.95, f'RMSE: {rmse_perm:.4f}\nR²: {r2_perm:.4f}', transform=ax.transAxes,
        verticalalignment='top', fontsize=10, fontname="Arial",
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
ax.legend(prop={'family': 'Arial'})
save_figure(fig, "perm_observed_vs_predicted_soh")

# 保存预测结果
pred_df_perm = pd.DataFrame({
    'Observed': y_test,
    'Predicted': preds_perm,
    'Error': y_test - preds_perm
})
save_table(pred_df_perm, "permutation_top_features_predictions")

# 特征选择稳定性分析
xgb_top_set = set(top_features)
perm_top_set = set(perm_top_features)
jaccard_similarity = len(xgb_top_set.intersection(perm_top_set)) / len(xgb_top_set.union(perm_top_set))

# 保存特征选择比较结果
feature_selection_df = pd.DataFrame({
    'Method': ['XGBoost', 'Permutation', 'Common'],
    'Feature Count': [len(xgb_top_set), len(perm_top_set), len(xgb_top_set.intersection(perm_top_set))],
    'Jaccard Similarity': [jaccard_similarity, jaccard_similarity, jaccard_similarity]
})
save_table(feature_selection_df, "feature_selection_comparison")

# Venn图比较
fig, ax = plt.subplots(figsize=(8, 6))
venn2([xgb_top_set, perm_top_set],
      set_labels=('XGBoost Top Features', 'Permutation Top Features'), ax=ax)
ax.set_title('Feature Selection Stability Analysis', fontsize=14, fontname="Arial")
plt.text(0, -0.2, f"Jaccard Similarity: {jaccard_similarity:.4f}",
         fontsize=12, fontname="Arial", ha='center')
save_figure(fig, "feature_selection_stability")

# 共同选择的特征分析
common_features = xgb_top_set.intersection(perm_top_set)
print(f"Number of common features selected by both methods: {len(common_features)}")

if len(common_features) > 0:
    # 保存共同特征列表
    common_features_df = pd.DataFrame({'Common Features': list(common_features)})
    save_table(common_features_df, "common_features_list")

    # 提取共同特征的重要性值
    common_feat_df = pd.DataFrame({
        'Feature': list(common_features),
        'XGBoost Importance': [feature_importances.get(f, 0) for f in common_features],
        'Permutation Importance': [perm_importance_df[perm_importance_df['Feature'] == f]['Importance'].values[0]
                                   if f in perm_importance_df['Feature'].values else 0
                                   for f in common_features]
    })

    # 标准化重要性值
    common_feat_df['XGBoost Importance'] = common_feat_df['XGBoost Importance'] / common_feat_df[
        'XGBoost Importance'].max()
    common_feat_df['Permutation Importance'] = common_feat_df['Permutation Importance'] / common_feat_df[
        'Permutation Importance'].max()
    common_feat_df['Average Importance'] = (common_feat_df['XGBoost Importance'] + common_feat_df[
        'Permutation Importance']) / 2
    common_feat_df = common_feat_df.sort_values('Average Importance', ascending=False)

    # 保存共同特征重要性
    save_table(common_feat_df, "common_features_importance")

    # 可视化共同特征的重要性
    top_n = min(20, len(common_features))
    top_common = common_feat_df.head(top_n)

    fig, ax = plt.subplots(figsize=(12, max(6, top_n * 0.3)))
    top_common[['XGBoost Importance', 'Permutation Importance']].plot(
        kind='barh', figsize=(12, max(6, top_n * 0.3)), ax=ax)
    ax.set_yticks(range(len(top_common)))
    ax.set_yticklabels(top_common['Feature'], fontname="Arial")
    ax.set_xlabel('Normalized Importance', fontsize=12, fontname="Arial")
    ax.set_title('Common Features Selected by Both Methods', fontsize=14, fontname="Arial")
    ax.legend(loc='lower right', prop={'family': 'Arial'})
    save_figure(fig, "common_features")

    # 训练仅使用共同特征的模型
    print("Training model with common features...")
    X_train_common = X_train[list(common_features)]
    X_test_common = X_test[list(common_features)]
    model_common, preds_common, rmse_common, r2_common = train_xgb_model(
        X_train_common, y_train, X_test_common, y_test, params)
    print(f"Common Features Model - RMSE: {rmse_common:.4f}, R²: {r2_common:.4f}")

    # 保存共同特征模型的预测结果
    pred_df_common = pd.DataFrame({
        'Observed': y_test,
        'Predicted': preds_common,
        'Error': y_test - preds_common
    })
    save_table(pred_df_common, "common_features_predictions")

    # 绘制共同特征模型的SOH预测效果图
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(x=y_test, y=preds_common, color=colors['negative'], alpha=0.6, edgecolor=None,
                    label='Observed vs Predicted', ax=ax)
    sns.regplot(x=y_test, y=preds_common, scatter=False, color=colors['positive'], label='regression line', ax=ax)
    max_val = max(max(y_test), max(preds_common))
    min_val = min(min(y_test), min(preds_common))
    ax.plot([min_val, max_val], [min_val, max_val], color=colors['neutral'], linestyle='--',
            label='ideal reference line (y=x)')
    ax.set_title('Observed vs Predicted SOH Values (Common Features)', fontsize=12, fontname="Arial")
    ax.set_xlabel('Observed SOH values', fontsize=10, fontname="Arial")
    ax.set_ylabel('Predicted SOH values', fontsize=10, fontname="Arial")
    ax.text(0.05, 0.95, f'RMSE: {rmse_common:.4f}\nR²: {r2_common:.4f}', transform=ax.transAxes,
            verticalalignment='top', fontsize=10, fontname="Arial",
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
    ax.legend(prop={'family': 'Arial'})
    save_figure(fig, "common_observed_vs_predicted_soh")

    # 更新性能比较
    performance_updated = {
        'Model': ['All Features', 'XGBoost Top 20%', 'Permutation Top 20%', 'Common Features'],
        'RMSE': [rmse, rmse_top, rmse_perm, rmse_common],
        'R²': [r2, r2_top, r2_perm, r2_common]
    }
    df_perf_updated = pd.DataFrame(performance_updated)

    # 保存更新后的性能比较
    save_table(df_perf_updated, "all_models_performance_comparison")

    # 绘制更新后的性能比较图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # RMSE比较
    sns.barplot(x='Model', y='RMSE', data=df_perf_updated,
                hue='Model',  # 将x变量同时作为hue
                legend=False,  # 不显示图例（因为它会重复x轴标签）
                palette=[colors['negative'], colors['positive'], colors['neutral'], colors['highlight']], ax=ax1)
    ax1.set_title('RMSE Comparison (All Models)', fontsize=12, fontname="Arial")
    ax1.set_ylabel('RMSE (lower is better)', fontsize=10, fontname="Arial")
    ax1.tick_params(axis='x', rotation=45, labelsize=9)

    # R²比较
    sns.barplot(x='Model', y='R²', data=df_perf_updated,
                hue='Model',  # 将x变量同时作为hue
                legend=False,  # 不显示图例（因为它会重复x轴标签）
                palette=[colors['negative'], colors['positive'], colors['neutral'], colors['highlight']], ax=ax2)
    ax2.set_title('R² Comparison (All Models)', fontsize=12, fontname="Arial")
    ax2.set_ylabel('R² (higher is better)', fontsize=10, fontname="Arial")
    ax2.tick_params(axis='x', rotation=45, labelsize=9)

    save_figure(fig, "all_models_comparison")

# SOH学习曲线分析 - 简化计算以避免重复
print("Computing learning curves...")

# 手动计算学习曲线函数
def manual_learning_curve(X, y, train_sizes, cv=8):
    n_samples = len(X)
    train_sizes_abs = np.round(train_sizes * n_samples).astype(int)

    train_scores = np.zeros((len(train_sizes_abs), cv))
    test_scores = np.zeros((len(train_sizes_abs), cv))

    cv_splitter = ShuffleSplit(n_splits=cv, test_size=0.3, random_state=42)

    for i, train_size in enumerate(train_sizes_abs):
        print(f"Processing train size: {train_size}/{n_samples} samples")

        for j, (train_idx, test_idx) in enumerate(cv_splitter.split(X)):
            print(f"  Fold {j + 1}/{cv}")

            if train_size < len(train_idx):
                train_subset_idx = np.random.choice(train_idx, train_size, replace=False)
            else:
                train_subset_idx = train_idx

            X_train_fold = X.iloc[train_subset_idx]
            y_train_fold = y.iloc[train_subset_idx]
            X_test_fold = X.iloc[test_idx]
            y_test_fold = y.iloc[test_idx]

            dtrain = xgb.DMatrix(X_train_fold, label=y_train_fold)
            dtest = xgb.DMatrix(X_test_fold, label=y_test_fold)
            model = xgb.train(
                params,
                dtrain,
                num_boost_round=100,
                verbose_eval=False
            )

            train_preds = model.predict(dtrain)
            test_preds = model.predict(dtest)

            train_rmse = np.sqrt(mean_squared_error(y_train_fold, train_preds))
            test_rmse = np.sqrt(mean_squared_error(y_test_fold, test_preds))

            train_scores[i, j] = train_rmse
            test_scores[i, j] = test_rmse

    return train_sizes, train_scores, test_scores

# 减少学习曲线计算的点数
train_sizes = np.linspace(0.1, 1.0, 10)

# 计算学习曲线
print("Computing learning curves for all features...")
train_sizes_all, train_scores_all, test_scores_all = manual_learning_curve(
    X_train, y_train, train_sizes, cv=5)

print("Computing learning curves for top features...")
train_sizes_top, train_scores_top, test_scores_top = manual_learning_curve(
    X_train_top, y_train, train_sizes, cv=5)

# 计算均值和标准差
train_rmse_all_mean = train_scores_all.mean(axis=1)
train_rmse_all_std = train_scores_all.std(axis=1)
test_rmse_all_mean = test_scores_all.mean(axis=1)
test_rmse_all_std = test_scores_all.std(axis=1)

train_rmse_top_mean = train_scores_top.mean(axis=1)
train_rmse_top_std = train_scores_top.std(axis=1)
test_rmse_top_mean = test_scores_top.mean(axis=1)
test_rmse_top_std = test_scores_top.std(axis=1)

# 保存学习曲线数据
learning_curve_df = pd.DataFrame({
    'Training Size (%)': train_sizes * 100,
    'All Features Train RMSE': train_rmse_all_mean,
    'All Features Train RMSE Std': train_rmse_all_std,
    'All Features Test RMSE': test_rmse_all_mean,
    'All Features Test RMSE Std': test_rmse_all_std,
    'Top Features Train RMSE': train_rmse_top_mean,
    'Top Features Train RMSE Std': train_rmse_top_std,
    'Top Features Test RMSE': test_rmse_top_mean,
    'Top Features Test RMSE Std': test_rmse_top_std
})
save_table(learning_curve_df, "learning_curves_data")

# 绘制学习曲线
train_sizes_abs_all = (train_sizes * len(X_train)).astype(int)
train_sizes_abs_top = (train_sizes * len(X_train_top)).astype(int)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

# # 全部特征的学习曲线
# ax1.set_title("Learning Curves (All Features)", fontsize=14, fontname="Arial")
# ax1.grid(True, linestyle='--', alpha=0.5)
# ax1.set_xlabel("Training Examples", fontsize=12, fontname="Arial")
# ax1.set_ylabel("RMSE", fontsize=12, fontname="Arial")
# ax1.plot(train_sizes_abs_all, train_rmse_all_mean, 'o-', color=colors['negative'], label="Training score")
# ax1.plot(train_sizes_abs_all, test_rmse_all_mean, 'o-', color=colors['positive'], label="Cross-validation score")
# ax1.fill_between(train_sizes_abs_all,
#                  train_rmse_all_mean - train_rmse_all_std,
#                  train_rmse_all_mean + train_rmse_all_std,
#                  alpha=0.1, color=colors['negative'])
# ax1.fill_between(train_sizes_abs_all,
#                  test_rmse_all_mean - test_rmse_all_std,
#                  test_rmse_all_mean + test_rmse_all_std,
#                  alpha=0.1, color=colors['positive'])
# ax1.legend(loc="best", prop={'family': 'Arial'})
#
# # 顶部特征的学习曲线
# ax2.set_title("Learning Curves (Top 20% Features)", fontsize=14, fontname="Arial")
# ax2.grid(True, linestyle='--', alpha=0.5)
# ax2.set_xlabel("Training Examples", fontsize=12, fontname="Arial")
# ax2.set_ylabel("RMSE", fontsize=12, fontname="Arial")
# ax2.plot(train_sizes_abs_top, train_rmse_top_mean, 'o-', color=colors['negative'], label="Training score")
# ax2.plot(train_sizes_abs_top, test_rmse_top_mean, 'o-', color=colors['positive'], label="Cross-validation score")
# ax2.fill_between(train_sizes_abs_top,
#                  train_rmse_top_mean - train_rmse_top_std,
#                  train_rmse_top_mean + train_rmse_top_std,
#                  alpha=0.1, color=colors['negative'])
# ax2.fill_between(train_sizes_abs_top,
#                  test_rmse_top_mean - test_rmse_top_std,
#                  test_rmse_top_mean + test_rmse_top_std,
#                  alpha=0.1, color=colors['positive'])
# ax2.legend(loc="best", prop={'family': 'Arial'})
#
# save_figure(fig_peise, "learning_curves")

# 学习曲线比较图
fig, ax = plt.subplots(figsize=(10, 6))
ax.set_title("Learning Curve Comparison", fontsize=14, fontname="Arial")
ax.grid(True, linestyle='--', alpha=0.5)
ax.set_xlabel("Training Examples (%)", fontsize=12, fontname="Arial")
ax.set_ylabel("RMSE", fontsize=12, fontname="Arial")

train_sizes_percent = train_sizes * 100

ax.plot(train_sizes_percent, test_rmse_all_mean, '-o', color=colors['negative'], label="Validation (All Features)")
ax.plot(train_sizes_percent, test_rmse_top_mean, '-o', color=colors['positive'], label="Validation (Top Features)")

ax.fill_between(train_sizes_percent,
                test_rmse_all_mean - test_rmse_all_std,
                test_rmse_all_mean + test_rmse_all_std,
                alpha=0.1, color=colors['negative'])
ax.fill_between(train_sizes_percent,
                test_rmse_top_mean - test_rmse_top_std,
                test_rmse_top_mean + test_rmse_top_std,
                alpha=0.1, color=colors['positive'])

ax.legend(loc="best", prop={'family': 'Arial'})
save_figure(fig, "learning_curves_comparison")

# 训练样本量与模型性能关系图
fig, ax1 = plt.subplots(figsize=(10, 6))
ax1.set_title("Training Size vs. Model Performance", fontsize=14, fontname="Arial")
ax1.grid(True, linestyle='--', alpha=0.5)
ax1.set_xlabel("Training Examples (%)", fontsize=12, fontname="Arial")
ax1.set_ylabel("RMSE", fontsize=12, fontname="Arial")

feature_ratio = len(top_features) / len(X_train.columns)

ax1.plot(train_sizes_percent, test_rmse_all_mean, 'o-', color=colors['negative'], label="RMSE (All Features)")
ax1.plot(train_sizes_percent, test_rmse_top_mean, 'o-', color=colors['positive'], label="RMSE (Top Features)")

ax2 = ax1.twinx()
ax2.set_ylabel('Feature Reduction Ratio', fontsize=12, fontname="Arial")
ax2.axhline(y=feature_ratio, color=colors['neutral'], linestyle='--',
            label=f"Feature Ratio ({feature_ratio:.2f})")
ax2.set_ylim([0, 1.1])

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="best", prop={'family': 'Arial'})

save_figure(fig, "performance_vs_training_size")

# 过拟合/欠拟合分析图
fig, ax = plt.subplots(figsize=(10, 6))
ax.set_title("Overfitting/Underfitting Analysis", fontsize=14, fontname="Arial")
ax.grid(True, linestyle='--', alpha=0.5)
ax.set_xlabel("Training Data Size (%)", fontsize=12, fontname="Arial")
ax.set_ylabel("RMSE Gap (Train - Validation)", fontsize=12, fontname="Arial")

overfitting_gap_all = test_rmse_all_mean - train_rmse_all_mean
overfitting_gap_top = test_rmse_top_mean - train_rmse_top_mean

# 保存过拟合/欠拟合分析数据
overfitting_df = pd.DataFrame({
    'Training Size (%)': train_sizes_percent,
    'All Features RMSE Gap': overfitting_gap_all,
    'Top Features RMSE Gap': overfitting_gap_top
})
save_table(overfitting_df, "overfitting_analysis_data")

x = np.arange(len(train_sizes_percent))
width = 0.35

ax.bar(x - width / 2, overfitting_gap_all, width, color=colors['negative'], label="All Features")
ax.bar(x + width / 2, overfitting_gap_top, width, color=colors['positive'], label="Top Features")

ax.set_xticks(x)
ax.set_xticklabels([f"{int(size)}%" for size in train_sizes_percent], fontname="Arial")

ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)

if max(overfitting_gap_all) > 0 or max(overfitting_gap_top) > 0:
    ax.text(len(train_sizes_percent) - 1.5, max(max(overfitting_gap_all), max(overfitting_gap_top)) * 0.9,
            "Overfitting", fontsize=12, fontname="Arial",
            color='red', ha='center', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
if min(overfitting_gap_all) < 0 or min(overfitting_gap_top) < 0:
    ax.text(len(train_sizes_percent) - 1.5, min(min(overfitting_gap_all), min(overfitting_gap_top)) * 0.9,
            "Underfitting", fontsize=12, fontname="Arial",
            color='blue', ha='center', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))

ax.legend(loc="best", prop={'family': 'Arial'})
save_figure(fig, "overfitting_analysis")

print("All analyses and visualizations completed!")