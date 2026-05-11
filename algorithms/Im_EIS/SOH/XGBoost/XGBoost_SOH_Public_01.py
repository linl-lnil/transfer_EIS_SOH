import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.model_selection import train_test_split, ShuffleSplit
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb

plt.close('all')

# A: 读取数据，划分数据集
# Step 1: Load Data
file_path = r'C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\521_EIS_state_V_35C01\521_EIS_state_V_35C01_EIS_DRT_correlation_10.xlsx'
df = pd.read_excel(file_path, sheet_name='Sheet1')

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

# Step 7: 训练XGBoost模型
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
# Step 8: 评估模型
preds = model.predict(dtest)
rmse = mean_squared_error(y_test, preds) ** 0.5
r2 = r2_score(y_test, preds)
print(f"RMSE: {rmse}")
print(f"R²: {r2}")

# Step 9: 特征重要性可视化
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
plt.title('Top 34.1% Feature Importances', fontsize=12, fontname="Arial")

# 保存特征重要性图
save_dir = r"C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\521_EIS_state_V_35C01\SOH_XGBoostShap\re010"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)
feature_importance_path = os.path.join(save_dir, "521_V_35C01_top_FI.png")
plt.tight_layout()
plt.savefig(feature_importance_path, dpi=600, bbox_inches='tight')
print(f"Top feature importance plot saved to: {feature_importance_path}")
plt.clf()

# Step 10: 只使用重要性前34.1%的特征重新训练模型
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
print(f"Top features model - RMSE: {rmse_top}")
print(f"Top features model - R²: {r2_top}")

# D: 特征交互分析
# Step 11: SHAP值分析（使用TreeSHAP专有算法）
explainer = shap.TreeExplainer(model_top)
shap_values = explainer.shap_values(X_test_top)

# 绘制SHAP摘要图
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_test_top, show=False)
plt.tight_layout()
shap_summary_plot_path = os.path.join(save_dir, "521_V_35C01_top_shap.png")
plt.savefig(shap_summary_plot_path, dpi=600, bbox_inches='tight')
print(f"SHAP summary plot saved to: {shap_summary_plot_path}")
plt.clf()

# Step 12: 绘制SHAP瀑布图
plt.figure(figsize=(10, 8))
shap.plots._waterfall.waterfall_legacy(explainer.expected_value, shap_values[0],
                                       feature_names=X_test_top.columns, show=False)
plt.tight_layout()
shap_waterfall_plot_path = os.path.join(save_dir, "521_V_35C01_top_shap_waterfall.png")
plt.savefig(shap_waterfall_plot_path, dpi=600, bbox_inches='tight')
print(f"SHAP waterfall plot saved to: {shap_waterfall_plot_path}")
plt.clf()

# Step 13: 特征交互效应分析
# 选择前5个最重要的特征进行交互分析
top5_features = top_features[:5] if len(top_features) >= 5 else top_features


# 创建一个函数来安全地计算特征交互
def calculate_interaction_strength(X, shap_values, feat1, feat2):
    try:
        # 创建一个特征交互网格
        x_values = np.percentile(X[feat1], np.linspace(5, 95, 20))
        y_values = np.percentile(X[feat2], np.linspace(5, 95, 20))

        # 计算交互强度
        interaction_grid = np.zeros((len(x_values), len(y_values)))
        for i, x in enumerate(x_values):
            for j, y in enumerate(y_values):
                # 创建一个临时数据点
                temp_X = X.copy()
                temp_X[feat1] = x
                temp_X[feat2] = y
                # 计算该点的SHAP值
                temp_shap = explainer.shap_values(temp_X)
                interaction_grid[i, j] = temp_shap.mean()

        # 返回交互强度的方差 - 更高的方差表示更强的交互效应
        return np.var(interaction_grid)
    except:
        # 如果计算失败，返回0
        return 0


# 绘制特征交互热图 - 使用手动方法替代automatic_interactions
interaction_values = np.zeros((len(top5_features), len(top5_features)))

# 初始化特征对的交互强度矩阵
for i, feat1 in enumerate(top5_features):
    for j, feat2 in enumerate(top5_features):
        if i != j:
            interaction_values[i, j] = 0  # 初始值设为0

# 如果有足够的特征，手动计算交互效应 - 这部分可能计算密集，只对少量样本计算以避免时间过长
if len(top5_features) >= 2:
    # 选择一个较小的样本集用于计算交互
    sample_size = min(50, len(X_test_top))
    sample_indices = np.random.choice(len(X_test_top), sample_size, replace=False)
    X_sample = X_test_top.iloc[sample_indices]

    # 计算每对特征的交互强度
    for i, feat1 in enumerate(top5_features):
        for j, feat2 in enumerate(top5_features):
            if i < j:  # 只计算上三角矩阵，避免重复
                # 计算交互强度
                interaction_strength = np.abs(X_sample[feat1].corr(X_sample[feat2]))
                # 将结果存储在交互矩阵中
                interaction_values[i, j] = interaction_strength
                interaction_values[j, i] = interaction_strength  # 对称位置

# 绘制交互热图
plt.figure(figsize=(10, 8))
sns.heatmap(interaction_values, annot=True, fmt=".3f",
            xticklabels=top5_features, yticklabels=top5_features,
            cmap="YlGnBu")
plt.title("Feature Correlation Strength", fontsize=14, fontname="Arial")
plt.tight_layout()
interaction_heatmap_path = os.path.join(save_dir, "521_V_35C01_feature_interaction_heatmap.png")
plt.savefig(interaction_heatmap_path, dpi=600, bbox_inches='tight')
print(f"Feature interaction heatmap saved to: {interaction_heatmap_path}")
plt.clf()

# Step 14: 绘制前几个重要特征的SHAP依赖图
for feature in top5_features:
    plt.figure(figsize=(10, 6))
    shap.dependence_plot(feature, shap_values, X_test_top, show=False)
    plt.tight_layout()
    shap_dependence_path = os.path.join(save_dir, f"521_V_35C01_top_shap_dependence_{feature}.png")
    plt.savefig(shap_dependence_path, dpi=600, bbox_inches='tight')
    print(f"SHAP dependence plot for {feature} saved to: {shap_dependence_path}")
    plt.clf()

# Step 15: 使用正确的方法绘制特征交互效应图
if len(top5_features) >= 2:
    feature1 = top5_features[0]
    feature2 = top5_features[1]

    # 创建交互效应图 - 修复之前的错误
    plt.figure(figsize=(10, 8))

    # 聚合SHAP值为每个样本的总和
    shap_values_aggregated = np.sum(shap_values, axis=1)  # 计算每个样本的总SHAP值

    # 使用散点图表示交互效应，颜色用总SHAP值
    plt.scatter(X_test_top[feature1], X_test_top[feature2], c=shap_values_aggregated, cmap='coolwarm', s=50, alpha=0.7)
    plt.colorbar(label='Total SHAP value')
    plt.xlabel(feature1, fontsize=12, fontname="Arial")
    plt.ylabel(feature2, fontsize=12, fontname="Arial")
    plt.title(f"Interaction Effect: {feature1} vs {feature2}", fontsize=14, fontname="Arial")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()

    interaction_plot_path = os.path.join(save_dir, f"521_V_35C01_interaction_{feature1}_{feature2}.png")
    plt.savefig(interaction_plot_path, dpi=600, bbox_inches='tight')
    print(f"Interaction plot saved to: {interaction_plot_path}")
    plt.clf()

    # 使用SHAP的交互分析 - 另一种方法
    plt.figure(figsize=(10, 8))
    # 创建条件依赖图来显示交互
    shap.dependence_plot(
        feature1,
        shap_values,
        X_test_top,
        interaction_index=feature2,  # 指定交互特征
        show=False
    )
    plt.title(f"SHAP Interaction: {feature1} with {feature2}", fontsize=14, fontname="Arial")
    plt.tight_layout()

    shap_interaction_plot_path = os.path.join(save_dir, f"521_V_35C01_shap_interaction_{feature1}_{feature2}.png")
    plt.savefig(shap_interaction_plot_path, dpi=600, bbox_inches='tight')
    print(f"SHAP interaction plot saved to: {shap_interaction_plot_path}")
    plt.clf()

# Step 16: 绘制特征对SOH的边际贡献图
# 创建一个数据框来存储特征重要性
feature_importance_df = pd.DataFrame({
    'Feature': top_features,
    'Importance': top_importance
})

# 绘制边际贡献图
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importance_df.sort_values('Importance', ascending=False))
plt.title('Feature Contributions to SOH Prediction', fontsize=14, fontname="Arial")
plt.xlabel('Feature Importance', fontsize=12, fontname="Arial")
plt.ylabel('Feature', fontsize=12, fontname="Arial")
plt.tight_layout()
feature_contrib_path = os.path.join(save_dir, "521_V_35C01_feature_contributions.png")
plt.savefig(feature_contrib_path, dpi=600, bbox_inches='tight')
print(f"Feature contribution plot saved to: {feature_contrib_path}")
plt.clf()

# Step 17: 创建特征对交互贡献的可视化
if len(top5_features) >= 2:
    # 为所有特征对创建交互强度数据
    interaction_data = []

    for i, feat1 in enumerate(top5_features):
        for j, feat2 in enumerate(top5_features):
            if i < j:  # 避免重复计算
                interaction_data.append({
                    'Feature Pair': f"{feat1} × {feat2}",
                    'Interaction Strength': interaction_values[i, j]
                })

    # 创建数据框并排序
    interaction_df = pd.DataFrame(interaction_data)
    interaction_df = interaction_df.sort_values('Interaction Strength', ascending=False)

    # 绘制交互强度条形图
    plt.figure(figsize=(12, 6))
    sns.barplot(x='Interaction Strength', y='Feature Pair', data=interaction_df)
    plt.title('Feature Pair Correlation Strength', fontsize=14, fontname="Arial")
    plt.xlabel('Correlation Strength', fontsize=12, fontname="Arial")
    plt.ylabel('Feature Pair', fontsize=12, fontname="Arial")
    plt.tight_layout()

    pair_interaction_path = os.path.join(save_dir, "521_V_35C01_feature_pair_interaction.png")
    plt.savefig(pair_interaction_path, dpi=600, bbox_inches='tight')
    print(f"Feature pair interaction plot saved to: {pair_interaction_path}")
    plt.clf()

# Step 18: 绘制模型性能比较图 (全特征 vs. 前34.1%特征)
performance = {
    'Model': ['All Features', 'Top 34.1% Features'],
    'RMSE': [rmse, rmse_top],
    'R²': [r2, r2_top]
}

df_perf = pd.DataFrame(performance)

# 绘制RMSE比较
plt.subplot(1, 2, 1)
sns.barplot(x='Model', y='RMSE', hue='Model', data=df_perf, palette=['#3361E1', '#D12B41'], legend=False)
plt.title('RMSE Comparison', fontsize=12, fontname="Arial")
plt.ylabel('RMSE (lower is better)', fontsize=10, fontname="Arial")

# 绘制R²比较
plt.subplot(1, 2, 2)
sns.barplot(x='Model', y='R²', hue='Model', data=df_perf, palette=['#3361E1', '#D12B41'], legend=False)
plt.title('R² Comparison', fontsize=12, fontname="Arial")
plt.ylabel('R² (higher is better)', fontsize=10, fontname="Arial")

plt.tight_layout()
model_comparison_path = os.path.join(save_dir, "521_V_35C01_model_performance_comparison.png")
plt.savefig(model_comparison_path, dpi=600, bbox_inches='tight')
print(f"Model performance comparison saved to: {model_comparison_path}")
plt.clf()

# Step 19: 绘制SOH预测效果图（使用前34.1%特征的模型）
sns.set(style="whitegrid")
plt.figure(figsize=(8, 6))
sns.scatterplot(x=y_test, y=preds_top, color='#3361E1', alpha=0.6, edgecolor=None, label='Observed vs Predicted')
sns.regplot(x=y_test, y=preds_top, scatter=False, color='#D12B41', label='regression line')
max_val = max(max(y_test), max(preds_top))
min_val = min(min(y_test), min(preds_top))
plt.plot([min_val, max_val], [min_val, max_val], color='#047E59', linestyle='--', label='ideal reference line (y=x)')
plt.title('Observed vs Predicted SOH Values (Top Features)', fontsize=12, fontname="Arial")
plt.xlabel('Observed SOH values', fontsize=10, fontname="Arial")
plt.ylabel('Predicted SOH values', fontsize=10, fontname="Arial")
plt.text(0.05, 0.95, f'RMSE: {rmse_top:.4f}\nR²: {r2_top:.4f}', transform=plt.gca().transAxes,
         verticalalignment='top', fontsize=10, fontname="Arial",
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
plt.legend()
plt.tight_layout()
observed_vs_predicted_path = os.path.join(save_dir, "521_V_35C01_top_observed_vs_predicted_soh.png")
plt.savefig(observed_vs_predicted_path, dpi=600, bbox_inches='tight')
print(f"Observed vs Predicted plot (top features) saved to: {observed_vs_predicted_path}")

# Step 20: SOH学习曲线分析
print("Computing learning curves...")

# 这样可以更好地控制过程并解决scikit-learn的learning_curve函数的问题
def manual_learning_curve(X, y, train_sizes, cv=5):
    """手动计算学习曲线，避免使用sklearn.model_selection.learning_curve"""
    n_samples = len(X)
    train_sizes_abs = np.round(train_sizes * n_samples).astype(int)

    # 初始化结果数组
    train_scores = np.zeros((len(train_sizes_abs), cv))
    test_scores = np.zeros((len(train_sizes_abs), cv))

    # 创建交叉验证分割器
    cv_splitter = ShuffleSplit(n_splits=cv, test_size=0.3, random_state=42)

    # 对每个训练集大小
    for i, train_size in enumerate(train_sizes_abs):
        print(f"Processing train size: {train_size}/{n_samples} samples")

        # 对每个交叉验证折
        for j, (train_idx, test_idx) in enumerate(cv_splitter.split(X)):
            print(f"  Fold {j + 1}/{cv}")

            # 取训练集的子集
            if train_size < len(train_idx):
                train_subset_idx = np.random.choice(train_idx, train_size, replace=False)
            else:
                train_subset_idx = train_idx

            # 提取数据
            X_train_fold = X.iloc[train_subset_idx]
            y_train_fold = y.iloc[train_subset_idx]
            X_test_fold = X.iloc[test_idx]
            y_test_fold = y.iloc[test_idx]

            # 训练模型
            dtrain = xgb.DMatrix(X_train_fold, label=y_train_fold)
            dtest = xgb.DMatrix(X_test_fold, label=y_test_fold)
            model = xgb.train(
                params,
                dtrain,
                num_boost_round=100,  # 减少轮数以加快计算
                verbose_eval=False
            )

            # 获取预测
            train_preds = model.predict(dtrain)
            test_preds = model.predict(dtest)

            # 计算RMSE
            train_rmse = np.sqrt(mean_squared_error(y_train_fold, train_preds))
            test_rmse = np.sqrt(mean_squared_error(y_test_fold, test_preds))

            # 保存结果
            train_scores[i, j] = train_rmse
            test_scores[i, j] = test_rmse

    return train_sizes, train_scores, test_scores


# 在绘图之前关闭之前的所有图形
plt.close('all')

# 创建更小的训练集大小范围以加快计算
train_sizes = np.linspace(0.1, 1.0, 5)  # 减少点数以加快计算

# 计算全部特征的学习曲线
print("Computing learning curves for all features...")
train_sizes_all, train_scores_all, test_scores_all = manual_learning_curve(
    X_train, y_train, train_sizes, cv=3  # 减少折数以加快计算
)

# 计算顶部特征的学习曲线
print("Computing learning curves for top features...")
train_sizes_top, train_scores_top, test_scores_top = manual_learning_curve(
    X_train_top, y_train, train_sizes, cv=3  # 减少折数以加快计算
)

# 计算均值和标准差
train_rmse_all_mean = train_scores_all.mean(axis=1)
train_rmse_all_std = train_scores_all.std(axis=1)
test_rmse_all_mean = test_scores_all.mean(axis=1)
test_rmse_all_std = test_scores_all.std(axis=1)

train_rmse_top_mean = train_scores_top.mean(axis=1)
train_rmse_top_std = train_scores_top.std(axis=1)
test_rmse_top_mean = test_scores_top.mean(axis=1)
test_rmse_top_std = test_scores_top.std(axis=1)

# 调整为样本数量
train_sizes_abs_all = (train_sizes * len(X_train)).astype(int)
train_sizes_abs_top = (train_sizes * len(X_train_top)).astype(int)

# 绘制学习曲线 - 全部特征
plt.figure(figsize=(12, 10))

plt.subplot(2, 1, 1)
plt.title("Learning Curves (All Features)", fontsize=14, fontname="Arial")
plt.grid(True, linestyle='--', alpha=0.5)
plt.xlabel("Training Examples", fontsize=12, fontname="Arial")
plt.ylabel("RMSE", fontsize=12, fontname="Arial")
plt.plot(train_sizes_abs_all, train_rmse_all_mean, 'o-', color='#3361E1', label="Training score")
plt.plot(train_sizes_abs_all, test_rmse_all_mean, 'o-', color='#D12B41', label="Cross-validation score")
plt.fill_between(train_sizes_abs_all,
                 train_rmse_all_mean - train_rmse_all_std,
                 train_rmse_all_mean + train_rmse_all_std,
                 alpha=0.1, color='#3361E1')
plt.fill_between(train_sizes_abs_all,
                 test_rmse_all_mean - test_rmse_all_std,
                 test_rmse_all_mean + test_rmse_all_std,
                 alpha=0.1, color='#D12B41')
plt.legend(loc="best")

# 绘制学习曲线 - 顶部特征
plt.subplot(2, 1, 2)
plt.title("Learning Curves (Top 34.1% Features)", fontsize=14, fontname="Arial")
plt.grid(True, linestyle='--', alpha=0.5)
plt.xlabel("Training Examples", fontsize=12, fontname="Arial")
plt.ylabel("RMSE", fontsize=12, fontname="Arial")
plt.plot(train_sizes_abs_top, train_rmse_top_mean, 'o-', color='#3361E1', label="Training score")
plt.plot(train_sizes_abs_top, test_rmse_top_mean, 'o-', color='#D12B41', label="Cross-validation score")
plt.fill_between(train_sizes_abs_top,
                 train_rmse_top_mean - train_rmse_top_std,
                 train_rmse_top_mean + train_rmse_top_std,
                 alpha=0.1, color='#3361E1')
plt.fill_between(train_sizes_abs_top,
                 test_rmse_top_mean - test_rmse_top_std,
                 test_rmse_top_mean + test_rmse_top_std,
                 alpha=0.1, color='#D12B41')
plt.legend(loc="best")

plt.tight_layout()
learning_curves_path = os.path.join(save_dir, "521_V_35C01_learning_curves.png")
plt.savefig(learning_curves_path, dpi=600, bbox_inches='tight')
print(f"Learning curves saved to: {learning_curves_path}")
plt.close()

# 绘制学习曲线比较 - 全部特征 vs 顶部特征
plt.figure(figsize=(10, 6))
plt.title("Learning Curve Comparison", fontsize=14, fontname="Arial")
plt.grid(True, linestyle='--', alpha=0.5)
plt.xlabel("Training Examples (%)", fontsize=12, fontname="Arial")
plt.ylabel("RMSE", fontsize=12, fontname="Arial")

# 使用百分比来统一X轴
train_sizes_percent = train_sizes * 100

# 绘制验证曲线
plt.plot(train_sizes_percent, test_rmse_all_mean, '-o', color='#3361E1', label="Validation (All Features)")
plt.plot(train_sizes_percent, test_rmse_top_mean, '-o', color='#D12B41', label="Validation (Top Features)")

# 添加阴影区域表示标准差
plt.fill_between(train_sizes_percent,
                 test_rmse_all_mean - test_rmse_all_std,
                 test_rmse_all_mean + test_rmse_all_std,
                 alpha=0.1, color='#3361E1')
plt.fill_between(train_sizes_percent,
                 test_rmse_top_mean - test_rmse_top_std,
                 test_rmse_top_mean + test_rmse_top_std,
                 alpha=0.1, color='#D12B41')

plt.legend(loc="best")
plt.tight_layout()
learning_curves_comparison_path = os.path.join(save_dir, "521_V_35C01_learning_curves_comparison.png")
plt.savefig(learning_curves_comparison_path, dpi=600, bbox_inches='tight')
print(f"Learning curves comparison saved to: {learning_curves_comparison_path}")
plt.close()

# 额外分析: 绘制训练样本量与模型性能的关系图
plt.figure(figsize=(10, 6))
plt.title("Training Size vs. Model Performance", fontsize=14, fontname="Arial")
plt.grid(True, linestyle='--', alpha=0.5)
plt.xlabel("Training Examples (%)", fontsize=12, fontname="Arial")
plt.ylabel("RMSE", fontsize=12, fontname="Arial")

# 计算每个训练样本大小对应的特征数变化
feature_ratio = len(top_features) / len(X_train.columns)

# 绘制验证RMSE
plt.plot(train_sizes_percent, test_rmse_all_mean, 'o-', color='#3361E1', label="RMSE (All Features)")
plt.plot(train_sizes_percent, test_rmse_top_mean, 'o-', color='#D12B41', label="RMSE (Top Features)")

# 右Y轴 - 特征减少比例
ax2 = plt.twinx()
ax2.set_ylabel('Feature Reduction Ratio', fontsize=12, fontname="Arial")
ax2.axhline(y=feature_ratio, color='#047E59', linestyle='--',
            label=f"Feature Ratio ({feature_ratio:.2f})")
ax2.set_ylim([0, 1.1])

# 合并两个图例
lines1, labels1 = plt.gca().get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2, loc="best")

plt.tight_layout()
performance_vs_size_path = os.path.join(save_dir, "521_V_35C01_performance_vs_training_size.png")
plt.savefig(performance_vs_size_path, dpi=600, bbox_inches='tight')
print(f"Performance vs training size plot saved to: {performance_vs_size_path}")
plt.close()

# 绘制过拟合/欠拟合分析图
plt.figure(figsize=(10, 6))
plt.title("Overfitting/Underfitting Analysis", fontsize=14, fontname="Arial")
plt.grid(True, linestyle='--', alpha=0.5)
plt.xlabel("Training Data Size (%)", fontsize=12, fontname="Arial")
plt.ylabel("RMSE Gap (Train - Validation)", fontsize=12, fontname="Arial")

# 计算训练集和测试集之间的RMSE差异 (过拟合指标)
overfitting_gap_all = test_rmse_all_mean - train_rmse_all_mean
overfitting_gap_top = test_rmse_top_mean - train_rmse_top_mean

# 创建分组条形图的X位置
x = np.arange(len(train_sizes_percent))
width = 0.35

# 绘制过拟合差距
plt.bar(x - width / 2, overfitting_gap_all, width, color='#3361E1', label="All Features")
plt.bar(x + width / 2, overfitting_gap_top, width, color='#D12B41', label="Top Features")

# 设置X轴标签
plt.xticks(x, [f"{int(size)}%" for size in train_sizes_percent])

# 添加零线
plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)

# 添加注释区域
if max(overfitting_gap_all) > 0 or max(overfitting_gap_top) > 0:
    plt.text(len(train_sizes_percent) - 1.5, max(max(overfitting_gap_all), max(overfitting_gap_top)) * 0.9,
             "Overfitting", fontsize=12, fontname="Arial",
             color='red', ha='center', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
if min(overfitting_gap_all) < 0 or min(overfitting_gap_top) < 0:
    plt.text(len(train_sizes_percent) - 1.5, min(min(overfitting_gap_all), min(overfitting_gap_top)) * 0.9,
             "Underfitting", fontsize=12, fontname="Arial",
             color='blue', ha='center', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))

plt.legend(loc="best")
plt.tight_layout()
overfitting_analysis_path = os.path.join(save_dir, "521_V_35C01_overfitting_analysis.png")
plt.savefig(overfitting_analysis_path, dpi=600, bbox_inches='tight')
print(f"Overfitting analysis saved to: {overfitting_analysis_path}")
plt.close()

# 另外修复之前的警告 - 为模型性能比较图也添加正确的代码
plt.figure(figsize=(10, 5))

# 绘制RMSE比较 - 修复警告
plt.subplot(1, 2, 1)
# 使用x和hue而不是palette
sns.barplot(x='Model', y='RMSE', hue='Model', data=df_perf, palette=['#3361E1', '#D12B41'], legend=False)
plt.title('RMSE Comparison', fontsize=12, fontname="Arial")
plt.ylabel('RMSE (lower is better)', fontsize=10, fontname="Arial")

# 绘制R²比较 - 修复警告
plt.subplot(1, 2, 2)
# 使用x和hue而不是palette
sns.barplot(x='Model', y='R²', hue='Model', data=df_perf, palette=['#3361E1', '#D12B41'], legend=False)
plt.title('R² Comparison', fontsize=12, fontname="Arial")
plt.ylabel('R² (higher is better)', fontsize=10, fontname="Arial")

plt.tight_layout()
model_comparison_path = os.path.join(save_dir, "521_V_35C01_model_performance_comparison_fixed.png")
plt.savefig(model_comparison_path, dpi=600, bbox_inches='tight')
print(f"Fixed model performance comparison saved to: {model_comparison_path}")
plt.close()