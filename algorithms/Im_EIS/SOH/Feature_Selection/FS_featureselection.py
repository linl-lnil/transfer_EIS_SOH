import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import time
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.feature_selection import RFE
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
import warnings
from scipy.stats import pearsonr, spearmanr
from math import sqrt

# 忽略警告
warnings.filterwarnings('ignore')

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

# 创建保存目录
save_dir = r"C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\511_EIS_state_V_25C01\Feature_Selection_Analysis"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# 定义颜色方案
colors = {
    'primary': '#3361E1',
    'secondary': '#D12B41',
    'tertiary': '#047E59',
    'quaternary': '#F7A614',
    'light': '#A1C5FF',
    'dark': '#2C3E50'
}

print("=" * 80)
print("Feature Selection Analysis Started")
print("=" * 80)

# 加载数据
file_path = r'C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\511_EIS_state_V_25C01\511_EIS_state_V_25C01_EIS_DRT_correlation_re.xlsx'
df = pd.read_excel(file_path, sheet_name='Sheet1')

print(f"Original data dimensions: {df.shape}")
print(f"Column names: {df.columns.tolist()[:5]}...")

# 准备数据
target = 'SOH'
if 'RPT' in df.columns:
    df = df.drop('RPT', axis=1)

X = df.drop(target, axis=1)
y = df[target]

print(f"Number of features: {X.shape[1]}")
print(f"Number of samples: {X.shape[0]}")

# 训练集和测试集划分
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")

# 创建结果存储数据框
results_df = pd.DataFrame(columns=[
    'Method', 'Num_Features', 'Features', 'RMSE_Train', 'R2_Train',
    'RMSE_Test', 'R2_Test', 'Training_Time', 'Inference_Time',
    'Efficiency_Index'
])

# 特征选择性能跟踪
feature_performance = pd.DataFrame(columns=[
    'Num_Features', 'Features_Added', 'RMSE_Train', 'R2_Train',
    'RMSE_Test', 'R2_Test', 'Training_Time', 'Inference_Time',
    'Marginal_RMSE_Gain', 'Marginal_R2_Gain', 'Efficiency_Index'
])

# ==============================================================================
# 方法一：基于XGBoost特征重要性的递增选择
# ==============================================================================
print("\n1. XGBoost Feature Importance-based Incremental Selection")

# 获取基准性能（无特征情况下）
base_rmse = sqrt(mean_squared_error(y_test, [y_train.mean()] * len(y_test)))
base_r2 = 0  # 无特征时R²为0

print(f"Baseline RMSE (mean prediction): {base_rmse:.4f}")

# XGBoost参数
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

# 训练包含所有特征的模型，获取特征重要性
start_time = time.time()
dtrain_full = xgb.DMatrix(X_train, label=y_train)
dtest_full = xgb.DMatrix(X_test, label=y_test)

model_full = xgb.train(
    params,
    dtrain_full,
    num_boost_round=100,
    early_stopping_rounds=10,
    evals=[(dtrain_full, 'train'), (dtest_full, 'test')],
    verbose_eval=False
)
training_time_full = time.time() - start_time

# 获取特征重要性得分
importance_gain = model_full.get_score(importance_type='gain')
importance_weight = model_full.get_score(importance_type='weight')
importance_cover = model_full.get_score(importance_type='cover')

# 整理特征重要性
importance_df = pd.DataFrame({
    'Feature': list(importance_gain.keys()),
    'Gain': list(importance_gain.values()),
    'Weight': [importance_weight.get(f, 0) for f in importance_gain.keys()],
    'Cover': [importance_cover.get(f, 0) for f in importance_gain.keys()]
})

# 标准化特征重要性
importance_df['Gain_Normalized'] = importance_df['Gain'] / importance_df['Gain'].sum()
importance_df['Weight_Normalized'] = importance_df['Weight'] / importance_df['Weight'].sum()
importance_df['Cover_Normalized'] = importance_df['Cover'] / importance_df['Cover'].sum()

# 按增益排序
importance_df = importance_df.sort_values('Gain', ascending=False).reset_index(drop=True)

# 保存特征重要性
importance_file = os.path.join(save_dir, 'Feature_Importance.xlsx')
importance_df.to_excel(importance_file, index=False)
print(f"Feature importance saved to: {importance_file}")

# 递增添加特征并分析性能
features_ordered = importance_df['Feature'].tolist()
total_features = len(features_ordered)

# 定义特征数量序列 (5%, 10%, 15%, ..., 100%)
feature_percentages = np.arange(0.05, 1.01, 0.05)
feature_counts = [max(1, int(p * total_features)) for p in feature_percentages]

# 确保没有重复
feature_counts = sorted(list(set(feature_counts)))

# 记录特征增加时的性能变化
prev_rmse_test = base_rmse
prev_r2_test = base_r2

for i, n_features in enumerate(feature_counts):
    selected_features = features_ordered[:n_features]

    print(f"\nAdding up to {n_features} features ({n_features / total_features:.1%})")

    # 准备数据
    X_train_selected = X_train[selected_features]
    X_test_selected = X_test[selected_features]

    dtrain = xgb.DMatrix(X_train_selected, label=y_train)
    dtest = xgb.DMatrix(X_test_selected, label=y_test)

    # 测量训练时间
    start_time = time.time()
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=100,
        early_stopping_rounds=10,
        evals=[(dtrain, 'train'), (dtest, 'test')],
        verbose_eval=False
    )
    training_time = time.time() - start_time

    # 测量预测和推理时间
    start_time = time.time()
    train_preds = model.predict(dtrain)
    test_preds = model.predict(dtest)
    inference_time = time.time() - start_time

    # 计算性能指标
    rmse_train = sqrt(mean_squared_error(y_train, train_preds))
    rmse_test = sqrt(mean_squared_error(y_test, test_preds))
    r2_train = r2_score(y_train, train_preds)
    r2_test = r2_score(y_test, test_preds)

    # 计算边际收益
    marginal_rmse_gain = prev_rmse_test - rmse_test if i > 0 else base_rmse - rmse_test
    marginal_r2_gain = r2_test - prev_r2_test if i > 0 else r2_test - base_r2

    # 更新上一次性能指标
    prev_rmse_test = rmse_test
    prev_r2_test = r2_test

    # 计算效率指数 (R²增益/特征比例)
    efficiency_index = marginal_r2_gain / (n_features / total_features)

    print(f"RMSE (Train/Test): {rmse_train:.4f} / {rmse_test:.4f}")
    print(f"R² (Train/Test): {r2_train:.4f} / {r2_test:.4f}")
    print(f"Marginal RMSE gain: {marginal_rmse_gain:.4f}")
    print(f"Marginal R² gain: {marginal_r2_gain:.4f}")
    print(f"Efficiency index: {efficiency_index:.4f}")

    # 如果是新添加的特征
    if i > 0:
        features_added = ", ".join(features_ordered[feature_counts[i - 1]:n_features])
    else:
        features_added = ", ".join(selected_features)

    # 记录结果 - 使用pd.concat代替append
    new_row = pd.DataFrame({
        'Num_Features': [n_features],
        'Features_Added': [features_added],
        'RMSE_Train': [rmse_train],
        'R2_Train': [r2_train],
        'RMSE_Test': [rmse_test],
        'R2_Test': [r2_test],
        'Training_Time': [training_time],
        'Inference_Time': [inference_time],
        'Marginal_RMSE_Gain': [marginal_rmse_gain],
        'Marginal_R2_Gain': [marginal_r2_gain],
        'Efficiency_Index': [efficiency_index]
    })
    feature_performance = pd.concat([feature_performance, new_row], ignore_index=True)

    # 记录XGBoost方法结果
    new_row_results = pd.DataFrame({
        'Method': ['XGBoost_Incremental'],
        'Num_Features': [n_features],
        'Features': [", ".join(selected_features)],
        'RMSE_Train': [rmse_train],
        'R2_Train': [r2_train],
        'RMSE_Test': [rmse_test],
        'R2_Test': [r2_test],
        'Training_Time': [training_time],
        'Inference_Time': [inference_time],
        'Efficiency_Index': [efficiency_index]
    })
    results_df = pd.concat([results_df, new_row_results], ignore_index=True)

# 保存XGBoost递增选择性能结果
xgb_incremental_file = os.path.join(save_dir, 'XGBoost_Incremental_Performance.xlsx')
feature_performance.to_excel(xgb_incremental_file, index=False)
print(f"XGBoost incremental performance results saved to: {xgb_incremental_file}")

# 可视化：特征数量与性能的关系
fig, ax1 = plt.subplots(figsize=(12, 6))

# 主轴：RMSE
ax1.plot(feature_performance['Num_Features'], feature_performance['RMSE_Test'],
         'o-', color=colors['primary'], label='RMSE (Test)')
ax1.plot(feature_performance['Num_Features'], feature_performance['RMSE_Train'],
         '--', color=colors['primary'], alpha=0.5, label='RMSE (Train)')
ax1.set_xlabel('Number of Features', fontsize=12, fontname="Arial")
ax1.set_ylabel('RMSE', fontsize=12, fontname="Arial")
ax1.tick_params(axis='y', labelcolor=colors['primary'])

# 标注数据点
for i, row in feature_performance.iterrows():
    if i % 2 == 0:  # 只标注部分点，以避免过度拥挤
        ax1.annotate(f"{row['RMSE_Test']:.3f}",
                     (row['Num_Features'], row['RMSE_Test']),
                     textcoords="offset points",
                     xytext=(0, 10),
                     ha='center',
                     fontsize=8,
                     fontname="Arial")

# 第二轴：R²
ax2 = ax1.twinx()
ax2.plot(feature_performance['Num_Features'], feature_performance['R2_Test'],
         'o-', color=colors['secondary'], label='R² (Test)')
ax2.plot(feature_performance['Num_Features'], feature_performance['R2_Train'],
         '--', color=colors['secondary'], alpha=0.5, label='R² (Train)')
ax2.set_ylabel('R²', fontsize=12, fontname="Arial")
ax2.tick_params(axis='y', labelcolor=colors['secondary'])

# 标注数据点
for i, row in feature_performance.iterrows():
    if i % 2 == 0:  # 只标注部分点，以避免过度拥挤
        ax2.annotate(f"{row['R2_Test']:.3f}",
                     (row['Num_Features'], row['R2_Test']),
                     textcoords="offset points",
                     xytext=(0, 10),
                     ha='center',
                     fontsize=8,
                     fontname="Arial")

# 合并图例
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=10, prop={'family': 'Arial'})

plt.title('Impact of Feature Count on Model Performance', fontsize=14, fontname="Arial")
plt.grid(alpha=0.3)
plt.tight_layout()

# 保存图像
performance_vs_features_file = os.path.join(save_dir, 'Performance_vs_Features.png')
plt.savefig(performance_vs_features_file, dpi=600, bbox_inches='tight')
plt.close()
print(f"Performance vs feature count plot saved to: {performance_vs_features_file}")

# 可视化：边际收益
fig, ax1 = plt.subplots(figsize=(12, 6))

# 主轴：边际RMSE收益
ax1.plot(feature_performance['Num_Features'], feature_performance['Marginal_RMSE_Gain'],
         'o-', color=colors['primary'], label='Marginal RMSE Gain')
ax1.set_xlabel('Number of Features', fontsize=12, fontname="Arial")
ax1.set_ylabel('Marginal RMSE Gain', fontsize=12, fontname="Arial")
ax1.tick_params(axis='y', labelcolor=colors['primary'])

# 标注数据点
for i, row in feature_performance.iterrows():
    if i % 2 == 0:  # 只标注部分点，以避免过度拥挤
        ax1.annotate(f"{row['Marginal_RMSE_Gain']:.3f}",
                     (row['Num_Features'], row['Marginal_RMSE_Gain']),
                     textcoords="offset points",
                     xytext=(0, 10),
                     ha='center',
                     fontsize=8,
                     fontname="Arial")

# 第二轴：边际R²收益
ax2 = ax1.twinx()
ax2.plot(feature_performance['Num_Features'], feature_performance['Marginal_R2_Gain'],
         'o-', color=colors['secondary'], label='Marginal R² Gain')
ax2.set_ylabel('Marginal R² Gain', fontsize=12, fontname="Arial")
ax2.tick_params(axis='y', labelcolor=colors['secondary'])

# 标注数据点
for i, row in feature_performance.iterrows():
    if i % 2 == 0:  # 只标注部分点，以避免过度拥挤
        ax2.annotate(f"{row['Marginal_R2_Gain']:.3f}",
                     (row['Num_Features'], row['Marginal_R2_Gain']),
                     textcoords="offset points",
                     xytext=(0, 10),
                     ha='center',
                     fontsize=8,
                     fontname="Arial")

# 合并图例
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=10, prop={'family': 'Arial'})

plt.title('Marginal Gain Analysis by Feature Count', fontsize=14, fontname="Arial")
plt.grid(alpha=0.3)
plt.tight_layout()

# 保存图像
marginal_gain_file = os.path.join(save_dir, 'Marginal_Gain_Analysis.png')
plt.savefig(marginal_gain_file, dpi=600, bbox_inches='tight')
plt.close()
print(f"Marginal gain analysis plot saved to: {marginal_gain_file}")

# 可视化：效率指数（R²收益/特征比例）
plt.figure(figsize=(12, 6))
plt.plot(feature_performance['Num_Features'], feature_performance['Efficiency_Index'],
         'o-', color=colors['tertiary'])

# 标注数据点
for i, row in feature_performance.iterrows():
    if i % 2 == 0:  # 只标注部分点，以避免过度拥挤
        plt.annotate(f"{row['Efficiency_Index']:.3f}",
                     (row['Num_Features'], row['Efficiency_Index']),
                     textcoords="offset points",
                     xytext=(0, 10),
                     ha='center',
                     fontsize=8,
                     fontname="Arial")

plt.xlabel('Number of Features', fontsize=12, fontname="Arial")
plt.ylabel('Efficiency Index (Marginal R² Gain/Feature Proportion)', fontsize=12, fontname="Arial")
plt.title('Feature Selection Efficiency Analysis', fontsize=14, fontname="Arial")
plt.grid(alpha=0.3)
plt.tight_layout()

# 保存图像
efficiency_file = os.path.join(save_dir, 'Efficiency_Index.png')
plt.savefig(efficiency_file, dpi=600, bbox_inches='tight')
plt.close()
print(f"Efficiency index analysis plot saved to: {efficiency_file}")

# 可视化：训练和推理时间
fig, ax1 = plt.subplots(figsize=(12, 6))

# 主轴：训练时间
ax1.plot(feature_performance['Num_Features'], feature_performance['Training_Time'],
         'o-', color=colors['primary'], label='Training Time (sec)')
ax1.set_xlabel('Number of Features', fontsize=12, fontname="Arial")
ax1.set_ylabel('Training Time (sec)', fontsize=12, fontname="Arial")
ax1.tick_params(axis='y', labelcolor=colors['primary'])

# 标注训练时间数据点
for i, row in feature_performance.iterrows():
    if i % 3 == 0:  # 减少标注以避免拥挤
        ax1.annotate(f"{row['Training_Time']:.2f}s",
                     (row['Num_Features'], row['Training_Time']),
                     textcoords="offset points",
                     xytext=(0, 10),
                     ha='center',
                     fontsize=8,
                     fontname="Arial")

# 第二轴：推理时间
ax2 = ax1.twinx()
ax2.plot(feature_performance['Num_Features'], feature_performance['Inference_Time'],
         'o-', color=colors['secondary'], label='Inference Time (sec)')
ax2.set_ylabel('Inference Time (sec)', fontsize=12, fontname="Arial")
ax2.tick_params(axis='y', labelcolor=colors['secondary'])

# 标注推理时间数据点
for i, row in feature_performance.iterrows():
    if i % 3 == 0:  # 减少标注以避免拥挤
        ax2.annotate(f"{row['Inference_Time']:.3f}s",
                     (row['Num_Features'], row['Inference_Time']),
                     textcoords="offset points",
                     xytext=(0, -15),
                     ha='center',
                     fontsize=8,
                     fontname="Arial")

# 合并图例
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=10, prop={'family': 'Arial'})

plt.title('Effect of Feature Count on Computation Time', fontsize=14, fontname="Arial")
plt.grid(alpha=0.3)
plt.tight_layout()

# 保存图像
time_analysis_file = os.path.join(save_dir, 'Computation_Time_Analysis.png')
plt.savefig(time_analysis_file, dpi=600, bbox_inches='tight')
plt.close()
print(f"Computation time analysis plot saved to: {time_analysis_file}")

# 分析最优特征数量
# 方法1：边际收益拐点（当边际R²收益小于阈值）
r2_threshold = 0.01  # 假设边际R²收益小于0.01为拐点
optimal_features1 = None
for i, row in feature_performance.iterrows():
    if i > 0 and row['Marginal_R2_Gain'] < r2_threshold:
        optimal_features1 = feature_performance.iloc[i - 1]['Num_Features']
        break

if optimal_features1 is None:
    optimal_features1 = feature_performance.iloc[-1]['Num_Features']

# 方法2：效率指数最大值
efficiency_argmax = feature_performance['Efficiency_Index'].argmax()
optimal_features2 = feature_performance.iloc[efficiency_argmax]['Num_Features']

# 方法3：当R²达到最大值的95%时
r2_max = feature_performance['R2_Test'].max()
r2_threshold = 0.95 * r2_max
optimal_features3 = None
for i, row in feature_performance.iterrows():
    if row['R2_Test'] >= r2_threshold:
        optimal_features3 = row['Num_Features']
        break

if optimal_features3 is None:
    optimal_features3 = feature_performance.iloc[-1]['Num_Features']

print(f"\nOptimal feature count analysis:")
print(f"Method 1 (Marginal gain inflection point): {optimal_features1} features")
print(f"Method 2 (Maximum efficiency index): {optimal_features2} features")
print(f"Method 3 (R² reaches 95% of maximum): {optimal_features3} features")

# ==============================================================================
# 方法二：冗余检测
# ==============================================================================
print("\n2. Redundancy Detection")

# 获取前50个最重要的特征
top_features = features_ordered[:50]
X_top = X[top_features]

# 计算相关性矩阵
corr_pearson = X_top.corr(method='pearson')
corr_spearman = X_top.corr(method='spearman')

# 保存相关性矩阵
corr_file = os.path.join(save_dir, 'Feature_Correlations.xlsx')
with pd.ExcelWriter(corr_file) as writer:
    corr_pearson.to_excel(writer, sheet_name='Pearson')
    corr_spearman.to_excel(writer, sheet_name='Spearman')
print(f"Feature correlation matrices saved to: {corr_file}")

# 可视化Spearman相关性热图
plt.figure(figsize=(16, 14))
mask = np.triu(np.ones_like(corr_spearman))
sns.heatmap(corr_spearman, mask=mask, annot=False, cmap='coolwarm',
            center=0, linewidths=0.5, cbar_kws={"shrink": .8})
plt.title('Spearman Correlation Matrix', fontsize=14, fontname="Arial")
plt.tight_layout()

# 保存热图
spearman_heatmap_file = os.path.join(save_dir, 'Spearman_Correlation_Heatmap.png')
plt.savefig(spearman_heatmap_file, dpi=600, bbox_inches='tight')
plt.close()
print(f"Spearman correlation heatmap saved to: {spearman_heatmap_file}")

# 查找高度相关的特征对
high_corr_pairs = []
corr_threshold = 0.9

for i in range(len(top_features)):
    for j in range(i + 1, len(top_features)):
        if abs(corr_pearson.iloc[i, j]) > corr_threshold:
            high_corr_pairs.append({
                'Feature1': top_features[i],
                'Feature2': top_features[j],
                'Pearson_Correlation': corr_pearson.iloc[i, j],
                'Spearman_Correlation': corr_spearman.iloc[i, j]
            })

# 创建高相关特征对数据框
high_corr_df = pd.DataFrame(high_corr_pairs)
if not high_corr_df.empty:
    high_corr_df = high_corr_df.sort_values('Spearman_Correlation', ascending=False)

    # 保存高相关特征对
    high_corr_file = os.path.join(save_dir, 'High_Correlation_Pairs.xlsx')
    high_corr_df.to_excel(high_corr_file, index=False)
    print(f"High correlation pairs saved to: {high_corr_file}")
    print(f"Found {len(high_corr_df)} high correlation pairs (|r| > {corr_threshold})")

    # 可视化部分高相关特征对的散点图
    if len(high_corr_df) > 0:
        n_plots = min(5, len(high_corr_df))
        fig, axes = plt.subplots(1, n_plots, figsize=(16, 4))

        if n_plots == 1:
            axes = [axes]  # 确保axes是可迭代的

        for i in range(n_plots):
            pair = high_corr_df.iloc[i]
            x_feat = pair['Feature1']
            y_feat = pair['Feature2']
            r = pair['Spearman_Correlation']

            axes[i].scatter(X[x_feat], X[y_feat], alpha=0.6, color=colors['primary'])
            axes[i].set_xlabel(x_feat, fontsize=10, fontname="Arial")
            axes[i].set_ylabel(y_feat, fontsize=10, fontname="Arial")
            axes[i].set_title(f'r = {r:.3f}', fontsize=12, fontname="Arial")
            axes[i].grid(alpha=0.3)

        plt.tight_layout()
        scatter_file = os.path.join(save_dir, 'Correlated_Features_Scatter.png')
        plt.savefig(scatter_file, dpi=600, bbox_inches='tight')
        plt.close()
        print(f"High correlation feature scatterplots saved to: {scatter_file}")
else:
    print(f"No high correlation pairs found (|r| > {corr_threshold})")

# 基于相关性的特征消除
non_redundant_features = []
redundant_map = {}  # 记录哪些特征替代了哪些特征

# 按重要性顺序处理特征
for feature in features_ordered:
    if feature in non_redundant_features:
        continue

    # 添加第一个特征
    if not non_redundant_features:
        non_redundant_features.append(feature)
        continue

    # 检查与已选特征的相关性
    is_redundant = False
    for selected_feature in non_redundant_features:
        # 计算与已选特征的相关性
        if feature in X.columns and selected_feature in X.columns:
            r, _ = spearmanr(X[feature], X[selected_feature])
            if abs(r) > corr_threshold:
                if selected_feature not in redundant_map:
                    redundant_map[selected_feature] = []
                redundant_map[selected_feature].append(feature)
                is_redundant = True
                break

    # 如果不是冗余的，添加到非冗余列表
    if not is_redundant:
        non_redundant_features.append(feature)

print(f"Original feature count: {len(features_ordered)}")
print(f"Non-redundant feature count: {len(non_redundant_features)}")
print(f"Removed {len(features_ordered) - len(non_redundant_features)} redundant features")

# 创建冗余特征映射数据框
redundant_records = []
for key, values in redundant_map.items():
    for value in values:
        redundant_records.append({
            'Retained_Feature': key,
            'Removed_Feature': value
        })

redundant_df = pd.DataFrame(redundant_records)
if not redundant_df.empty:
    redundant_file = os.path.join(save_dir, 'Redundant_Features_Map.xlsx')
    redundant_df.to_excel(redundant_file, index=False)
    print(f"Redundant feature mapping saved to: {redundant_file}")

# 使用非冗余特征训练模型
print("\nTraining models with non-redundant features")

# 递增添加非冗余特征
non_redundant_performance = pd.DataFrame(columns=[
    'Num_Features', 'Features_Added', 'RMSE_Train', 'R2_Train',
    'RMSE_Test', 'R2_Test', 'Training_Time', 'Inference_Time',
    'Marginal_RMSE_Gain', 'Marginal_R2_Gain', 'Efficiency_Index'
])

prev_rmse_test = base_rmse
prev_r2_test = base_r2

# 定义特征数量序列
feature_percentages = np.arange(0.1, 1.01, 0.1)
feature_counts = [max(1, int(p * len(non_redundant_features))) for p in feature_percentages]
feature_counts = sorted(list(set(feature_counts)))

for i, n_features in enumerate(feature_counts):
    selected_features = non_redundant_features[:n_features]

    print(f"\nAdding up to {n_features} non-redundant features ({n_features / len(non_redundant_features):.1%})")

    # 准备数据
    X_train_selected = X_train[selected_features]
    X_test_selected = X_test[selected_features]

    dtrain = xgb.DMatrix(X_train_selected, label=y_train)
    dtest = xgb.DMatrix(X_test_selected, label=y_test)

    # 测量训练时间
    start_time = time.time()
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=100,
        early_stopping_rounds=10,
        evals=[(dtrain, 'train'), (dtest, 'test')],
        verbose_eval=False
    )
    training_time = time.time() - start_time

    # 测量预测和推理时间
    start_time = time.time()
    train_preds = model.predict(dtrain)
    test_preds = model.predict(dtest)
    inference_time = time.time() - start_time

    # 计算性能指标
    rmse_train = sqrt(mean_squared_error(y_train, train_preds))
    rmse_test = sqrt(mean_squared_error(y_test, test_preds))
    r2_train = r2_score(y_train, train_preds)
    r2_test = r2_score(y_test, test_preds)

    # 计算边际收益
    marginal_rmse_gain = prev_rmse_test - rmse_test if i > 0 else base_rmse - rmse_test
    marginal_r2_gain = r2_test - prev_r2_test if i > 0 else r2_test - base_r2

    # 更新上一次性能指标
    prev_rmse_test = rmse_test
    prev_r2_test = r2_test

    # 计算效率指数
    efficiency_index = marginal_r2_gain / (n_features / len(non_redundant_features))

    print(f"RMSE (Train/Test): {rmse_train:.4f} / {rmse_test:.4f}")
    print(f"R² (Train/Test): {r2_train:.4f} / {r2_test:.4f}")

    # 如果是新添加的特征
    if i > 0:
        features_added = ", ".join(non_redundant_features[feature_counts[i - 1]:n_features])
    else:
        features_added = ", ".join(selected_features)

    # 记录结果 - 使用pd.concat代替append
    new_row = pd.DataFrame({
        'Num_Features': [n_features],
        'Features_Added': [features_added],
        'RMSE_Train': [rmse_train],
        'R2_Train': [r2_train],
        'RMSE_Test': [rmse_test],
        'R2_Test': [r2_test],
        'Training_Time': [training_time],
        'Inference_Time': [inference_time],
        'Marginal_RMSE_Gain': [marginal_rmse_gain],
        'Marginal_R2_Gain': [marginal_r2_gain],
        'Efficiency_Index': [efficiency_index]
    })
    non_redundant_performance = pd.concat([non_redundant_performance, new_row], ignore_index=True)

    # 记录非冗余方法结果
    new_row_results = pd.DataFrame({
        'Method': ['Non_Redundant'],
        'Num_Features': [n_features],
        'Features': [", ".join(selected_features)],
        'RMSE_Train': [rmse_train],
        'R2_Train': [r2_train],
        'RMSE_Test': [rmse_test],
        'R2_Test': [r2_test],
        'Training_Time': [training_time],
        'Inference_Time': [inference_time],
        'Efficiency_Index': [efficiency_index]
    })
    results_df = pd.concat([results_df, new_row_results], ignore_index=True)

# 保存非冗余特征性能结果
non_redundant_file = os.path.join(save_dir, 'Non_Redundant_Features_Performance.xlsx')
non_redundant_performance.to_excel(non_redundant_file, index=False)
print(f"Non-redundant feature performance results saved to: {non_redundant_file}")

# 可视化：比较XGBoost递增与非冗余特征性能
plt.figure(figsize=(12, 6))

# 从feature_performance中提取与非冗余特征数匹配的数据点
xgb_incremental_points = []
for nr_point in non_redundant_performance['Num_Features']:
    # 找到最接近的点
    closest_idx = np.argmin(np.abs(feature_performance['Num_Features'] - nr_point))
    xgb_incremental_points.append(closest_idx)

# 提取这些点的性能数据
xgb_incremental_selected = feature_performance.iloc[xgb_incremental_points]

# 绘制R²比较
plt.plot(xgb_incremental_selected['Num_Features'], xgb_incremental_selected['R2_Test'],
         'o-', color=colors['primary'], label='XGBoost Incremental Features')
plt.plot(non_redundant_performance['Num_Features'], non_redundant_performance['R2_Test'],
         'o-', color=colors['secondary'], label='Non-Redundant Features')

# 标注数据点
for i, row in xgb_incremental_selected.iterrows():
    plt.annotate(f"{row['R2_Test']:.3f}",
                 (row['Num_Features'], row['R2_Test']),
                 textcoords="offset points",
                 xytext=(0, 10),
                 ha='center',
                 fontsize=8,
                 fontname="Arial")

for i, row in non_redundant_performance.iterrows():
    plt.annotate(f"{row['R2_Test']:.3f}",
                 (row['Num_Features'], row['R2_Test']),
                 textcoords="offset points",
                 xytext=(0, -15),
                 ha='center',
                 fontsize=8,
                 fontname="Arial")

plt.xlabel('Number of Features', fontsize=12, fontname="Arial")
plt.ylabel('Test Set R²', fontsize=12, fontname="Arial")
plt.title('XGBoost Incremental vs Non-Redundant Features Performance', fontsize=14, fontname="Arial")
plt.legend(fontsize=10, prop={'family': 'Arial'})
plt.grid(alpha=0.3)
plt.tight_layout()

# 保存图像
comparison_file = os.path.join(save_dir, 'Incremental_vs_NonRedundant_Comparison.png')
plt.savefig(comparison_file, dpi=600, bbox_inches='tight')
plt.close()
print(f"Feature selection method comparison plot saved to: {comparison_file}")

# ==============================================================================
# 方法三：使用HistGradientBoosting进行特征选择
# ==============================================================================
print("\n3. Using HistGradientBoosting for Feature Selection")

# 标准化特征
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 创建记录性能的数据框
hgbr_performance = pd.DataFrame(columns=[
    'Max_Depth', 'Num_Features', 'Features', 'RMSE_Train', 'R2_Train',
    'RMSE_Test', 'R2_Test', 'Training_Time', 'Inference_Time'
])

# 测试不同的max_depth值（控制模型复杂度）
max_depths = [None, 2, 3, 5, 10]

for max_depth in max_depths:
    print(f"\nHistGradientBoosting Max Depth = {max_depth}")

    # 训练模型
    start_time = time.time()
    hgbr = HistGradientBoostingRegressor(
        max_depth=max_depth,
        max_iter=100,
        random_state=42
    )
    hgbr.fit(X_train_scaled, y_train)
    training_time = time.time() - start_time

    # 测量预测时间
    start_time = time.time()
    train_preds = hgbr.predict(X_train_scaled)
    test_preds = hgbr.predict(X_test_scaled)
    inference_time = time.time() - start_time

    # 获取特征重要性
    if hasattr(hgbr, 'feature_importances_'):
        importances = hgbr.feature_importances_
        indices = np.argsort(importances)[::-1]

        # 选择重要性非零的特征
        selected_features = [X_train.columns[i] for i in indices if importances[i] > 0]
        n_selected = len(selected_features)
    else:
        # 如果没有feature_importances_属性，使用所有特征
        selected_features = X_train.columns.tolist()
        n_selected = len(selected_features)

    # 计算性能指标
    rmse_train = sqrt(mean_squared_error(y_train, train_preds))
    rmse_test = sqrt(mean_squared_error(y_test, test_preds))
    r2_train = r2_score(y_train, train_preds)
    r2_test = r2_score(y_test, test_preds)

    print(f"Selected features: {n_selected}")
    print(f"RMSE (Train/Test): {rmse_train:.4f} / {rmse_test:.4f}")
    print(f"R² (Train/Test): {r2_train:.4f} / {r2_test:.4f}")

    # 记录结果 - 使用pd.concat代替append
    new_row = pd.DataFrame({
        'Max_Depth': [max_depth],
        'Num_Features': [n_selected],
        'Features': [", ".join(selected_features)],
        'RMSE_Train': [rmse_train],
        'R2_Train': [r2_train],
        'RMSE_Test': [rmse_test],
        'R2_Test': [r2_test],
        'Training_Time': [training_time],
        'Inference_Time': [inference_time]
    })
    hgbr_performance = pd.concat([hgbr_performance, new_row], ignore_index=True)

    # 记录方法结果
    new_row_results = pd.DataFrame({
        'Method': [f'HistGBoost_Depth_{max_depth}'],
        'Num_Features': [n_selected],
        'Features': [", ".join(selected_features)],
        'RMSE_Train': [rmse_train],
        'R2_Train': [r2_train],
        'RMSE_Test': [rmse_test],
        'R2_Test': [r2_test],
        'Training_Time': [training_time],
        'Inference_Time': [inference_time],
        'Efficiency_Index': [r2_test / n_selected if n_selected > 0 else 0]
    })
    results_df = pd.concat([results_df, new_row_results], ignore_index=True)

# 保存HistGradientBoosting性能结果
hgbr_file = os.path.join(save_dir, 'HistGradientBoosting_Feature_Selection.xlsx')
hgbr_performance.to_excel(hgbr_file, index=False)
print(f"HistGradientBoosting feature selection results saved to: {hgbr_file}")

# 可视化：Max_Depth vs 特征数量和性能
fig, ax1 = plt.subplots(figsize=(12, 6))

# 为分类的max_depth创建x刻度
x = np.arange(len(hgbr_performance))
max_depth_labels = [str(depth) if depth is not None else "None" for depth in hgbr_performance['Max_Depth']]

# 主轴：特征数量
ax1.bar(x, hgbr_performance['Num_Features'], width=0.4, color=colors['primary'], label='Feature Count')
ax1.set_xlabel('Max Depth', fontsize=12, fontname="Arial")
ax1.set_ylabel('Number of Features', fontsize=12, fontname="Arial")
ax1.tick_params(axis='y', labelcolor=colors['primary'])

# 标注特征数量
for i, row in hgbr_performance.iterrows():
    ax1.annotate(f"{int(row['Num_Features'])}",
                 (i, row['Num_Features']),
                 textcoords="offset points",
                 xytext=(0, 10),
                 ha='center',
                 fontsize=8,
                 fontname="Arial")

# 第二轴：R²
ax2 = ax1.twinx()
ax2.plot(x, hgbr_performance['R2_Test'], 'o-', color=colors['secondary'], label='Test Set R²')
ax2.set_ylabel('Test Set R²', fontsize=12, fontname="Arial")
ax2.tick_params(axis='y', labelcolor=colors['secondary'])

# 标注R²值
for i, row in hgbr_performance.iterrows():
    ax2.annotate(f"{row['R2_Test']:.3f}",
                 (i, row['R2_Test']),
                 textcoords="offset points",
                 xytext=(0, -15),
                 ha='center',
                 fontsize=8,
                 fontname="Arial")

# 设置x刻度
plt.xticks(x, max_depth_labels)

# 合并图例
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper center', fontsize=10, prop={'family': 'Arial'})

plt.title('Effect of HistGradientBoosting Max Depth on Feature Selection', fontsize=14, fontname="Arial")
plt.grid(alpha=0.3)
plt.tight_layout()

# 保存图像
hgbr_plot_file = os.path.join(save_dir, 'HistGradientBoosting_Performance.png')
plt.savefig(hgbr_plot_file, dpi=600, bbox_inches='tight')
plt.close()
print(f"HistGradientBoosting analysis plot saved to: {hgbr_plot_file}")

# ==============================================================================
# 方法四：递归特征消除 (RFE)
# ==============================================================================
print("\n4. Using Recursive Feature Elimination (RFE)")


# 创建XGBoost模型包装器用于RFE
class XGBRegWrapper:
    def __init__(self, learning_rate=0.1, n_estimators=100, max_depth=6):
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.model = xgb.XGBRegressor(
            learning_rate=self.learning_rate,
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            objective='reg:squarederror',
            random_state=42
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def score(self, X, y):
        return r2_score(y, self.model.predict(X))

    def transform(self, X):
        return X

    def fit_transform(self, X, y):
        self.fit(X, y)
        return self.transform(X)

    # 添加这两个方法使类兼容scikit-learn接口
    def get_params(self, deep=True):
        return {
            'learning_rate': self.learning_rate,
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth
        }

    def set_params(self, **parameters):
        for parameter, value in parameters.items():
            setattr(self, parameter, value)
        self.model = xgb.XGBRegressor(
            learning_rate=self.learning_rate,
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            objective='reg:squarederror',
            random_state=42
        )
        return self

    @property
    def feature_importances_(self):
        return self.model.feature_importances_


# 创建记录RFE性能的数据框
rfe_performance = pd.DataFrame(columns=[
    'Num_Features', 'Features', 'RMSE_Train', 'R2_Train',
    'RMSE_Test', 'R2_Test', 'Training_Time'
])

# 测试不同的特征数量
feature_counts_rfe = [5, 10, 20, 30, 40, 50, 100]

for n_features in feature_counts_rfe:
    if n_features > X_train.shape[1]:
        print(f"Skipping {n_features} features because total feature count is {X_train.shape[1]}")
        continue

    print(f"\nRFE selecting {n_features} features")

    # 训练RFE模型
    start_time = time.time()
    estimator = XGBRegWrapper(learning_rate=0.1, n_estimators=100, max_depth=6)
    rfe = RFE(estimator=estimator, n_features_to_select=n_features, step=1, verbose=0)
    rfe.fit(X_train, y_train)
    training_time = time.time() - start_time

    # 获取选定的特征
    selected_features_mask = rfe.support_
    selected_features = X_train.columns[selected_features_mask].tolist()

    # 使用选定的特征训练XGBoost
    X_train_selected = X_train[selected_features]
    X_test_selected = X_test[selected_features]

    dtrain = xgb.DMatrix(X_train_selected, label=y_train)
    dtest = xgb.DMatrix(X_test_selected, label=y_test)

    model = xgb.train(
        params,
        dtrain,
        num_boost_round=100,
        early_stopping_rounds=10,
        evals=[(dtrain, 'train'), (dtest, 'test')],
        verbose_eval=False
    )

    # 预测
    train_preds = model.predict(dtrain)
    test_preds = model.predict(dtest)

    # 计算性能指标
    rmse_train = sqrt(mean_squared_error(y_train, train_preds))
    rmse_test = sqrt(mean_squared_error(y_test, test_preds))
    r2_train = r2_score(y_train, train_preds)
    r2_test = r2_score(y_test, test_preds)

    print(f"RMSE (Train/Test): {rmse_train:.4f} / {rmse_test:.4f}")
    print(f"R² (Train/Test): {r2_train:.4f} / {r2_test:.4f}")

    # 记录结果 - 使用pd.concat代替append
    new_row = pd.DataFrame({
        'Num_Features': [n_features],
        'Features': [", ".join(selected_features)],
        'RMSE_Train': [rmse_train],
        'R2_Train': [r2_train],
        'RMSE_Test': [rmse_test],
        'R2_Test': [r2_test],
        'Training_Time': [training_time]
    })
    rfe_performance = pd.concat([rfe_performance, new_row], ignore_index=True)

    # 记录RFE方法结果
    new_row_results = pd.DataFrame({
        'Method': [f'RFE_{n_features}'],
        'Num_Features': [n_features],
        'Features': [", ".join(selected_features)],
        'RMSE_Train': [rmse_train],
        'R2_Train': [r2_train],
        'RMSE_Test': [rmse_test],
        'R2_Test': [r2_test],
        'Training_Time': [training_time],
        'Inference_Time': [0],  # 未测量
        'Efficiency_Index': [r2_test / n_features]
    })
    results_df = pd.concat([results_df, new_row_results], ignore_index=True)

# 保存RFE性能结果
rfe_file = os.path.join(save_dir, 'RFE_Feature_Selection.xlsx')
rfe_performance.to_excel(rfe_file, index=False)
print(f"RFE feature selection results saved to: {rfe_file}")

# 可视化：特征数量 vs 性能 (RFE)
plt.figure(figsize=(12, 6))

# 绘制R²和RMSE
plt.plot(rfe_performance['Num_Features'], rfe_performance['R2_Test'],
         'o-', color=colors['secondary'], label='Test Set R²')
plt.plot(rfe_performance['Num_Features'], rfe_performance['RMSE_Test'],
         'o-', color=colors['primary'], label='Test Set RMSE')

# 标注R²值
for i, row in rfe_performance.iterrows():
    plt.annotate(f"R²: {row['R2_Test']:.3f}",
                 (row['Num_Features'], row['R2_Test']),
                 textcoords="offset points",
                 xytext=(0, 10),
                 ha='center',
                 fontsize=8,
                 fontname="Arial")
    plt.annotate(f"RMSE: {row['RMSE_Test']:.3f}",
                 (row['Num_Features'], row['RMSE_Test']),
                 textcoords="offset points",
                 xytext=(0, -15),
                 ha='center',
                 fontsize=8,
                 fontname="Arial")

plt.xlabel('Number of Features', fontsize=12, fontname="Arial")
plt.title('Recursive Feature Elimination (RFE) Performance Analysis', fontsize=14, fontname="Arial")
plt.legend(fontsize=10, prop={'family': 'Arial'})
plt.grid(alpha=0.3)
plt.tight_layout()

# 保存图像
rfe_plot_file = os.path.join(save_dir, 'RFE_Performance.png')
plt.savefig(rfe_plot_file, dpi=600, bbox_inches='tight')
plt.close()
print(f"RFE feature selection analysis plot saved to: {rfe_plot_file}")

# ==============================================================================
# 方法比较
# ==============================================================================
print("\n5. Comparing Feature Selection Methods")

# 选择每种方法中性能最佳的配置
methods = results_df['Method'].str.split('_').str[0].unique()
best_by_method = pd.DataFrame(columns=results_df.columns)

for method in methods:
    # 过滤该方法的结果
    method_results = results_df[results_df['Method'].str.startswith(method)]

    # 找到R²最高的行
    best_idx = method_results['R2_Test'].idxmax()

    # 使用pd.concat添加行
    best_row = pd.DataFrame(results_df.loc[[best_idx]])
    best_by_method = pd.concat([best_by_method, best_row], ignore_index=True)

# 结果排序
best_by_method = best_by_method.sort_values('R2_Test', ascending=False).reset_index(drop=True)

# 保存最佳结果
best_methods_file = os.path.join(save_dir, 'Best_Feature_Selection_Methods.xlsx')
best_by_method.to_excel(best_methods_file, index=False)
print(f"Best methods by feature selection approach saved to: {best_methods_file}")

# 可视化：方法比较
fig, ax1 = plt.subplots(figsize=(12, 6))

# 主轴：R²
x = np.arange(len(best_by_method))
ax1.bar(x, best_by_method['R2_Test'], width=0.4, color=colors['secondary'], label='Test Set R²')
ax1.set_ylabel('Test Set R²', fontsize=12, fontname="Arial")
ax1.set_xlabel('Feature Selection Method', fontsize=12, fontname="Arial")

# 标注R²值
for i, row in best_by_method.iterrows():
    ax1.annotate(f"{row['R2_Test']:.3f}",
                 (i, row['R2_Test']),
                 textcoords="offset points",
                 xytext=(0, 5),
                 ha='center',
                 fontsize=8,
                 fontname="Arial")

# 设置x刻度
ax1.set_xticks(x)
method_labels = [f"{row['Method']} ({int(row['Num_Features'])} features)" for _, row in best_by_method.iterrows()]
ax1.set_xticklabels(method_labels, rotation=45, ha='right', fontname="Arial")

# 第二轴：特征数量
ax2 = ax1.twinx()
ax2.plot(x, best_by_method['Num_Features'], 'o-', color=colors['primary'], label='Feature Count')
ax2.set_ylabel('Feature Count', fontsize=12, fontname="Arial")
ax2.tick_params(axis='y', labelcolor=colors['primary'])

# 合并图例
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=10, prop={'family': 'Arial'})

plt.title('Performance Comparison of Feature Selection Methods', fontsize=14, fontname="Arial")
plt.tight_layout()

# 保存图像
methods_comparison_file = os.path.join(save_dir, 'Methods_Comparison.png')
plt.savefig(methods_comparison_file, dpi=600, bbox_inches='tight')
plt.close()
print(f"Method comparison plot saved to: {methods_comparison_file}")

# 效率指数比较
plt.figure(figsize=(12, 6))
plt.bar(x, best_by_method['Efficiency_Index'], color=colors['tertiary'])

# 标注效率指数
for i, row in best_by_method.iterrows():
    plt.annotate(f"{row['Efficiency_Index']:.4f}",
                 (i, row['Efficiency_Index']),
                 textcoords="offset points",
                 xytext=(0, 5),
                 ha='center',
                 fontsize=8,
                 fontname="Arial")

plt.ylabel('Efficiency Index (R² / Feature Proportion)', fontsize=12, fontname="Arial")
plt.title('Efficiency Comparison of Feature Selection Methods', fontsize=14, fontname="Arial")
plt.xticks(x, method_labels, rotation=45, ha='right', fontname="Arial")
plt.tight_layout()

# 保存图像
efficiency_comparison_file = os.path.join(save_dir, 'Methods_Efficiency_Comparison.png')
plt.savefig(efficiency_comparison_file, dpi=600, bbox_inches='tight')
plt.close()
print(f"Method efficiency comparison plot saved to: {efficiency_comparison_file}")

# ==============================================================================
# 集成方法：特征选择集成
# ==============================================================================
print("\n6. Ensemble Feature Selection - Combining Important Features from All Methods")

# 从每种方法中提取选择的特征
all_selected_features = set()
feature_votes = {}

for _, row in best_by_method.iterrows():
    method = row['Method']
    features = row['Features'].split(", ")

    for feature in features:
        all_selected_features.add(feature)
        if feature not in feature_votes:
            feature_votes[feature] = []
        feature_votes[feature].append(method)

# 创建特征投票统计
feature_votes_df = pd.DataFrame([
    {'Feature': feature, 'Votes': len(methods), 'Voting_Methods': ", ".join(methods)}
    for feature, methods in feature_votes.items()
]).sort_values('Votes', ascending=False)

# 保存特征投票统计
votes_file = os.path.join(save_dir, 'Feature_Voting.xlsx')
feature_votes_df.to_excel(votes_file, index=False)
print(f"Feature voting statistics saved to: {votes_file}")

# 选择得票数高的特征（至少被2种方法选择）
min_votes = 2
ensemble_features = feature_votes_df[feature_votes_df['Votes'] >= min_votes]['Feature'].tolist()
print(f"Ensemble selected features (votes ≥ {min_votes}): {len(ensemble_features)}")

# 使用集成选择的特征训练模型
X_train_ensemble = X_train[ensemble_features]
X_test_ensemble = X_test[ensemble_features]

dtrain_ensemble = xgb.DMatrix(X_train_ensemble, label=y_train)
dtest_ensemble = xgb.DMatrix(X_test_ensemble, label=y_test)

# 测量训练时间
start_time = time.time()
model_ensemble = xgb.train(
    params,
    dtrain_ensemble,
    num_boost_round=100,
    early_stopping_rounds=10,
    evals=[(dtrain_ensemble, 'train'), (dtest_ensemble, 'test')],
    verbose_eval=False
)
training_time = time.time() - start_time

# 测量预测和推理时间
start_time = time.time()
train_preds = model_ensemble.predict(dtrain_ensemble)
test_preds = model_ensemble.predict(dtest_ensemble)
inference_time = time.time() - start_time

# 计算性能指标
rmse_train = sqrt(mean_squared_error(y_train, train_preds))
rmse_test = sqrt(mean_squared_error(y_test, test_preds))
r2_train = r2_score(y_train, train_preds)
r2_test = r2_score(y_test, test_preds)

print(f"Ensemble Feature Selection - RMSE (Train/Test): {rmse_train:.4f} / {rmse_test:.4f}")
print(f"Ensemble Feature Selection - R² (Train/Test): {r2_train:.4f} / {r2_test:.4f}")

# 添加集成方法结果 - 使用pd.concat代替append
new_row_ensemble = pd.DataFrame({
    'Method': ['Ensemble'],
    'Num_Features': [len(ensemble_features)],
    'Features': [", ".join(ensemble_features)],
    'RMSE_Train': [rmse_train],
    'R2_Train': [r2_train],
    'RMSE_Test': [rmse_test],
    'R2_Test': [r2_test],
    'Training_Time': [training_time],
    'Inference_Time': [inference_time],
    'Efficiency_Index': [r2_test / len(ensemble_features)]
})
results_df = pd.concat([results_df, new_row_ensemble], ignore_index=True)

# 可视化：特征投票分布
plt.figure(figsize=(12, 8))
sns.countplot(y='Votes', data=feature_votes_df, palette='Blues_r')
plt.title('Distribution of Feature Selection Frequency', fontsize=14, fontname="Arial")
plt.xlabel('Number of Features', fontsize=12, fontname="Arial")
plt.ylabel('Vote Count', fontsize=12, fontname="Arial")
plt.tight_layout()

# 保存图像
votes_dist_file = os.path.join(save_dir, 'Feature_Votes_Distribution.png')
plt.savefig(votes_dist_file, dpi=600, bbox_inches='tight')
plt.close()
print(f"Feature vote distribution plot saved to: {votes_dist_file}")

# 添加集成方法到比较中
best_by_method = pd.concat([best_by_method, results_df[results_df['Method'] == 'Ensemble']], ignore_index=True)
best_by_method = best_by_method.sort_values('R2_Test', ascending=False).reset_index(drop=True)

# 更新最佳方法比较
best_methods_file = os.path.join(save_dir, 'Best_Feature_Selection_Methods_with_Ensemble.xlsx')
best_by_method.to_excel(best_methods_file, index=False)
print(f"Best methods including ensemble approach saved to: {best_methods_file}")

# 更新方法比较可视化
fig, ax1 = plt.subplots(figsize=(14, 6))

# 主轴：R²
x = np.arange(len(best_by_method))
bars = ax1.bar(x, best_by_method['R2_Test'], width=0.4,
               color=[colors['quaternary'] if method == 'Ensemble' else colors['secondary']
                      for method in best_by_method['Method']])
ax1.set_ylabel('Test Set R²', fontsize=12, fontname="Arial")
ax1.set_xlabel('Feature Selection Method', fontsize=12, fontname="Arial")

# 标注R²值
for i, row in best_by_method.iterrows():
    ax1.annotate(f"{row['R2_Test']:.3f}",
                 (i, row['R2_Test']),
                 textcoords="offset points",
                 xytext=(0, 5),
                 ha='center',
                 fontsize=8,
                 fontname="Arial")

# 设置x刻度
ax1.set_xticks(x)
method_labels = [f"{row['Method']} ({int(row['Num_Features'])} features)" for _, row in best_by_method.iterrows()]
ax1.set_xticklabels(method_labels, rotation=45, ha='right', fontname="Arial")

# 第二轴：特征数量
ax2 = ax1.twinx()
ax2.plot(x, best_by_method['Num_Features'], 'o-', color=colors['primary'], label='Feature Count')
ax2.set_ylabel('Feature Count', fontsize=12, fontname="Arial")
ax2.tick_params(axis='y', labelcolor=colors['primary'])

# 添加图例
handles, labels = ax1.get_legend_handles_labels()
handles.append(bars[0])
handles.append(bars[-1] if len(bars) > 1 else bars[0])
labels.append('Standard Method R²')
labels.append('Ensemble Method R²')
ax1.legend(handles, labels, loc='upper right', fontsize=10, prop={'family': 'Arial'})

plt.title('Performance Comparison of Feature Selection Methods (Including Ensemble)', fontsize=14, fontname="Arial")
plt.tight_layout()

# 保存图像
updated_comparison_file = os.path.join(save_dir, 'Methods_Comparison_with_Ensemble.png')
plt.savefig(updated_comparison_file, dpi=600, bbox_inches='tight')
plt.close()
print(f"Updated method comparison plot saved to: {updated_comparison_file}")

# 保存所有结果
results_file = os.path.join(save_dir, 'All_Feature_Selection_Results.xlsx')
results_df.to_excel(results_file, index=False)
print(f"All feature selection results saved to: {results_file}")

# 总结最优特征选择方法
best_method_idx = best_by_method['R2_Test'].idxmax()
best_method = best_by_method.iloc[best_method_idx]

print("\n" + "=" * 80)
print("Feature Selection Analysis Summary")
print("=" * 80)
print(f"Best Method: {best_method['Method']}")
print(f"Feature Count: {int(best_method['Num_Features'])}")
print(f"Test Set RMSE: {best_method['RMSE_Test']:.4f}")
print(f"Test Set R²: {best_method['R2_Test']:.4f}")
print(f"Efficiency Index: {best_method['Efficiency_Index']:.4f}")
print("=" * 80)

print("\nAnalysis complete! All results saved to specified directory.")