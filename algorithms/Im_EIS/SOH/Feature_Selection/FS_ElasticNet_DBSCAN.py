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
from sklearn.impute import MissingIndicator
from sklearn.linear_model import ElasticNetCV
from sklearn.inspection import permutation_importance
from scipy.stats import pearsonr, spearmanr
from math import sqrt
import warnings
from xgboost import XGBRegressor

# 忽略警告
warnings.filterwarnings('ignore')

# 设置全局字体
plt.rcParams['font.family'] = 'Arial'

# 创建保存目录
save_dir = r"C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\531_EIS_state_V_45C01\Feature_Selection_Analysis"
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
file_path = r'C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\531_EIS_state_V_45C01\531_EIS_state_V_45C01_EIS_DRT_correlation_re.xlsx'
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

# 检查NaN值
nan_count = X.isna().sum().sum()
print(f"Total NaN values in dataset: {nan_count}")
print(f"Features with NaN values: {X.columns[X.isna().any()].tolist()}")

# 创建NaN位置的指示器特征
indicator = MissingIndicator()
missing_indicators = indicator.fit_transform(X)
if indicator.features_.size > 0:  # 确保有含NaN的特征
    missing_indicators_df = pd.DataFrame(
        missing_indicators,
        columns=[f"{X.columns[i]}_missing" for i in indicator.features_]
    )
    # 将缺失指示器与原始数据合并
    X_with_indicators = pd.concat([X.reset_index(drop=True), missing_indicators_df.reset_index(drop=True)], axis=1)
else:
    X_with_indicators = X.copy()

print(f"Enhanced dataset with missing indicators: {X_with_indicators.shape}")

# 训练集和测试集划分
X_train, X_test, y_train, y_test = train_test_split(X_with_indicators, y, test_size=0.2, random_state=42)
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
# 方法一：基于XGBoost特征重要性的递增选择（保留NaN值）
# ==============================================================================
print("\n1. XGBoost Feature Importance-based Incremental Selection (NaN preserved)")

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
# 正确处理NaN值
dtrain_full = xgb.DMatrix(X_train, label=y_train, missing=np.nan)
dtest_full = xgb.DMatrix(X_test, label=y_test, missing=np.nan)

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

    # 正确处理NaN值
    dtrain = xgb.DMatrix(X_train_selected, label=y_train, missing=np.nan)
    dtest = xgb.DMatrix(X_test_selected, label=y_test, missing=np.nan)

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

# ==============================================================================
# 方法二：冗余检测（保留NaN值）
# ==============================================================================
print("\n2. Redundancy Detection (NaN preserved)")

# 获取前50个最重要的特征
top_features = features_ordered[:50]
X_top = X[top_features]

# 计算相关性矩阵，pandas的corr会自动处理NaN值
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
corr_threshold = 0.95

for i in range(len(top_features)):
    for j in range(i + 1, len(top_features)):
        # 使用pandas的corr方法会自动处理NaN值
        if abs(corr_spearman.iloc[i, j]) > corr_threshold:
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
            # 使用pandas的corr处理带有NaN值的相关性计算
            r = X[[feature, selected_feature]].corr(method='spearman').iloc[0, 1]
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

    # 正确处理NaN值
    dtrain = xgb.DMatrix(X_train_selected, label=y_train, missing=np.nan)
    dtest = xgb.DMatrix(X_test_selected, label=y_test, missing=np.nan)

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

# ==============================
# 方法三：ElasticNet 稀疏建模选择（使用NaN标记策略）
# ==============================
print("\n3. ElasticNet Feature Selection (with NaN indicators)")

# 创建用于ElasticNet的数据 - 带有NaN指示器
X_safe = X.copy().fillna(-9999)  # 用一个极端值替换NaN以便ElasticNet处理

# 创建NaN位置的指示器特征
indicator = MissingIndicator()
missing_indicators = indicator.fit_transform(X)
if indicator.features_.size > 0:
    missing_indicators_df = pd.DataFrame(
        missing_indicators,
        columns=[f"{X.columns[i]}_missing" for i in indicator.features_]
    )
    # 将缺失指示器与安全替代的数据合并
    X_elastic = pd.concat([pd.DataFrame(X_safe), missing_indicators_df], axis=1)
else:
    X_elastic = pd.DataFrame(X_safe)

# 创建训练和测试集
X_train_elastic, X_test_elastic, y_train_elastic, y_test_elastic = train_test_split(
    X_elastic, y, test_size=0.3, random_state=42)

# 训练ElasticNet
start_time = time.time()
enet = ElasticNetCV(l1_ratio=[.1, .5, .7, .9, .95, .99], cv=5, random_state=42)
enet.fit(X_train_elastic, y_train_elastic)
elastic_training_time = time.time() - start_time

# 获取非零系数的特征
selected_enet_features = X_elastic.columns[enet.coef_ != 0].tolist()

# 使用选定特征进行预测
start_time = time.time()
y_train_pred = enet.predict(X_train_elastic)
y_test_pred = enet.predict(X_test_elastic)
elastic_inference_time = time.time() - start_time

# 计算性能指标
rmse_train = sqrt(mean_squared_error(y_train_elastic, y_train_pred))
rmse_test = sqrt(mean_squared_error(y_test_elastic, y_test_pred))
r2_train = r2_score(y_train_elastic, y_train_pred)
r2_test = r2_score(y_test_elastic, y_test_pred)

# 将ElasticNet结果添加到结果数据框
results_df = pd.concat([results_df, pd.DataFrame({
    'Method': ['ElasticNet_NaN_Indicator'],
    'Num_Features': [len(selected_enet_features)],
    'Features': [", ".join(selected_enet_features)],
    'RMSE_Train': [rmse_train],
    'R2_Train': [r2_train],
    'RMSE_Test': [rmse_test],
    'R2_Test': [r2_test],
    'Training_Time': [elastic_training_time],
    'Inference_Time': [elastic_inference_time],
    'Efficiency_Index': [r2_test / len(selected_enet_features) if len(selected_enet_features) > 0 else 0]
})], ignore_index=True)

print(f"ElasticNet selected {len(selected_enet_features)} features. R2 Test: {r2_test:.4f}")

# 保存ElasticNet特征
enet_features_df = pd.DataFrame({
    'Feature': selected_enet_features,
    'Coefficient': enet.coef_[enet.coef_ != 0]
}).sort_values('Coefficient', key=abs, ascending=False)

enet_file = os.path.join(save_dir, 'ElasticNet_Selected_Features.xlsx')
enet_features_df.to_excel(enet_file, index=False)
print(f"ElasticNet feature selection results saved to: {enet_file}")

# ==============================
# 方法四：Permutation Importance（保留NaN值）
# ==============================
print("\n4. Permutation Importance Feature Selection")


# 创建XGBoost包装器以用于Permutation Importance
xgb_sklearn = XGBRegressor(
    objective='reg:squarederror',
    learning_rate=0.1,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    alpha=0,
    lambda_=1,
    n_estimators=100,
    random_state=42
)

# 训练模型，允许处理NaN值
xgb_sklearn.fit(X_train, y_train)

# 现在使用这个模型进行permutation_importance计算
result = permutation_importance(
    xgb_sklearn, X_test, y_test,
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)
perm_imp_time = time.time() - start_time

# 创建Permutation Importance数据框
if isinstance(X_test, pd.DataFrame):
    features = X_test.columns
else:
    features = X.columns[:X_test.shape[1]]  # 假设X_test的列顺序与X相同

perm_importance_df = pd.DataFrame({
    'Feature': features,
    'Importance': result.importances_mean,
    'Std': result.importances_std
}).sort_values('Importance', ascending=False)

# 保存Permutation Importance表格
perm_importance_file = os.path.join(save_dir, 'Permutation_Importance.xlsx')
perm_importance_df.to_excel(perm_importance_file, index=False)
print(f"Permutation importance saved to: {perm_importance_file}")

# 计算需要显示的前20%特征数量
perm_top_n_display = int(len(perm_importance_df) * 0.2)
print(
    f"Displaying top {perm_top_n_display} features ({perm_top_n_display / len(perm_importance_df):.1%}) by permutation importance")

# 可视化Permutation Importance
fig, ax = plt.subplots(figsize=(10, 8))
y_pos = np.arange(perm_top_n_display)

ax.barh(y_pos, perm_importance_df['Importance'].values[:perm_top_n_display],
        xerr=perm_importance_df['Std'].values[:perm_top_n_display], align='center',
        color=colors['secondary'], ecolor='black', alpha=0.8)
ax.set_yticks(y_pos)
ax.set_yticklabels(perm_importance_df['Feature'].values[:perm_top_n_display], fontname="Arial")
ax.set_xlabel('Permutation Importance (decrease in model score)', fontsize=12, fontname="Arial")
ax.set_title(f'Top 20% Permutation Feature Importance', fontsize=14, fontname="Arial")

# 保存Permutation Importance图
perm_imp_figure_file = os.path.join(save_dir, 'Permutation_Importance.png')
plt.savefig(perm_imp_figure_file, dpi=600, bbox_inches='tight')
plt.close()
print(f"Permutation importance figure saved to: {perm_imp_figure_file}")

# 比较XGBoost和Permutation特征重要性
common_features = set(importance_df['Feature'].tolist()) & set(perm_importance_df['Feature'].values)
print(f"Number of common features between XGBoost and Permutation importance: {len(common_features)}")

# 创建比较数据框
compare_df = pd.DataFrame(index=list(common_features))
compare_df['XGBoost Importance'] = pd.Series({
    f: importance_df[importance_df['Feature'] == f]['Gain_Normalized'].values[0]
    if f in importance_df['Feature'].values else 0
    for f in common_features
})
compare_df['Permutation Importance'] = pd.Series({
    f: perm_importance_df[perm_importance_df['Feature'] == f]['Importance'].values[0]
    if f in perm_importance_df['Feature'].values else 0
    for f in common_features
})

# 标准化两个重要性度量
compare_df['XGBoost Importance'] = compare_df['XGBoost Importance'] / compare_df['XGBoost Importance'].max()
compare_df['Permutation Importance'] = compare_df['Permutation Importance'] / compare_df['Permutation Importance'].max()
compare_df = compare_df.sort_values('Permutation Importance', ascending=False).head(20)

# 保存特征重要性比较表格
compare_file = os.path.join(save_dir, 'Importance_Comparison.xlsx')
compare_df.to_excel(compare_file)
print(f"Feature importance comparison saved to: {compare_file}")

# 可视化比较
fig, ax = plt.subplots(figsize=(7, 5.25))
compare_df.plot(kind='barh', figsize=(7, 5.25), ax=ax)
ax.set_xlabel('Normalized Importance', fontsize=12, fontname="Arial")
ax.set_title('XGBoost vs Permutation Feature Importance', fontsize=14, fontname="Arial")
ax.legend(loc='lower right', prop={'family': 'Arial'})

# 保存比较图
compare_figure_file = os.path.join(save_dir, 'Importance_Comparison.png')
plt.savefig(compare_figure_file, dpi=600, bbox_inches='tight')
plt.close()
print(f"Feature importance comparison figure saved to: {compare_figure_file}")

# 基于Permutation Importance选择特征
perm_top_features_count = int(len(perm_importance_df) * 0.2)
perm_top_features = perm_importance_df['Feature'].values[:perm_top_features_count]
print(f"Number of features selected based on Permutation Importance: {len(perm_top_features)}")

# 保存Permutation top特征表格
perm_top_df = pd.DataFrame({
    'Feature': perm_top_features,
    'Importance': perm_importance_df['Importance'].values[:perm_top_features_count]
})
perm_top_file = os.path.join(save_dir, 'Permutation_Top_Features.xlsx')
perm_top_df.to_excel(perm_top_file, index=False)
print(f"Permutation top features saved to: {perm_top_file}")

# 使用Permutation选择的特征训练XGBoost模型
print("Training model with Permutation Importance selected features...")
X_train_perm = X_train[perm_top_features]
X_test_perm = X_test[perm_top_features]

# 正确处理NaN值
dtrain_perm = xgb.DMatrix(X_train_perm, label=y_train, missing=np.nan)
dtest_perm = xgb.DMatrix(X_test_perm, label=y_test, missing=np.nan)

# 测量训练时间
start_time = time.time()
model_perm = xgb.train(
    params,
    dtrain_perm,
    num_boost_round=100,
    early_stopping_rounds=10,
    evals=[(dtrain_perm, 'train'), (dtest_perm, 'test')],
    verbose_eval=False
)
perm_training_time = time.time() - start_time

# 测量预测时间
start_time = time.time()
preds_train_perm = model_perm.predict(dtrain_perm)
preds_test_perm = model_perm.predict(dtest_perm)
perm_inference_time = time.time() - start_time

# 计算性能指标
rmse_train_perm = sqrt(mean_squared_error(y_train, preds_train_perm))
rmse_test_perm = sqrt(mean_squared_error(y_test, preds_test_perm))
r2_train_perm = r2_score(y_train, preds_train_perm)
r2_test_perm = r2_score(y_test, preds_test_perm)

print(f"Permutation-based Feature Selection - RMSE: {rmse_test_perm:.4f}, R²: {r2_test_perm:.4f}")

# 将Permutation结果添加到结果数据框
results_df = pd.concat([results_df, pd.DataFrame({
    'Method': ['Permutation_Importance'],
    'Num_Features': [len(perm_top_features)],
    'Features': [", ".join(perm_top_features)],
    'RMSE_Train': [rmse_train_perm],
    'R2_Train': [r2_train_perm],
    'RMSE_Test': [rmse_test_perm],
    'R2_Test': [r2_test_perm],
    'Training_Time': [perm_training_time],
    'Inference_Time': [perm_inference_time],
    'Efficiency_Index': [r2_test_perm / len(perm_top_features)]
})], ignore_index=True)

# ==============================================================================
# 方法五：递归特征消除 (RFE)，保留NaN值
# ==============================================================================
print("\n5. Using Recursive Feature Elimination (RFE) with NaN preservation")


# 创建XGBoost模型包装器用于RFE，能够处理NaN值
class XGBRegWrapper:
    def __init__(self, learning_rate=0.1, n_estimators=100, max_depth=6, missing=np.nan):
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.missing = missing
        self.model = None
        self.feature_importances_ = None

    def fit(self, X, y):
        # 将X转换为DataFrame如果它不是
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        dtrain = xgb.DMatrix(X, label=y, missing=self.missing)
        params = {
            'learning_rate': self.learning_rate,
            'max_depth': self.max_depth,
            'objective': 'reg:squarederror'
        }
        self.model = xgb.train(params, dtrain, num_boost_round=self.n_estimators)

        # 获取特征重要性
        importance = self.model.get_score(importance_type='gain')
        self.feature_importances_ = np.zeros(X.shape[1])
        for i, col in enumerate(X.columns):
            if col in importance:
                self.feature_importances_[i] = importance[col]

        return self

    def predict(self, X):
        if self.model is None:
            raise ValueError("Model not fitted yet.")
        dtest = xgb.DMatrix(X, missing=self.missing)
        return self.model.predict(dtest)

    def score(self, X, y):
        preds = self.predict(X)
        return r2_score(y, preds)

    def transform(self, X):
        return X

    def fit_transform(self, X, y):
        self.fit(X, y)
        return self.transform(X)

    def get_params(self, deep=True):
        return {
            'learning_rate': self.learning_rate,
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
            'missing': self.missing
        }

    def set_params(self, **parameters):
        for parameter, value in parameters.items():
            setattr(self, parameter, value)
        return self


# 创建记录RFE性能的数据框
rfe_performance = pd.DataFrame(columns=[
    'Num_Features', 'Features', 'RMSE_Train', 'R2_Train',
    'RMSE_Test', 'R2_Test', 'Training_Time'
])

# 测试不同的特征数量
# feature_counts_rfe = [5, 10, 20, 30, 40, 50]
feature_counts_rfe = [1, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60]

for n_features in feature_counts_rfe:
    if n_features > X_train.shape[1]:
        print(f"Skipping {n_features} features because total feature count is {X_train.shape[1]}")
        continue

    print(f"\nRFE selecting {n_features} features")

    # 训练RFE模型
    start_time = time.time()
    estimator = XGBRegWrapper(learning_rate=0.1, n_estimators=100, max_depth=6, missing=np.nan)

    # 使用pandas DataFrame，这样RFE可以获取列名
    X_train_df = pd.DataFrame(X_train)
    X_test_df = pd.DataFrame(X_test)

    rfe = RFE(estimator=estimator, n_features_to_select=n_features, step=1, verbose=0)
    rfe.fit(X_train_df, y_train)
    training_time = time.time() - start_time

    # 获取选定的特征
    selected_features_mask = rfe.support_
    # 确保X_train是DataFrame或使用原始特征名
    if isinstance(X_train, pd.DataFrame):
        selected_features = X_train.columns[selected_features_mask].tolist()
    else:
        # 使用原始的特征名列表
        original_features = X.columns.tolist()
        selected_features = [original_features[i] for i in range(len(selected_features_mask)) if
                             selected_features_mask[i]]

    # 使用选定的特征训练XGBoost
    X_train_selected = X_train[selected_features]
    X_test_selected = X_test[selected_features]

    # 正确处理NaN值
    dtrain = xgb.DMatrix(X_train_selected, label=y_train, missing=np.nan)
    dtest = xgb.DMatrix(X_test_selected, label=y_test, missing=np.nan)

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

# ==============================
# 方法六：DBSCAN特征聚类选择（保留NaN值）
# ==============================
print("\n6. DBSCAN Feature Clustering for Selection (NaN preserved)")

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import nan_euclidean_distances
import scipy.stats as stats


# 计算特征的相关性矩阵，处理NaN值
def correlation_matrix_with_nan(X):
    n_features = X.shape[1]
    corr_matrix = np.zeros((n_features, n_features))

    for i in range(n_features):
        for j in range(i, n_features):
            # 获取两个特征的值
            x_i = X.iloc[:, i].values
            x_j = X.iloc[:, j].values

            # 找出两个特征都不是NaN的样本
            mask = ~(np.isnan(x_i) | np.isnan(x_j))

            if mask.sum() > 1:  # 至少需要两个样本进行相关性计算
                # 计算Spearman相关系数
                corr, _ = stats.spearmanr(x_i[mask], x_j[mask])
                if np.isnan(corr):
                    corr = 0  # 处理极端情况
                corr_matrix[i, j] = corr
                corr_matrix[j, i] = corr
            else:
                corr_matrix[i, j] = 0
                corr_matrix[j, i] = 0

    # 设置对角线为1
    np.fill_diagonal(corr_matrix, 1)
    return corr_matrix


# 基于相关性创建特征距离矩阵
# 相关性高的特征距离小，相关性低的特征距离大
def correlation_distance_matrix(corr_matrix):
    # 将相关系数转换为距离：1 - |corr|
    # 相关性强(正或负)的特征距离小，不相关的特征距离大
    return 1 - np.abs(corr_matrix)


print("Computing feature correlation matrix...")
corr_matrix = correlation_matrix_with_nan(X)
distance_matrix = correlation_distance_matrix(corr_matrix)

# 应用DBSCAN聚类
print("Applying DBSCAN clustering to features...")
# 尝试不同的eps值来优化聚类
eps_values = [0.1, 0.2, 0.3, 0.4, 0.5]
min_samples_values = [2, 3, 4, 5]

best_n_clusters = 0
best_params = None
best_labels = None

# 寻找最佳DBSCAN参数
for eps in eps_values:
    for min_samples in min_samples_values:
        dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric='precomputed')
        cluster_labels = dbscan.fit_predict(distance_matrix)

        # 计算有效聚类数（不包括噪声点，标记为-1）
        n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)

        # 我们希望聚类数在特征总数的10%-30%之间
        target_range = (X.shape[1] * 0.1, X.shape[1] * 0.3)

        if target_range[0] <= n_clusters <= target_range[1]:
            # 找到符合目标范围的聚类参数
            best_n_clusters = n_clusters
            best_params = (eps, min_samples)
            best_labels = cluster_labels
            break

    if best_params is not None:
        break

# 如果没有找到合适的参数，使用默认参数
if best_params is None:
    print("No optimal parameters found, using default...")
    dbscan = DBSCAN(eps=0.3, min_samples=3, metric='precomputed')
    best_labels = dbscan.fit_predict(distance_matrix)
    best_n_clusters = len(set(best_labels)) - (1 if -1 in best_labels else 0)
    best_params = (0.3, 3)

print(f"DBSCAN clustering completed with eps={best_params[0]}, min_samples={best_params[1]}")
print(f"Number of feature clusters: {best_n_clusters}")

# 创建特征聚类映射
feature_clusters = {}
for i, label in enumerate(best_labels):
    if label not in feature_clusters:
        feature_clusters[label] = []
    feature_clusters[label].append(X.columns[i])

# 保存特征聚类结果
cluster_records = []
for cluster_id, features in feature_clusters.items():
    for feature in features:
        cluster_records.append({
            'Cluster_ID': cluster_id,
            'Feature': feature
        })

cluster_df = pd.DataFrame(cluster_records)
cluster_file = os.path.join(save_dir, 'DBSCAN_Feature_Clusters.xlsx')
cluster_df.to_excel(cluster_file, index=False)
print(f"Feature clustering results saved to: {cluster_file}")

# 基于聚类结果选择特征
# 策略：从每个聚类中选择重要性最高的特征
print("Selecting representative features from each cluster...")

# 使用XGBoost特征重要性作为参考
# 假设importance_df是之前计算的XGBoost特征重要性表格
importance_dict = dict(zip(importance_df['Feature'], importance_df['Gain']))

# 从每个聚类中选择最重要的特征
selected_dbscan_features = []

for cluster_id, features in feature_clusters.items():
    if cluster_id == -1:  # 噪声点，每个都单独考虑
        selected_dbscan_features.extend(features)
    else:
        # 按重要性排序特征
        cluster_features_importance = [(f, importance_dict.get(f, 0)) for f in features]
        cluster_features_importance.sort(key=lambda x: x[1], reverse=True)

        # 选择最重要的特征（或者可以选择前N个）
        selected_dbscan_features.append(cluster_features_importance[0][0])

print(f"Selected {len(selected_dbscan_features)} features using DBSCAN clustering")

# 使用DBSCAN选择的特征训练模型
X_train_dbscan = X_train[selected_dbscan_features]
X_test_dbscan = X_test[selected_dbscan_features]

# 正确处理NaN值
dtrain_dbscan = xgb.DMatrix(X_train_dbscan, label=y_train, missing=np.nan)
dtest_dbscan = xgb.DMatrix(X_test_dbscan, label=y_test, missing=np.nan)

# 测量训练时间
start_time = time.time()
model_dbscan = xgb.train(
    params,
    dtrain_dbscan,
    num_boost_round=100,
    early_stopping_rounds=10,
    evals=[(dtrain_dbscan, 'train'), (dtest_dbscan, 'test')],
    verbose_eval=False
)
dbscan_training_time = time.time() - start_time

# 测量预测时间
start_time = time.time()
train_preds_dbscan = model_dbscan.predict(dtrain_dbscan)
test_preds_dbscan = model_dbscan.predict(dtest_dbscan)
dbscan_inference_time = time.time() - start_time

# 计算性能指标
rmse_train_dbscan = sqrt(mean_squared_error(y_train, train_preds_dbscan))
rmse_test_dbscan = sqrt(mean_squared_error(y_test, test_preds_dbscan))
r2_train_dbscan = r2_score(y_train, train_preds_dbscan)
r2_test_dbscan = r2_score(y_test, test_preds_dbscan)

print(f"DBSCAN Feature Selection - RMSE (Train/Test): {rmse_train_dbscan:.4f} / {rmse_test_dbscan:.4f}")
print(f"DBSCAN Feature Selection - R² (Train/Test): {r2_train_dbscan:.4f} / {r2_test_dbscan:.4f}")

# 将DBSCAN结果添加到结果数据框
results_df = pd.concat([results_df, pd.DataFrame({
    'Method': ['DBSCAN_Clustering'],
    'Num_Features': [len(selected_dbscan_features)],
    'Features': [", ".join(selected_dbscan_features)],
    'RMSE_Train': [rmse_train_dbscan],
    'R2_Train': [r2_train_dbscan],
    'RMSE_Test': [rmse_test_dbscan],
    'R2_Test': [r2_test_dbscan],
    'Training_Time': [dbscan_training_time],
    'Inference_Time': [dbscan_inference_time],
    'Efficiency_Index': [r2_test_dbscan / len(selected_dbscan_features)]
})], ignore_index=True)

# 可视化DBSCAN聚类结果
try:
    # 使用多维缩放(MDS)将特征距离矩阵降到2D进行可视化
    from sklearn.manifold import MDS

    # 应用MDS降维
    mds = MDS(n_components=2, dissimilarity='precomputed', random_state=42)
    feature_positions = mds.fit_transform(distance_matrix)

    # 创建可视化
    plt.figure(figsize=(12, 10))

    # 为每个聚类分配颜色
    unique_labels = set(best_labels)
    colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels)))

    for k, col in zip(unique_labels, colors):
        if k == -1:
            # 噪声点为黑色
            col = 'k'

        class_member_mask = (best_labels == k)

        xy = feature_positions[class_member_mask]
        plt.scatter(xy[:, 0], xy[:, 1], s=50, c=[col], label=f'Cluster {k}')

        # 添加特征名标签
        for i, (x, y) in enumerate(xy):
            feat_idx = np.where(class_member_mask)[0][i]
            feat_name = X.columns[feat_idx]
            plt.annotate(feat_name, (x, y), fontsize=8, alpha=0.7)

    plt.title('DBSCAN Feature Clustering Visualization', fontsize=14, fontname="Arial")
    plt.legend(loc='best')
    plt.grid(alpha=0.3)

    # 保存图像
    dbscan_vis_file = os.path.join(save_dir, 'DBSCAN_Clustering_Visualization.png')
    plt.savefig(dbscan_vis_file, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"DBSCAN clustering visualization saved to: {dbscan_vis_file}")
except Exception as e:
    print(f"Could not create DBSCAN visualization: {str(e)}")

# 可视化不同聚类的特征重要性分布
try:
    plt.figure(figsize=(14, 8))

    # 准备聚类统计数据
    cluster_stats = []
    for cluster_id, features in feature_clusters.items():
        if cluster_id == -1:
            cluster_name = "Noise"
        else:
            cluster_name = f"Cluster {cluster_id}"

        # 获取该聚类中所有特征的重要性
        importances = [importance_dict.get(f, 0) for f in features]

        cluster_stats.append({
            'Cluster': cluster_name,
            'Avg_Importance': np.mean(importances),
            'Max_Importance': np.max(importances),
            'Feature_Count': len(features)
        })

    # 创建统计数据框
    cluster_stats_df = pd.DataFrame(cluster_stats)
    cluster_stats_df = cluster_stats_df.sort_values('Avg_Importance', ascending=False)

    # 绘制聚类特征数量和平均重要性
    ax1 = plt.subplot(111)
    bars = ax1.bar(
        cluster_stats_df['Cluster'],
        cluster_stats_df['Feature_Count'],
        alpha=0.7,
        color='skyblue',
        label='Feature Count'
    )
    ax1.set_ylabel('Feature Count', fontsize=12)

    # 添加数据标签
    for bar in bars:
        height = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.,
            height,
            f'{int(height)}',
            ha='center', va='bottom'
        )

    # 创建第二个Y轴显示平均重要性
    ax2 = ax1.twinx()
    ax2.plot(
        cluster_stats_df['Cluster'],
        cluster_stats_df['Avg_Importance'],
        'ro-',
        label='Avg Importance'
    )
    ax2.set_ylabel('Average Feature Importance', fontsize=12, color='r')

    # 添加图例
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc='upper right')

    plt.title('Feature Distribution and Importance by Cluster', fontsize=14, fontname="Arial")
    plt.xticks(rotation=45)
    plt.tight_layout()

    # 保存图像
    cluster_stats_file = os.path.join(save_dir, 'DBSCAN_Cluster_Statistics.png')
    plt.savefig(cluster_stats_file, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"DBSCAN cluster statistics saved to: {cluster_stats_file}")

    # 保存聚类统计数据
    cluster_stats_excel = os.path.join(save_dir, 'DBSCAN_Cluster_Statistics.xlsx')
    cluster_stats_df.to_excel(cluster_stats_excel, index=False)
    print(f"DBSCAN cluster statistics data saved to: {cluster_stats_excel}")
except Exception as e:
    print(f"Could not create DBSCAN statistics: {str(e)}")

# ==============================================================================
# 方法比较和特征选择稳定性分析
# ==============================================================================
print("\n6. Comparing Feature Selection Methods and Analyzing Stability")

# 选择每种方法中性能最佳的配置
methods = results_df['Method'].str.split('_').str[0].unique()
best_by_method = pd.DataFrame(columns=results_df.columns)

# 存储每种方法选择的特征及其排序
method_features = {}

for method in methods:
    # 过滤该方法的结果
    method_results = results_df[results_df['Method'].str.startswith(method)]

    # 找到R²最高的行
    best_idx = method_results['R2_Test'].idxmax()

    # 使用pd.concat添加行
    best_row = pd.DataFrame(results_df.loc[[best_idx]])
    best_by_method = pd.concat([best_by_method, best_row], ignore_index=True)

    # 存储该方法选择的特征
    selected_features = results_df.loc[best_idx, 'Features'].split(", ")
    method_features[method] = selected_features

# 结果排序
best_by_method = best_by_method.sort_values('R2_Test', ascending=False).reset_index(drop=True)

# 保存最佳结果
best_methods_file = os.path.join(save_dir, 'Best_Feature_Selection_Methods.xlsx')
best_by_method.to_excel(best_methods_file, index=False)
print(f"Best methods by feature selection approach saved to: {best_methods_file}")

# 计算方法间的Jaccard相似度并存储
jaccard_matrix = np.zeros((len(methods), len(methods)))

for i, method1 in enumerate(methods):
    for j, method2 in enumerate(methods):
        features1 = set(method_features[method1])
        features2 = set(method_features[method2])

        # Jaccard相似度 = |交集| / |并集|
        intersection = len(features1.intersection(features2))
        union = len(features1.union(features2))

        jaccard = intersection / union if union > 0 else 0.0
        jaccard_matrix[i, j] = jaccard

# 转换为DataFrame
jaccard_df = pd.DataFrame(jaccard_matrix, index=methods, columns=methods)

# 确保所有值都是浮点数
jaccard_df = jaccard_df.astype(float)

# 保存Jaccard相似度矩阵
jaccard_file = os.path.join(save_dir, 'Feature_Selection_Jaccard_Similarity.xlsx')
jaccard_df.to_excel(jaccard_file)
print(f"Feature selection method similarity matrix saved to: {jaccard_file}")

# 可视化Jaccard相似度热图
plt.figure(figsize=(10, 8))
sns.heatmap(jaccard_df, annot=True, cmap='YlGnBu', vmin=0, vmax=1,
            linewidths=0.5, fmt='.3f', cbar_kws={'label': 'Jaccard Similarity'})
plt.title('Feature Selection Method Similarity (Jaccard Index)', fontsize=14, fontname="Arial")
plt.tight_layout()

# 保存热图
jaccard_heatmap_file = os.path.join(save_dir, 'Feature_Selection_Similarity_Heatmap.png')
plt.savefig(jaccard_heatmap_file, dpi=600, bbox_inches='tight')
plt.close()
print(f"Method similarity heatmap saved to: {jaccard_heatmap_file}")

# 为每对方法创建Venn图比较选择的特征
# 首先选择最主要的几种方法进行比较
main_methods = ['XGBoost', 'Permutation', 'ElasticNet', 'RFE']
main_methods = [m for m in main_methods if m in methods]

# 如果方法太多，只取性能最好的前4个
if len(main_methods) > 4:
    method_performance = [(m, best_by_method[best_by_method['Method'] == m]['R2_Test'].values[0])
                          for m in main_methods if m in best_by_method['Method'].values]
    method_performance.sort(key=lambda x: x[1], reverse=True)
    main_methods = [m[0] for m in method_performance[:4]]

# 生成所有方法对的Venn图
from matplotlib_venn import venn2, venn3

for i in range(len(main_methods)):
    for j in range(i + 1, len(main_methods)):
        method1 = main_methods[i]
        method2 = main_methods[j]

        # 获取两种方法选择的特征集
        features1 = set(method_features[method1])
        features2 = set(method_features[method2])

        # 计算Jaccard相似度
        intersection = len(features1.intersection(features2))
        union = len(features1.union(features2))
        jaccard = intersection / union if union > 0 else 0

        # 创建Venn图
        plt.figure(figsize=(10, 8))
        venn = venn2([features1, features2],
                     set_labels=[f"{method1} Top Features", f"{method2} Top Features"])

        # 添加Jaccard相似度信息
        plt.annotate(f"Jaccard Similarity: {jaccard:.4f}",
                     xy=(0.5, 0.05),
                     xycoords='figure fraction',
                     ha='center',
                     fontsize=12,
                     fontname="Arial")

        plt.title("Feature Selection Stability Analysis", fontsize=14, fontname="Arial")

        # 保存Venn图
        venn_file = os.path.join(save_dir, f'Feature_Selection_Venn_{method1}_vs_{method2}.png')
        plt.savefig(venn_file, dpi=600, bbox_inches='tight')
        plt.close()
        print(f"Feature selection comparison Venn diagram saved to: {venn_file}")

# 如果有3个主要方法，创建三向Venn图
if len(main_methods) >= 3:
    plt.figure(figsize=(10, 8))

    method1, method2, method3 = main_methods[:3]
    features1 = set(method_features[method1])
    features2 = set(method_features[method2])
    features3 = set(method_features[method3])

    venn = venn3([features1, features2, features3],
                 set_labels=[f"{method1} Top Features",
                             f"{method2} Top Features",
                             f"{method3} Top Features"])

    # 计算三个集合的Jaccard相似度（取平均）
    pairwise_jaccards = []
    for m1, m2 in [(method1, method2), (method1, method3), (method2, method3)]:
        s1 = set(method_features[m1])
        s2 = set(method_features[m2])
        jaccard = len(s1.intersection(s2)) / len(s1.union(s2)) if len(s1.union(s2)) > 0 else 0
        pairwise_jaccards.append(jaccard)

    avg_jaccard = sum(pairwise_jaccards) / len(pairwise_jaccards) if pairwise_jaccards else 0

    plt.annotate(f"Average Pairwise Jaccard: {avg_jaccard:.4f}",
                 xy=(0.5, 0.05),
                 xycoords='figure fraction',
                 ha='center',
                 fontsize=12,
                 fontname="Arial")

    plt.title("Feature Selection Stability Analysis", fontsize=14, fontname="Arial")

    # 保存三向Venn图
    venn3_file = os.path.join(save_dir, 'Feature_Selection_Venn_3way.png')
    plt.savefig(venn3_file, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"Three-way feature selection comparison saved to: {venn3_file}")

# 创建特征选择稳定性排名表
stability_records = []

for feature in set().union(*[set(features) for features in method_features.values()]):
    selection_count = sum(1 for method_feats in method_features.values() if feature in method_feats)
    selection_ratio = selection_count / len(methods)

    # 获取每种方法中该特征的排名
    ranks = {}
    for method, features in method_features.items():
        if feature in features:
            ranks[method] = features.index(feature) + 1

    avg_rank = sum(ranks.values()) / len(ranks) if ranks else float('inf')

    # 创建包含排名的字符串
    rank_str = ", ".join([f"{method}: {rank}" for method, rank in ranks.items()])

    stability_records.append({
        'Feature': feature,
        'Selection_Count': selection_count,
        'Selection_Ratio': selection_ratio,
        'Average_Rank': avg_rank,
        'Method_Ranks': rank_str,
        'Selected_By': ", ".join([method for method in methods if feature in method_features[method]])
    })

# 创建并保存稳定性表格
stability_df = pd.DataFrame(stability_records)
stability_df = stability_df.sort_values(['Selection_Count', 'Average_Rank'],
                                        ascending=[False, True]).reset_index(drop=True)

stability_file = os.path.join(save_dir, 'Feature_Selection_Stability.xlsx')
stability_df.to_excel(stability_file, index=False)
print(f"Feature selection stability analysis saved to: {stability_file}")

# 可视化特征选择频率
plt.figure(figsize=(14, 10))
top_features = stability_df.head(30)  # 只显示前30个特征

# 创建横向条形图
bars = plt.barh(top_features['Feature'], top_features['Selection_Ratio'],
                color=plt.cm.viridis(top_features['Selection_Ratio']),
                alpha=0.8)

# 添加频率标签
for i, bar in enumerate(bars):
    plt.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
             f"{top_features['Selection_Ratio'].iloc[i]:.2f}",
             va='center', fontsize=9, fontname="Arial")

plt.xlabel('Selection Frequency Across Methods', fontsize=12, fontname="Arial")
plt.title('Top 30 Most Stable Features', fontsize=14, fontname="Arial")
plt.xlim(0, 1.1)  # 设置x轴范围
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()

# 保存频率图
stability_freq_file = os.path.join(save_dir, 'Feature_Selection_Frequency.png')
plt.savefig(stability_freq_file, dpi=600, bbox_inches='tight')
plt.close()
print(f"Feature selection frequency visualization saved to: {stability_freq_file}")

# 可视化：方法比较
fig, ax1 = plt.subplots(figsize=(12, 6))

# 主轴：R²
x = np.arange(len(best_by_method))  # 创建整数索引数组

# 确保R2_Test是数值类型
best_by_method['R2_Test'] = best_by_method['R2_Test'].astype(float)

# 使用直接的颜色值而不是字典索引
ax1.bar(x, best_by_method['R2_Test'].values, width=0.4, color='royalblue', label='Test Set R²')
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
method_labels = [f"{row['Method']} ({int(row['Num_Features'])})" for _, row in best_by_method.iterrows()]
ax1.set_xticklabels(method_labels, rotation=45, ha='right', fontname="Arial")

# 第二轴：特征数量
ax2 = ax1.twinx()
ax2.plot(x, best_by_method['Num_Features'].values, 'o-', color='crimson', label='Feature Count')
ax2.set_ylabel('Feature Count', fontsize=12, fontname="Arial")
ax2.tick_params(axis='y', labelcolor='crimson')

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
plt.bar(x, best_by_method['Efficiency_Index'].values, color='teal')  # 直接使用颜色名称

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
# 集成方法：特征选择集成（增强版 - 考虑特征稳定性）
# ==============================================================================
print("\n7. Enhanced Ensemble Feature Selection - Considering Feature Stability")

# 使用稳定性分析结果进行集成特征选择
# 策略1：选择被多种方法选中的特征
min_votes = 2  # 至少被多少种方法选择
# 策略2：根据稳定性得分加权选择
stability_threshold = 0.4  # 稳定性得分阈值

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
    {'Feature': feature,
     'Votes': len(methods),
     'Voting_Methods': ", ".join(methods),
     'Stability_Score': len(methods) / len(methods)  # 归一化的稳定性分数
     }
    for feature, methods in feature_votes.items()
]).sort_values('Votes', ascending=False)

# 考虑稳定性得分的集成特征选择
ensemble_features_stability = stability_df[
    stability_df['Selection_Ratio'] >= stability_threshold
    ]['Feature'].tolist()

# 保存特征投票统计
votes_file = os.path.join(save_dir, 'Feature_Voting_with_Stability.xlsx')
pd.concat([
    feature_votes_df,
    pd.DataFrame({
        'Feature': ensemble_features_stability,
        'Selected_by_Stability': ['Yes'] * len(ensemble_features_stability)
    }).set_index('Feature')
], axis=1).to_excel(votes_file)
print(f"Feature voting statistics with stability saved to: {votes_file}")

print(f"Ensemble selected features (stability ≥ {stability_threshold}): {len(ensemble_features_stability)}")

# 使用稳定性选择的特征训练模型
X_train_ensemble = X_train[ensemble_features_stability]
X_test_ensemble = X_test[ensemble_features_stability]

# 正确处理NaN值
dtrain_ensemble = xgb.DMatrix(X_train_ensemble, label=y_train, missing=np.nan)
dtest_ensemble = xgb.DMatrix(X_test_ensemble, label=y_test, missing=np.nan)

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

print(f"Stability-Based Ensemble - RMSE (Train/Test): {rmse_train:.4f} / {rmse_test:.4f}")
print(f"Stability-Based Ensemble - R² (Train/Test): {r2_train:.4f} / {r2_test:.4f}")

# 添加集成方法结果 - 使用pd.concat代替append
new_row_ensemble = pd.DataFrame({
    'Method': ['Stability_Ensemble'],
    'Num_Features': [len(ensemble_features_stability)],
    'Features': [", ".join(ensemble_features_stability)],
    'RMSE_Train': [rmse_train],
    'R2_Train': [r2_train],
    'RMSE_Test': [rmse_test],
    'R2_Test': [r2_test],
    'Training_Time': [training_time],
    'Inference_Time': [inference_time],
    'Efficiency_Index': [r2_test / len(ensemble_features_stability)]
})
results_df = pd.concat([results_df, new_row_ensemble], ignore_index=True)

# 也实现原来的投票阈值方法作为比较
vote_threshold_features = feature_votes_df[feature_votes_df['Votes'] >= min_votes]['Feature'].tolist()

# 使用投票阈值选择的特征训练模型
X_train_votes = X_train[vote_threshold_features]
X_test_votes = X_test[vote_threshold_features]

# 正确处理NaN值
dtrain_votes = xgb.DMatrix(X_train_votes, label=y_train, missing=np.nan)
dtest_votes = xgb.DMatrix(X_test_votes, label=y_test, missing=np.nan)

# 测量训练时间
start_time = time.time()
model_votes = xgb.train(
    params,
    dtrain_votes,
    num_boost_round=100,
    early_stopping_rounds=10,
    evals=[(dtrain_votes, 'train'), (dtest_votes, 'test')],
    verbose_eval=False
)
votes_training_time = time.time() - start_time

# 测量预测和推理时间
start_time = time.time()
train_preds_votes = model_votes.predict(dtrain_votes)
test_preds_votes = model_votes.predict(dtest_votes)
votes_inference_time = time.time() - start_time

# 计算性能指标
rmse_train_votes = sqrt(mean_squared_error(y_train, train_preds_votes))
rmse_test_votes = sqrt(mean_squared_error(y_test, test_preds_votes))
r2_train_votes = r2_score(y_train, train_preds_votes)
r2_test_votes = r2_score(y_test, test_preds_votes)

print(f"Vote-Based Ensemble (≥{min_votes} votes) - RMSE (Train/Test): {rmse_train_votes:.4f} / {rmse_test_votes:.4f}")
print(f"Vote-Based Ensemble (≥{min_votes} votes) - R² (Train/Test): {r2_train_votes:.4f} / {r2_test_votes:.4f}")

# 添加投票阈值集成方法结果
new_row_votes = pd.DataFrame({
    'Method': [f'Vote_Ensemble_{min_votes}'],
    'Num_Features': [len(vote_threshold_features)],
    'Features': [", ".join(vote_threshold_features)],
    'RMSE_Train': [rmse_train_votes],
    'R2_Train': [r2_train_votes],
    'RMSE_Test': [rmse_test_votes],
    'R2_Test': [r2_test_votes],
    'Training_Time': [votes_training_time],
    'Inference_Time': [votes_inference_time],
    'Efficiency_Index': [r2_test_votes / len(vote_threshold_features)]
})
results_df = pd.concat([results_df, new_row_votes], ignore_index=True)

# 比较两种集成方法和单个方法的特征选择稳定性
# 创建Venn图比较
plt.figure(figsize=(10, 8))

# 选择XGBoost和Permutation作为比较
xgb_features = set(method_features.get('XGBoost', []))
perm_features = set(method_features.get('Permutation', []))

# 计算Jaccard相似度
intersection = len(xgb_features.intersection(perm_features))
union = len(xgb_features.union(perm_features))
jaccard = intersection / union if union > 0 else 0

# 创建Venn图
venn = venn2([xgb_features, perm_features],
             set_labels=["XGBoost Top Features", "Permutation Top Features"])

# 添加Jaccard相似度信息
plt.annotate(f"Jaccard Similarity: {jaccard:.4f}",
             xy=(0.5, 0.05),
             xycoords='figure fraction',
             ha='center',
             fontsize=12,
             fontname="Arial")

plt.title("Feature Selection Stability Analysis", fontsize=14, fontname="Arial")

# 保存Venn图
stability_venn_file = os.path.join(save_dir, 'Feature_Selection_Stability_XGB_vs_Perm.png')
plt.savefig(stability_venn_file, dpi=600, bbox_inches='tight')
plt.close()
print(f"Feature selection stability Venn diagram saved to: {stability_venn_file}")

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
ensemble_methods = pd.concat([
    new_row_ensemble,
    new_row_votes
])
best_by_method = pd.concat([best_by_method, ensemble_methods], ignore_index=True)
best_by_method = best_by_method.sort_values('R2_Test', ascending=False).reset_index(drop=True)

# 更新最佳方法比较
best_methods_file = os.path.join(save_dir, 'Best_Feature_Selection_Methods_with_Ensemble.xlsx')
best_by_method.to_excel(best_methods_file, index=False)
print(f"Best methods including ensemble approaches saved to: {best_methods_file}")

# 更新方法比较可视化
fig, ax1 = plt.subplots(figsize=(14, 6))

# 主轴：R²
x = np.arange(len(best_by_method))

# 根据方法类型设置颜色
bar_colors = []
for method in best_by_method['Method']:
    if 'Ensemble' in method or 'Vote' in method:
        bar_colors.append('mediumseagreen')  # 集成方法
    else:
        bar_colors.append('royalblue')       # 标准方法

bars = ax1.bar(x, best_by_method['R2_Test'].values, width=0.4, color=bar_colors)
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
ax2.plot(x, best_by_method['Num_Features'].values, 'o-', color='crimson', label='Feature Count')
ax2.set_ylabel('Feature Count', fontsize=12, fontname="Arial")
ax2.tick_params(axis='y', labelcolor='crimson')

# 添加图例
handles, labels = ax1.get_legend_handles_labels()
standard_patch = plt.Rectangle((0, 0), 1, 1, color='royalblue')
ensemble_patch = plt.Rectangle((0, 0), 1, 1, color='mediumseagreen')
feature_line = plt.Line2D([0], [0], marker='o', color='crimson',
                         markersize=8, linewidth=2)

ax1.legend([standard_patch, ensemble_patch, feature_line],
           ['Standard Method R²', 'Ensemble Method R²', 'Feature Count'],
           loc='upper right', fontsize=10, prop={'family': 'Arial'})

plt.title('Performance Comparison of Feature Selection Methods (Including Ensembles)', fontsize=14, fontname="Arial")
plt.tight_layout()

# 保存图像
updated_comparison_file = os.path.join(save_dir, 'Methods_Comparison_with_Ensembles.png')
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