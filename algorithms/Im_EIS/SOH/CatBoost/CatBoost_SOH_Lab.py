import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端，避免主线程问题
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.model_selection import train_test_split, ShuffleSplit
from sklearn.metrics import mean_squared_error, r2_score
from catboost import CatBoostRegressor, Pool
from sklearn.inspection import permutation_importance
from matplotlib_venn import venn2
from math import sqrt
import matplotlib as mpl
import warnings

warnings.filterwarnings('ignore')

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
file_path = r'C:\Users\12561\Desktop\EIS_data\EIS_DRT_data\Cell 12\Cell12_EIS_DRT_correlation.xlsx'
df = pd.read_excel(file_path, sheet_name='Sheet1')

# 设置文件名前缀用于保存图片和表格
file_prefix = "Cell12"

# 创建保存目录
save_dir = r"C:\Users\12561\Desktop\EIS_data\EIS_DRT_data\Cell 12\SOH_CatBoostShap"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)


# 改进的绘图及保存函数
def save_figure(fig, filename, tight=True, dpi=600):
    try:
        fig_path_base = os.path.join(save_dir, f"{file_prefix}_{filename}")
        if tight:
            plt.tight_layout()
        fig.savefig(fig_path_base + ".png", dpi=dpi, bbox_inches='tight')
        print(f"Figure saved to: {fig_path_base}.png")
        plt.close(fig)
    except Exception as e:
        plt.close(fig)  # 确保在出现异常时也关闭图形
        print(f"Error saving figure {filename}: {str(e)}")


# 保存表格数据的函数
def save_table(df, filename):
    table_path = os.path.join(save_dir, f"{file_prefix}_{filename}.xlsx")
    df.to_excel(table_path, index=True)
    print(f"Table saved to: {table_path}")


# 定义颜色方案
colors = {
    'positive': '#D12B41',  # 红色，用于正向影响
    'negative': '#3361E1',  # 蓝色，用于负向影响
    'neutral': '#047E59',  # 绿色，用于中性/基准线
    'highlight': '#F7A614'  # 橙色，用于突出显示
}

# Step 2: Handle Missing Values
print("Missing values:")
print(df.isnull().sum())

# 处理缺失值
if df.isnull().sum().sum() > 0:
    print("Filling missing values...")
    df = df.fillna(df.median())

# Step 3: SOC数据探索与预处理
if 'SOC' in df.columns:
    print("SOC is in the dataset. Performing SOC-specific analysis...")

    # 查看SOC的分布情况
    print("Unique SOC values:", df['SOC'].unique())
    print("SOC value counts:")
    print(df['SOC'].value_counts())

    # SOC与SOH关系的初步分析
    try:
        plt.figure(figsize=(10, 6))
        sns.boxplot(x='SOC', y='SOH', data=df)
        plt.title('SOH Distribution Across Different SOC Values', fontsize=14)
        plt.xlabel('State of Charge (SOC %)', fontsize=12)
        plt.ylabel('State of Health (SOH)', fontsize=12)
        plt.savefig(os.path.join(save_dir, f"{file_prefix}_SOC_SOH_boxplot.png"), dpi=600, bbox_inches='tight')
        plt.close()
    except Exception as e:
        plt.close()
        print(f"Error creating SOC-SOH boxplot: {str(e)}")

    # 按RPT和SOC绘制SOH热图
    if 'RPT' in df.columns:
        try:
            pivot_df = df.pivot_table(index='RPT', columns='SOC', values='SOH', aggfunc='mean')
            plt.figure(figsize=(12, 8))
            sns.heatmap(pivot_df, annot=True, cmap='viridis', fmt='.1f')
            plt.title('SOH Values Across RPT and SOC', fontsize=14)
            plt.xlabel('SOC (%)', fontsize=12)
            plt.ylabel('RPT (Cycle)', fontsize=12)
            plt.savefig(os.path.join(save_dir, f"{file_prefix}_RPT_SOC_SOH_heatmap.png"), dpi=600, bbox_inches='tight')
            plt.close()
        except Exception as e:
            plt.close()
            print(f"Error creating RPT-SOC heatmap: {str(e)}")

    # 创建SOC的多项式特征
    df['SOC_squared'] = df['SOC'] ** 2
    df['SOC_cubed'] = df['SOC'] ** 3
    df['SOC_sqrt'] = np.sqrt(df['SOC'] + 0.01)  # 加0.01避免对0开方的问题

    # 为主要特征创建与SOC的交互项
    feature_cols = [col for col in df.columns if
                    col not in ['RPT', 'SOH', 'SOC', 'SOC_squared', 'SOC_cubed', 'SOC_sqrt']]
    if len(feature_cols) >= 5:
        top5_features = feature_cols[:5]
        for feature in top5_features:
            df[f'{feature}_x_SOC'] = df[feature] * df['SOC']

# Step 4: Prepare Features and Target
target = 'SOH'  # 目标变量

# 移除RPT列，不再考虑为特征
if 'RPT' in df.columns:
    df = df.drop('RPT', axis=1)

X = df.drop(target, axis=1)
y = df[target]

# 识别类别特征
cat_features = []
for col in X.columns:
    if X[col].dtype == 'object' or X[col].dtype.name == 'category':
        cat_features.append(col)

print(f"Categorical features: {cat_features}")

# Step 5: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)


# 创建训练和预测模型的函数
def train_catboost_model(X_train, y_train, X_test, y_test, cat_features=None, params=None):
    if params is None:
        params = {
            'iterations': 1000,
            'learning_rate': 0.05,
            'depth': 6,
            'l2_leaf_reg': 3,
            'loss_function': 'RMSE',
            'eval_metric': 'RMSE',
            'random_seed': 42,
            'verbose': 100
        }

    # 创建CatBoost数据池
    train_pool = Pool(X_train, y_train, cat_features=cat_features)
    test_pool = Pool(X_test, y_test, cat_features=cat_features)

    # 初始化模型
    model = CatBoostRegressor(**params)

    # 训练模型
    model.fit(train_pool, eval_set=test_pool, early_stopping_rounds=50, verbose=100)

    # 输出训练和测试误差
    train_preds = model.predict(X_train)
    train_rmse = sqrt(mean_squared_error(y_train, train_preds))
    print(f"Training RMSE: {train_rmse:.4f}")

    preds = model.predict(X_test)
    rmse = sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    print(f"Test RMSE: {rmse:.4f}, R2: {r2:.4f}")

    return model, preds, rmse, r2


# B: 使用CatBoost模型训练和评估
params = {
    'iterations': 1000,
    'learning_rate': 0.05,
    'depth': 6,
    'l2_leaf_reg': 3,
    'loss_function': 'RMSE',
    'eval_metric': 'RMSE',
    'random_seed': 42,
    'task_type': 'CPU',  # 或者'GPU'如果有GPU可用
    'verbose': 100
}

print("Training CatBoost model with all features...")
model, preds, rmse, r2 = train_catboost_model(X_train, y_train, X_test, y_test, cat_features, params)
print(f"All features - RMSE: {rmse:.4f}, R2: {r2:.4f}")

# C: SOC分层建模分析
if 'SOC' in X.columns:
    print("\n=== 开始SOC分层建模分析 ===")

    # 获取唯一SOC值并排序
    soc_values = sorted(df['SOC'].unique())

    # 存储不同SOC下的模型性能和特征重要性
    soc_models = {}
    soc_performance = {}
    soc_feature_importance = {}

    # 为每个SOC值构建单独的模型
    for soc in soc_values:
        print(f"\n=== 训练SOC={soc}%的模型 ===")
        # 过滤特定SOC的数据
        soc_df = df[df['SOC'] == soc].copy()

        # 如果数据点太少，跳过此SOC
        if len(soc_df) < 10:
            print(f"SOC={soc}%的数据点不足（{len(soc_df)}个），跳过建模")
            continue

        # 准备特征和目标
        if 'RPT' in soc_df.columns:
            X_soc = soc_df.drop(['RPT', target, 'SOC', 'SOC_squared', 'SOC_cubed', 'SOC_sqrt'], axis=1)
        else:
            X_soc = soc_df.drop([target, 'SOC', 'SOC_squared', 'SOC_cubed', 'SOC_sqrt'], axis=1)

        # 移除交互特征
        for feat in X_soc.columns:
            if '_x_SOC' in feat:
                X_soc = X_soc.drop(feat, axis=1)

        y_soc = soc_df[target]

        # 识别SOC特定数据集的类别特征
        cat_features_soc = []
        for col in X_soc.columns:
            if X_soc[col].dtype == 'object' or X_soc[col].dtype.name == 'category':
                cat_features_soc.append(col)

        # 分割训练集和测试集
        try:
            X_train_soc, X_test_soc, y_train_soc, y_test_soc = train_test_split(X_soc, y_soc, test_size=0.3,
                                                                                random_state=42)

            # 训练模型
            model_soc, preds_soc, rmse_soc, r2_soc = train_catboost_model(
                X_train_soc, y_train_soc, X_test_soc, y_test_soc, cat_features_soc, params
            )

            # 存储模型和性能
            soc_models[soc] = model_soc
            soc_performance[soc] = {'RMSE': rmse_soc, 'R2': r2_soc, 'Samples': len(soc_df)}

            # 获取特征重要性
            feature_imp_soc = dict(zip(X_soc.columns, model_soc.feature_importances_))
            # 归一化特征重要性
            total_imp = sum(feature_imp_soc.values())
            if total_imp > 0:
                normalized_imp = {feat: imp / total_imp for feat, imp in feature_imp_soc.items()}
            else:
                normalized_imp = feature_imp_soc
            soc_feature_importance[soc] = normalized_imp

            # 为每个SOC绘制和保存预测vs实际图
            try:
                plt.figure(figsize=(8, 6))
                plt.scatter(y_test_soc, preds_soc, color=colors['negative'], alpha=0.7)
                plt.plot([min(y_test_soc), max(y_test_soc)], [min(y_test_soc), max(y_test_soc)], 'r--')
                plt.xlabel('Observed SOH', fontsize=12)
                plt.ylabel('Predicted SOH', fontsize=12)
                plt.title(f'SOH Prediction at SOC={soc}% (RMSE={rmse_soc:.4f}, R2={r2_soc:.4f})', fontsize=14)
                plt.grid(True, linestyle='--', alpha=0.7)
                plt.savefig(os.path.join(save_dir, f"{file_prefix}_SOC{soc}_prediction.png"), dpi=600,
                            bbox_inches='tight')
                plt.close()
            except Exception as e:
                plt.close()
                print(f"Error creating prediction plot for SOC={soc}%: {str(e)}")

            # 绘制Top10特征重要性
            if len(feature_imp_soc) > 0:
                try:
                    sorted_imp = sorted(feature_imp_soc.items(), key=lambda x: x[1], reverse=True)
                    top_features_soc = [x[0] for x in sorted_imp[:min(10, len(sorted_imp))]]
                    top_importance_soc = [x[1] for x in sorted_imp[:min(10, len(sorted_imp))]]

                    plt.figure(figsize=(10, 6))
                    plt.barh(top_features_soc, top_importance_soc, color=colors['negative'])
                    plt.xlabel('Feature Importance', fontsize=12)
                    plt.title(f'Top Features for SOH Prediction at SOC={soc}%', fontsize=14)
                    plt.gca().invert_yaxis()  # 反转y轴，使最重要的特征显示在顶部
                    plt.tight_layout()
                    plt.savefig(os.path.join(save_dir, f"{file_prefix}_SOC{soc}_feature_importance.png"), dpi=600,
                                bbox_inches='tight')
                    plt.close()
                except Exception as e:
                    plt.close()
                    print(f"Error creating feature importance plot for SOC={soc}%: {str(e)}")

        except Exception as e:
            print(f"Error training model for SOC={soc}%: {str(e)}")

    # 比较不同SOC下的模型性能
    if len(soc_performance) > 0:
        performance_df = pd.DataFrame.from_dict(soc_performance, orient='index')
        performance_df.index.name = 'SOC'
        performance_df = performance_df.reset_index()
        performance_df = performance_df.sort_values('SOC')

        # 添加全局模型性能
        all_soc_row = pd.DataFrame({
            'SOC': ['All'],
            'RMSE': [rmse],
            'R2': [r2],
            'Samples': [len(df)]
        })
        performance_df = pd.concat([performance_df, all_soc_row], ignore_index=True)

        # 保存性能比较表格
        save_table(performance_df, "SOC_models_performance")

        # 绘制不同SOC下的模型性能对比
        try:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12))

            # RMSE比较
            bars1 = ax1.bar(performance_df['SOC'].astype(str), performance_df['RMSE'], color=colors['negative'])
            ax1.set_xlabel('SOC (%)', fontsize=12)
            ax1.set_ylabel('RMSE (lower is better)', fontsize=12)
            ax1.set_title('Model Performance (RMSE) Across Different SOC Values', fontsize=14)
            ax1.grid(True, linestyle='--', alpha=0.5)

            # 为"All"列使用不同颜色
            if 'All' in performance_df['SOC'].values:
                all_idx = performance_df[performance_df['SOC'] == 'All'].index[0]
                bars1[all_idx].set_color(colors['highlight'])

            # R2比较
            bars2 = ax2.bar(performance_df['SOC'].astype(str), performance_df['R2'], color=colors['positive'])
            ax2.set_xlabel('SOC (%)', fontsize=12)
            ax2.set_ylabel('R2 (higher is better)', fontsize=12)
            ax2.set_title('Model Performance (R2) Across Different SOC Values', fontsize=14)
            ax2.grid(True, linestyle='--', alpha=0.5)

            # 为"All"列使用不同颜色
            if 'All' in performance_df['SOC'].values:
                all_idx = performance_df[performance_df['SOC'] == 'All'].index[0]
                bars2[all_idx].set_color(colors['highlight'])

            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"{file_prefix}_SOC_model_performance_comparison.png"), dpi=600,
                        bbox_inches='tight')
            plt.close()
        except Exception as e:
            plt.close()
            print(f"Error creating SOC model performance comparison: {str(e)}")

        # 分析特征在不同SOC下的重要性变化
        if len(soc_feature_importance) > 0:
            # 获取所有使用过的特征
            all_features_soc = set()
            for soc_imp in soc_feature_importance.values():
                all_features_soc.update(soc_imp.keys())

            # 创建特征-SOC重要性矩阵
            feature_soc_matrix = {}
            for feature in all_features_soc:
                feature_soc_matrix[feature] = [soc_feature_importance.get(soc, {}).get(feature, 0)
                                               for soc in soc_values if soc in soc_feature_importance]

            # 转换为DataFrame
            feature_soc_df = pd.DataFrame.from_dict(feature_soc_matrix, orient='index',
                                                    columns=[f"SOC_{soc}%" for soc in soc_values if
                                                             soc in soc_feature_importance])

            # 添加特征的平均重要性和一致性得分
            feature_soc_df['Avg_Importance'] = feature_soc_df.mean(axis=1)
            feature_soc_df['Consistency'] = feature_soc_df.apply(lambda x: (x > 0).mean(), axis=1)  # 计算特征在多少比例的SOC中被使用
            feature_soc_df = feature_soc_df.sort_values('Avg_Importance', ascending=False)

            # 保存特征-SOC重要性矩阵
            save_table(feature_soc_df, "Feature_importance_across_SOC")

            # 绘制Top15特征在不同SOC下的重要性热图
            try:
                top_n = min(15, len(feature_soc_df))
                top_features_heatmap = feature_soc_df.head(top_n).drop(['Avg_Importance', 'Consistency'], axis=1)

                plt.figure(figsize=(12, 10))
                sns.heatmap(top_features_heatmap, cmap='viridis', annot=True, fmt='.3f', linewidths=.5)
                plt.title('Top Features Importance Across Different SOC Values', fontsize=14)
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f"{file_prefix}_feature_importance_soc_heatmap.png"), dpi=600,
                            bbox_inches='tight')
                plt.close()
            except Exception as e:
                plt.close()
                print(f"Error creating feature importance heatmap: {str(e)}")

            # 分析具有高一致性的特征
            consistent_features = feature_soc_df[feature_soc_df['Consistency'] > 0.7].head(10)  # 选择在>70%的SOC点中都有重要性的特征
            consistent_features_list = consistent_features.index.tolist()

            print("\n在大多数SOC下都保持重要的特征:")
            for feature in consistent_features_list:
                print(f"- {feature}")

            # 绘制高一致性特征在不同SOC下的重要性变化
            if len(consistent_features_list) > 0:
                try:
                    plt.figure(figsize=(12, 8))
                    for feature in consistent_features_list:
                        imp_values = [soc_feature_importance.get(soc, {}).get(feature, 0)
                                      for soc in soc_values if soc in soc_feature_importance]
                        plt.plot([f"SOC_{soc}%" for soc in soc_values if soc in soc_feature_importance],
                                 imp_values, marker='o', label=feature)

                    plt.xlabel('SOC Value', fontsize=12)
                    plt.ylabel('Normalized Feature Importance', fontsize=12)
                    plt.title('Importance of Consistent Features Across SOC Values', fontsize=14)
                    plt.legend(loc='best')
                    plt.grid(True, linestyle='--', alpha=0.5)
                    plt.xticks(rotation=45)
                    plt.tight_layout()
                    plt.savefig(os.path.join(save_dir, f"{file_prefix}_consistent_features_soc_trend.png"), dpi=600,
                                bbox_inches='tight')
                    plt.close()
                except Exception as e:
                    plt.close()
                    print(f"Error creating consistent features trend plot: {str(e)}")

        # 使用集成方法预测SOH
        print("\n=== 使用集成方法预测SOH ===")

        # 使用未参与训练的测试集来评估集成模型
        ensemble_preds = []
        ensemble_actual = []

        for soc, X_test_soc_data in X_test.groupby('SOC'):
            if soc in soc_models and len(X_test_soc_data) > 0:
                # 获取当前SOC下的测试样本
                y_test_soc_data = y_test[X_test_soc_data.index]

                # 准备特征（排除SOC相关列和交互特征）
                X_test_soc_feat = X_test_soc_data.drop(['SOC', 'SOC_squared', 'SOC_cubed', 'SOC_sqrt'], axis=1)
                drop_cols = []
                for feat in X_test_soc_feat.columns:
                    if '_x_SOC' in feat:
                        drop_cols.append(feat)
                X_test_soc_feat = X_test_soc_feat.drop(drop_cols, axis=1)

                # 确保特征集合匹配
                try:
                    # 获取模型使用的特征
                    model_features = list(soc_feature_importance[soc].keys())

                    # 确保测试集中有所有需要的特征
                    missing_features = [f for f in model_features if f not in X_test_soc_feat.columns]
                    if missing_features:
                        print(f"SOC={soc}%: 测试集缺少特征: {missing_features}")
                        continue

                    # 只保留模型训练时使用的特征
                    X_test_soc_feat = X_test_soc_feat[model_features]

                    # 使用SOC专用模型预测
                    soc_preds = soc_models[soc].predict(X_test_soc_feat)

                    ensemble_preds.extend(soc_preds)
                    ensemble_actual.extend(y_test_soc_data.values)

                except Exception as e:
                    print(f"SOC={soc}%: 预测错误: {str(e)}")

        # 计算集成模型性能
        if len(ensemble_preds) > 0:
            ensemble_rmse = sqrt(mean_squared_error(ensemble_actual, ensemble_preds))
            ensemble_r2 = r2_score(ensemble_actual, ensemble_preds)

            print(f"集成模型性能 - RMSE: {ensemble_rmse:.4f}, R2: {ensemble_r2:.4f}")

            # 绘制集成模型的预测vs实际图
            try:
                plt.figure(figsize=(8, 6))
                plt.scatter(ensemble_actual, ensemble_preds, color=colors['negative'], alpha=0.7)
                plt.plot([min(ensemble_actual), max(ensemble_actual)], [min(ensemble_actual), max(ensemble_actual)],
                         'r--')
                plt.xlabel('Observed SOH', fontsize=12)
                plt.ylabel('Predicted SOH', fontsize=12)
                plt.title(f'SOH Prediction - Ensemble Model (RMSE={ensemble_rmse:.4f}, R2={ensemble_r2:.4f})',
                          fontsize=14)
                plt.grid(True, linestyle='--', alpha=0.7)
                plt.savefig(os.path.join(save_dir, f"{file_prefix}_Ensemble_model_prediction.png"), dpi=600,
                            bbox_inches='tight')
                plt.close()
            except Exception as e:
                plt.close()
                print(f"Error creating ensemble model prediction plot: {str(e)}")

            # 添加集成模型性能到比较表格
            ensemble_row = pd.DataFrame({
                'SOC': ['Ensemble'],
                'RMSE': [ensemble_rmse],
                'R2': [ensemble_r2],
                'Samples': [len(ensemble_actual)]
            })
            performance_df = pd.concat([performance_df, ensemble_row], ignore_index=True)
            save_table(performance_df, "All_models_performance")

            # 更新性能比较图，添加集成模型
            try:
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 14))

                # RMSE比较
                bars1 = ax1.bar(performance_df['SOC'].astype(str), performance_df['RMSE'], color=colors['negative'])
                ax1.set_xlabel('SOC (%) / Model Type', fontsize=12)
                ax1.set_ylabel('RMSE (lower is better)', fontsize=12)
                ax1.set_title('Model Performance (RMSE) Comparison', fontsize=14)
                ax1.grid(True, linestyle='--', alpha=0.5)

                # 为特殊模型使用不同颜色
                for i, soc in enumerate(performance_df['SOC']):
                    if soc == 'All':
                        bars1[i].set_color(colors['highlight'])
                    elif soc == 'Ensemble':
                        bars1[i].set_color(colors['neutral'])

                # R2比较
                bars2 = ax2.bar(performance_df['SOC'].astype(str), performance_df['R2'], color=colors['positive'])
                ax2.set_xlabel('SOC (%) / Model Type', fontsize=12)
                ax2.set_ylabel('R2 (higher is better)', fontsize=12)
                ax2.set_title('Model Performance (R2) Comparison', fontsize=14)
                ax2.grid(True, linestyle='--', alpha=0.5)

                # 为特殊模型使用不同颜色
                for i, soc in enumerate(performance_df['SOC']):
                    if soc == 'All':
                        bars2[i].set_color(colors['highlight'])
                    elif soc == 'Ensemble':
                        bars2[i].set_color(colors['neutral'])

                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f"{file_prefix}_All_models_performance_comparison.png"), dpi=600,
                            bbox_inches='tight')
                plt.close()
            except Exception as e:
                plt.close()
                print(f"Error creating all models performance comparison: {str(e)}")

# D: 常规CatBoost特征重要性分析
# 获取CatBoost模型中使用的特征及其重要性
feature_importances = dict(zip(X_train.columns, model.feature_importances_))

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

# 如果数据中有SOC，分析SOC相关特征的重要性
if 'SOC' in X_train.columns:
    soc_related_features = [feat for feat in sorted_features
                            if 'SOC' in feat or '_x_SOC' in feat]
    if soc_related_features:
        print("\nSOC相关特征的重要性排名:")
        for feat in soc_related_features:
            rank = sorted_features.index(feat) + 1
            print(f"{feat}: 排名 {rank}/{len(sorted_features)}, 重要性: {complete_importances[feat]:.4f}")

        # 创建SOC相关特征重要性表格
        soc_related_importances = [complete_importances[feat] for feat in soc_related_features]
        soc_fi_df = pd.DataFrame({
            'Feature': soc_related_features,
            'Importance': soc_related_importances
        }).sort_values('Importance', ascending=False)

        save_table(soc_fi_df, "soc_feature_importance")

        # 绘制SOC相关特征重要性
        try:
            plt.figure(figsize=(10, 6))
            plt.bar(soc_related_features, soc_related_importances, color=colors['highlight'])
            plt.xticks(rotation=90, fontname="Arial")
            plt.title('SOC-Related Feature Importances', fontsize=12, fontname="Arial")
            plt.xlabel('Features', fontsize=10, fontname="Arial")
            plt.ylabel('Importance', fontsize=10, fontname="Arial")
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"{file_prefix}_SOC_feature_importance.png"), dpi=600,
                        bbox_inches='tight')
            plt.close()
        except Exception as e:
            plt.close()
            print(f"Error creating SOC feature importance plot: {str(e)}")

# 计算特征利用率
used_features_count = sum(1 for imp in sorted_importance if imp > 0)
print(f"特征利用率: {used_features_count}/{len(all_features)} ({used_features_count / len(all_features):.1%})")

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
try:
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(top_features, top_importance, color=colors['negative'])
    plt.xticks(rotation=90, fontname="Arial")
    plt.title('Top 20% Feature Importances', fontsize=12, fontname="Arial")
    plt.xlabel('Features', fontsize=10, fontname="Arial")
    plt.ylabel('Importance', fontsize=10, fontname="Arial")
    save_figure(fig, "top_FI")
except Exception as e:
    plt.close()
    print(f"Error creating top feature importance plot: {str(e)}")

# E: Permutation Importance 分析
print("Computing permutation importance...")

# 计算Permutation Importance
result = permutation_importance(
    model, X_test, y_test,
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

# 保存Permutation Importance表格
save_table(perm_importance_df, "permutation_importance")

# 计算需要显示的前20%特征数量
perm_top_n_display = int(len(perm_importance_df) * 0.2)
print(
    f"Displaying top {perm_top_n_display} features ({perm_top_n_display / len(perm_importance_df):.1%}) by permutation importance")

# 分析SOC相关特征在Permutation Importance中的排名
if 'SOC' in X_test.columns:
    soc_perm_features = [feat for feat in perm_importance_df['Feature']
                         if 'SOC' in feat or '_x_SOC' in feat]
    if soc_perm_features:
        print("\nSOC相关特征的Permutation Importance排名:")
        for feat in soc_perm_features:
            rank = perm_importance_df[perm_importance_df['Feature'] == feat].index[0] + 1
            importance = perm_importance_df[perm_importance_df['Feature'] == feat]['Importance'].values[0]
            print(f"{feat}: 排名 {rank}/{len(perm_importance_df)}, 重要性: {importance:.4f}")

# 比较两种特征重要性方法
common_features = set(sorted_features) & set(perm_importance_df['Feature'].values)
print(f"Number of common features between CatBoost and Permutation importance: {len(common_features)}")

# 创建比较数据框
compare_df = pd.DataFrame(index=list(common_features))
compare_df['CatBoost Importance'] = pd.Series({f: feature_importances.get(f, 0) for f in common_features})
compare_df['Permutation Importance'] = pd.Series(
    {f: perm_importance_df[perm_importance_df['Feature'] == f]['Importance'].values[0]
    if f in perm_importance_df['Feature'].values else 0
     for f in common_features})

# 标准化两个重要性度量
compare_df['CatBoost Importance'] = compare_df['CatBoost Importance'] / compare_df['CatBoost Importance'].max()
compare_df['Permutation Importance'] = compare_df['Permutation Importance'] / compare_df['Permutation Importance'].max()
compare_df = compare_df.sort_values('Permutation Importance', ascending=False).head(20)

# 保存特征重要性比较表格
save_table(compare_df, "importance_comparison")

# 可视化比较
try:
    fig, ax = plt.subplots(figsize=(7, 5.25))
    compare_df.plot(kind='barh', figsize=(7, 5.25), ax=ax)
    ax.set_xlabel('Normalized Importance', fontsize=12, fontname="Arial")
    ax.set_title('CatBoost vs Permutation Feature Importance', fontsize=14, fontname="Arial")
    ax.legend(loc='lower right', prop={'family': 'Arial'})
    save_figure(fig, "importance_comparison")
except Exception as e:
    plt.close()
    print(f"Error creating importance comparison plot: {str(e)}")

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

# F: 训练不同特征选择方法的模型
# 训练基于Permutation Importance特征的模型
print("Training model with Permutation Importance selected features...")
X_train_perm = X_train[perm_top_features]
X_test_perm = X_test[perm_top_features]

# 检查类别特征
cat_features_perm = [col for col in cat_features if col in perm_top_features]
model_perm, preds_perm, rmse_perm, r2_perm = train_catboost_model(
    X_train_perm, y_train, X_test_perm, y_test, cat_features_perm, params
)
print(f"Permutation-based Feature Selection - RMSE: {rmse_perm:.4f}, R2: {r2_perm:.4f}")

# 训练使用CatBoost重要性选择的特征的模型
print("Training model with CatBoost selected features...")
X_train_top = X_train[top_features]
X_test_top = X_test[top_features]

# 检查类别特征
cat_features_top = [col for col in cat_features if col in top_features]
model_top, preds_top, rmse_top, r2_top = train_catboost_model(
    X_train_top, y_train, X_test_top, y_test, cat_features_top, params
)
print(f"CatBoost Top features model - RMSE: {rmse_top:.4f}, R2: {r2_top:.4f}")

# 创建一个表格存储不同模型的性能
performance_df = pd.DataFrame({
    'Model': ['All Features', 'CB Top 20%', 'Permutation Top 20%'],
    'RMSE': [rmse, rmse_top, rmse_perm],
    'R2': [r2, r2_top, r2_perm]
})

# 如果执行了SOC分层建模，加入集成模型性能
if 'SOC' in X.columns and 'ensemble_rmse' in locals():
    performance_df = pd.concat([
        performance_df,
        pd.DataFrame({
            'Model': ['SOC Ensemble'],
            'RMSE': [ensemble_rmse],
            'R2': [ensemble_r2]
        })
    ], ignore_index=True)

save_table(performance_df, "model_performance")

# G: 特征交互分析
# CatBoost中的SHAP值分析
print("Creating SHAP values analysis...")
try:
    # 使用CatBoost内置的SHAP值计算
    shap_values = model_top.get_feature_importance(
        X_test_top,
        type='ShapValues',
        verbose=False
    )

    # 去掉最后一列（期望值）
    shap_values = shap_values[:, :-1]

    # 保存SHAP值
    shap_df = pd.DataFrame(
        shap_values,
        columns=X_test_top.columns
    )
    save_table(shap_df, "shap_values")

    # 绘制SHAP摘要图
    try:
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(shap_values, X_test_top, show=False)
        ax.set_title("SHAP Summary Plot", fontsize=14, fontname="Arial")
        for text in ax.get_xticklabels() + ax.get_yticklabels():
            text.set_fontname("Arial")
        save_figure(fig, "top_shap")
    except Exception as e:
        plt.close()
        print(f"Error creating SHAP summary plot: {str(e)}")

    # 绘制SHAP瀑布图
    try:
        # 获取基础值 (CatBoost中是最后一列)
        expected_value = model_top.get_feature_importance(
            X_test_top,
            type='ShapValues',
            verbose=False
        )[0, -1]

        fig, ax = plt.subplots(figsize=(10, 8))
        shap.plots._waterfall.waterfall_legacy(
            expected_value,
            shap_values[0],
            feature_names=X_test_top.columns,
            show=False
        )
        ax.set_title("SHAP Waterfall Plot", fontsize=14, fontname="Arial")
        for text in ax.get_xticklabels() + ax.get_yticklabels():
            text.set_fontname("Arial")
        save_figure(fig, "top_shap_waterfall_1")
    except Exception as e:
        plt.close()
        print(f"Error creating SHAP waterfall plot: {str(e)}")

    # 如果数据中有SOC相关特征，分析其SHAP值
    if 'SOC' in X_test_top.columns or any('SOC' in feat for feat in X_test_top.columns):
        print("\n分析SOC相关特征的SHAP值...")
        # 找出所有SOC相关特征
        soc_feat_indices = [i for i, feat in enumerate(X_test_top.columns) if 'SOC' in feat]

        for idx in soc_feat_indices:
            try:
                feat = X_test_top.columns[idx]
                fig, ax = plt.subplots(figsize=(10, 6))
                shap.dependence_plot(
                    idx,
                    shap_values,
                    X_test_top,
                    show=False,
                    ax=ax
                )
                ax.set_title(f"SHAP Dependence Plot for {feat}", fontsize=14, fontname="Arial")
                ax.set_xlabel(feat, fontsize=12, fontname="Arial")
                ax.set_ylabel(f"SHAP value for {feat}", fontsize=12, fontname="Arial")
                save_figure(fig, f"shap_dependence_{feat}")
            except Exception as e:
                plt.close()
                print(f"Error creating SHAP dependence plot for {feat}: {str(e)}")
except Exception as e:
    print(f"Error in SHAP analysis: {str(e)}")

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
try:
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(interaction_values, annot=True, fmt=".3f",
                xticklabels=top5_features, yticklabels=top5_features,
                cmap="YlGnBu", ax=ax)
    ax.set_title("Feature Correlation Strength", fontsize=14, fontname="Arial")
    save_figure(fig, "feature_interaction_heatmap")
except Exception as e:
    plt.close()
    print(f"Error creating feature interaction heatmap: {str(e)}")

# 为主要特征绘制SHAP依赖图
if 'shap_values' in locals():
    for i, feature in enumerate(top5_features):
        try:
            feature_idx = list(X_test_top.columns).index(feature)
            fig, ax = plt.subplots(figsize=(10, 6))
            shap.dependence_plot(
                feature_idx,
                shap_values,
                X_test_top,
                show=False,
                ax=ax
            )
            ax.set_title(f"SHAP Dependence: {feature}", fontsize=14, fontname="Arial")
            ax.set_xlabel(feature, fontsize=12, fontname="Arial")
            ax.set_ylabel(f"SHAP value for {feature}", fontsize=12, fontname="Arial")
            save_figure(fig, f"top_shap_dependence_{feature}")
        except Exception as e:
            plt.close()
            print(f"Error creating SHAP dependence plot for {feature}: {str(e)}")

# 绘制特征交互效应图
if len(top5_features) >= 2 and 'shap_values' in locals():
    feature1, feature2 = top5_features[0], top5_features[1]

    # 交互效应散点图
    try:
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
    except Exception as e:
        plt.close()
        print(f"Error creating interaction effect plot: {str(e)}")

    # SHAP交互分析
    try:
        feature1_idx = list(X_test_top.columns).index(feature1)
        feature2_idx = list(X_test_top.columns).index(feature2)

        fig, ax = plt.subplots(figsize=(10, 8))
        shap.dependence_plot(
            feature1_idx,
            shap_values,
            X_test_top,
            interaction_index=feature2_idx,
            ax=ax,
            show=False
        )
        ax.set_title(f"SHAP Interaction: {feature1} with {feature2}", fontsize=14, fontname="Arial")
        save_figure(fig, f"shap_interaction_{feature1}_{feature2}")
    except Exception as e:
        plt.close()
        print(f"Error creating SHAP interaction plot: {str(e)}")

# 创建特征对交互贡献的可视化
if len(top5_features) >= 2:
    interaction_data = []
    for i, feat1 in enumerate(top5_features):
        for j, feat2 in enumerate(top5_features):
            if i < j:  # 避免重复
                interaction_data.append({
                    'Feature Pair': f"{feat1} x {feat2}",
                    'Interaction Strength': interaction_values[i, j]
                })

    interaction_df = pd.DataFrame(interaction_data).sort_values('Interaction Strength', ascending=False)
    # 保存特征对交互强度
    save_table(interaction_df, "feature_pair_interaction")

    try:
        fig, ax = plt.subplots(figsize=(12, 6))
        sns.barplot(x='Interaction Strength', y='Feature Pair', data=interaction_df, ax=ax)
        ax.set_title('Feature Pair Correlation Strength', fontsize=14, fontname="Arial")
        ax.set_xlabel('Correlation Strength', fontsize=12, fontname="Arial")
        ax.set_ylabel('Feature Pair', fontsize=12, fontname="Arial")
        save_figure(fig, "feature_pair_interaction")
    except Exception as e:
        plt.close()
        print(f"Error creating feature pair interaction plot: {str(e)}")

# H: 模型性能比较与可视化
# 更新性能数据框以包含可能的SOC集成模型
performance = {
    'Model': ['All Features', 'CB Top 20%', 'Permutation Top 20%'],
    'RMSE': [rmse, rmse_top, rmse_perm],
    'R2': [r2, r2_top, r2_perm]
}

# 如果有SOC集成模型，添加它
if 'ensemble_rmse' in locals() and 'ensemble_r2' in locals():
    performance['Model'].append('SOC Ensemble')
    performance['RMSE'].append(ensemble_rmse)
    performance['R2'].append(ensemble_r2)

df_perf = pd.DataFrame(performance)

try:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    # RMSE比较
    colors_palette = [colors['negative'], colors['positive'], colors['neutral']]
    if len(df_perf) > 3:
        colors_palette.append(colors['highlight'])

    sns.barplot(x='Model', y='RMSE', data=df_perf,
                hue='Model',  # 将x变量同时作为hue
                legend=False,  # 不显示图例（因为它会重复x轴标签）
                palette=colors_palette, ax=ax1)
    ax1.set_title('RMSE Comparison', fontsize=12, fontname="Arial")
    ax1.set_ylabel('RMSE (lower is better)', fontsize=10, fontname="Arial")
    ax1.tick_params(axis='x', rotation=45, labelsize=9)

    # R2比较
    sns.barplot(x='Model', y='R2', data=df_perf,
                hue='Model',  # 将x变量同时作为hue
                legend=False,  # 不显示图例（因为它会重复x轴标签）
                palette=colors_palette, ax=ax2)
    ax2.set_title('R2 Comparison', fontsize=12, fontname="Arial")
    ax2.set_ylabel('R2 (higher is better)', fontsize=10, fontname="Arial")
    ax2.tick_params(axis='x', rotation=45, labelsize=9)

    save_figure(fig, "model_performance_comparison")
except Exception as e:
    plt.close()
    print(f"Error creating model performance comparison: {str(e)}")

# 单独绘制每个模型的SOH预测效果图并保存表格
# 1. 全部特征
try:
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
    ax.text(0.05, 0.95, f'RMSE: {rmse:.4f}\nR2: {r2:.4f}', transform=ax.transAxes,
            verticalalignment='top', fontsize=10, fontname="Arial",
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
    ax.legend(prop={'family': 'Arial'})
    save_figure(fig, "all_observed_vs_predicted_soh")
except Exception as e:
    plt.close()
    print(f"Error creating all features prediction plot: {str(e)}")

# 保存预测结果
pred_df_all = pd.DataFrame({
    'Observed': y_test,
    'Predicted': preds,
    'Error': y_test - preds
})
save_table(pred_df_all, "all_features_predictions")

# 2. CatBoost Top特征
try:
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(x=y_test, y=preds_top, color=colors['negative'], alpha=0.6, edgecolor=None,
                    label='Observed vs Predicted', ax=ax)
    sns.regplot(x=y_test, y=preds_top, scatter=False, color=colors['positive'], label='regression line', ax=ax)
    max_val = max(max(y_test), max(preds_top))
    min_val = min(min(y_test), min(preds_top))
    ax.plot([min_val, max_val], [min_val, max_val], color=colors['neutral'], linestyle='--',
            label='ideal reference line (y=x)')
    ax.set_title('Observed vs Predicted SOH Values (CB Top Features)', fontsize=12, fontname="Arial")
    ax.set_xlabel('Observed SOH values', fontsize=10, fontname="Arial")
    ax.set_ylabel('Predicted SOH values', fontsize=10, fontname="Arial")
    ax.text(0.05, 0.95, f'RMSE: {rmse_top:.4f}\nR2: {r2_top:.4f}', transform=ax.transAxes,
            verticalalignment='top', fontsize=10, fontname="Arial",
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
    ax.legend(prop={'family': 'Arial'})
    save_figure(fig, "top_observed_vs_predicted_soh")
except Exception as e:
    plt.close()
    print(f"Error creating top features prediction plot: {str(e)}")

# 保存预测结果
pred_df_top = pd.DataFrame({
    'Observed': y_test,
    'Predicted': preds_top,
    'Error': y_test - preds_top
})
save_table(pred_df_top, "catboost_top_features_predictions")

# 3. Permutation Top特征
try:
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
    ax.text(0.05, 0.95, f'RMSE: {rmse_perm:.4f}\nR2: {r2_perm:.4f}', transform=ax.transAxes,
            verticalalignment='top', fontsize=10, fontname="Arial",
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
    ax.legend(prop={'family': 'Arial'})
    save_figure(fig, "perm_observed_vs_predicted_soh")
except Exception as e:
    plt.close()
    print(f"Error creating permutation top features prediction plot: {str(e)}")

# 保存预测结果
pred_df_perm = pd.DataFrame({
    'Observed': y_test,
    'Predicted': preds_perm,
    'Error': y_test - preds_perm
})
save_table(pred_df_perm, "permutation_top_features_predictions")

# I: 特征选择稳定性分析
cb_top_set = set(top_features)
perm_top_set = set(perm_top_features)
jaccard_similarity = len(cb_top_set.intersection(perm_top_set)) / len(cb_top_set.union(perm_top_set))

# 保存特征选择比较结果
feature_selection_df = pd.DataFrame({
    'Method': ['CatBoost', 'Permutation', 'Common'],
    'Feature Count': [len(cb_top_set), len(perm_top_set), len(cb_top_set.intersection(perm_top_set))],
    'Jaccard Similarity': [jaccard_similarity, jaccard_similarity, jaccard_similarity]
})
save_table(feature_selection_df, "feature_selection_comparison")

# Venn图比较
try:
    fig, ax = plt.subplots(figsize=(8, 6))
    venn2([cb_top_set, perm_top_set],
          set_labels=('CatBoost Top Features', 'Permutation Top Features'), ax=ax)
    ax.set_title('Feature Selection Stability Analysis', fontsize=14, fontname="Arial")
    plt.text(0, -0.2, f"Jaccard Similarity: {jaccard_similarity:.4f}",
             fontsize=12, fontname="Arial", ha='center')
    save_figure(fig, "feature_selection_stability")
except Exception as e:
    plt.close()
    print(f"Error creating feature selection stability plot: {str(e)}")

# 共同选择的特征分析
common_features = cb_top_set.intersection(perm_top_set)
print(f"Number of common features selected by both methods: {len(common_features)}")

if len(common_features) > 0:
    # 保存共同特征列表
    common_features_df = pd.DataFrame({'Common Features': list(common_features)})
    save_table(common_features_df, "common_features_list")

    # 提取共同特征的重要性值
    common_feat_df = pd.DataFrame({
        'Feature': list(common_features),
        'CatBoost Importance': [feature_importances.get(f, 0) for f in common_features],
        'Permutation Importance': [perm_importance_df[perm_importance_df['Feature'] == f]['Importance'].values[0]
                                   if f in perm_importance_df['Feature'].values else 0
                                   for f in common_features]
    })

    # 标准化重要性值
    common_feat_df['CatBoost Importance'] = common_feat_df['CatBoost Importance'] / common_feat_df[
        'CatBoost Importance'].max()
    common_feat_df['Permutation Importance'] = common_feat_df['Permutation Importance'] / common_feat_df[
        'Permutation Importance'].max()
    common_feat_df['Average Importance'] = (common_feat_df['CatBoost Importance'] + common_feat_df[
        'Permutation Importance']) / 2
    common_feat_df = common_feat_df.sort_values('Average Importance', ascending=False)

    # 保存共同特征重要性
    save_table(common_feat_df, "common_features_importance")

    # 可视化共同特征的重要性
    try:
        top_n = min(20, len(common_features))
        top_common = common_feat_df.head(top_n)

        fig, ax = plt.subplots(figsize=(12, max(6, top_n * 0.3)))
        top_common[['CatBoost Importance', 'Permutation Importance']].plot(
            kind='barh', figsize=(12, max(6, top_n * 0.3)), ax=ax)
        ax.set_yticks(range(len(top_common)))
        ax.set_yticklabels(top_common['Feature'], fontname="Arial")
        ax.set_xlabel('Normalized Importance', fontsize=12, fontname="Arial")
        ax.set_title('Common Features Selected by Both Methods', fontsize=14, fontname="Arial")
        ax.legend(loc='lower right', prop={'family': 'Arial'})
        save_figure(fig, "common_features")
    except Exception as e:
        plt.close()
        print(f"Error creating common features plot: {str(e)}")

    # 训练仅使用共同特征的模型
    print("Training model with common features...")
    X_train_common = X_train[list(common_features)]
    X_test_common = X_test[list(common_features)]
    cat_features_common = [col for col in cat_features if col in common_features]
    model_common, preds_common, rmse_common, r2_common = train_catboost_model(
        X_train_common, y_train, X_test_common, y_test, cat_features_common, params)
    print(f"Common Features Model - RMSE: {rmse_common:.4f}, R2: {r2_common:.4f}")

    # 保存共同特征模型的预测结果
    pred_df_common = pd.DataFrame({
        'Observed': y_test,
        'Predicted': preds_common,
        'Error': y_test - preds_common
    })
    save_table(pred_df_common, "common_features_predictions")

    # 绘制共同特征模型的SOH预测效果图
    try:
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
        ax.text(0.05, 0.95, f'RMSE: {rmse_common:.4f}\nR2: {r2_common:.4f}', transform=ax.transAxes,
                verticalalignment='top', fontsize=10, fontname="Arial",
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
        ax.legend(prop={'family': 'Arial'})
        save_figure(fig, "common_observed_vs_predicted_soh")
    except Exception as e:
        plt.close()
        print(f"Error creating common features prediction plot: {str(e)}")

    # 更新性能比较
    performance_updated = {
        'Model': ['All Features', 'CB Top 20%', 'Permutation Top 20%', 'Common Features'],
        'RMSE': [rmse, rmse_top, rmse_perm, rmse_common],
        'R2': [r2, r2_top, r2_perm, r2_common]
    }

    # 如果有SOC集成模型，添加它
    if 'ensemble_rmse' in locals() and 'ensemble_r2' in locals():
        performance_updated['Model'].append('SOC Ensemble')
        performance_updated['RMSE'].append(ensemble_rmse)
        performance_updated['R2'].append(ensemble_r2)

    df_perf_updated = pd.DataFrame(performance_updated)

    # 保存更新后的性能比较
    save_table(df_perf_updated, "all_models_performance_comparison")

    # 绘制更新后的性能比较图
    try:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # 创建颜色映射
        color_map = {}
        for i, model in enumerate(df_perf_updated['Model']):
            if model == 'All Features':
                color_map[model] = colors['negative']
            elif model == 'CB Top 20%':
                color_map[model] = colors['positive']
            elif model == 'Permutation Top 20%':
                color_map[model] = colors['neutral']
            elif model == 'Common Features':
                color_map[model] = colors['highlight']
            elif model == 'SOC Ensemble':
                color_map[model] = '#800080'  # 紫色

        # RMSE比较
        colors_list = [color_map[model] for model in df_perf_updated['Model']]
        sns.barplot(x='Model', y='RMSE', data=df_perf_updated,
                    hue='Model',  # 将x变量同时作为hue
                    legend=False,  # 不显示图例（因为它会重复x轴标签）
                    palette=colors_list, ax=ax1)
        ax1.set_title('RMSE Comparison (All Models)', fontsize=12, fontname="Arial")
        ax1.set_ylabel('RMSE (lower is better)', fontsize=10, fontname="Arial")
        ax1.tick_params(axis='x', rotation=45, labelsize=9)

        # R2比较
        sns.barplot(x='Model', y='R2', data=df_perf_updated,
                    hue='Model',  # 将x变量同时作为hue
                    legend=False,  # 不显示图例（因为它会重复x轴标签）
                    palette=colors_list, ax=ax2)
        ax2.set_title('R2 Comparison (All Models)', fontsize=12, fontname="Arial")
        ax2.set_ylabel('R2 (higher is better)', fontsize=10, fontname="Arial")
        ax2.tick_params(axis='x', rotation=45, labelsize=9)

        save_figure(fig, "all_models_comparison")
    except Exception as e:
        plt.close()
        print(f"Error creating all models comparison plot: {str(e)}")

# J: SOH学习曲线分析
print("Computing learning curves...")


# 手动计算学习曲线函数
def manual_learning_curve(X, y, train_sizes, cv=5, cat_features=None):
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

            # 使用CatBoost的简化训练参数
            train_params = {
                'iterations': 300,  # 减少迭代次数以加快学习曲线计算
                'learning_rate': 0.1,
                'depth': 6,
                'loss_function': 'RMSE',
                'verbose': 0,
                'random_seed': 42
            }

            # 创建和训练模型
            model = CatBoostRegressor(**train_params)
            model.fit(X_train_fold, y_train_fold, cat_features=cat_features, verbose=False)

            # 预测
            train_preds = model.predict(X_train_fold)
            test_preds = model.predict(X_test_fold)

            # 计算RMSE
            train_rmse = np.sqrt(mean_squared_error(y_train_fold, train_preds))
            test_rmse = np.sqrt(mean_squared_error(y_test_fold, test_preds))

            train_scores[i, j] = train_rmse
            test_scores[i, j] = test_rmse

    return train_sizes, train_scores, test_scores


# 减少学习曲线计算的点数
train_sizes = np.linspace(0.1, 1.0, 5)  # 降低点数以加快计算

# 计算学习曲线
print("Computing learning curves for all features...")
train_sizes_all, train_scores_all, test_scores_all = manual_learning_curve(
    X_train, y_train, train_sizes, cv=3, cat_features=cat_features)  # 降低CV折数以加快计算

print("Computing learning curves for top features...")
train_sizes_top, train_scores_top, test_scores_top = manual_learning_curve(
    X_train_top, y_train, train_sizes, cv=3, cat_features=cat_features_top)  # 降低CV折数以加快计算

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

# 学习曲线比较图
try:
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
except Exception as e:
    plt.close()
    print(f"Error creating learning curves comparison: {str(e)}")

# 训练样本量与模型性能关系图
try:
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
except Exception as e:
    plt.close()
    print(f"Error creating performance vs training size plot: {str(e)}")

# 过拟合/欠拟合分析图
try:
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
except Exception as e:
    plt.close()
    print(f"Error creating overfitting analysis plot: {str(e)}")

# K: CatBoost特有功能：特征交互重要性
try:
    # 计算特征交互重要性
    print("\n=== 计算特征交互重要性 ===")
    interaction_importances = model.get_feature_importance(
        X_test,
        type='Interaction',
        prettified=True,
        verbose=0
    )

    # 最多保留前20个交互
    interaction_importances = interaction_importances[:20]

    # 创建交互特征重要性表格
    interaction_imp_df = pd.DataFrame(interaction_importances)
    save_table(interaction_imp_df, "catboost_feature_interactions")

    # 绘制交互特征重要性条形图
    top_n = min(10, len(interaction_importances))
    top_interactions = interaction_importances[:top_n]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(
        [f"{row['First Feature']} × {row['Second Feature']}" for row in top_interactions],
        [row['Interaction Strength'] for row in top_interactions],
        color=colors['positive']
    )
    ax.set_title('Top Feature Interactions by CatBoost', fontsize=14, fontname="Arial")
    ax.set_xlabel('Interaction Strength', fontsize=12, fontname="Arial")
    ax.set_ylabel('Feature Pairs', fontsize=12, fontname="Arial")
    ax.invert_yaxis()  # 最强的交互显示在顶部
    save_figure(fig, "catboost_interaction_importance")
except Exception as e:
    print(f"Error calculating or visualizing feature interactions: {str(e)}")

# L: 参数敏感性分析（CatBoost特有）
print("\n=== 参数敏感性分析 ===")

# 定义要测试的参数组合
param_tests = {
    'depth': [3, 6, 9],
    'learning_rate': [0.01, 0.05, 0.1],
    'iterations': [300, 500, 1000]
}

# 对小数据集进行参数测试
sample_size = min(500, len(X_train))
indices = np.random.choice(len(X_train), sample_size, replace=False)
X_sample = X_train.iloc[indices]
y_sample = y_train.iloc[indices]

# 交叉验证分割
cv_split = ShuffleSplit(n_splits=3, test_size=0.3, random_state=42)

# 存储参数测试结果
param_results = []

# 固定一些基本参数
base_params = {
    'loss_function': 'RMSE',
    'random_seed': 42,
    'verbose': 0
}

# 测试不同深度
print("Testing different tree depths...")
for depth in param_tests['depth']:
    cv_scores = []
    for train_idx, test_idx in cv_split.split(X_sample):
        X_train_cv = X_sample.iloc[train_idx]
        y_train_cv = y_sample.iloc[train_idx]
        X_test_cv = X_sample.iloc[test_idx]
        y_test_cv = y_sample.iloc[test_idx]

        test_params = base_params.copy()
        test_params['depth'] = depth
        test_params['learning_rate'] = 0.05
        test_params['iterations'] = 500

        model_cv = CatBoostRegressor(**test_params)
        model_cv.fit(X_train_cv, y_train_cv, cat_features=cat_features, verbose=False)

        preds_cv = model_cv.predict(X_test_cv)
        rmse_cv = np.sqrt(mean_squared_error(y_test_cv, preds_cv))
        r2_cv = r2_score(y_test_cv, preds_cv)

        cv_scores.append((rmse_cv, r2_cv))

    avg_rmse = np.mean([score[0] for score in cv_scores])
    avg_r2 = np.mean([score[1] for score in cv_scores])

    param_results.append({
        'Parameter': 'depth',
        'Value': depth,
        'RMSE': avg_rmse,
        'R2': avg_r2
    })

# 测试不同学习率
print("Testing different learning rates...")
for lr in param_tests['learning_rate']:
    cv_scores = []
    for train_idx, test_idx in cv_split.split(X_sample):
        X_train_cv = X_sample.iloc[train_idx]
        y_train_cv = y_sample.iloc[train_idx]
        X_test_cv = X_sample.iloc[test_idx]
        y_test_cv = y_sample.iloc[test_idx]

        test_params = base_params.copy()
        test_params['depth'] = 6
        test_params['learning_rate'] = lr
        test_params['iterations'] = 500

        model_cv = CatBoostRegressor(**test_params)
        model_cv.fit(X_train_cv, y_train_cv, cat_features=cat_features, verbose=False)

        preds_cv = model_cv.predict(X_test_cv)
        rmse_cv = np.sqrt(mean_squared_error(y_test_cv, preds_cv))
        r2_cv = r2_score(y_test_cv, preds_cv)

        cv_scores.append((rmse_cv, r2_cv))

    avg_rmse = np.mean([score[0] for score in cv_scores])
    avg_r2 = np.mean([score[1] for score in cv_scores])

    param_results.append({
        'Parameter': 'learning_rate',
        'Value': lr,
        'RMSE': avg_rmse,
        'R2': avg_r2
    })

# 测试不同迭代次数
print("Testing different iteration counts...")
for iters in param_tests['iterations']:
    cv_scores = []
    for train_idx, test_idx in cv_split.split(X_sample):
        X_train_cv = X_sample.iloc[train_idx]
        y_train_cv = y_sample.iloc[train_idx]
        X_test_cv = X_sample.iloc[test_idx]
        y_test_cv = y_sample.iloc[test_idx]

        test_params = base_params.copy()
        test_params['depth'] = 6
        test_params['learning_rate'] = 0.05
        test_params['iterations'] = iters

        model_cv = CatBoostRegressor(**test_params)
        model_cv.fit(X_train_cv, y_train_cv, cat_features=cat_features, verbose=False)

        preds_cv = model_cv.predict(X_test_cv)
        rmse_cv = np.sqrt(mean_squared_error(y_test_cv, preds_cv))
        r2_cv = r2_score(y_test_cv, preds_cv)

        cv_scores.append((rmse_cv, r2_cv))

    avg_rmse = np.mean([score[0] for score in cv_scores])
    avg_r2 = np.mean([score[1] for score in cv_scores])

    param_results.append({
        'Parameter': 'iterations',
        'Value': iters,
        'RMSE': avg_rmse,
        'R2': avg_r2
    })

# 转换为DataFrame并保存
param_results_df = pd.DataFrame(param_results)
save_table(param_results_df, "parameter_sensitivity")

# 绘制参数敏感性图表
try:
    fig, axs = plt.subplots(3, 2, figsize=(14, 12))

    # 树深度分析
    depth_df = param_results_df[param_results_df['Parameter'] == 'depth']
    axs[0, 0].plot(depth_df['Value'], depth_df['RMSE'], 'o-', color=colors['negative'])
    axs[0, 0].set_title('Tree Depth vs RMSE', fontsize=12, fontname="Arial")
    axs[0, 0].set_xlabel('Tree Depth', fontsize=10, fontname="Arial")
    axs[0, 0].set_ylabel('RMSE (lower is better)', fontsize=10, fontname="Arial")
    axs[0, 0].grid(True, linestyle='--', alpha=0.5)

    axs[0, 1].plot(depth_df['Value'], depth_df['R2'], 'o-', color=colors['positive'])
    axs[0, 1].set_title('Tree Depth vs R2', fontsize=12, fontname="Arial")
    axs[0, 1].set_xlabel('Tree Depth', fontsize=10, fontname="Arial")
    axs[0, 1].set_ylabel('R2 (higher is better)', fontsize=10, fontname="Arial")
    axs[0, 1].grid(True, linestyle='--', alpha=0.5)

    # 学习率分析
    lr_df = param_results_df[param_results_df['Parameter'] == 'learning_rate']
    axs[1, 0].plot(lr_df['Value'], lr_df['RMSE'], 'o-', color=colors['negative'])
    axs[1, 0].set_title('Learning Rate vs RMSE', fontsize=12, fontname="Arial")
    axs[1, 0].set_xlabel('Learning Rate', fontsize=10, fontname="Arial")
    axs[1, 0].set_ylabel('RMSE (lower is better)', fontsize=10, fontname="Arial")
    axs[1, 0].grid(True, linestyle='--', alpha=0.5)

    axs[1, 1].plot(lr_df['Value'], lr_df['R2'], 'o-', color=colors['positive'])
    axs[1, 1].set_title('Learning Rate vs R2', fontsize=12, fontname="Arial")
    axs[1, 1].set_xlabel('Learning Rate', fontsize=10, fontname="Arial")
    axs[1, 1].set_ylabel('R2 (higher is better)', fontsize=10, fontname="Arial")
    axs[1, 1].grid(True, linestyle='--', alpha=0.5)

    # 迭代次数分析
    iter_df = param_results_df[param_results_df['Parameter'] == 'iterations']
    axs[2, 0].plot(iter_df['Value'], iter_df['RMSE'], 'o-', color=colors['negative'])
    axs[2, 0].set_title('Iterations vs RMSE', fontsize=12, fontname="Arial")
    axs[2, 0].set_xlabel('Iterations', fontsize=10, fontname="Arial")
    axs[2, 0].set_ylabel('RMSE (lower is better)', fontsize=10, fontname="Arial")
    axs[2, 0].grid(True, linestyle='--', alpha=0.5)

    axs[2, 1].plot(iter_df['Value'], iter_df['R2'], 'o-', color=colors['positive'])
    axs[2, 1].set_title('Iterations vs R2', fontsize=12, fontname="Arial")
    axs[2, 1].set_xlabel('Iterations', fontsize=10, fontname="Arial")
    axs[2, 1].set_ylabel('R2 (higher is better)', fontsize=10, fontname="Arial")
    axs[2, 1].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    save_figure(fig, "parameter_sensitivity_analysis")
except Exception as e:
    plt.close()
    print(f"Error creating parameter sensitivity analysis: {str(e)}")

print("All analyses and visualizations completed!")