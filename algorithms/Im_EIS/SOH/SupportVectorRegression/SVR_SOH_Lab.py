import pandas as pd
import numpy as np
import os
import matplotlib

matplotlib.use('Agg')  # 使用非交互式后端，避免主线程问题
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.model_selection import train_test_split, ShuffleSplit, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.inspection import permutation_importance
from matplotlib.colors import LinearSegmentedColormap
from math import sqrt
import matplotlib as mpl
import joblib
import warnings
import random
import torch

warnings.filterwarnings('ignore')
plt.close('all')

# =============================================================================
#  0. 设置全局随机种子，确保结果一致性
# =============================================================================
SEED = 42  # 使用固定种子
random.seed(SEED)
np.random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# =============================================================================
#  1. 统一字体与可视化主题
# =============================================================================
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

# =============================================================================
#  2. 紫→绿渐变配色方案
# =============================================================================
colors = {
    'positive': '#7B3294',  # 深紫色，用于正向影响
    'negative': '#008837',  # 深绿色，用于负向影响
    'neutral': '#FF9A05',  # 橙黄色，用于中性/基准线
    'highlight': '#C2A5CF'  # 淡紫色，用于突出显示
    # 'highlight': '#dce9fb'  # 淡紫色，用于突出显示
}

# 创建自定义色彩映射：紫-淡黄-绿
purple_yellow_green = LinearSegmentedColormap.from_list(
    'purple_yellow_green',
    ['#874F9B', '#ffe8ff', '#17994B'],
    N=256
)

# 直接使用自定义色彩映射对象
default_cmap = purple_yellow_green  # 不再是字符串，而是直接使用对象
default_cmap_r = purple_yellow_green.reversed()  # 现在是从绿色经过淡黄色到紫色


# =============================================================================
#  3. 工具函数
# =============================================================================
def safe_index(data, indices):
    """安全地从不同类型的数据结构中获取元素"""
    if isinstance(data, (pd.DataFrame, pd.Series)):
        return data.iloc[indices]
    else:
        return data[indices]


def save_figure(fig, filename, save_dir, prefix, dpi=600, tight=True):
    path = os.path.join(save_dir, f"{prefix}_{filename}.png")
    if tight:
        plt.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def save_table(df_, filename, save_dir, prefix):
    path = os.path.join(save_dir, f"{prefix}_{filename}.xlsx")
    df_.to_excel(path, index=True)


# =============================================================================
# 添加SOH预测值去归一化的函数
# =============================================================================
def denormalize_soh(normalized_values, scaler_y=None):
    """
    将模型预测的归一化SOH值转换回原始尺度

    参数:
    normalized_values: 归一化后的SOH值
    scaler_y: 用于目标变量的归一化器，如果为None则假设SOH已经是原始尺度(0-1范围)

    返回:
    去归一化后的SOH值
    """
    if scaler_y is not None:
        # 如果存在归一化器，使用它来逆转换
        if isinstance(normalized_values, (pd.Series, pd.DataFrame)):
            return scaler_y.inverse_transform(normalized_values.values.reshape(-1, 1)).flatten()
        else:
            return scaler_y.inverse_transform(np.array(normalized_values).reshape(-1, 1)).flatten()
    else:
        # 如果没有归一化器，假设值已经在正确的尺度
        return normalized_values

# =============================================================================
#  4. 数据读取与基本处理
# =============================================================================
# A: 读取数据，划分数据集
# Step 1: Load Data
file_path = r'C:\Users\12561\Desktop\EIS_data\EIS_DRT_data\Cell 1\Cell1_ElS_DRT_correlation_test.xlsx'
df = pd.read_excel(file_path, sheet_name='Sheet1')
# 设置文件名前缀用于保存图片和表格
file_prefix = "Cell1"
# 创建保存目录
save_dir = r"C:\Users\12561\Desktop\EIS_data\EIS_DRT_data\Cell 1\SOH_SVRShap\test"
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


# Step 2: Handle Missing Values
print("Dataset shape:", df.shape)
print("Data types:")
print(df.dtypes.value_counts())
print("\nMissing values:")
print(df.isnull().sum())

# 处理缺失值
if df.isnull().sum().sum() > 0:
    print("Filling missing values...")
    df = df.fillna(df.median())

# =============================================================================
#  5. 特征工程：SOC 多项式 & 交互
# =============================================================================
# Step 3: 特征分组与数据探索
# 识别不同类型的特征以便正确处理
if 'SOC' in df.columns:
    print("\nSOC range:", df['SOC'].min(), "-", df['SOC'].max())

if 'SOH' in df.columns:
    print("SOH range:", df['SOH'].min(), "-", df['SOH'].max())

# 识别阻抗相关特征
impedance_features = [col for col in df.columns if
                      any(x in col.lower() for x in ['re_z', 'im_z', 'z_', 'phase', 'eis', 'drt'])]
if impedance_features:
    print(f"\nFound {len(impedance_features)} impedance-related features")
    # 显示前几个阻抗特征的范围
    for feat in impedance_features[:5]:
        print(f"{feat} range: {df[feat].min():.6f} - {df[feat].max():.6f}")

# SOC数据探索与预处理
if 'SOC' in df.columns:
    print("\nSOC is in the dataset. Performing SOC-specific analysis...")

    # 查看SOC的分布情况
    print("Unique SOC values:", df['SOC'].unique())
    print("SOC value counts:")
    print(df['SOC'].value_counts())

    # SOC与SOH关系的初步分析
    try:
        plt.figure(figsize=(10, 6))
        sns.boxplot(x='SOC', y='SOH', data=df, palette=default_cmap)  # 使用PRGn色谱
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
            sns.heatmap(pivot_df, annot=True, cmap=default_cmap, fmt='.1f')  # 使用PRGn色谱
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

# =============================================================================
#  6. 目标与特征矩阵
# =============================================================================
# Step 4: Prepare Features and Target
target = 'SOH'  # 目标变量

# 确保保留RPT列用于时序可视化
has_rpt = 'RPT' in df.columns
if has_rpt:
    # 保存RPT信息，但不作为特征
    rpt_values = df['RPT'].copy()
    df_with_rpt = df.copy()  # 保存一个包含RPT的完整数据副本用于后续可视化
    df = df.drop('RPT', axis=1)

X = df.drop(target, axis=1)
y = df[target]

# B: 特征标准化
# 根据特征类型应用不同的标准化方法
print("\n=== 应用特征标准化 ===")

# 创建特征分组
soc_features = ['SOC', 'SOC_squared', 'SOC_cubed', 'SOC_sqrt']
soc_features = [f for f in soc_features if f in X.columns]
soc_interaction_features = [col for col in X.columns if '_x_SOC' in col]

# 创建各组的特征副本用于标准化
X_copy = X.copy()

# 1. 对阻抗特征使用StandardScaler（Z-score标准化）
if impedance_features:
    impedance_cols = [col for col in impedance_features if col in X.columns]
    scaler_impedance = StandardScaler()
    X_copy[impedance_cols] = scaler_impedance.fit_transform(X_copy[impedance_cols])
    joblib.dump(scaler_impedance, os.path.join(save_dir, f"{file_prefix}_impedance_scaler.pkl"))
    print(f"Applied StandardScaler to {len(impedance_cols)} impedance features")

# 2. 对SOC特征使用MinMaxScaler
if soc_features:
    scaler_soc = MinMaxScaler()
    X_copy[soc_features] = scaler_soc.fit_transform(X_copy[soc_features])
    joblib.dump(scaler_soc, os.path.join(save_dir, f"{file_prefix}_soc_scaler.pkl"))
    print(f"Applied MinMaxScaler to {len(soc_features)} SOC features")

# 3. 对SOC交互特征使用StandardScaler
if soc_interaction_features:
    scaler_interaction = StandardScaler()
    X_copy[soc_interaction_features] = scaler_interaction.fit_transform(X_copy[soc_interaction_features])
    joblib.dump(scaler_interaction, os.path.join(save_dir, f"{file_prefix}_interaction_scaler.pkl"))
    print(f"Applied StandardScaler to {len(soc_interaction_features)} SOC interaction features")

# 4. 对其他特征使用StandardScaler
if 'impedance_cols' not in locals():
    impedance_cols = []

other_features = [col for col in X.columns if col not in (impedance_cols + soc_features + soc_interaction_features)]
if other_features:
    scaler_other = StandardScaler()
    X_copy[other_features] = scaler_other.fit_transform(X_copy[other_features])
    joblib.dump(scaler_other, os.path.join(save_dir, f"{file_prefix}_other_scaler.pkl"))
    print(f"Applied StandardScaler to {len(other_features)} other features")

# 5. 对目标变量应用MinMaxScaler (可选，取决于SOH的分布)
scaler_y = None
if y.min() >= 0 and y.max() <= 1:
    print("SOH already in [0,1] range, no scaling applied to target")
else:
    scaler_y = MinMaxScaler(feature_range=(0, 1))
    y_scaled = scaler_y.fit_transform(y.values.reshape(-1, 1)).ravel()
    joblib.dump(scaler_y, os.path.join(save_dir, f"{file_prefix}_target_scaler.pkl"))
    print("Applied MinMaxScaler to target variable SOH")
    y = y_scaled

# 保存标准化后的特征
scaled_df = X_copy.copy()
scaled_df[target] = y
save_table(scaled_df, "scaled_features")

# =============================================================================
#  7. 训练 / 测试划分 - 使用固定随机种子
# =============================================================================
# Step 5: Train-Test Split - 使用已标准化的数据
X_train, X_test, y_train, y_test = train_test_split(X_copy, y, test_size=0.3, random_state=SEED)

print(f"Training set: {X_train.shape}")
print(f"Test set: {X_test.shape}")


# =============================================================================
#  8. SVR 训练函数
# =============================================================================
# 创建SVR训练函数 - 不再需要内部标准化
def train_svr_model(X_train, y_train, X_test, y_test, params=None, do_grid_search=False):
    """训练SVR模型并返回结果，输入已经是标准化后的数据"""
    if params is None:
        params = {
            'kernel': 'rbf',
            'C': 1.0,  # 对标准化数据使用适中的C值
            'gamma': 'auto',  # 对标准化数据适用
            'epsilon': 0.05  # 适中的epsilon值
        }

    # 如果需要网格搜索最佳参数
    if do_grid_search:
        print("Performing grid search for SVR parameters...")
        param_grid = {
            'kernel': ['linear', 'rbf', 'poly'],
            'C': [0.1, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.01, 0.1, 1],
            'epsilon': [0.01, 0.05, 0.1, 0.2]
        }

        # 修复：移除random_state参数
        grid_search = GridSearchCV(
            SVR(),
            param_grid,
            cv=5,
            scoring='neg_root_mean_squared_error',  # 使用RMSE作为评分标准
            verbose=1,
            n_jobs=-1
        )

        # 使用固定随机状态的CV拆分器
        cv_splits = ShuffleSplit(n_splits=5, test_size=0.2, random_state=SEED).split(X_train)

        # 手动创建训练和验证集，确保随机性可控
        best_score = -float('inf')
        best_params = None
        best_model = None

        print("开始网格搜索...")
        for kernel in param_grid['kernel']:
            for C in param_grid['C']:
                for gamma in param_grid['gamma']:
                    for epsilon in param_grid['epsilon']:
                        params_to_test = {
                            'kernel': kernel,
                            'C': C,
                            'gamma': gamma,
                            'epsilon': epsilon
                        }

                        # 使用交叉验证评估当前参数
                        cv_scores = []
                        for train_idx, val_idx in cv_splits:
                            # 分割训练和验证集
                            X_train_cv = X_train.iloc[train_idx] if isinstance(X_train, pd.DataFrame) else X_train[
                                train_idx]
                            y_train_cv = y_train.iloc[train_idx] if isinstance(y_train, pd.Series) else y_train[
                                train_idx]
                            X_val_cv = X_train.iloc[val_idx] if isinstance(X_train, pd.DataFrame) else X_train[val_idx]
                            y_val_cv = y_train.iloc[val_idx] if isinstance(y_train, pd.Series) else y_train[val_idx]

                            # 训练模型
                            model_cv = SVR(**params_to_test)
                            model_cv.fit(X_train_cv, y_train_cv)

                            # 评估性能
                            y_pred_cv = model_cv.predict(X_val_cv)
                            score_cv = r2_score(y_val_cv, y_pred_cv)
                            cv_scores.append(score_cv)

                        # 计算平均分数
                        mean_score = np.mean(cv_scores)

                        # 更新最佳参数
                        if mean_score > best_score:
                            best_score = mean_score
                            best_params = params_to_test
                            print(f"新的最佳参数: {best_params}, R²: {best_score:.4f}")

        print(f"网格搜索完成. 最佳参数: {best_params}, R²: {best_score:.4f}")

        # 使用最佳参数训练最终模型
        model = SVR(**best_params)
        model.fit(X_train, y_train)

        # 保存最佳参数
        pd.DataFrame([best_params]).to_excel(
            os.path.join(save_dir, f"{file_prefix}_best_svr_params.xlsx"),
            index=False
        )
    else:
        model = SVR(**params)
        model.fit(X_train, y_train)

    # 保存模型
    joblib.dump(model, os.path.join(save_dir, f"{file_prefix}_svr_model.pkl"))

    # 输出训练和测试误差
    train_preds = model.predict(X_train)
    train_rmse = sqrt(mean_squared_error(y_train, train_preds))
    train_r2 = r2_score(y_train, train_preds)
    print(f"Training RMSE: {train_rmse:.4f}, R²: {train_r2:.4f}")

    preds = model.predict(X_test)
    rmse = sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    print(f"Test RMSE: {rmse:.4f}, R²: {r2:.4f}")

    return model, preds, rmse, r2


# C: 使用SVR模型训练和评估 - 使用更合适的初始参数
params = {
    'kernel': 'rbf',  # 径向基函数核，适合非线性关系
    'C': 1.0,  # 对标准化数据使用适中的C值
    'gamma': 'auto',  # 对标准化数据使用auto
    'epsilon': 0.05  # 使用更小的epsilon值
}

print("\n=== Training SVR model with all features ===")
# 执行网格搜索以找到最佳参数
model, preds, rmse, r2 = train_svr_model(
    X_train, y_train, X_test, y_test, params, do_grid_search=True
)
print(f"All features - RMSE: {rmse:.4f}, R²: {r2:.4f}")

# =============================================================================
# 【新增部分】: RPT-SOH可视化 - 时序预测趋势图
# =============================================================================
if has_rpt:
    print("\n=== Creating RPT-SOH Prediction Visualization ===")

    # 创建包含RPT信息的测试数据
    test_indices = X_test.index
    test_with_rpt = df_with_rpt.loc[test_indices].copy()

    # 去归一化预测的SOH值
    if scaler_y is not None:
        denorm_preds = denormalize_soh(preds, scaler_y)
        test_with_rpt['Predicted_SOH'] = denorm_preds
    else:
        test_with_rpt['Predicted_SOH'] = preds

    # 按RPT值排序以确保正确的时序显示
    test_with_rpt = test_with_rpt.sort_values('RPT')

    # 绘制SOH随RPT变化的预测趋势图
    try:
        plt.figure(figsize=(12, 6))

        # 绘制真实SOH值
        plt.plot(test_with_rpt['RPT'], test_with_rpt['SOH'],
                 'o-', color=colors['negative'], linewidth=2,
                 label='True Capacity', alpha=0.8)

        # 绘制预测SOH值（已去归一化）
        plt.plot(test_with_rpt['RPT'], test_with_rpt['Predicted_SOH'],
                 'o--', color=colors['positive'], linewidth=2,
                 label='SVR Prediction', alpha=0.8)

        # 添加其他可视化元素
        plt.xlabel('Cycle Number (RPT)', fontsize=14)
        plt.ylabel('State of Health (SOH)', fontsize=14)
        plt.title('Battery Degradation Prediction Performance', fontsize=16)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(fontsize=12)

        # 计算去归一化后的性能指标
        rmse_denorm = sqrt(mean_squared_error(test_with_rpt['SOH'], test_with_rpt['Predicted_SOH']))
        r2_denorm = r2_score(test_with_rpt['SOH'], test_with_rpt['Predicted_SOH'])

        # 添加性能指标文本框
        plt.text(0.02, 0.05, f'RMSE: {rmse_denorm:.4f}\nR²: {r2_denorm:.4f}',
                 transform=plt.gca().transAxes, fontsize=12,
                 bbox=dict(facecolor='white', alpha=0.8))

        # 保存图形
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{file_prefix}_RPT_SOH_prediction.png"), dpi=600)
        plt.close()
    except Exception as e:
        plt.close()
        print(f"Error creating RPT-SOH prediction visualization: {str(e)}")

        # # 尝试创建类似参考图片的缩放细节视图
        # # 获取数据范围
        # max_rpt = test_with_rpt['RPT'].max()
        # min_rpt = test_with_rpt['RPT'].min()
        # last_quarter_threshold = min_rpt + 0.75 * (max_rpt - min_rpt)
        #
        # # 选择后1/4的数据来创建缩放视图
        # zoom_data = test_with_rpt[test_with_rpt['RPT'] >= last_quarter_threshold]
        #
        # if not zoom_data.empty:
        #     plt.figure(figsize=(12, 6))
        #
        #     # 主图 - 全部数据
        #     plt.plot(test_with_rpt['RPT'], test_with_rpt['SOH'],
        #              'o-', color=colors['negative'], linewidth=2,
        #              label='True Capacity', alpha=0.8)
        #     plt.plot(test_with_rpt['RPT'], test_with_rpt['Predicted_SOH'],
        #              'o--', color=colors['positive'], linewidth=2,
        #              label='SVR Prediction', alpha=0.8)
        #
        #     # 添加标签和网格
        #     plt.xlabel('Cycle Number (RPT)', fontsize=14)
        #     plt.ylabel('State of Health (SOH)', fontsize=14)
        #     plt.title('Battery Degradation Prediction with Detail View', fontsize=16)
        #     plt.grid(True, linestyle='--', alpha=0.6)
        #     plt.legend(fontsize=12)
        #
        #     # 创建缩放区域标记
        #     if len(zoom_data) >= 2:
        #         # 计算缩放区域的坐标
        #         x_min = zoom_data['RPT'].min()
        #         x_max = zoom_data['RPT'].max()
        #         y_min = min(zoom_data['SOH'].min(), zoom_data['Predicted_SOH'].min()) - 0.05
        #         y_max = max(zoom_data['SOH'].max(), zoom_data['Predicted_SOH'].max()) + 0.05
        #
        #         # 绘制缩放区域矩形
        #         plt.gca().add_patch(plt.Rectangle((x_min, y_min),
        #                                           x_max - x_min, y_max - y_min,
        #                                           fill=False, edgecolor='black',
        #                                           linestyle='--', linewidth=1.5))
        #
        #         # 创建插入的缩放图
        #         zoom_ax = plt.axes([0.55, 0.2, 0.3, 0.3])  # [left, bottom, width, height]
        #         zoom_ax.plot(zoom_data['RPT'], zoom_data['SOH'],
        #                      'o-', color=colors['negative'], linewidth=2, alpha=0.8)
        #         zoom_ax.plot(zoom_data['RPT'], zoom_data['Predicted_SOH'],
        #                      'o--', color=colors['positive'], linewidth=2, alpha=0.8)
        #         zoom_ax.set_xlim(x_min, x_max)
        #         zoom_ax.set_ylim(y_min, y_max)
        #         zoom_ax.grid(True, linestyle='--', alpha=0.6)
        #         zoom_ax.set_title('Detail View', fontsize=10)
        #
        #     # 保存带缩放区域的图形
        #     plt.tight_layout()
        #     plt.savefig(os.path.join(save_dir, f"{file_prefix}_RPT_SOH_prediction_with_zoom.png"), dpi=600)
        #     plt.close()

    except Exception as e:
        plt.close()
        print(f"Error creating RPT-SOH prediction visualization: {str(e)}")

# =============================================================================
# 【修改部分】: 专门处理同SOH不同SOC特征 - SOC分层建模改进
# =============================================================================
if 'SOC' in X.columns:
    print("\n=== 开始改进的SOC分层建模分析 ===")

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
        soc_mask = df['SOC'] == soc
        if soc_mask.sum() < 10:
            print(f"SOC={soc}%的数据点不足（{soc_mask.sum()}个），跳过建模")
            continue

        # 使用已标准化的特征
        X_soc = X_copy.loc[soc_mask].copy()

        # =============================================================================
        # 【关键修改】: 针对同SOH不同SOC特征的处理
        # =============================================================================
        # 1. 提取并移除SOC相关特征，防止它们与特定SOC的阻抗特征混淆
        X_soc = X_soc.drop([col for col in soc_features if col in X_soc.columns], axis=1)

        # 2. 移除SOC交互特征，这些特征对单一SOC值无意义且会引入混淆
        X_soc = X_soc.drop([col for col in soc_interaction_features if col in X_soc.columns], axis=1)

        # 3. 获取该SOC组的唯一RPT值
        if has_rpt:
            soc_rpts = df_with_rpt.loc[soc_mask, 'RPT'].unique()
            print(f"SOC={soc}%有{len(soc_rpts)}个不同的RPT值")

        # 获取对应的目标变量
        y_soc = y[soc_mask]

        # 分割训练集和测试集
        try:
            # 确保按RPT时序排序后再分割，避免信息泄露
            if has_rpt:
                # 获取带RPT信息的数据
                soc_data_with_rpt = df_with_rpt.loc[soc_mask].sort_values('RPT')
                # 按时间顺序分割
                split_idx = int(len(soc_data_with_rpt) * 0.7)
                train_indices = soc_data_with_rpt.index[:split_idx]
                test_indices = soc_data_with_rpt.index[split_idx:]

                X_train_soc = X_soc.loc[train_indices]
                y_train_soc = y_soc.loc[train_indices]
                X_test_soc = X_soc.loc[test_indices]
                y_test_soc = y_soc.loc[test_indices]

                print(f"按时序分割：训练集{len(X_train_soc)}样本，测试集{len(X_test_soc)}样本")
            else:
                # 随机分割
                X_train_soc, X_test_soc, y_train_soc, y_test_soc = train_test_split(
                    X_soc, y_soc, test_size=0.3, random_state=SEED)

            # 训练模型 - 使用更合适的参数，这些参数可能与全局模型的最佳参数不同
            soc_params = {
                'kernel': 'rbf',
                'C': 1.0,
                'gamma': 'auto',
                'epsilon': 0.05
            }

            model_soc, preds_soc, rmse_soc, r2_soc = train_svr_model(
                X_train_soc, y_train_soc, X_test_soc, y_test_soc, soc_params
            )

            # 存储模型和性能
            soc_models[soc] = model_soc
            soc_performance[soc] = {'RMSE': rmse_soc, 'R²': r2_soc, 'Samples': soc_mask.sum()}

            # =============================================================================
            # 为每个SOC创建RPT-SOH预测可视化
            # =============================================================================
            if has_rpt:
                try:
                    # 为测试数据添加预测结果
                    test_soc_with_rpt = df_with_rpt.loc[test_indices].copy()
                    test_soc_with_rpt['Predicted_SOH'] = preds_soc
                    test_soc_with_rpt = test_soc_with_rpt.sort_values('RPT')

                    # 创建SOC特定的RPT-SOH图
                    plt.figure(figsize=(10, 6))
                    plt.plot(test_soc_with_rpt['RPT'], test_soc_with_rpt['SOH'],
                             'o-', color=colors['negative'], linewidth=2,
                             label='True SOH', alpha=0.8)
                    plt.plot(test_soc_with_rpt['RPT'], test_soc_with_rpt['Predicted_SOH'],
                             'o--', color=colors['positive'], linewidth=2,
                             label='Predicted SOH', alpha=0.8)

                    plt.xlabel('Cycle Number (RPT)', fontsize=14)
                    plt.ylabel('State of Health (SOH)', fontsize=14)
                    plt.title(f'SOH Prediction at SOC={soc}% (RMSE={rmse_soc:.4f}, R²={r2_soc:.4f})', fontsize=14)
                    plt.grid(True, linestyle='--', alpha=0.6)
                    plt.legend(fontsize=12)

                    plt.tight_layout()
                    plt.savefig(os.path.join(save_dir, f"{file_prefix}_SOC{soc}_RPT_SOH_prediction.png"), dpi=600)
                    plt.close()

                except Exception as e:
                    plt.close()
                    print(f"Error creating SOC-specific RPT-SOH plot: {str(e)}")

            # =============================================================================
            #  9. Permutation Importance & 顶部特征
            # =============================================================================
            # 为SVR计算特征重要性（使用permutation importance）
            perm_importance = permutation_importance(
                model_soc,
                X_test_soc,
                y_test_soc,
                n_repeats=10,
                random_state=SEED  # 使用固定种子
            )

            # 创建特征重要性字典
            feature_imp_soc = dict(zip(
                X_soc.columns,
                perm_importance.importances_mean
            ))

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
                plt.title(f'SOH Prediction at SOC={soc}% (RMSE={rmse_soc:.4f}, R²={r2_soc:.4f})', fontsize=14)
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

    # =============================================================================
    # 10. 性能分析 (KernelExplainer)
    # =============================================================================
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
            'R²': [r2],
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

            # R²比较
            bars2 = ax2.bar(performance_df['SOC'].astype(str), performance_df['R²'], color=colors['positive'])
            ax2.set_xlabel('SOC (%)', fontsize=12)
            ax2.set_ylabel('R² (higher is better)', fontsize=12)
            ax2.set_title('Model Performance (R²) Across Different SOC Values', fontsize=14)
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
                sns.heatmap(top_features_heatmap, cmap=default_cmap, annot=True, fmt='.3f', linewidths=.5)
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

        # =============================================================================
        # 改进集成方法预测SOH - 考虑时序性和SOC-SOH关系
        # =============================================================================
        print("\n=== 使用改进的集成方法预测SOH ===")

        # 处理未参与训练的测试集数据
        if has_rpt:
            # 按RPT排序，确保时序正确
            test_with_rpt = df_with_rpt.loc[X_test.index].sort_values('RPT')
            ensemble_results = []

            # 分别对每个测试样本使用对应SOC的模型预测
            for idx, row in test_with_rpt.iterrows():
                soc = row['SOC']

                if soc in soc_models:
                    # 准备特征（排除SOC相关列和交互特征）
                    features = X_test.loc[idx].drop(soc_features + soc_interaction_features, errors='ignore')

                    # 获取此SOC模型使用的特征列表
                    model_features = list(soc_feature_importance[soc].keys())

                    # 确保所有需要的特征都可用
                    missing_features = [f for f in model_features if f not in features.index]

                    if not missing_features:
                        # 选择需要的特征
                        features = features[model_features]

                        # 使用SOC特定模型预测
                        pred = soc_models[soc].predict([features])[0]

                        # 存储结果
                        ensemble_results.append({
                            'RPT': row['RPT'],
                            'SOC': soc,
                            'Actual_SOH': row['SOH'],
                            'Predicted_SOH': pred,
                            'Model': f'SOC_{soc}'
                        })
                    else:
                        print(f"样本 {idx} (SOC={soc}%) 缺少特征: {missing_features}")
                else:
                    print(f"SOC={soc}%没有可用的特定模型")

            # 创建结果DataFrame
            if ensemble_results:
                ensemble_df = pd.DataFrame(ensemble_results)

                # 按RPT排序以保持时序
                ensemble_df = ensemble_df.sort_values('RPT')

                # 计算性能指标
                ensemble_rmse = sqrt(mean_squared_error(ensemble_df['Actual_SOH'], ensemble_df['Predicted_SOH']))
                ensemble_r2 = r2_score(ensemble_df['Actual_SOH'], ensemble_df['Predicted_SOH'])

                print(f"集成模型性能 - RMSE: {ensemble_rmse:.4f}, R²: {ensemble_r2:.4f}")

                # 保存预测结果
                save_table(ensemble_df, "ensemble_predictions")

                # 创建集成模型的RPT-SOH预测可视化
                try:
                    plt.figure(figsize=(12, 6))

                    # 绘制真实SOH值
                    plt.plot(ensemble_df['RPT'], ensemble_df['Actual_SOH'],
                             'o-', color=colors['negative'], linewidth=2,
                             label='True Capacity', alpha=0.8)

                    # 绘制预测SOH值
                    plt.plot(ensemble_df['RPT'], ensemble_df['Predicted_SOH'],
                             'o--', color=colors['positive'], linewidth=2,
                             label='SOC-Specific Model Prediction', alpha=0.8)

                    # 添加性能指标文本框
                    plt.text(0.02, 0.05, f'RMSE: {ensemble_rmse:.4f}\nR²: {ensemble_r2:.4f}',
                             transform=plt.gca().transAxes, fontsize=12,
                             bbox=dict(facecolor='white', alpha=0.8))

                    # 设置标签和标题
                    plt.xlabel('Cycle Number (RPT)', fontsize=14)
                    plt.ylabel('State of Health (SOH)', fontsize=14)
                    plt.title('Battery Degradation Prediction with SOC-Specific Models', fontsize=16)
                    plt.grid(True, linestyle='--', alpha=0.6)
                    plt.legend(fontsize=12)

                    plt.tight_layout()
                    plt.savefig(os.path.join(save_dir, f"{file_prefix}_ensemble_rpt_soh_prediction.png"), dpi=600)
                    plt.close()

                    # 为不同SOC组合创建单独的可视化
                    for soc in ensemble_df['SOC'].unique():
                        soc_data = ensemble_df[ensemble_df['SOC'] == soc]

                        if len(soc_data) >= 3:  # 至少需要3个点才能创建有意义的线图
                            plt.figure(figsize=(10, 6))

                            plt.plot(soc_data['RPT'], soc_data['Actual_SOH'],
                                     'o-', color=colors['negative'], linewidth=2,
                                     label='True SOH', alpha=0.8)
                            plt.plot(soc_data['RPT'], soc_data['Predicted_SOH'],
                                     'o--', color=colors['positive'], linewidth=2,
                                     label='Predicted SOH', alpha=0.8)

                            # 计算SOC特定的性能指标
                            soc_rmse = sqrt(mean_squared_error(soc_data['Actual_SOH'], soc_data['Predicted_SOH']))
                            soc_r2 = r2_score(soc_data['Actual_SOH'], soc_data['Predicted_SOH'])

                            plt.text(0.02, 0.05, f'RMSE: {soc_rmse:.4f}\nR²: {soc_r2:.4f}',
                                     transform=plt.gca().transAxes, fontsize=12,
                                     bbox=dict(facecolor='white', alpha=0.8))

                            plt.xlabel('Cycle Number (RPT)', fontsize=14)
                            plt.ylabel('State of Health (SOH)', fontsize=14)
                            plt.title(f'SOH Prediction for SOC={soc}%', fontsize=14)
                            plt.grid(True, linestyle='--', alpha=0.6)
                            plt.legend(fontsize=12)

                            plt.tight_layout()
                            plt.savefig(os.path.join(save_dir, f"{file_prefix}_ensemble_soc{soc}_prediction.png"),
                                        dpi=600)
                            plt.close()

                except Exception as e:
                    plt.close()
                    print(f"Error creating ensemble RPT-SOH visualization: {str(e)}")

                # 添加集成模型性能到比较表格
                ensemble_row = pd.DataFrame({
                    'SOC': ['Ensemble'],
                    'RMSE': [ensemble_rmse],
                    'R²': [ensemble_r2],
                    'Samples': [len(ensemble_df)]
                })
                performance_df = pd.concat([performance_df, ensemble_row], ignore_index=True)
                save_table(performance_df, "All_models_performance")
            else:
                print("警告：没有可用的集成预测结果")
        else:
            # 原来基于SOC分组的集成方法
            ensemble_preds = []
            ensemble_actual = []

            # 确保X_test和y_test使用相同的索引
            X_test_indexed = X_test.copy()
            y_test_series = pd.Series(y_test, index=X_test.index)

            for soc, X_test_soc_data in X_test_indexed.groupby('SOC'):
                if soc in soc_models and len(X_test_soc_data) > 0:
                    try:
                        # 使用索引获取对应的目标值
                        y_test_soc_data = y_test_series[X_test_soc_data.index]

                        # 准备特征（排除SOC相关列和交互特征）
                        X_test_soc_feat = X_test_soc_data.drop(soc_features + soc_interaction_features, axis=1,
                                                               errors='ignore')

                        # 确保特征集合匹配
                        # 获取模型使用的特征，通过查找模型的特征重要性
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

                print(f"集成模型性能 - RMSE: {ensemble_rmse:.4f}, R²: {ensemble_r2:.4f}")

                # 绘制集成模型的预测vs实际图
                try:
                    plt.figure(figsize=(8, 6))
                    plt.scatter(ensemble_actual, ensemble_preds, color=colors['negative'], alpha=0.7)
                    plt.plot([min(ensemble_actual), max(ensemble_actual)], [min(ensemble_actual), max(ensemble_actual)],
                             'r--')
                    plt.xlabel('Observed SOH', fontsize=12)
                    plt.ylabel('Predicted SOH', fontsize=12)
                    plt.title(f'SOH Prediction - Ensemble Model (RMSE={ensemble_rmse:.4f}, R²={ensemble_r2:.4f})',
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
                    'R²': [ensemble_r2],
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

                # R²比较
                bars2 = ax2.bar(performance_df['SOC'].astype(str), performance_df['R²'], color=colors['positive'])
                ax2.set_xlabel('SOC (%) / Model Type', fontsize=12)
                ax2.set_ylabel('R² (higher is better)', fontsize=12)
                ax2.set_title('Model Performance (R²) Comparison', fontsize=14)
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

# E: 特征重要性分析（对于SVR，使用Permutation Importance）
print("\n=== Computing feature importance for SVR ===")

# 获取SVR模型的特征重要性（通过permutation importance）
result = permutation_importance(
    model,
    X_test,
    y_test,
    n_repeats=10,
    random_state=SEED,  # 使用固定种子
    n_jobs=-1
)

# 创建特征重要性字典
feature_importances = dict(zip(X_test.columns, result.importances_mean))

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
                            if any(s in feat for s in ['SOC', '_x_SOC'])]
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

# F: 训练使用选定特征的模型
# 训练使用permutation importance选择的特征的模型
print("\n=== Training model with top features ===")
X_train_top = X_train[top_features]
X_test_top = X_test[top_features]
model_top, preds_top, rmse_top, r2_top = train_svr_model(X_train_top, y_train, X_test_top, y_test, params)
print(f"Top features model - RMSE: {rmse_top:.4f}, R²: {r2_top:.4f}")

# =============================================================================
# 绘制Top特征模型的RPT-SOH预测图
# =============================================================================
if has_rpt:
    try:
        # 创建包含RPT和预测结果的DataFrame
        test_top_with_rpt = df_with_rpt.loc[X_test.index].copy()
        test_top_with_rpt['Predicted_SOH'] = preds_top
        test_top_with_rpt = test_top_with_rpt.sort_values('RPT')

        # 绘制预测vs实际图
        plt.figure(figsize=(12, 6))
        plt.plot(test_top_with_rpt['RPT'], test_top_with_rpt['SOH'],
                 'o-', color=colors['negative'], linewidth=2,
                 label='True Capacity', alpha=0.8)
        plt.plot(test_top_with_rpt['RPT'], test_top_with_rpt['Predicted_SOH'],
                 'o--', color=colors['positive'], linewidth=2,
                 label='Top Features Model Prediction', alpha=0.8)

        # 添加性能指标文本框
        plt.text(0.02, 0.05, f'RMSE: {rmse_top:.4f}\nR²: {r2_top:.4f}',
                 transform=plt.gca().transAxes, fontsize=12,
                 bbox=dict(facecolor='white', alpha=0.8))

        plt.xlabel('Cycle Number (RPT)', fontsize=14)
        plt.ylabel('State of Health (SOH)', fontsize=14)
        plt.title('Battery Degradation Prediction with Top Features Model', fontsize=16)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(fontsize=12)

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{file_prefix}_top_features_rpt_soh.png"), dpi=600)
        plt.close()
    except Exception as e:
        plt.close()
        print(f"Error creating top features RPT-SOH plot: {str(e)}")

# 创建一个表格存储不同模型的性能
performance_df = pd.DataFrame({
    'Model': ['All Features', 'Top 20%'],
    'RMSE': [rmse, rmse_top],
    'R²': [r2, r2_top]
})

# 如果执行了SOC分层建模，加入集成模型性能
if 'SOC' in X.columns and 'ensemble_rmse' in locals():
    performance_df = pd.concat([
        performance_df,
        pd.DataFrame({
            'Model': ['SOC Ensemble'],
            'RMSE': [ensemble_rmse],
            'R²': [ensemble_r2]
        })
    ], ignore_index=True)

save_table(performance_df, "model_performance")

# G: 特征交互分析
# 对于SVR，我们可以使用SHAP值，但需要使用KernelExplainer
print("\n=== Creating SHAP values analysis for SVR ===")
# 使用KernelExplainer创建SVR的SHAP解释器
try:
    # 选择一个背景数据集用于KernelExplainer（仅选择少量样本以加快计算）
    # 使用固定随机种子进行采样
    np.random.seed(SEED)
    background_data = shap.sample(X_train_top, min(100, len(X_train_top)))


    # 创建一个预测函数
    def f(X):
        return model_top.predict(X)


    # 创建SHAP解释器
    explainer = shap.KernelExplainer(f, background_data)

    # 计算测试集的SHAP值（使用较小的样本量来加快计算）
    sample_size = min(100, len(X_test_top))
    # 使用固定随机种子进行采样
    rng = np.random.RandomState(SEED)
    sample_indices = rng.choice(len(X_test_top), sample_size, replace=False)
    X_test_sample = X_test_top.iloc[sample_indices]

    # 计算SHAP值
    shap_values = explainer.shap_values(X_test_sample)

    # 保存SHAP值
    shap_df = pd.DataFrame(
        shap_values,
        columns=X_test_sample.columns
    )
    save_table(shap_df, "shap_values")

    # 使用紫-绿配色方案的SHAP摘要图
    try:
        # 使用正确的方法修改SHAP颜色
        plt.figure(figsize=(10, 8))
        # 直接使用cmap参数指定颜色映射
        shap.summary_plot(shap_values, X_test_sample, show=False, cmap=default_cmap)
        plt.title("SHAP Summary Plot", fontsize=14, fontname="Arial")
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{file_prefix}_top_shap.png"), dpi=600, bbox_inches='tight')
        plt.close()
    except Exception as e:
        plt.close()
        print(f"Error creating SHAP summary plot: {str(e)}")

    # 绘制SHAP瀑布图 - 修复waterfall图问题
    if len(X_test_sample) > 0:
        try:
            # 使用更简单的方法创建waterfall图
            plt.figure(figsize=(10, 8))
            # 使用不同的方法来显示waterfall图
            expected_value = explainer.expected_value
            sample_index = 0  # 选择第一个样本

            feature_names = X_test_sample.columns.tolist()
            feature_values = X_test_sample.iloc[sample_index].values
            shap_values_sample = shap_values[sample_index]

            # 手动创建瀑布图
            features_with_shap = list(zip(feature_names, shap_values_sample, feature_values))
            sorted_features = sorted(features_with_shap, key=lambda x: abs(x[1]), reverse=True)

            top_features = sorted_features[:10]  # 只显示前10个特征
            feature_names = [x[0] for x in top_features]
            shap_vals = [x[1] for x in top_features]

            # 绘制条形图代替瀑布图
            plt.barh(feature_names, shap_vals,
                     color=[colors['positive'] if x > 0 else colors['negative'] for x in shap_vals])
            plt.axvline(x=0, color='k', linestyle='-', alpha=0.3)
            plt.title("SHAP Feature Importance for Sample", fontsize=14, fontname="Arial")
            plt.xlabel("SHAP Value (Impact on Model Output)", fontsize=12, fontname="Arial")
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"{file_prefix}_top_shap_waterfall_1.png"), dpi=600, bbox_inches='tight')
            plt.close()
        except Exception as e:
            plt.close()
            print(f"Error creating SHAP waterfall plot: {str(e)}")

    # 创建依赖图保存目录
    dependency_dir = os.path.join(save_dir, "dependence_plots")
    if not os.path.exists(dependency_dir):
        os.makedirs(dependency_dir)

    # ==================== 新增的五种SHAP依赖图可视化 ====================
    print("\n=== 创建增强的SHAP依赖图可视化 ===")


    # 1. 自定义的SHAP依赖图函数，确保可靠工作
    def create_custom_dependence_plot(feature, shap_values, X, save_path,
                                      cmap=default_cmap,
                                      interaction_feature=None,
                                      title=None):
        """创建自定义的SHAP依赖图，避免shap库的兼容性问题"""
        try:
            # 转换为numpy数组以确保兼容性
            shap_values_arr = np.array(shap_values)

            # 获取要绘制的特征索引
            feature_idx = list(X.columns).index(feature)
            feature_values = X[feature].values
            feature_shap_values = shap_values_arr[:, feature_idx]

            # 创建图形
            plt.figure(figsize=(10, 7))

            # 如果有交互特征，用颜色表示
            if interaction_feature is not None:
                interaction_idx = list(X.columns).index(interaction_feature)
                interaction_values = X[interaction_feature].values

                # 创建散点图，颜色表示交互特征
                scatter = plt.scatter(
                    feature_values,
                    feature_shap_values,
                    c=interaction_values,
                    cmap=cmap,
                    s=80,
                    alpha=0.8
                )

                # 添加颜色条
                cbar = plt.colorbar(scatter)
                cbar.set_label(f'{interaction_feature} value', rotation=270, labelpad=20)

                # 设置标题
                if title is None:
                    title = f"SHAP Dependence: {feature} (colored by {interaction_feature})"
            else:
                # 创建散点图，颜色表示SHAP值
                scatter = plt.scatter(
                    feature_values,
                    feature_shap_values,
                    c=feature_shap_values,
                    cmap=cmap,
                    s=80,
                    alpha=0.8
                )

                # 添加颜色条
                cbar = plt.colorbar(scatter)
                cbar.set_label('SHAP Value', rotation=270, labelpad=20)

                # 设置标题
                if title is None:
                    title = f"SHAP Dependence: {feature}"

            # 添加趋势线
            from scipy.stats import linregress
            slope, intercept, r_value, p_value, _ = linregress(feature_values, feature_shap_values)
            x_line = np.array([min(feature_values), max(feature_values)])
            y_line = slope * x_line + intercept
            plt.plot(x_line, y_line, 'k--', alpha=0.7)

            # 计算特征重要性（平均绝对SHAP值）
            importance = np.abs(feature_shap_values).mean()

            # 添加重要性信息
            plt.text(0.05, 0.95,
                     f"Importance: {importance:.4f}\nR²: {r_value ** 2:.3f}",
                     transform=plt.gca().transAxes,
                     fontsize=10, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

            # 添加零线
            plt.axhline(y=0, color='gray', linestyle='-', alpha=0.5)

            # 增强图表
            plt.title(title, fontsize=14, fontweight='bold', fontname="Arial")
            plt.xlabel(f"Feature value: {feature}", fontsize=12, fontweight='bold', fontname="Arial")
            plt.ylabel("SHAP value (impact on prediction)", fontsize=12, fontweight='bold', fontname="Arial")
            plt.grid(True, linestyle='--', alpha=0.6)

            # 保存图表
            plt.tight_layout()
            plt.savefig(save_path, dpi=600, bbox_inches='tight')
            plt.close()

            return True
        except Exception as e:
            plt.close()
            print(f"Error creating custom dependence plot for {feature}: {str(e)}")
            import traceback
            traceback.print_exc()
            return False


    # 获取绝对SHAP值的均值，用于特征排序
    mean_abs_shap = np.mean(np.abs(np.array(shap_values)), axis=0)
    feature_importance = dict(zip(X_test_sample.columns, mean_abs_shap))
    sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
    top_features_by_shap = [x[0] for x in sorted_features]

    # 类型1: 为所有特征创建基本依赖图
    print("1. 为所有特征创建基本SHAP依赖图...")
    for feature in X_test_sample.columns:
        save_path = os.path.join(dependency_dir, f"{file_prefix}_dependence_{feature}.png")
        create_custom_dependence_plot(
            feature=feature,
            shap_values=shap_values,
            X=X_test_sample,
            save_path=save_path,
            cmap=default_cmap
        )

    # 类型2: 创建带交互效应的依赖图（顶部特征）
    print("2. 创建带交互效应的SHAP依赖图...")
    top_n = min(5, len(top_features_by_shap))
    for i, feature1 in enumerate(top_features_by_shap[:top_n]):
        for j, feature2 in enumerate(top_features_by_shap[:top_n]):
            if i < j:  # 避免重复
                save_path = os.path.join(dependency_dir, f"{file_prefix}_interaction_{feature1}_{feature2}.png")
                create_custom_dependence_plot(
                    feature=feature1,
                    shap_values=shap_values,
                    X=X_test_sample,
                    save_path=save_path,
                    cmap=default_cmap,
                    interaction_feature=feature2,
                    title=f"Interaction: {feature1} × {feature2}"
                )

    # 类型3: 创建多面板SHAP依赖图
    try:
        print("3. 创建多面板SHAP依赖图...")
        top_n = min(9, len(top_features_by_shap))
        n_cols = 3
        n_rows = (top_n + 2) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
        axes = axes.flatten()

        for i, feature in enumerate(top_features_by_shap[:top_n]):
            ax = axes[i]
            feature_idx = list(X_test_sample.columns).index(feature)

            # 获取该特征的SHAP值和特征值
            feature_values = X_test_sample[feature].values
            feature_shap = np.array(shap_values)[:, feature_idx]

            # 创建散点图
            scatter = ax.scatter(feature_values, feature_shap,
                                 c=feature_shap, cmap=default_cmap,
                                 alpha=0.8, s=80)

            # 添加趋势线
            from scipy.stats import linregress

            slope, intercept, r_value, p_value, _ = linregress(feature_values, feature_shap)
            x_line = np.array([min(feature_values), max(feature_values)])
            y_line = slope * x_line + intercept
            ax.plot(x_line, y_line, 'k--', alpha=0.7)

            # 添加零线
            ax.axhline(y=0, color='gray', linestyle='-', alpha=0.5)

            # 添加网格
            ax.grid(True, linestyle='--', alpha=0.4)

            # 添加标题和统计信息
            ax.set_title(feature, fontsize=12, fontweight='bold', fontname="Arial")
            ax.text(0.05, 0.95, f"R²: {r_value ** 2:.3f}", transform=ax.transAxes,
                    fontsize=9, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.6))

            # 设置标签
            ax.set_xlabel("Feature value", fontsize=9)
            ax.set_ylabel("SHAP value", fontsize=9)

        # 隐藏多余的子图
        for i in range(top_n, len(axes)):
            axes[i].set_visible(False)

        # 添加颜色条
        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        cbar = fig.colorbar(scatter, cax=cbar_ax)
        cbar.set_label('SHAP Value', rotation=270, labelpad=20, fontsize=12)

        # 添加整体标题
        fig.suptitle("SHAP Dependence Plots for Top Features",
                     fontsize=16, fontweight='bold', fontname="Arial", y=0.98)

        plt.tight_layout(rect=[0, 0, 0.9, 0.95])
        plt.savefig(os.path.join(dependency_dir, f"{file_prefix}_multi_panel_dependence.png"),
                    dpi=600, bbox_inches='tight')
        plt.close()
    except Exception as e:
        plt.close()
        print(f"Error creating multi-panel dependence plot: {str(e)}")

    # 类型4: 创建SHAP交互热图
    try:
        print("4. 创建SHAP交互热图...")

        # 计算特征间SHAP值的相关性
        n_top = min(8, len(top_features_by_shap))
        top_features_subset = top_features_by_shap[:n_top]

        # 初始化相关性矩阵
        interaction_matrix = np.zeros((n_top, n_top))

        # 提取SHAP值
        shap_values_array = np.array(shap_values)

        # 计算SHAP值之间的相关性
        for i, feat_i in enumerate(top_features_subset):
            i_idx = list(X_test_sample.columns).index(feat_i)
            for j, feat_j in enumerate(top_features_subset):
                j_idx = list(X_test_sample.columns).index(feat_j)

                if i == j:
                    interaction_matrix[i, j] = 1.0
                else:
                    # 计算SHAP值之间的相关性
                    corr = np.corrcoef(shap_values_array[:, i_idx], shap_values_array[:, j_idx])[0, 1]
                    interaction_matrix[i, j] = np.abs(corr)  # 使用绝对值

        # 创建热图
        plt.figure(figsize=(10, 8))
        mask = np.zeros_like(interaction_matrix)
        mask[np.triu_indices_from(mask, k=1)] = True  # 只显示下三角

        sns.heatmap(interaction_matrix,
                    mask=mask,
                    annot=True,
                    fmt='.3f',
                    cmap=default_cmap,
                    xticklabels=top_features_subset,
                    yticklabels=top_features_subset,
                    linewidths=0.5)

        plt.title("SHAP Interaction Strength Between Features",
                  fontsize=16, fontweight='bold', fontname="Arial")
        plt.tight_layout()
        plt.savefig(os.path.join(dependency_dir, f"{file_prefix}_shap_interaction_heatmap.png"),
                    dpi=600, bbox_inches='tight')
        plt.close()
    except Exception as e:
        plt.close()
        print(f"Error creating SHAP interaction heatmap: {str(e)}")

    # 类型5: SOC特征的特殊分析 (如果存在)
    soc_features = [feat for feat in X_test_sample.columns if 'SOC' in feat]
    if soc_features:
        try:
            print("5. 创建SOC特征的特殊依赖图...")

            # 确定布局
            n_soc = len(soc_features)
            n_cols = min(3, n_soc)
            n_rows = (n_soc + n_cols - 1) // n_cols

            fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
            if n_rows * n_cols == 1:  # 单个图的情况
                axes = np.array([axes])
            axes = axes.flatten()

            for i, feature in enumerate(soc_features):
                if i < len(axes):
                    ax = axes[i]
                    feature_idx = list(X_test_sample.columns).index(feature)

                    # 获取该特征的数据
                    feature_values = X_test_sample[feature].values
                    feature_shap = np.array(shap_values)[:, feature_idx]

                    # 创建带颜色的散点图
                    scatter = ax.scatter(feature_values, feature_shap,
                                         c=feature_shap, cmap='coolwarm',  # 使用特殊的配色
                                         s=100, alpha=0.8)

                    # 尝试添加平滑曲线
                    try:
                        from scipy.interpolate import make_interp_spline

                        # 对数据排序
                        sort_idx = np.argsort(feature_values)
                        x_sorted = feature_values[sort_idx]
                        y_sorted = feature_shap[sort_idx]

                        # 创建平滑曲线
                        if len(x_sorted) > 3:
                            x_smooth = np.linspace(min(x_sorted), max(x_sorted), 100)
                            spl = make_interp_spline(x_sorted, y_sorted, k=min(3, len(x_sorted) - 1))
                            y_smooth = spl(x_smooth)
                            ax.plot(x_smooth, y_smooth, 'r-', linewidth=2)
                    except Exception as inner_e:
                        print(f"无法为 {feature} 创建平滑曲线: {str(inner_e)}")
                        # 使用简单的趋势线作为备选
                        slope, intercept, _, _, _ = linregress(feature_values, feature_shap)
                        x_line = np.array([min(feature_values), max(feature_values)])
                        y_line = slope * x_line + intercept
                        ax.plot(x_line, y_line, 'r--', linewidth=2)

                    # 计算特征重要性
                    importance = np.abs(feature_shap).mean()

                    # 设置标题和标签
                    ax.set_title(f"{feature}\nImportance: {importance:.4f}",
                                 fontsize=12, fontweight='bold', fontname="Arial")
                    ax.set_xlabel("Feature value", fontsize=10)
                    ax.set_ylabel("SHAP value", fontsize=10)

                    # 添加零线和网格
                    ax.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
                    ax.grid(True, linestyle='--', alpha=0.4)

            # 隐藏多余的子图
            for i in range(n_soc, len(axes)):
                axes[i].set_visible(False)

            # 添加颜色条和标题
            cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
            cbar = fig.colorbar(scatter, cax=cbar_ax)
            cbar.set_label('SHAP Value', rotation=270, labelpad=20, fontsize=12)

            fig.suptitle("SHAP Dependence Analysis for SOC Features",
                         fontsize=16, fontweight='bold', fontname="Arial", y=0.98)

            plt.tight_layout(rect=[0, 0, 0.9, 0.95])
            plt.savefig(os.path.join(dependency_dir, f"{file_prefix}_soc_features_special_analysis.png"),
                        dpi=600, bbox_inches='tight')
            plt.close()
        except Exception as e:
            plt.close()
            print(f"Error creating SOC features special analysis: {str(e)}")

except Exception as e:
    print(f"Error in SHAP analysis: {str(e)}")
    print("Skipping SHAP analysis for SVR due to error.")

# 特征交互分析通过相关性矩阵
print("\n=== 开始特征交互分析 ===")
# 直接从X_test_top获取列名
if isinstance(X_test_top, pd.DataFrame) and len(X_test_top.columns) >= 2:
    # 使用X_test_top中实际存在的列
    available_features = X_test_top.columns.tolist()

    # 如果已经计算了特征重要性，则按重要性排序
    if 'feature_importances' in locals() and isinstance(feature_importances, dict):
        # 按重要性排序可用特征
        sorted_avail_features = sorted(
            [(feat, feature_importances.get(feat, 0)) for feat in available_features],
            key=lambda x: x[1],
            reverse=True
        )
        # 提取特征名
        top_feature_names = [feat[0] for feat in sorted_avail_features[:5]]
    else:
        # 如果没有特征重要性，就选择前5个特征
        top_feature_names = available_features[:5]

    print(f"使用以下{len(top_feature_names)}个特征进行交互分析:")
    for i, feat in enumerate(top_feature_names):
        print(f"{i + 1}. {feat}")

    # 初始化特征对的交互强度矩阵
    interaction_values = np.zeros((len(top_feature_names), len(top_feature_names)))

    # 选择样本用于计算交互 - 使用固定随机种子
    sample_size = min(50, len(X_test_top))
    rng = np.random.RandomState(SEED)  # 使用固定种子
    sample_indices = rng.choice(len(X_test_top), sample_size, replace=False)
    X_sample = X_test_top.iloc[sample_indices]

    # 计算相关性矩阵
    print("计算特征对相关性...")
    for i, feat1 in enumerate(top_feature_names):
        for j, feat2 in enumerate(top_feature_names):
            if i < j:  # 仅计算上三角矩阵
                try:
                    interaction_strength = np.abs(X_sample[feat1].corr(X_sample[feat2]))
                    # 存储交互强度
                    interaction_values[i, j] = interaction_strength
                    interaction_values[j, i] = interaction_strength  # 对称
                except Exception as e:
                    print(f"无法计算特征 {feat1} 和 {feat2} 的相关性: {str(e)}")
                    interaction_values[i, j] = 0
                    interaction_values[j, i] = 0

    # 保存特征交互强度矩阵
    interaction_df = pd.DataFrame(
        interaction_values,
        index=top_feature_names,
        columns=top_feature_names
    )
    save_table(interaction_df, "feature_interaction_matrix")

    # 绘制交互热图
    try:
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(interaction_values, annot=True, fmt=".3f",
                    xticklabels=top_feature_names, yticklabels=top_feature_names,
                    cmap=default_cmap, ax=ax)  # 使用紫-绿色映射
        ax.set_title("Feature Correlation Strength", fontsize=14, fontname="Arial")
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{file_prefix}_feature_interaction_heatmap.png"), dpi=600,
                    bbox_inches='tight')
        plt.close()
    except Exception as e:
        plt.close()
        print(f"创建特征交互热图时出错: {str(e)}")

    # 创建特征对交互贡献的可视化
    interaction_data = []
    for i, feat1 in enumerate(top_feature_names):
        for j, feat2 in enumerate(top_feature_names):
            if i < j:  # 避免重复
                interaction_data.append({
                    'Feature Pair': f"{feat1} x {feat2}",
                    'Interaction Strength': interaction_values[i, j]
                })

    if interaction_data:  # 确保有数据
        interaction_df = pd.DataFrame(interaction_data).sort_values('Interaction Strength', ascending=False)
        # 保存特征对交互强度
        save_table(interaction_df, "feature_pair_interaction")

        try:
            fig, ax = plt.subplots(figsize=(12, 6))
            sns.barplot(x='Interaction Strength', y='Feature Pair', data=interaction_df, ax=ax, palette=default_cmap)
            ax.set_title('Feature Pair Correlation Strength', fontsize=14, fontname="Arial")
            ax.set_xlabel('Correlation Strength', fontsize=12, fontname="Arial")
            ax.set_ylabel('Feature Pair', fontsize=12, fontname="Arial")
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"{file_prefix}_feature_pair_interaction.png"), dpi=600,
                        bbox_inches='tight')
            plt.close()
        except Exception as e:
            plt.close()
            print(f"创建特征对交互图时出错: {str(e)}")
    else:
        print("警告: 没有有效的特征对交互数据可用于可视化")
else:
    print("警告: X_test_top不是DataFrame或没有足够的特征，无法进行特征交互分析")

# H: 模型性能比较与可视化
# 更新性能数据框以包含可能的SOC集成模型
performance = {
    'Model': ['All Features', 'Top 20%'],
    'RMSE': [rmse, rmse_top],
    'R²': [r2, r2_top]
}

# 如果有SOC集成模型，添加它
if 'ensemble_rmse' in locals() and 'ensemble_r2' in locals():
    performance['Model'].append('SOC Ensemble')
    performance['RMSE'].append(ensemble_rmse)
    performance['R²'].append(ensemble_r2)

df_perf = pd.DataFrame(performance)

try:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    # RMSE比较
    colors_palette = [colors['negative'], colors['positive']]
    if len(df_perf) > 2:
        colors_palette.append(colors['neutral'])

    sns.barplot(x='Model', y='RMSE', data=df_perf,
                hue='Model',  # 将x变量同时作为hue
                legend=False,  # 不显示图例（因为它会重复x轴标签）
                palette=colors_palette, ax=ax1)
    ax1.set_title('RMSE Comparison', fontsize=12, fontname="Arial")
    ax1.set_ylabel('RMSE (lower is better)', fontsize=10, fontname="Arial")
    ax1.tick_params(axis='x', rotation=45, labelsize=9)

    # R²比较
    sns.barplot(x='Model', y='R²', data=df_perf,
                hue='Model',  # 将x变量同时作为hue
                legend=False,  # 不显示图例（因为它会重复x轴标签）
                palette=colors_palette, ax=ax2)
    ax2.set_title('R² Comparison', fontsize=12, fontname="Arial")
    ax2.set_ylabel('R² (higher is better)', fontsize=10, fontname="Arial")
    ax2.tick_params(axis='x', rotation=45, labelsize=9)

    save_figure(fig, "model_performance_comparison")
except Exception as e:
    plt.close()
    print(f"Error creating model performance comparison: {str(e)}")

# 单独绘制每个模型的SOH预测效果图并保存表格
# 1. 全部特征
try:
    fig, ax = plt.subplots(figsize=(8, 6))

    # 去归一化预测值和实际值
    if scaler_y is not None:
        y_test_denorm = denormalize_soh(y_test, scaler_y)
        preds_denorm = denormalize_soh(preds, scaler_y)
    else:
        y_test_denorm = y_test
        preds_denorm = preds

    # 绘制散点图 - 使用去归一化的值
    sns.scatterplot(x=y_test_denorm, y=preds_denorm, color=colors['negative'], alpha=0.6, edgecolor=None,
                    label='Observed vs Predicted', ax=ax)

    # 添加回归线 - 使用去归一化的值
    sns.regplot(x=y_test_denorm, y=preds_denorm, scatter=False, color=colors['positive'],
                label='regression line', ax=ax)

    # 添加理想参考线(y=x) - 使用去归一化的值
    max_val = max(max(y_test_denorm), max(preds_denorm))
    min_val = min(min(y_test_denorm), min(preds_denorm))
    ax.plot([min_val, max_val], [min_val, max_val], color=colors['neutral'], linestyle='--',
            label='ideal reference line (y=x)')

    # 计算去归一化后的性能指标
    rmse_denorm = sqrt(mean_squared_error(y_test_denorm, preds_denorm))
    r2_denorm = r2_score(y_test_denorm, preds_denorm)

    ax.set_title('Observed vs Predicted SOH Values (All Features)', fontsize=12, fontname="Arial")
    ax.set_xlabel('Observed SOH values', fontsize=10, fontname="Arial")
    ax.set_ylabel('Predicted SOH values', fontsize=10, fontname="Arial")
    ax.text(0.05, 0.95, f'RMSE: {rmse_denorm:.4f}\nR²: {r2_denorm:.4f}', transform=ax.transAxes,
            verticalalignment='top', fontsize=10, fontname="Arial",
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
    ax.legend(prop={'family': 'Arial'})
    save_figure(fig, "all_observed_vs_predicted_soh")
except Exception as e:
    plt.close()
    print(f"Error creating all features prediction plot: {str(e)}")

# 保存预测结果 - 包含去归一化的值
pred_df_all = pd.DataFrame({
    'Observed_SOH_Normalized': y_test,
    'Predicted_SOH_Normalized': preds,
    'Observed_SOH': y_test_denorm,
    'Predicted_SOH': preds_denorm,
    'Error_SOH': y_test_denorm - preds_denorm
})
save_table(pred_df_all, "all_features_predictions")

# 2. Top特征
try:
    fig, ax = plt.subplots(figsize=(8, 6))

    # 去归一化预测值和实际值
    if scaler_y is not None:
        y_test_denorm = denormalize_soh(y_test, scaler_y)
        preds_top_denorm = denormalize_soh(preds_top, scaler_y)
    else:
        y_test_denorm = y_test
        preds_top_denorm = preds_top

    # 绘制散点图 - 使用去归一化的值
    sns.scatterplot(x=y_test_denorm, y=preds_top_denorm, color=colors['negative'], alpha=0.6, edgecolor=None,
                    label='Observed vs Predicted', ax=ax)

    # 添加回归线 - 使用去归一化的值
    sns.regplot(x=y_test_denorm, y=preds_top_denorm, scatter=False, color=colors['positive'],
                label='regression line', ax=ax)

    # 添加理想参考线(y=x) - 使用去归一化的值
    max_val = max(max(y_test_denorm), max(preds_top_denorm))
    min_val = min(min(y_test_denorm), min(preds_top_denorm))
    ax.plot([min_val, max_val], [min_val, max_val], color=colors['neutral'], linestyle='--',
            label='ideal reference line (y=x)')

    # 计算去归一化后的性能指标
    rmse_denorm = sqrt(mean_squared_error(y_test_denorm, preds_top_denorm))
    r2_denorm = r2_score(y_test_denorm, preds_top_denorm)

    ax.set_title('Observed vs Predicted SOH Values (Top Features)', fontsize=12, fontname="Arial")
    ax.set_xlabel('Observed SOH values', fontsize=10, fontname="Arial")
    ax.set_ylabel('Predicted SOH values', fontsize=10, fontname="Arial")
    ax.text(0.05, 0.95, f'RMSE: {rmse_denorm:.4f}\nR²: {r2_denorm:.4f}', transform=ax.transAxes,
            verticalalignment='top', fontsize=10, fontname="Arial",
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
    ax.legend(prop={'family': 'Arial'})
    save_figure(fig, "top_observed_vs_predicted_soh")
except Exception as e:
    plt.close()
    print(f"Error creating top features prediction plot: {str(e)}")

# 保存预测结果 - 包含去归一化的值
pred_df_top = pd.DataFrame({
    'Observed_SOH_Normalized': y_test,
    'Predicted_SOH_Normalized': preds_top,
    'Observed_SOH': y_test_denorm,
    'Predicted_SOH': preds_top_denorm,
    'Error_SOH': y_test_denorm - preds_top_denorm
})
save_table(pred_df_top, "top_features_predictions")

# I: SVR核参数分析
print("\n=== 核参数影响分析 ===")

# 准备要测试的参数组合
kernels = ['linear', 'rbf', 'poly']
C_values = [0.1, 1, 10, 100]
gamma_values = ['scale', 'auto', 0.01, 0.1, 1]

# 选择一个小的数据集以加快实验 - 使用固定随机种子
sample_size = min(200, len(X_train))
rng = np.random.RandomState(SEED)  # 使用固定种子
indices = rng.choice(len(X_train), sample_size, replace=False)
X_sample = safe_index(X_train, indices)
y_sample = safe_index(y_train, indices)

# 准备存储结果的数据框
kernel_results = []

# 对每种核函数进行测试
for kernel in kernels:
    print(f"Testing kernel: {kernel}")
    # 对C值进行测试
    for C in C_values:
        # 对gamma值进行测试（仅对RBF和poly核有效）
        gamma_to_test = gamma_values if kernel in ['rbf', 'poly'] else ['scale']  # 对线性核gamma无效，但需要一个值

        for gamma in gamma_to_test:
            try:
                # 创建参数字典
                params_test = {
                    'kernel': kernel,
                    'C': C,
                    'gamma': gamma,
                    'epsilon': 0.05  # 固定epsilon值以简化实验
                }

                # 使用交叉验证评估模型
                cv_splitter = ShuffleSplit(n_splits=3, test_size=0.3, random_state=SEED)  # 使用固定种子
                cv_scores = []

                for train_idx, test_idx in cv_splitter.split(X_sample):
                    X_train_cv = safe_index(X_sample, train_idx)
                    y_train_cv = safe_index(y_sample, train_idx)
                    X_test_cv = safe_index(X_sample, test_idx)
                    y_test_cv = safe_index(y_sample, test_idx)

                    # 训练和评估模型
                    model_cv = SVR(**params_test)
                    model_cv.fit(X_train_cv, y_train_cv)

                    # 预测
                    y_pred_cv = model_cv.predict(X_test_cv)

                    # 计算性能指标
                    rmse_cv = sqrt(mean_squared_error(y_test_cv, y_pred_cv))
                    r2_cv = r2_score(y_test_cv, y_pred_cv)

                    cv_scores.append((rmse_cv, r2_cv))

                # 计算平均性能
                avg_rmse = np.mean([score[0] for score in cv_scores])
                avg_r2 = np.mean([score[1] for score in cv_scores])

                # 存储结果
                kernel_results.append({
                    'Kernel': kernel,
                    'C': C,
                    'Gamma': str(gamma),
                    'RMSE': avg_rmse,
                    'R²': avg_r2
                })

            except Exception as e:
                print(f"Error with kernel={kernel}, C={C}, gamma={gamma}: {str(e)}")

# 将结果转换为DataFrame并保存
kernel_df = pd.DataFrame(kernel_results)
save_table(kernel_df, "kernel_parameter_analysis")

# 绘制核函数比较图 - 修复LinearSegmentedColormap错误
try:
    best_configs = kernel_df.loc[kernel_df.groupby('Kernel')['RMSE'].idxmin()]
    best_configs = best_configs.sort_values('RMSE')

    # 绘制最佳配置的性能比较
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # 创建单独的颜色列表而不是使用cmap对象
    bar_colors = [colors['negative'], colors['positive'], colors['highlight']][:len(best_configs)]

    # RMSE比较 - 使用颜色列表而不是cmap
    bars1 = ax1.bar(range(len(best_configs)), best_configs['RMSE'], color=bar_colors)
    ax1.set_xticks(range(len(best_configs)))
    ax1.set_xticklabels(best_configs['Kernel'], fontsize=10, fontname="Arial")
    ax1.set_title('Best RMSE by Kernel Type', fontsize=12, fontname="Arial")
    ax1.set_ylabel('RMSE (lower is better)', fontsize=10, fontname="Arial")

    for i, row in enumerate(best_configs.itertuples()):
        ax1.text(i, row.RMSE + 0.01, f"C={row.C}, g={row.Gamma}",
                 ha='center', va='bottom', fontsize=9, rotation=0, fontname="Arial")

    # R2比较 - 使用相同的颜色列表
    bars2 = ax2.bar(range(len(best_configs)), best_configs['R²'], color=bar_colors)
    ax2.set_xticks(range(len(best_configs)))
    ax2.set_xticklabels(best_configs['Kernel'], fontsize=10, fontname="Arial")
    ax2.set_title('Best R² by Kernel Type', fontsize=12, fontname="Arial")
    ax2.set_ylabel('R² (higher is better)', fontsize=10, fontname="Arial")

    # 修复: 使用DataFrame索引而不是namedtuple
    for i, (idx, row) in enumerate(best_configs.iterrows()):
        # 直接使用DataFrame的行访问方式
        r2_val = row['R²']  # 使用字典式访问
        ax2.text(i, max(0.05, r2_val - 0.05), f"C={row['C']}, g={row['Gamma']}",
                 ha='center', va='bottom', fontsize=9, rotation=0, fontname="Arial")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{file_prefix}_kernel_comparison.png"), dpi=600, bbox_inches='tight')
    plt.close()
except Exception as e:
    plt.close()
    print(f"Error creating kernel comparison plot: {str(e)}")
    import traceback

    traceback.print_exc()  # 打印详细错误信息

# 对于RBF核，分析C和gamma的交互影响
if 'rbf' in kernels:
    try:
        rbf_results = kernel_df[kernel_df['Kernel'] == 'rbf']

        # 创建C和gamma的交叉表
        rbf_pivot_rmse = rbf_results.pivot_table(
            values='RMSE',
            index='C',
            columns='Gamma',
            aggfunc='mean'
        )

        rbf_pivot_r2 = rbf_results.pivot_table(
            values='R²',
            index='C',
            columns='Gamma',
            aggfunc='mean'
        )

        # 绘制热图
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # RMSE热图 - 反向PRGn映射(值越低越好)
        sns.heatmap(rbf_pivot_rmse, annot=True, fmt='.3f', cmap=default_cmap_r, ax=ax1)
        ax1.set_title('RMSE for Different C and Gamma Values (RBF Kernel)', fontsize=12, fontname="Arial")
        ax1.set_xlabel('Gamma', fontsize=10, fontname="Arial")
        ax1.set_ylabel('C', fontsize=10, fontname="Arial")

        # R2热图 - 正向PRGn映射(值越高越好)
        sns.heatmap(rbf_pivot_r2, annot=True, fmt='.3f', cmap=default_cmap, ax=ax2)
        ax2.set_title('R² for Different C and Gamma Values (RBF Kernel)', fontsize=12, fontname="Arial")
        ax2.set_xlabel('Gamma', fontsize=10, fontname="Arial")
        ax2.set_ylabel('C', fontsize=10, fontname="Arial")

        save_figure(fig, "rbf_parameter_heatmap")
    except Exception as e:
        plt.close()
        print(f"Error creating RBF parameter heatmap: {str(e)}")

# J: 敏感度分析 - epsilon参数 - 全面修复版本
print("\n=== epsilon 参数敏感度分析 ===")

# 准备要测试的epsilon值
epsilon_values = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]

# 使用最佳核和参数组合，确保gamma参数正确处理
if 'best_configs' in locals() and len(best_configs) > 0:
    best_kernel_row = best_configs.iloc[0]
    best_kernel = best_kernel_row['Kernel']
    best_C = best_kernel_row['C']

    # 安全获取gamma值
    if 'Gamma' in best_configs.columns:
        best_gamma = best_kernel_row['Gamma']
        # 确保gamma值是合法的
        if isinstance(best_gamma, str) and best_gamma not in ['auto', 'scale']:
            print(f"警告: 无效的gamma字符串值 '{best_gamma}'，使用'auto'代替")
            best_gamma = 'auto'
    else:
        best_gamma = 'auto'  # 默认值
else:
    # 默认值
    best_kernel = 'rbf'
    best_C = 1
    best_gamma = 'auto'

print(f"使用以下参数进行epsilon敏感度分析: kernel={best_kernel}, C={best_C}, gamma={best_gamma}")

# 准备存储结果的数据框
epsilon_results = []

# 重新创建一个小样本用于分析 - 确保使用DataFrame - 使用固定随机种子
try:
    # 创建用于敏感度分析的新样本
    sample_size = min(200, len(X_train))
    rng = np.random.RandomState(SEED)  # 使用固定种子
    indices = rng.choice(len(X_train), sample_size, replace=False)

    # 确保X_train是DataFrame
    if isinstance(X_train, pd.DataFrame):
        X_sample = X_train.iloc[indices].copy()
        if isinstance(y_train, pd.Series):
            y_sample = y_train.iloc[indices].copy()
        else:
            y_sample = pd.Series(y_train[indices], index=X_sample.index)
    else:
        # 如果X_train是numpy数组，转换为DataFrame
        X_sample = pd.DataFrame(X_train[indices],
                                columns=[f'feature_{i}' for i in range(X_train.shape[1])])
        y_sample = pd.Series(y_train[indices], index=X_sample.index)

    print(f"创建了样本数据集: X_sample.shape={X_sample.shape}, y_sample.shape={y_sample.shape}")
except Exception as e:
    print(f"创建样本数据集时出错: {e}")
    # 创建一个简单的随机数据集作为后备 - 使用固定种子
    rng = np.random.RandomState(SEED)
    X_sample = pd.DataFrame(rng.randn(100, 5), columns=[f'feature_{i}' for i in range(5)])
    y_sample = pd.Series(rng.randn(100), index=X_sample.index)
    print("使用随机生成的后备数据集")

# 对每个epsilon值进行测试
for epsilon in epsilon_values:
    try:
        # 创建参数字典
        params_test = {
            'kernel': best_kernel,
            'C': best_C,
            'gamma': best_gamma,
            'epsilon': epsilon
        }

        # 使用交叉验证评估模型
        cv_splitter = ShuffleSplit(n_splits=3, test_size=0.3, random_state=SEED)  # 使用固定种子
        cv_scores = []

        for train_idx, test_idx in cv_splitter.split(X_sample):
            try:
                # 确保使用正确的DataFrame索引方法
                X_train_cv = X_sample.iloc[train_idx]
                y_train_cv = y_sample.iloc[train_idx]
                X_test_cv = X_sample.iloc[test_idx]
                y_test_cv = y_sample.iloc[test_idx]

                # 验证数据维度
                print(f"CV数据: X_train_cv.shape={X_train_cv.shape}, y_train_cv.shape={y_train_cv.shape}")

                # 训练和评估模型
                model_cv = SVR(**params_test)
                model_cv.fit(X_train_cv, y_train_cv)

                # 预测
                y_pred_cv = model_cv.predict(X_test_cv)

                # 计算性能指标
                rmse_cv = sqrt(mean_squared_error(y_test_cv, y_pred_cv))
                r2_cv = r2_score(y_test_cv, y_pred_cv)

                # 计算支持向量数量（模型复杂度指标）
                n_support_vectors = len(model_cv.support_)

                cv_scores.append((rmse_cv, r2_cv, n_support_vectors))
            except Exception as e:
                print(f"CV迭代时出错: {e}")
                continue

        # 确保有分数可用
        if cv_scores:
            # 计算平均性能
            avg_rmse = np.mean([score[0] for score in cv_scores])
            avg_r2 = np.mean([score[1] for score in cv_scores])
            avg_n_sv = np.mean([score[2] for score in cv_scores])
            sv_ratio = avg_n_sv / len(X_train_cv)

            # 存储结果
            epsilon_results.append({
                'Epsilon': epsilon,
                'RMSE': avg_rmse,
                'R²': avg_r2,
                'Avg_Support_Vectors': avg_n_sv,
                'Support_Vector_Ratio': sv_ratio
            })
            print(f"Epsilon={epsilon}: RMSE={avg_rmse:.4f}, R²={avg_r2:.4f}, SV比例={sv_ratio:.2f}")
        else:
            print(f"警告: Epsilon={epsilon}没有可用的CV分数")

    except Exception as e:
        print(f"处理epsilon={epsilon}时出错: {str(e)}")

# 将结果转换为DataFrame并保存
if epsilon_results:
    epsilon_df = pd.DataFrame(epsilon_results)
    save_table(epsilon_df, "epsilon_sensitivity_analysis")

    # 绘制epsilon敏感度分析图
    try:
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))

        # RMSE vs epsilon
        sns.lineplot(x='Epsilon', y='RMSE', data=epsilon_df, marker='o', ax=ax1, color=colors['negative'])
        ax1.set_title('Epsilon vs RMSE', fontsize=12, fontname="Arial")
        ax1.set_xlabel('Epsilon Value', fontsize=10, fontname="Arial")
        ax1.set_ylabel('RMSE (lower is better)', fontsize=10, fontname="Arial")
        ax1.grid(True, linestyle='--', alpha=0.5)

        # R2 vs epsilon
        sns.lineplot(x='Epsilon', y='R²', data=epsilon_df, marker='o', ax=ax2, color=colors['positive'])
        ax2.set_title('Epsilon vs R²', fontsize=12, fontname="Arial")
        ax2.set_xlabel('Epsilon Value', fontsize=10, fontname="Arial")
        ax2.set_ylabel('R² (higher is better)', fontsize=10, fontname="Arial")
        ax2.grid(True, linestyle='--', alpha=0.5)

        # Support vector count vs epsilon
        sns.lineplot(x='Epsilon', y='Support_Vector_Ratio', data=epsilon_df, marker='o', ax=ax3,
                     color=colors['neutral'])
        ax3.set_title('Epsilon vs Support Vector Ratio', fontsize=12, fontname="Arial")
        ax3.set_xlabel('Epsilon Value', fontsize=10, fontname="Arial")
        ax3.set_ylabel('Support Vector Ratio', fontsize=10, fontname="Arial")
        ax3.grid(True, linestyle='--', alpha=0.5)

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{file_prefix}_epsilon_sensitivity_analysis.png"), dpi=600,
                    bbox_inches='tight')
        plt.close()
    except Exception as e:
        plt.close()
        print(f"创建epsilon敏感度分析图时出错: {str(e)}")
else:
    print("警告: 没有epsilon分析结果可用于图表创建")

print("\nAll analyses and visualizations completed!")