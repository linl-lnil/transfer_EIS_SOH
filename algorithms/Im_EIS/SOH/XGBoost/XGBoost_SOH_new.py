import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import random
from sklearn.model_selection import train_test_split, ShuffleSplit
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb
from sklearn.inspection import permutation_importance
from matplotlib_venn import venn2
from math import sqrt
import matplotlib as mpl
from statsmodels.nonparametric.smoothers_lowess import lowess
from scipy import stats
from pygam import LinearGAM, s
import matplotlib.gridspec as gridspec

# 环境设置
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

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
file_path = r'C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\511_EIS_state_V_25C01\511_EIS_state_V_25C01_EIS_DRT_correlation_re.xlsx'
df = pd.read_excel(file_path, sheet_name='Sheet1')

# 设置文件名前缀用于保存图片和表格
file_prefix = "511_V_25C01"

# Step 2: Check data types and handle non-numeric columns
print("\nData types before cleaning:")
print(df.dtypes)

# Check for 'Filename' column or any other object columns
object_columns = df.select_dtypes(include=['object']).columns.tolist()
print(f"\nObject columns found: {object_columns}")

# Remove 'Filename' column and any other non-numeric columns
if 'Filename' in df.columns:
    print("Removing 'Filename' column as it's a non-numeric object type")
    df = df.drop('Filename', axis=1)

# If there are other object columns, handle them appropriately
for col in object_columns:
    if col != 'Filename' and col in df.columns:
        print(f"Handling object column: {col}")
        # Option 1: Drop the column
        df = df.drop(col, axis=1)
        # Option 2 (alternative): Convert to numeric if appropriate
        # df[col] = pd.to_numeric(df[col], errors='coerce')
        # df = df.dropna(subset=[col])  # Drop rows with NaN if conversion failed

print("\nData types after cleaning:")
print(df.dtypes)

# Step 3: Handle Missing Values
print("\nMissing values:")
print(df.isnull().sum())

# Step 4: Prepare Features and Target
target = 'SOH'  # 目标变量

# 移除RPT列，不再考虑为特征
if 'RPT' in df.columns:
    df = df.drop('RPT', axis=1)

# Convert all remaining columns to numeric to avoid any type issues
for col in df.columns:
    if col != target:  # Keep target column as is
        df[col] = pd.to_numeric(df[col], errors='coerce')

# # Drop rows with NaN values
# df = df.dropna()

X = df.drop(target, axis=1)
y = df[target]

# Step 5: Train-Test Split - 使用固定随机种子
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=SEED)

# 创建保存目录
save_dir = r"C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\511_EIS_state_V_25C01\SOH_XGBoostShap\newtest1"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# 定义颜色方案
colors = {
    'positive': '#D12B41',  # 红色，用于正向影响
    'negative': '#3361E1',  # 蓝色，用于负向影响
    'neutral': '#047E59',  # 绿色，用于中性/基准线
    'highlight': '#F7A614'  # 橙色，用于突出显示
}

# 创建训练和预测模型的函数 - 增加随机种子和确定性设置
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
            'lambda': 1,
            'seed': SEED,  # 添加随机种子
            'random_state': SEED,  # 添加随机状态
            'nthread': 1  # 设置单线程以确保结果一致性
        }
    else:
        # 确保参数中包含随机种子
        params.update({
            'seed': SEED,
            'random_state': SEED,
            'nthread': 1
        })

    # Ensure feature consistency between train and test
    common_features = list(set(X_train.columns) & set(X_test.columns))
    print(f"Using {len(common_features)} common features for model training")

    # Use only common features
    X_train_common = X_train[common_features]
    X_test_common = X_test[common_features]

    # Print first few feature names to check
    print("First 6 feature names:", common_features[:6])

    # Convert to DMatrix
    dtrain = xgb.DMatrix(X_train_common, label=y_train)
    dtest = xgb.DMatrix(X_test_common, label=y_test)

    watchlist = [(dtrain, 'train'), (dtest, 'test')]
    model = xgb.train(
        params,
        dtrain,
        num_rounds,
        evals=watchlist,
        early_stopping_rounds=50,
        verbose_eval=50
    )

    # Save the feature names used for training
    model.feature_names = common_features

    preds = model.predict(dtest)
    rmse = sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    return model, preds, rmse, r2, common_features


# 改进的绘图及保存函数
def save_figure(fig, filename, tight=True, dpi=600):
    fig_path_base = os.path.join(save_dir, f"{file_prefix}_{filename}")
    if tight:
        plt.tight_layout()
    # fig_peise.savefig(fig_path_base + ".tif", dpi=dpi, bbox_inches='tight')
    fig.savefig(fig_path_base + ".png", dpi=dpi, bbox_inches='tight')
    print(f"Figure saved to: {fig_path_base}.png")
    plt.close(fig)


# 保存表格数据的函数
def save_table(df, filename):
    table_path = os.path.join(save_dir, f"{file_prefix}_{filename}.xlsx")
    df.to_excel(table_path, index=True)
    print(f"Table saved to: {table_path}")

# 绘制LOESS平滑趋势线及置信区间
def plot_lowess_ci(x, y, ax, frac=0.6, confidence=0.95, color='red', label='Trendline'):
    """
    绘制LOESS平滑趋势线及置信区间 - 简化多项式表达式输出

    参数:
    x: x轴数据
    y: y轴数据
    ax: matplotlib轴对象
    frac: LOESS平滑参数，控制拟合的窗口大小
    confidence: 置信区间，例如0.95表示95%置信区间
    color: 趋势线颜色
    label: 趋势线标签
    """
    # Handle empty data
    if len(x) < 3:
        print("Not enough data points for LOESS smoothing")
        return 0, "y = 0"

    # 将数据排序
    sorted_indices = np.argsort(x)
    sorted_x = np.array(x)[sorted_indices]
    sorted_y = np.array(y)[sorted_indices]

    # 应用LOESS平滑
    lowess_result = lowess(sorted_y, sorted_x, frac=frac, it=3, return_sorted=False)

    # 计算置信区间
    residuals = sorted_y - lowess_result
    std_resid = np.std(residuals)

    # 使用t分布计算置信区间
    t_value = stats.t.ppf((1 + confidence) / 2, len(x) - 2)
    ci_width = t_value * std_resid

    # 计算R²（LOESS拟合的近似R²）
    ss_total = np.sum((sorted_y - np.mean(sorted_y)) ** 2)
    ss_residual = np.sum(residuals ** 2)
    r2 = 1 - (ss_residual / ss_total) if ss_total > 0 else 0

    # 计算多项式拟合方程
    # 根据数据分布选择合适的多项式次数
    if len(sorted_x) > 5:
        # 尝试不同阶数的多项式，选择BIC最小的
        min_bic = float('inf')
        best_degree = 1
        for degree in range(1, min(4, len(sorted_x) // 5)):
            try:
                coeffs = np.polyfit(sorted_x, sorted_y, degree)
                y_pred = np.polyval(coeffs, sorted_x)
                resid = sorted_y - y_pred
                n = len(sorted_y)
                sse = np.sum(resid ** 2)
                bic = n * np.log(sse / n) + (degree + 1) * np.log(n)
                if bic < min_bic:
                    min_bic = bic
                    best_degree = degree
            except np.linalg.LinAlgError:
                # If we encounter a LinAlgError, skip this degree
                continue

        # 使用最佳次数拟合多项式
        try:
            coeffs = np.polyfit(sorted_x, sorted_y, best_degree)

            # 构建简化的多项式表达式 - 限制小数位数和处理长表达式
            eq = "y = "
            for i, coef in enumerate(coeffs):
                power = best_degree - i
                # 格式化系数，限制小数位数
                if abs(coef) < 0.001:  # 对于非常小的系数，使用科学计数法
                    coef_str = f"{coef:.2e}"
                else:
                    coef_str = f"{coef:.3f}"

                # 去除前导零：将0.123变为.123以节省空间
                if abs(coef) < 1 and abs(coef) > 0:
                    coef_str = coef_str.replace("0.", ".")

                # 对于正数，添加+号（第一项除外）
                if i > 0 and coef > 0:
                    eq += "+ "
                elif coef < 0:
                    eq += "- "
                    coef_str = coef_str.replace("-", "")  # 移除负号，因为已经在表达式中添加了
                elif i > 0:  # 系数为0
                    continue  # 跳过零系数项

                # 根据幂次添加适当的项
                if power > 1:
                    eq += f"{coef_str}x^{power} "
                elif power == 1:
                    eq += f"{coef_str}x "
                else:
                    eq += f"{coef_str}"

            # 如果表达式太长，进行截断
            if len(eq) > 30:  # 限制方程长度
                eq_parts = eq.split()
                short_eq = " ".join(eq_parts[:4])  # 保留前几项
                eq = short_eq + " + ..."  # 添加省略号

        except np.linalg.LinAlgError:
            # If we encounter a LinAlgError, use a simple equation
            eq = "y = [fitting failed]"
    else:
        # 数据点太少，使用线性拟合
        try:
            coeffs = np.polyfit(sorted_x, sorted_y, 1)
            a, b = coeffs
            # 格式化系数，限制小数位数
            if abs(a) < 0.001:
                a_str = f"{a:.2e}"
            else:
                a_str = f"{a:.3f}"

            if abs(b) < 0.001:
                b_str = f"{b:.2e}"
            else:
                b_str = f"{b:.3f}"

            # 组合方程
            if b >= 0:
                eq = f"y = {a_str}x + {b_str}"
            else:
                eq = f"y = {a_str}x - {abs(b):.3f}"
        except np.linalg.LinAlgError:
            eq = "y = [fitting failed]"

    return r2, eq

# 创建增强版SHAP依赖图
def enhanced_shap_dependence_plot(feature_idx, shap_values, features, feature_names=None, ax=None,
                                  cmap='coolwarm', dot_size=20, alpha=0.6, lowess_frac=0.6):
    """
    创建增强版SHAP依赖图，包含LOESS趋势线和置信区间

    参数:
    feature_idx: 特征索引或名称
    shap_values: SHAP值数组
    features: 特征数据（DataFrame或数组）
    feature_names: 特征名称列表（如果features不是DataFrame）
    ax: matplotlib轴对象
    cmap: 颜色映射
    dot_size: 散点大小
    alpha: 散点透明度
    lowess_frac: LOESS平滑参数
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))

    # 获取特征名称
    if feature_names is None and hasattr(features, 'columns'):
        feature_names = features.columns

    # 确保feature_idx是索引
    if isinstance(feature_idx, str) and feature_names is not None:
        if feature_idx in feature_names:
            feature_idx = list(feature_names).index(feature_idx)
        else:
            print(f"Feature {feature_idx} not found in feature_names")
            return ax, 0, "feature not found"

    # Verify feature_idx is valid
    if feature_idx >= len(feature_names):
        print(f"Feature index {feature_idx} out of bounds (max: {len(feature_names) - 1})")
        return ax, 0, "feature index out of bounds"

    feature_name = feature_names[feature_idx] if feature_names is not None else f"Feature {feature_idx}"

    # 提取特征值和对应的SHAP值
    if hasattr(features, 'values'):
        feature_values = features.values[:, feature_idx]
    else:
        feature_values = features[:, feature_idx]

    shap_values_for_feature = shap_values[:, feature_idx]

    # 正规化特征值用于颜色映射
    if len(np.unique(feature_values)) > 1:
        norm_values = (feature_values - np.min(feature_values)) / (np.max(feature_values) - np.min(feature_values))
    else:
        norm_values = np.zeros_like(feature_values)

    # 绘制散点图
    scatter = ax.scatter(feature_values, shap_values_for_feature,
                         c=norm_values, cmap=cmap, s=dot_size, alpha=alpha)

    # 添加LOESS趋势线和置信区间
    r2, eq = plot_lowess_ci(feature_values, shap_values_for_feature, ax, frac=lowess_frac)

    # 添加零线
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.6)

    # 设置标签和标题
    ax.set_xlabel(feature_name)
    ax.set_ylabel(f"SHAP value")
    ax.set_title(f"SHAP Dependence Plot: {feature_name}")

    # 添加R²和方程文本
    text_str = f"R² = {r2:.2f}\n{eq}"
    ax.text(0.05, 0.95, text_str, transform=ax.transAxes,
            verticalalignment='top', horizontalalignment='left',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    # 添加颜色条
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label(f"{feature_name} Value")

    return ax, r2, eq


# 使用GAM识别特征影响阈值 - 保存阈值数据并增加原始数据点信息
def identify_feature_thresholds(feature_values, shap_values, feature_name=None, X_original=None, y_original=None):
    """
    使用广义加法模型(GAM)识别特征影响的阈值点，并找到最近的原始数据点

    参数:
    feature_values: 特征值数组
    shap_values: 对应的SHAP值数组
    feature_name: 特征名称（用于记录）
    X_original: 原始特征数据框（用于查找最近的原始数据点）
    y_original: 原始SOH值（用于记录对应的SOH）

    返回:
    threshold_points: 识别出的阈值点列表
    zero_crossings: SHAP值为0的点列表
    threshold_data: 阈值点详细数据
    gam_model: 训练好的GAM模型
    """
    # Handle empty data
    if len(feature_values) < 10:
        print("Not enough data points for GAM modeling")
        return [], [], {}, None

    try:
        # 创建GAM模型，使用样条函数拟合非线性关系
        gam = LinearGAM(s(0, n_splines=min(10, len(feature_values) // 2), spline_order=3))

        # 训练模型
        X = feature_values.reshape(-1, 1)
        gam.fit(X, shap_values)

        # 创建密集的预测点
        xx = np.linspace(np.min(feature_values), np.max(feature_values), 1000).reshape(-1, 1)

        # 预测SHAP值
        predicted = gam.predict(xx)

        # 计算导数以找到转折点
        derivatives = np.gradient(predicted, xx.flatten())

        # 找到导数变号点（转折点）
        threshold_points = []
        threshold_types = []
        threshold_shap_values = []
        threshold_derivatives = []

        # 如果提供了原始数据，为阈值点查找最近的原始数据点
        nearest_original_points = []
        nearest_original_shaps = []
        nearest_original_rpts = []
        nearest_original_sohs = []
        nearest_original_distances = []

        for i in range(1, len(derivatives)):
            if derivatives[i - 1] * derivatives[i] <= 0:  # 导数变号
                threshold_points.append(xx[i][0])
                # 确定阈值类型（极大值、极小值或拐点）
                if derivatives[i - 1] > 0 and derivatives[i] <= 0:
                    threshold_types.append("Maximum")
                elif derivatives[i - 1] < 0 and derivatives[i] >= 0:
                    threshold_types.append("Minimum")
                else:
                    threshold_types.append("Inflection")

                threshold_shap_values.append(predicted[i])
                threshold_derivatives.append(derivatives[i])

                # 查找最近的原始数据点
                if X_original is not None and feature_name in X_original.columns:
                    original_values = X_original[feature_name].values
                    distances = np.abs(original_values - xx[i][0])
                    nearest_idx = np.argmin(distances)

                    nearest_original_points.append(original_values[nearest_idx])
                    nearest_original_distances.append(distances[nearest_idx])

                    # 如果有SHAP值信息，记录对应的SHAP值
                    if len(shap_values) == len(original_values):
                        nearest_original_shaps.append(shap_values[nearest_idx])
                    else:
                        nearest_original_shaps.append(None)

                    # 如果原始数据中有RPT列，记录对应的RPT
                    if 'RPT' in X_original.columns:
                        nearest_original_rpts.append(X_original['RPT'].values[nearest_idx])
                    else:
                        nearest_original_rpts.append(None)

                    # 如果提供了SOH值，记录对应的SOH
                    if y_original is not None:
                        nearest_original_sohs.append(y_original.values[nearest_idx])
                    else:
                        nearest_original_sohs.append(None)
                else:
                    nearest_original_points.append(None)
                    nearest_original_shaps.append(None)
                    nearest_original_rpts.append(None)
                    nearest_original_sohs.append(None)
                    nearest_original_distances.append(None)

        # 找到SHAP值为0的点（特征影响为零的阈值）
        zero_crossings = []
        zero_derivatives = []
        zero_nearest_points = []
        zero_nearest_shaps = []
        zero_nearest_rpts = []
        zero_nearest_sohs = []
        zero_nearest_distances = []

        for i in range(1, len(predicted)):
            if predicted[i - 1] * predicted[i] <= 0:  # SHAP值变号
                zero_crossings.append(xx[i][0])
                zero_derivatives.append(derivatives[i])

                # 查找最近的原始数据点
                if X_original is not None and feature_name in X_original.columns:
                    original_values = X_original[feature_name].values
                    distances = np.abs(original_values - xx[i][0])
                    nearest_idx = np.argmin(distances)

                    zero_nearest_points.append(original_values[nearest_idx])
                    zero_nearest_distances.append(distances[nearest_idx])

                    # 如果有SHAP值信息，记录对应的SHAP值
                    if len(shap_values) == len(original_values):
                        zero_nearest_shaps.append(shap_values[nearest_idx])
                    else:
                        zero_nearest_shaps.append(None)

                    # 如果原始数据中有RPT列，记录对应的RPT
                    if 'RPT' in X_original.columns:
                        zero_nearest_rpts.append(X_original['RPT'].values[nearest_idx])
                    else:
                        zero_nearest_rpts.append(None)

                    # 如果提供了SOH值，记录对应的SOH
                    if y_original is not None:
                        zero_nearest_sohs.append(y_original.values[nearest_idx])
                    else:
                        zero_nearest_sohs.append(None)
                else:
                    zero_nearest_points.append(None)
                    zero_nearest_shaps.append(None)
                    zero_nearest_rpts.append(None)
                    zero_nearest_sohs.append(None)
                    zero_nearest_distances.append(None)

        # 创建阈值点详细数据字典
        threshold_data = {
            'feature_name': feature_name,
            'threshold_points': threshold_points,
            'threshold_types': threshold_types,
            'threshold_shap_values': threshold_shap_values,
            'threshold_derivatives': threshold_derivatives,
            'nearest_original_points': nearest_original_points,
            'nearest_original_shaps': nearest_original_shaps,
            'nearest_original_rpts': nearest_original_rpts,
            'nearest_original_sohs': nearest_original_sohs,
            'nearest_original_distances': nearest_original_distances,
            'zero_crossings': zero_crossings,
            'zero_derivatives': zero_derivatives,
            'zero_nearest_points': zero_nearest_points,
            'zero_nearest_shaps': zero_nearest_shaps,
            'zero_nearest_rpts': zero_nearest_rpts,
            'zero_nearest_sohs': zero_nearest_sohs,
            'zero_nearest_distances': zero_nearest_distances,
            'min_feature_value': np.min(feature_values),
            'max_feature_value': np.max(feature_values),
            'xx': xx.flatten(),
            'predicted': predicted,
            'derivatives': derivatives
        }

        return threshold_points, zero_crossings, threshold_data, gam

    except Exception as e:
        print(f"Error in GAM modeling: {e}")
        return [], [], {}, None

# B: 使用XGBoost模型训练和评估 - 添加随机种子
params = {
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',
    'learning_rate': 0.1,
    'max_depth': 6,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'alpha': 0,
    'lambda': 1,
    'seed': SEED,  # 添加随机种子
    'random_state': SEED,  # 添加随机状态
    'nthread': 1  # 使用单线程以确保结果一致性
}

print("Training XGBoost model with all features...")
model, preds, rmse, r2, used_features = train_xgb_model(X_train, y_train, X_test, y_test, params)
print(f"All features - RMSE: {rmse:.4f}, R²: {r2:.4f}")

# Step 9: 特征重要性可视化
# 获取XGBoost模型中使用的特征及其重要性
print("计算稳定的特征重要性（多次运行平均）...")
# 替换单次训练评估为多次运行平均
importance_results = []
num_runs = 10  # 运行10次以获得稳定结果

for i in range(num_runs):
    print(f"运行 {i + 1}/{num_runs}...")
    # 为每次运行使用不同但确定的种子
    run_seed = SEED + i
    run_params = params.copy()
    run_params['seed'] = run_seed
    run_params['random_state'] = run_seed

    # 训练模型并获取特征重要性
    model_i, _, _, _, _ = train_xgb_model(X_train, y_train, X_test, y_test, run_params)
    # 使用weight而非gain，可获得更稳定的特征重要性
    feature_imp_i = model_i.get_score(importance_type='weight')
    importance_results.append(feature_imp_i)

# 整合多次运行结果
all_features = set()
for result in importance_results:
    all_features.update(result.keys())

print(f"共发现 {len(all_features)} 个特征")

# 初始化所有特征的平均重要性
avg_importance = {feature: 0 for feature in all_features}
# 累加每次运行的重要性值
for result in importance_results:
    for feature in all_features:
        avg_importance[feature] += result.get(feature, 0)

# 计算平均值
for feature in avg_importance:
    avg_importance[feature] /= num_runs

# 转换为特征重要性字典用于后续处理
feature_importances = avg_importance

# 计算特征重要性的变异系数(CV)以评估稳定性
feature_cv = {}
for feature in all_features:
    values = [result.get(feature, 0) for result in importance_results]
    if np.mean(values) > 0:
        feature_cv[feature] = np.std(values) / np.mean(values)
    else:
        feature_cv[feature] = 0

# 保存特征重要性稳定性数据
stability_df = pd.DataFrame({
    'Feature': list(feature_cv.keys()),
    'Mean_Importance': [avg_importance[f] for f in feature_cv.keys()],
    'CV': list(feature_cv.values())
})
stability_df = stability_df.sort_values('Mean_Importance', ascending=False)
save_table(stability_df, "feature_importance_stability")

# 可视化特征重要性的稳定性
top_n_stability = min(20, len(stability_df))
top_stability_df = stability_df.head(top_n_stability)

fig, ax = plt.subplots(figsize=(12, 8))
bars = ax.bar(top_stability_df['Feature'], top_stability_df['Mean_Importance'],
              yerr=top_stability_df['Mean_Importance'] * top_stability_df['CV'],
              capsize=5, color=colors['negative'], alpha=0.7)

# 在条形上标注CV值
for i, bar in enumerate(bars):
    cv_value = top_stability_df.iloc[i]['CV']
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (top_stability_df['Mean_Importance'] * top_stability_df['CV']).max() * 0.1,
            f'CV: {cv_value:.2f}',
            ha='center', va='bottom', rotation=90, fontsize=8)

plt.xticks(rotation=90)
plt.title('Top Feature Importance with Stability (CV)', fontsize=14)
plt.xlabel('Features')
plt.ylabel('Mean Importance ± CV')
plt.tight_layout()
save_figure(fig, "feature_importance_stability")

print("已完成多次运行的特征重要性整合")

# Update all_features to be the common features actually used in the model
all_features = used_features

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
print(f"特征利用率: {used_features_count}/{len(all_features)} ({used_features_count / len(all_features):.1%})")

# 计算需要保留的前20%的特征数量
top_features_count = max(1, int(len(sorted_features) * 0.2))
top_features = sorted_features[:top_features_count]
top_importance = sorted_importance[:top_features_count]

# 保存顶部特征表格
top_fi_df = pd.DataFrame({
    'Feature': top_features,
    'Importance': top_importance
})
save_table(top_fi_df, "top_feature_importance")

# 新增：特征重要性热图
plt.figure(figsize=(12, 10))
# 准备数据：只展示前20个特征
top_n = min(20, len(sorted_features))
features_for_heatmap = sorted_features[:top_n]
importance_for_heatmap = sorted_importance[:top_n]

# 创建热图矩阵（单列）
heatmap_data = np.array(importance_for_heatmap).reshape(-1, 1)
norm_heatmap_data = heatmap_data / np.max(heatmap_data)  # 正规化

# 绘制热图
ax = sns.heatmap(norm_heatmap_data,
                 annot=True,
                 cmap='YlOrRd',
                 yticklabels=features_for_heatmap,
                 xticklabels=['Importance'],
                 fmt='.2f',
                 cbar_kws={'label': 'Normalized Importance'})

plt.title('Feature Importance Heatmap', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(save_dir, f"{file_prefix}_feature_importance_heatmap.png"), dpi=300, bbox_inches='tight')
plt.close()

# 绘制特征重要性图
fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(top_features, top_importance, color=colors['negative'])
plt.xticks(rotation=90, fontname="Arial")
plt.title('Top 20% Feature Importances', fontsize=12, fontname="Arial")
plt.xlabel('Features', fontsize=10, fontname="Arial")
plt.ylabel('Importance', fontsize=10, fontname="Arial")
save_figure(fig, "top_FI")

# Step 9.5: Permutation Importance 分析 - 添加随机种子
print("Computing permutation importance...")


# 创建XGBoost预测器包装类
class XGBWrapper:
    def __init__(self, model, feature_names):
        self.model = model
        self.feature_names = feature_names

    def fit(self, X, y):
        return self

    def predict(self, X):
        # Ensure X has the same features in the same order as used in training
        X_aligned = X[self.feature_names]
        dtest = xgb.DMatrix(X_aligned)
        return self.model.predict(dtest)

    def score(self, X, y):
        # Ensure X has the same features in the same order as used in training
        X_aligned = X[self.feature_names]
        dtest = xgb.DMatrix(X_aligned)
        preds = self.model.predict(dtest)
        return -mean_squared_error(y, preds)


# 包装XGBoost模型并计算Permutation Importance
wrapped_model = XGBWrapper(model, used_features)

# Use X_test with only the features used in the model
X_test_used = X_test[used_features]

result = permutation_importance(
    wrapped_model, X_test_used, y_test,
    n_repeats=10,
    random_state=SEED,  # 使用固定随机种子
    n_jobs=1  # 使用单线程以确保结果一致性
)

# 创建Permutation Importance数据框
perm_importance_df = pd.DataFrame({
    'Feature': used_features,
    'Importance': result.importances_mean,
    'Std': result.importances_std
}).sort_values('Importance', ascending=False)

# 保存Permutation Importance表格
save_table(perm_importance_df, "permutation_importance")

# 计算需要显示的前20%特征数量
perm_top_n_display = max(1, int(len(perm_importance_df) * 0.2))
print(
    f"Displaying top {perm_top_n_display} features ({perm_top_n_display / len(perm_importance_df):.1%}) by permutation importance")

fig, ax = plt.subplots(figsize=(10, 8))
y_pos = np.arange(perm_top_n_display)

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
if len(compare_df) > 0 and compare_df['XGBoost Importance'].max() > 0:
    compare_df['XGBoost Importance'] = compare_df['XGBoost Importance'] / compare_df['XGBoost Importance'].max()
if len(compare_df) > 0 and compare_df['Permutation Importance'].max() > 0:
    compare_df['Permutation Importance'] = compare_df['Permutation Importance'] / compare_df[
        'Permutation Importance'].max()
compare_df = compare_df.sort_values('Permutation Importance', ascending=False).head(20)

# 保存特征重要性比较表格
save_table(compare_df, "importance_comparison")

# # 可视化比较
# if len(compare_df) > 0:
#     fig_peise, ax = plt.subplots(figsize=(7, 5.25))
#     compare_df.plot(kind='barh', figsize=(7, 5.25), ax=ax)
#     ax.set_xlabel('Normalized Importance', fontsize=12, fontname="Arial")
#     ax.set_title('XGBoost vs Permutation Feature Importance', fontsize=14, fontname="Arial")
#     ax.legend(loc='lower right', prop={'family': 'Arial'})
#     save_figure(fig_peise, "importance_comparison")

# 基于Permutation Importance选择特征
perm_top_features_count = max(1, int(len(perm_importance_df) * 0.2))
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
model_perm, preds_perm, rmse_perm, r2_perm, used_perm_features = train_xgb_model(X_train_perm, y_train, X_test_perm,
                                                                                 y_test, params)
print(f"Permutation-based Feature Selection - RMSE: {rmse_perm:.4f}, R²: {r2_perm:.4f}")

# 训练使用XGBoost重要性选择的特征的模型
print("Training model with XGBoost selected features...")
X_train_top = X_train[top_features]
X_test_top = X_test[top_features]
model_top, preds_top, rmse_top, r2_top, used_top_features = train_xgb_model(X_train_top, y_train, X_test_top, y_test,
                                                                            params)
print(f"XGBoost Top features model - RMSE: {rmse_top:.4f}, R²: {r2_top:.4f}")

# 创建一个表格存储不同模型的性能
performance_df = pd.DataFrame({
    'Model': ['All Features', 'XGBoost Top 20%', 'Permutation Top 20%'],
    'RMSE': [rmse, rmse_top, rmse_perm],
    'R²': [r2, r2_top, r2_perm]
})
save_table(performance_df, "model_performance")

# D: 特征交互分析
# SHAP值分析 - 确保使用固定随机种子
print("Creating SHAP values analysis...")
explainer = shap.TreeExplainer(model_top)

# Use only the features that were actually used in the model
X_test_top_used = X_test_top[used_top_features]
shap_values = explainer.shap_values(X_test_top_used)

# 保存SHAP值
shap_df = pd.DataFrame(
    shap_values,
    columns=used_top_features
)
save_table(shap_df, "shap_values")

# 绘制SHAP摘要图
fig, ax = plt.subplots(figsize=(10, 8))
shap.summary_plot(shap_values, X_test_top_used, show=False)
ax.set_title("SHAP Summary Plot", fontsize=14, fontname="Arial")
for text in ax.get_xticklabels() + ax.get_yticklabels():
    text.set_fontname("Arial")
save_figure(fig, "top_shap")

# 绘制SHAP瀑布图
if len(shap_values) > 0:
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.plots._waterfall.waterfall_legacy(explainer.expected_value, shap_values[0],
                                           feature_names=used_top_features, show=False)
    ax.set_title("SHAP Waterfall Plot", fontsize=14, fontname="Arial")
    for text in ax.get_xticklabels() + ax.get_yticklabels():
        text.set_fontname("Arial")
    save_figure(fig, "top_shap_waterfall_1")

# 特征交互分析
top6_features = used_top_features[:6] if len(used_top_features) >= 6 else used_top_features

# 初始化特征对的交互强度矩阵
interaction_values = np.zeros((len(top6_features), len(top6_features)))

# 计算交互效应
if len(top6_features) >= 2:
    # 选择样本用于计算交互 - 使用固定随机种子
    sample_size = min(50, len(X_test_top_used))
    np.random.seed(SEED)  # 确保样本选择的一致性
    sample_indices = np.random.choice(len(X_test_top_used), sample_size, replace=False)
    X_sample = X_test_top_used.iloc[sample_indices]

    # 计算相关性矩阵
    for i, feat1 in enumerate(top6_features):
        for j, feat2 in enumerate(top6_features):
            if i < j:  # 仅计算上三角矩阵
                interaction_strength = np.abs(X_sample[feat1].corr(X_sample[feat2]))
                # 存储交互强度
                interaction_values[i, j] = interaction_strength
                interaction_values[j, i] = interaction_strength  # 对称

    # 保存特征交互强度矩阵
    interaction_df = pd.DataFrame(
        interaction_values,
        index=top6_features,
        columns=top6_features
    )
    save_table(interaction_df, "feature_interaction_matrix")

# 绘制交互热图
if len(top6_features) >= 2:
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(interaction_values, annot=True, fmt=".3f",
                xticklabels=top6_features, yticklabels=top6_features,
                cmap="YlGnBu", ax=ax)
    ax.set_title("Feature Correlation Strength", fontsize=14, fontname="Arial")
    save_figure(fig, "feature_interaction_heatmap")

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
jaccard_similarity = len(xgb_top_set.intersection(perm_top_set)) / len(xgb_top_set.union(perm_top_set)) if len(
    xgb_top_set.union(perm_top_set)) > 0 else 0

# 保存特征选择比较结果
feature_selection_df = pd.DataFrame({
    'Method': ['XGBoost', 'Permutation', 'Common'],
    'Feature Count': [len(xgb_top_set), len(perm_top_set), len(xgb_top_set.intersection(perm_top_set))],
    'Jaccard Similarity': [jaccard_similarity, jaccard_similarity, jaccard_similarity]
})
save_table(feature_selection_df, "feature_selection_comparison")

# Venn图比较
if len(xgb_top_set) > 0 and len(perm_top_set) > 0:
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
    if common_feat_df['XGBoost Importance'].max() > 0:
        common_feat_df['XGBoost Importance'] = common_feat_df['XGBoost Importance'] / common_feat_df[
            'XGBoost Importance'].max()
    if common_feat_df['Permutation Importance'].max() > 0:
        common_feat_df['Permutation Importance'] = common_feat_df['Permutation Importance'] / common_feat_df[
            'Permutation Importance'].max()
    common_feat_df['Average Importance'] = (common_feat_df['XGBoost Importance'] + common_feat_df[
        'Permutation Importance']) / 2
    common_feat_df = common_feat_df.sort_values('Average Importance', ascending=False)

    # 保存共同特征重要性
    save_table(common_feat_df, "common_features_importance")

    # 可视化共同特征的重要性
    top_n = min(15, len(common_features))
    # 按Average Importance排序（降序，最重要的在上面）
    top_common = common_feat_df.sort_values(by='Average Importance', ascending=True).head(top_n)

    # 设置4:3的宽高比
    width = 12  # 宽度单位
    height = 9  # 高度单位 (4:3比例)
    fig, ax = plt.subplots(figsize=(width, height))

    # 使用和紫色调色板协调的颜色
    xgb_color = '#4C2D82'  # 深蓝紫色
    perm_color = '#CB5CC4'  # 粉紫色

    # 绘制水平条形图
    top_common[['XGBoost Importance', 'Permutation Importance']].plot(
        kind='barh', ax=ax, color=[xgb_color, perm_color])

    # 创建颜色映射
    import matplotlib.colors as mcolors
    import matplotlib.cm as cm
    import matplotlib.patches as patches
    import numpy as np

    # 使用紫色调色板作为背景色
    cmap = cm.Purples

    # 标准化重要性值用于颜色映射
    norm = mcolors.Normalize(vmin=top_common['Average Importance'].min(),
                             vmax=top_common['Average Importance'].max())

    # 设置y轴标签
    ax.set_yticks(range(len(top_common)))
    ax.set_yticklabels(top_common['Feature'], fontname="Arial", fontweight='bold', color='black')

    # 添加背景色矩形，显示热图效果
    for i, (idx, row) in enumerate(top_common.iterrows()):
        # 创建一个矩形作为背景
        rect_color = cmap(norm(row['Average Importance']))
        rect = patches.Rectangle(
            (ax.get_xlim()[0], i - 0.4),  # 左下角坐标
            ax.get_xlim()[1] - ax.get_xlim()[0],  # 宽度（覆盖整个水平范围）
            0.8,  # 高度
            facecolor=rect_color,  # 使用facecolor代替color
            alpha=0.6,  # 透明度
            zorder=0,  # 确保矩形在条形图后面
            edgecolor='none'  # 边框颜色
        )
        ax.add_patch(rect)

    # 确保坐标轴在补丁上方
    ax.set_axisbelow(False)
    ax.set_zorder(10)

    # 添加颜色条来显示重要性与颜色的关系
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="2%", pad=0.2)
    cbar = plt.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cbar.set_label('Average Importance', fontname="Arial", fontsize=12)

    # # 添加网格线，提高可读性
    # ax.grid(axis='x', linestyle='--', alpha=0.5, color="#CCCCCC", zorder=1)

    # 设置其他图表元素
    ax.set_xlabel('Normalized Importance', fontsize=14, fontname="Arial")
    ax.set_title('Common Features Selected by Both Methods', fontsize=16, fontname="Arial")

    # 设置特征名称字体大小
    for label in ax.get_yticklabels():
        label.set_fontsize(12)

    # 自定义图例样式
    legend = ax.legend(loc='lower right', prop={'family': 'Arial', 'size': 12},
                       framealpha=0.7, edgecolor='#CCCCCC')

    # 添加边框
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_zorder(20)
        spine.set_color('#AAAAAA')  # 更柔和的边框颜色

    # 重新绘制刻度和标签，确保它们在最前面
    for label in ax.get_yticklabels():
        label.set_zorder(20)

    # 确保x轴从0开始
    ax.set_xlim(0, None)

    # # 关闭顶部和右侧边框
    # ax.spines['top'].set_visible(False)
    # ax.spines['right'].set_visible(False)

    # 调整布局
    plt.tight_layout()
    save_figure(fig, "common_features")

    # 训练仅使用共同特征的模型
    print("Training model with common features...")
    X_train_common = X_train[list(common_features)]
    X_test_common = X_test[list(common_features)]
    model_common, preds_common, rmse_common, r2_common, used_common_features = train_xgb_model(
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

# SOH学习曲线分析 - 简化计算以避免重复 - 使用固定随机种子
print("Computing learning curves...")

# 创建增强版SHAP依赖图
# 选择最重要的6个特征
print("创建综合重要性特征的SHAP依赖图...")

# 如果有共同特征，优先使用共同特征中的综合重要性最高的特征
if len(common_features) >= 6:
    # 使用共同特征中的综合重要性最高的特征
    top_common_features = common_feat_df.sort_values('Average Importance', ascending=False)['Feature'].values[:6]
    top6_features = list(top_common_features)
    print(f"使用共同特征中综合重要性最高的6个特征: {top6_features}")
else:
    # 如果共同特征不足6个，创建综合特征集
    # 1. 首先添加所有共同特征
    combined_features = list(common_features) if len(common_features) > 0 else []

    # 2. 然后添加XGBoost特有的高重要性特征
    xgb_unique = list(xgb_top_set - set(combined_features))
    xgb_unique_sorted = [f for f in top_features if f in xgb_unique]

    # 3. 最后添加Permutation特有的高重要性特征
    perm_unique = list(perm_top_set - set(combined_features) - set(xgb_unique))
    perm_unique_sorted = [f for f in perm_top_features if f in perm_unique]

    # 合并特征列表，确保总数不超过6个
    remaining_slots = 6 - len(combined_features)
    if remaining_slots > 0:
        # 交替添加XGBoost和Permutation特征
        for i in range(min(remaining_slots, max(len(xgb_unique_sorted), len(perm_unique_sorted)))):
            if i < len(xgb_unique_sorted):
                combined_features.append(xgb_unique_sorted[i])
            if len(combined_features) < 6 and i < len(perm_unique_sorted):
                combined_features.append(perm_unique_sorted[i])
            if len(combined_features) >= 6:
                break

    top6_features = combined_features[:6]
    print(f"使用综合选择的6个特征: {top6_features}")

# 确保所有选择的特征都在测试数据中
top6_features = [f for f in top6_features if f in X_test_top_used.columns]
n_features = len(top6_features)
print(f"最终使用 {n_features} 个特征进行SHAP依赖图分析")

if n_features > 0:
    # 创建网格布局
    n_rows = (n_features + 1) // 2  # 向上取整，确保有足够的行
    n_cols = min(2, n_features)  # 最多2列

    fig = plt.figure(figsize=(15, 4 * n_rows))
    gs = gridspec.GridSpec(n_rows, n_cols, figure=fig)

    # 为每个特征创建SHAP依赖图
    shap_dependence_data = []
    all_threshold_data = []  # 收集所有特征的阈值数据

    for i, feature in enumerate(top6_features):
        ax = fig.add_subplot(gs[i // n_cols, i % n_cols])

        # 提取特征索引
        feature_idx = list(X_test_top_used.columns).index(feature)

        # 创建增强版SHAP依赖图
        ax, r2, eq = enhanced_shap_dependence_plot(feature_idx, shap_values, X_test_top_used, ax=ax)

        # 标记子图
        ax.set_title(f"({chr(97 + i)}) {feature}", fontsize=12, fontname="Arial")

        # 识别特征阈值
        feature_values = X_test_top_used[feature].values
        feature_shap = shap_values[:, feature_idx]

        # 传递原始数据，用于查找最近的实际数据点
        thresholds, zero_crossings, threshold_data, gam_model = identify_feature_thresholds(
            feature_values, feature_shap, feature_name=feature,
            X_original=X_test, y_original=y_test)  # 传入原始测试数据

        # 将阈值数据添加到集合中
        if threshold_data:
            all_threshold_data.append(threshold_data)

        # 绘制GAM拟合线（如果模型成功创建）
        if gam_model is not None:
            xx = np.linspace(np.min(feature_values), np.max(feature_values), 1000)
            XX = xx.reshape(-1, 1)
            try:
                y_pred = gam_model.predict(XX)
                ax.plot(xx, y_pred, 'g--', linewidth=1, alpha=0.7, label='GAM Fit')

                # 标记转折点
                for j, threshold in enumerate(thresholds):
                    if threshold_data['threshold_types'][j] == "Maximum":
                        line_color = 'red'
                        label = 'Max'
                    elif threshold_data['threshold_types'][j] == "Minimum":
                        line_color = 'blue'
                        label = 'Min'
                    else:
                        line_color = 'purple'
                        label = 'Infl'

                    ax.axvline(x=threshold, color=line_color, linestyle=':', alpha=0.5)
                    ax.text(threshold, ax.get_ylim()[1] * 0.9, label,
                            rotation=90, verticalalignment='top',
                            color=line_color, fontsize=8)

                # 标记SHAP=0的点（特征没有影响的点）
                for zero in zero_crossings:
                    ax.axvline(x=zero, color='green', linestyle='-', alpha=0.5)
                    ax.text(zero, ax.get_ylim()[0], 'SHAP=0', rotation=90, verticalalignment='bottom',
                            color='green', fontsize=8)
            except Exception as e:
                print(f"Error plotting GAM fit for {feature}: {e}")

        # 收集数据用于保存
        shap_dependence_data.append({
            'Feature': feature,
            'R²': r2,
            'Equation': eq,
            'Thresholds': thresholds if thresholds else [],
            'Threshold_Types': threshold_data.get('threshold_types', []) if threshold_data else [],
            'Zero_Crossings': zero_crossings if zero_crossings else []
        })

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{file_prefix}_enhanced_shap_dependence_panel.png"), dpi=300,
                bbox_inches='tight')
    plt.close()

    # 保存SHAP依赖分析数据
    shap_dependence_df = pd.DataFrame(shap_dependence_data)
    save_table(shap_dependence_df, "shap_dependence_analysis")

    # 保存详细的阈值数据
    for threshold_data in all_threshold_data:
        feature_name = threshold_data['feature_name']

        # 创建阈值点详细信息表，包括最近的原始数据点信息
        if len(threshold_data['threshold_points']) > 0:
            threshold_points_df = pd.DataFrame({
                'Threshold_Value': threshold_data['threshold_points'],
                'Threshold_Type': threshold_data['threshold_types'],
                'SHAP_Value': threshold_data['threshold_shap_values'],
                'Derivative': threshold_data['threshold_derivatives'],
                'Nearest_Original_Point': threshold_data['nearest_original_points'],
                'Nearest_Original_SHAP': threshold_data['nearest_original_shaps'],
                'Nearest_Original_RPT': threshold_data['nearest_original_rpts'],
                'Nearest_Original_SOH': threshold_data['nearest_original_sohs'],
                'Distance': threshold_data['nearest_original_distances']
            })
            save_table(threshold_points_df, f"threshold_points_{feature_name}")

        # 创建SHAP=0交叉点详细信息表，包括最近的原始数据点信息
        if len(threshold_data['zero_crossings']) > 0:
            zero_crossings_df = pd.DataFrame({
                'Zero_Crossing_Value': threshold_data['zero_crossings'],
                'Derivative': threshold_data['zero_derivatives'],
                'Nearest_Original_Point': threshold_data['zero_nearest_points'],
                'Nearest_Original_SHAP': threshold_data['zero_nearest_shaps'],
                'Nearest_Original_RPT': threshold_data['zero_nearest_rpts'],
                'Nearest_Original_SOH': threshold_data['zero_nearest_sohs'],
                'Distance': threshold_data['zero_nearest_distances']
            })
            save_table(zero_crossings_df, f"zero_crossings_{feature_name}")

        # 创建GAM拟合曲线数据表，包含1000个点可用于绘图
        gam_curve_df = pd.DataFrame({
            'Feature_Value': threshold_data['xx'],
            'SHAP_Value': threshold_data['predicted'],
            'Derivative': threshold_data['derivatives']
        })
        save_table(gam_curve_df, f"gam_curve_{feature_name}")

    # 为主要特征绘制SHAP依赖图
    for feature in top6_features:
        fig, ax = plt.subplots(figsize=(10, 6))
        feature_idx = list(X_test_top_used.columns).index(feature)
        shap.dependence_plot(feature_idx, shap_values, X_test_top_used, show=False, ax=ax)
        ax.set_title(f"SHAP Dependence: {feature}", fontsize=14, fontname="Arial")
        ax.set_xlabel(feature, fontsize=12, fontname="Arial")
        ax.set_ylabel(f"SHAP value for {feature}", fontsize=12, fontname="Arial")
        save_figure(fig, f"top_shap_dependence_{feature}")

    # 绘制所有特征对的交互效应图并保存到子文件夹
    if len(top6_features) >= 2:
        # 创建存储交互图的子文件夹
        interaction_dir = os.path.join(save_dir, f"{file_prefix}_feature_interactions")
        if not os.path.exists(interaction_dir):
            os.makedirs(interaction_dir)
            print(f"创建特征交互图子文件夹: {interaction_dir}")

        # 生成所有可能的特征对组合
        from itertools import combinations

        feature_pairs = list(combinations(top6_features, 2))

        print(f"生成 {len(feature_pairs)} 个特征对的交互图...")

        # 创建一个表格记录所有特征对交互的信息
        interaction_info = []

        # 为所有特征对创建交互图
        for i, (feature1, feature2) in enumerate(feature_pairs):
            print(f"处理特征对 {i + 1}/{len(feature_pairs)}: {feature1} vs {feature2}")

            try:
                # 交互效应散点图
                fig, ax = plt.subplots(figsize=(10, 8))
                # 计算总SHAP值
                shap_values_aggregated = np.sum(shap_values, axis=1)
                scatter = ax.scatter(X_test_top_used[feature1], X_test_top_used[feature2],
                                     c=shap_values_aggregated, cmap='coolwarm', s=50, alpha=0.7)
                fig.colorbar(scatter, label='Total SHAP value')
                ax.set_xlabel(feature1, fontsize=12, fontname="Arial")
                ax.set_ylabel(feature2, fontsize=12, fontname="Arial")
                ax.set_title(f"Interaction Effect: {feature1} vs {feature2}", fontsize=14, fontname="Arial")
                ax.grid(True, linestyle='--', alpha=0.5)

                # 保存到子文件夹
                fig_path = os.path.join(interaction_dir, f"interaction_{feature1}_{feature2}.png")
                plt.savefig(fig_path, dpi=300, bbox_inches='tight')
                plt.close(fig)
                print(f"  保存交互散点图到: {fig_path}")

                # 计算相关系数
                correlation = X_test_top_used[feature1].corr(X_test_top_used[feature2])

                # SHAP交互分析
                fig, ax = plt.subplots(figsize=(10, 8))
                feature1_idx = list(X_test_top_used.columns).index(feature1)
                feature2_idx = list(X_test_top_used.columns).index(feature2)
                shap.dependence_plot(
                    feature1_idx,
                    shap_values,
                    X_test_top_used,
                    interaction_index=feature2_idx,
                    ax=ax,
                    show=False
                )
                ax.set_title(f"SHAP Interaction: {feature1} with {feature2}", fontsize=14, fontname="Arial")

                # 保存到子文件夹
                fig_path = os.path.join(interaction_dir, f"shap_interaction_{feature1}_{feature2}.png")
                plt.savefig(fig_path, dpi=300, bbox_inches='tight')
                plt.close(fig)
                print(f"  保存SHAP交互图到: {fig_path}")

                # 记录交互信息
                interaction_info.append({
                    'Feature1': feature1,
                    'Feature2': feature2,
                    'Correlation': correlation,
                    'Status': 'Success'
                })

            except Exception as e:
                print(f"为特征对 {feature1} 和 {feature2} 创建交互图时出错: {e}")
                interaction_info.append({
                    'Feature1': feature1,
                    'Feature2': feature2,
                    'Correlation': None,
                    'Status': f'Error: {str(e)}'
                })

        # 保存特征交互信息表格
        interaction_df = pd.DataFrame(interaction_info)
        if len(interaction_df) > 0:
            # 按相关系数绝对值排序
            interaction_df['Abs_Correlation'] = interaction_df['Correlation'].abs()
            interaction_df = interaction_df.sort_values('Abs_Correlation', ascending=False)
            interaction_df = interaction_df.drop('Abs_Correlation', axis=1)

            # 保存表格
            table_path = os.path.join(interaction_dir, f"{file_prefix}_feature_interaction_summary.xlsx")
            interaction_df.to_excel(table_path, index=False)
            print(f"保存特征交互摘要表格到: {table_path}")

        # 创建HTML索引页面以便于浏览所有交互图
        try:
            html_content = f"""<!DOCTYPE html>
            <html>
            <head>
                <title>{file_prefix} - Feature Interactions</title>
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 20px; }}
                    h1, h2 {{ color: #333; }}
                    .gallery {{ display: flex; flex-wrap: wrap; gap: 20px; }}
                    .interaction {{ 
                        border: 1px solid #ddd; 
                        padding: 15px; 
                        border-radius: 5px;
                        width: 45%;
                    }}
                    .interaction h3 {{ margin-top: 0; }}
                    img {{ max-width: 100%; height: auto; }}
                    table {{ border-collapse: collapse; width: 100%; margin-bottom: 20px; }}
                    th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                    th {{ background-color: #f2f2f2; }}
                    tr:nth-child(even) {{ background-color: #f9f9f9; }}
                </style>
            </head>
            <body>
                <h1>{file_prefix} - Feature Interactions</h1>

                <h2>Interaction Matrix</h2>
                <img src="interaction_matrix.png" alt="Interaction Matrix" style="max-width: 800px;">

                <h2>Interaction Summary</h2>
                <table>
                    <tr>
                        <th>Feature 1</th>
                        <th>Feature 2</th>
                        <th>Correlation</th>
                        <th>Status</th>
                    </tr>
            """

            # 添加表格行
            for _, row in interaction_df.iterrows():
                corr_value = f"{row['Correlation']:.4f}" if pd.notnull(row['Correlation']) else "N/A"
                html_content += f"""
                    <tr>
                        <td>{row['Feature1']}</td>
                        <td>{row['Feature2']}</td>
                        <td>{corr_value}</td>
                        <td>{row['Status']}</td>
                    </tr>
                """

            html_content += """
                </table>

                <h2>Interaction Plots</h2>
                <div class="gallery">
            """

            # 添加成功生成的交互图
            for _, row in interaction_df[interaction_df['Status'] == 'Success'].iterrows():
                feat1 = row['Feature1']
                feat2 = row['Feature2']
                corr_value = f"{row['Correlation']:.4f}" if pd.notnull(row['Correlation']) else "N/A"

                html_content += f"""
                    <div class="interaction">
                        <h3>{feat1} vs {feat2} (Corr: {corr_value})</h3>
                        <img src="interaction_{feat1}_{feat2}.png" alt="Scatter Interaction">
                        <img src="shap_interaction_{feat1}_{feat2}.png" alt="SHAP Interaction">
                    </div>
                """

            html_content += """
                </div>
            </body>
            </html>
            """

            # 保存HTML文件
            html_path = os.path.join(interaction_dir, "index.html")
            with open(html_path, 'w') as f:
                f.write(html_content)

            print(f"创建交互图索引页面: {html_path}")

        except Exception as e:
            print(f"创建HTML索引页面时出错: {e}")

# 创建特征对交互贡献的可视化
if len(top6_features) >= 2:
    interaction_data = []
    for i, feat1 in enumerate(top6_features):
        for j, feat2 in enumerate(top6_features):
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


# 手动计算学习曲线函数
def manual_learning_curve(X, y, train_sizes, cv=8):
    n_samples = len(X)
    train_sizes_abs = np.round(train_sizes * n_samples).astype(int)

    train_scores = np.zeros((len(train_sizes_abs), cv))
    test_scores = np.zeros((len(train_sizes_abs), cv))

    cv_splitter = ShuffleSplit(n_splits=cv, test_size=0.3, random_state=SEED)  # 使用固定随机种子

    for i, train_size in enumerate(train_sizes_abs):
        print(f"Processing train size: {train_size}/{n_samples} samples")

        for j, (train_idx, test_idx) in enumerate(cv_splitter.split(X)):
            print(f"  Fold {j + 1}/{cv}")

            if train_size < len(train_idx):
                # 使用固定随机种子确保样本选择一致性
                np.random.seed(SEED + i * 100 + j)  # 为每个折叠使用不同但确定的种子
                train_subset_idx = np.random.choice(train_idx, train_size, replace=False)
            else:
                train_subset_idx = train_idx

            X_train_fold = X.iloc[train_subset_idx]
            y_train_fold = y.iloc[train_subset_idx]
            X_test_fold = X.iloc[test_idx]
            y_test_fold = y.iloc[test_idx]

            # Ensure feature consistency
            common_features = list(set(X_train_fold.columns) & set(X_test_fold.columns))
            X_train_fold = X_train_fold[common_features]
            X_test_fold = X_test_fold[common_features]

            dtrain = xgb.DMatrix(X_train_fold, label=y_train_fold)
            dtest = xgb.DMatrix(X_test_fold, label=y_test_fold)

            # 确保使用固定随机种子
            local_params = params.copy()
            local_params['seed'] = SEED + i * 100 + j

            model = xgb.train(
                local_params,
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
train_sizes = np.linspace(0.2, 1.0, 5)  # Use fewer points to save time

# 计算学习曲线
print("Computing learning curves for all features...")
train_sizes_all, train_scores_all, test_scores_all = manual_learning_curve(
    X_train, y_train, train_sizes, cv=3)  # Reduce CV folds to save time

print("Computing learning curves for top features...")
train_sizes_top, train_scores_top, test_scores_top = manual_learning_curve(
    X_train_top, y_train, train_sizes, cv=3)  # Reduce CV folds to save time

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

feature_ratio = len(top_features) / len(used_features) if len(used_features) > 0 else 0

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
ax.set_ylabel("RMSE Gap (Validation - Train)", fontsize=12, fontname="Arial")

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