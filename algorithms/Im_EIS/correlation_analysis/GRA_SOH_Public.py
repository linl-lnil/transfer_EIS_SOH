import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


def grey_relational_analysis(df, feature_cols, target_col='SOH', rho=0.5):
    """
    执行灰色关联分析(GRA)
    参数:
    df: 包含特征和目标变量的DataFrame
    feature_cols: 特征列名列表
    target_col: 目标变量列名(默认为'SOH')
    rho: 分辨系数(默认为0.5)
    返回:
    关联度DataFrame
    """
    # 提取数据并转为numpy数组
    data = df[feature_cols + [target_col]].copy()
    data = data.apply(pd.to_numeric, errors='coerce').dropna()

    # 数据标准化(极差变换)
    normalized_data = pd.DataFrame()
    for col in data.columns:
        min_val = data[col].min()
        max_val = data[col].max()
        if max_val == min_val:  # 避免常数列导致的除零错误
            normalized_data[col] = 0
        else:
            normalized_data[col] = (data[col] - min_val) / (max_val - min_val)

    # 设置参考序列(目标变量)和比较序列(特征变量)
    reference_series = normalized_data[target_col].values
    comparison_matrix = normalized_data[feature_cols].values

    # 计算绝对差值
    n_features = len(feature_cols)
    n_samples = len(reference_series)
    absolute_diff = np.zeros((n_features, n_samples))

    for i in range(n_features):
        for j in range(n_samples):
            absolute_diff[i, j] = abs(reference_series[j] - comparison_matrix[j, i])

    # 求最小差值和最大差值
    min_diff = absolute_diff.min()
    max_diff = absolute_diff.max()

    # 计算关联系数
    grey_coef = np.zeros_like(absolute_diff)
    for i in range(n_features):
        for j in range(n_samples):
            grey_coef[i, j] = (min_diff + rho * max_diff) / (absolute_diff[i, j] + rho * max_diff)

    # 计算关联度
    grey_grade = np.mean(grey_coef, axis=1)

    # 创建关联度DataFrame
    result_df = pd.DataFrame({
        'Feature': feature_cols,
        'Grey_Relational_Grade': grey_grade
    })

    # 按关联度降序排序
    result_df = result_df.sort_values('Grey_Relational_Grade', ascending=False)

    return result_df


# 读取数据
file_path = r'C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\511_EIS_state_V_25C01\511_EIS_state_V_25C01_EIS_DRT_correlation_re.xlsx'
df_merged = pd.read_excel(file_path)

# 定义特征列(使用与原代码相同的特征列)
eis_features = [
    'f1_Freq', 'f1_Real', 'f1_Imag', 'f1_abs',
    'f2_Freq', 'f2_Real', 'f2_Imag', 'f2_abs',
    'f3_Freq', 'f3_Real', 'f3_Imag', 'f3_abs',
    'f4_Freq', 'f4_Real', 'f4_Imag', 'f4_abs',
    'f5_Freq', 'f5_Real', 'f5_Imag', 'f5_abs',
    'peakValue_1', 'peakTime_1', 'leftBaseline_1', 'rightBaseline_1', 'leftHalfWidthTime_1', 'rightHalfWidthTime_1',
    'peakArea_1', 'l_r_difference_1',
    'peakValue_1.5', 'peakTime_1.5', 'leftBaseline_1.5', 'rightBaseline_1.5', 'leftHalfWidthTime_1.5',
    'rightHalfWidthTime_1.5', 'peakArea_1.5', 'l_r_difference_1.5',
    'peakValue_2', 'peakTime_2', 'leftBaseline_2', 'rightBaseline_2', 'leftHalfWidthTime_2', 'rightHalfWidthTime_2',
    'peakArea_2', 'l_r_difference_2',
    'peakValue_2.5', 'peakTime_2.5', 'leftBaseline_2.5', 'rightBaseline_2.5', 'leftHalfWidthTime_2.5',
    'rightHalfWidthTime_2.5', 'peakArea_2.5', 'l_r_difference_2.5',
    'peakValue_3', 'peakTime_3', 'leftBaseline_3', 'rightBaseline_3', 'leftHalfWidthTime_3', 'rightHalfWidthTime_3',
    'peakArea_3', 'l_r_difference_3',
    'peakValue_4', 'peakTime_4', 'leftBaseline_4', 'rightBaseline_4', 'leftHalfWidthTime_4', 'rightHalfWidthTime_4',
    'peakArea_4', 'l_r_difference_4',
]
available_features = [feature for feature in eis_features if feature in df_merged.columns]

# 执行灰色关联分析
gra_results = grey_relational_analysis(df_merged, available_features)

# 打印结果
print("灰色关联分析结果:")
print(gra_results)

# 可视化关联度(Top 20特征)
plt.figure(figsize=(10, 12))
top_features = gra_results.head(20)
sns.barplot(x='Grey_Relational_Grade', y='Feature', data=top_features)
plt.title('Top 20 Features by Grey Relational Grade', fontsize=12)
plt.xlabel('Grey Relational Grade', fontsize=10)
plt.ylabel('Features', fontsize=10)
plt.tight_layout()

# 保存路径
save_dir = r"C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\511_EIS_state_V_25C01\correlation"
os.makedirs(save_dir, exist_ok=True)

# 保存图片
img_path = os.path.join(save_dir, "511_EIS_state_V_25C01_GRA_results.png")
plt.savefig(img_path, dpi=600, bbox_inches='tight')
print(f"GRA分析图像已保存至: {img_path}")

# 保存表格
table_path = os.path.join(save_dir, "511_EIS_state_V_25C01_GRA_results.xlsx")
gra_results.to_excel(table_path, index=False)
print(f"GRA分析表格已保存至: {table_path}")

# 将GRA结果与相关性分析结果合并比较
corr_methods = ['kendall', 'spearman', 'pearson']
corr_df_all = pd.DataFrame(index=available_features)

for method in corr_methods:
    corr_series = df_merged[available_features].corrwith(df_merged['SOH'], method=method)
    corr_df_all[method.capitalize()] = corr_series

# 添加GRA结果
corr_df_all['GRA'] = pd.Series(dict(zip(gra_results['Feature'], gra_results['Grey_Relational_Grade'])))

# 保存综合结果
compare_path = os.path.join(save_dir, "511_EIS_state_V_25C01_Correlation_GRA_Compare.xlsx")
corr_df_all.to_excel(compare_path)
print(f"综合比较结果已保存至: {compare_path}")