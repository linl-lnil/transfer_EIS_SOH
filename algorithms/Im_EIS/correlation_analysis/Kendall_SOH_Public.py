import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# 1. 读取 Excel 中的数据
file_path = r'C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\531_EIS_state_V_45C01\531_EIS_state_V_45C01_EIS_DRT_correlation.xlsx'
df_merged = pd.read_excel(file_path)

# 2. 需要的 EIS 特征列（保持不变）
eis_features = [
    'f1_Freq', 'f1_Real', 'f1_Imag', 'f1_abs',
    'f2_Freq', 'f2_Real', 'f2_Imag', 'f2_abs',
    'f3_Freq', 'f3_Real', 'f3_Imag', 'f3_abs',
    'f4_Freq', 'f4_Real', 'f4_Imag', 'f4_abs',
    'f5_Freq', 'f5_Real', 'f5_Imag', 'f5_abs',
    # 'peakDifferences_1', 'peakDifferences_2', 'peakDifferences_3', 'peakDifferences_4',
    'peakValue_1', 'peakTime_1', 'leftBaseline_1', 'rightBaseline_1', 'leftHalfWidthTime_1', 'rightHalfWidthTime_1', 'peakArea_1', 'l_r_difference_1',
    'peakValue_1.5', 'peakTime_1.5', 'leftBaseline_1.5', 'rightBaseline_1.5', 'leftHalfWidthTime_1.5', 'rightHalfWidthTime_1.5', 'peakArea_1.5', 'l_r_difference_1.5',
    'peakValue_2', 'peakTime_2', 'leftBaseline_2', 'rightBaseline_2', 'leftHalfWidthTime_2', 'rightHalfWidthTime_2', 'peakArea_2', 'l_r_difference_2',
    'peakValue_2.5', 'peakTime_2.5', 'leftBaseline_2.5', 'rightBaseline_2.5', 'leftHalfWidthTime_2.5', 'rightHalfWidthTime_2.5', 'peakArea_2.5', 'l_r_difference_2.5',
    'peakValue_3', 'peakTime_3', 'leftBaseline_3', 'rightBaseline_3', 'leftHalfWidthTime_3', 'rightHalfWidthTime_3', 'peakArea_3', 'l_r_difference_3',
    'peakValue_4', 'peakTime_4', 'leftBaseline_4', 'rightBaseline_4', 'leftHalfWidthTime_4', 'rightHalfWidthTime_4', 'peakArea_4', 'l_r_difference_4',
]

# 3. 确保仅使用存在于数据中的列
available_features = [feature for feature in eis_features if feature in df_merged.columns]
print(f"有效特征列: {available_features}")

# 4. 初始化存储相关系数的 DataFrame
corr_results = pd.DataFrame(index=available_features, columns=['Kendall Correlation'])

# 5. 选择相关性分析的列
cols_for_corr = available_features + ['SOH']
if 'SOH' not in df_merged.columns:
    raise KeyError("列 'SOH' 不存在于数据中，无法进行相关性分析。")
df_corr = df_merged[cols_for_corr].copy()

# 6. 数据处理
df_corr[available_features] = df_corr[available_features].apply(pd.to_numeric, errors='coerce')
df_corr['SOH'] = pd.to_numeric(df_corr['SOH'], errors='coerce')
df_corr = df_corr.dropna().loc[:, df_corr.apply(pd.Series.nunique) != 1]  # 删除常数列和缺失值

# 7. 计算 Kendall 相关系数
corr_series = df_corr[available_features].corrwith(df_corr['SOH'], method='kendall')

# 8. 存储结果
corr_results['Kendall Correlation'] = corr_series

# 9. 打印结果
print(corr_results)

# 10. 可视化热图
plt.figure(figsize=(6, len(available_features) * 0.5))  # 动态调整图像高度
cmap = sns.diverging_palette(240, 10, as_cmap=True)

ax = sns.heatmap(
    corr_results,
    annot=True,
    fmt=".2f",
    cmap=cmap,
    cbar=True,
    vmin=-1, vmax=1,
    square=False,
    annot_kws={"size": 6, "fontname": "Arial"}
)

plt.title("Kendall correlation coefficient", fontsize=12, fontname="Arial")  # 修改标题
plt.xticks(fontname="Arial", fontsize=8, rotation=45, ha='right')
plt.yticks(fontname="Arial", fontsize=8, rotation=0)
plt.tight_layout()

# 11. 保存相关性表格和图像
save_dir = r"C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\531_EIS_state_V_45C01\correlation"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# 保存图片
save_path_img = os.path.join(save_dir, "531_EIS_state_V_45C01_EIS_DRT_correlation_K.png")
try:
    plt.savefig(save_path_img, dpi=600, bbox_inches='tight')
    print(f"图像已成功保存至: {save_path_img}")
except Exception as e:
    print(f"保存图像时出错: {e}")

# 保存表格
save_path_table = os.path.join(save_dir, "531_EIS_state_V_45C01_EIS_DRT_correlation_table_K.xlsx")
try:
    corr_results.to_excel(save_path_table, index=True)
    print(f"表格已成功保存至: {save_path_table}")
except Exception as e:
    print(f"保存表格时出错: {e}")