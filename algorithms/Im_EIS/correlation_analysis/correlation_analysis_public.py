import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# 读取数据
file_path = r'C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\511_EIS_state_V_25C01\511_EIS_state_V_25C01_EIS_DRT_correlation_re.xlsx'
df_merged = pd.read_excel(file_path)

# 定义特征�?
eis_features = [
    'f1_Freq', 'f1_Real', 'f1_Imag', 'f1_abs',
    'f2_Freq', 'f2_Real', 'f2_Imag', 'f2_abs',
    'f3_Freq', 'f3_Real', 'f3_Imag', 'f3_abs',
    'f4_Freq', 'f4_Real', 'f4_Imag', 'f4_abs',
    'f5_Freq', 'f5_Real', 'f5_Imag', 'f5_abs',
    'peakValue_1', 'peakTime_1', 'leftBaseline_1', 'rightBaseline_1', 'leftHalfWidthTime_1', 'rightHalfWidthTime_1', 'peakArea_1', 'l_r_difference_1',
    'peakValue_1.5', 'peakTime_1.5', 'leftBaseline_1.5', 'rightBaseline_1.5', 'leftHalfWidthTime_1.5', 'rightHalfWidthTime_1.5', 'peakArea_1.5', 'l_r_difference_1.5',
    'peakValue_2', 'peakTime_2', 'leftBaseline_2', 'rightBaseline_2', 'leftHalfWidthTime_2', 'rightHalfWidthTime_2', 'peakArea_2', 'l_r_difference_2',
    'peakValue_2.5', 'peakTime_2.5', 'leftBaseline_2.5', 'rightBaseline_2.5', 'leftHalfWidthTime_2.5', 'rightHalfWidthTime_2.5', 'peakArea_2.5', 'l_r_difference_2.5',
    'peakValue_3', 'peakTime_3', 'leftBaseline_3', 'rightBaseline_3', 'leftHalfWidthTime_3', 'rightHalfWidthTime_3', 'peakArea_3', 'l_r_difference_3',
    'peakValue_4', 'peakTime_4', 'leftBaseline_4', 'rightBaseline_4', 'leftHalfWidthTime_4', 'rightHalfWidthTime_4', 'peakArea_4', 'l_r_difference_4',
]
available_features = [feature for feature in eis_features if feature in df_merged.columns]

# 准备数据
df_corr = df_merged[available_features + ['SOH']].copy()
df_corr = df_corr.apply(pd.to_numeric, errors='coerce').dropna()
df_corr = df_corr.loc[:, df_corr.apply(pd.Series.nunique) > 1]  # 删除常数�?

# 三种方法的相关系�?
methods = ['kendall', 'spearman', 'pearson']
corr_df_all = pd.DataFrame(index=available_features)

for method in methods:
    corr_series = df_corr[available_features].corrwith(df_corr['SOH'], method=method)
    corr_df_all[method.capitalize()] = corr_series

# 输出打印
print(corr_df_all)

# 可视化三种热�?
plt.figure(figsize=(12, len(available_features) * 0.35))
cmap = sns.diverging_palette(240, 10, as_cmap=True)

for i, method in enumerate(corr_df_all.columns):
    plt.subplot(1, 3, i + 1)
    sns.heatmap(
        corr_df_all[[method]],
        annot=True,
        fmt=".2f",
        cmap=cmap,
        cbar=(i == 2),
        vmin=-1, vmax=1,
        annot_kws={"size": 5, "fontname": "Arial"}
    )
    plt.title(f"{method} correlation", fontsize=10, fontname="Arial")
    plt.xticks(fontname="Arial", fontsize=8, rotation=45, ha='right')
    plt.yticks(fontname="Arial", fontsize=6, rotation=0)

plt.tight_layout()

# 保存路径
save_dir = r"C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\511_EIS_st  te_V_25C01\correlation"
os.makedirs(save_dir, exist_ok=True)

# 保存图片
img_path = os.path.join(save_dir, "511_EIS_state_V_25C01_EIS_DRT_correlation_compare_KSP.png")
plt.savefig(img_path, dpi=600, bbox_inches='tight')
print(f"图像已保存至: {img_path}")

# 保存表格
table_path = os.path.join(save_dir, "511_EIS_state_V_25C01_EIS_DRT_correlation_table_KSP.xlsx")
corr_df_all.to_excel(table_path)
print(f"表格已保存至: {table_path}")
