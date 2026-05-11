import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# 1. 读取 Excel 中的数据
file_path = r'C:\Users\12561\Desktop\EIS_data\EIS_DRT_data\Cell 9\allEIS\Cell9_EIS_DRT_correlation_divided\Cell9_EIS_DRT_correlation1-12.xlsx'
df_merged = pd.read_excel(file_path)

# 2. 需要的 EIS 特征列（保持不变）
eis_features = [
    'f1_Freq', 'f1_Real', 'f1_Imag',
    'f2_Freq', 'f2_Real', 'f2_Imag',
    'f3_Freq', 'f3_Real', 'f3_Imag',
    'f4_Freq', 'f4_Real', 'f4_Imag',
    'f5_Freq', 'f5_Real', 'f5_Imag',
    'peakTime_1', 'peakValue_1', 'peakArea_1', 'leftHalfWidthTime_1', 'rightHalfWidthTime_1', 'l_r_difference_1',
    'peakTime_2', 'peakValue_2', 'peakArea_2', 'leftHalfWidthTime_2', 'rightHalfWidthTime_2', 'l_r_difference_2',
    'peakTime_3', 'peakValue_3', 'peakArea_3', 'leftHalfWidthTime_3', 'rightHalfWidthTime_3', 'l_r_difference_3',
    'peakTime_4', 'peakValue_4', 'peakArea_4', 'leftHalfWidthTime_4', 'rightHalfWidthTime_4', 'l_r_difference_4',
    'peakDifferences_1', 'peakDifferences_2', 'peakDifferences_3',
]

# 3. 定义需要分析的 SOC 水平
soc_levels = [0, 10, 30, 50, 70, 90, 100]

# 4. 初始化存储相关系数的 DataFrame
corr_results = pd.DataFrame(index=eis_features, columns=[f'SOC={soc}%' for soc in soc_levels])

# 5. 计算 Kendall 相关系数
for soc in soc_levels:
    # 5.1 过滤当前 SOC 数据
    df_soc = df_merged[df_merged['SOC'] == soc].copy()

    # 5.2 选择相关性分析的列
    cols_for_corr = eis_features + ['SOH']
    df_corr = df_soc[cols_for_corr].copy()

    # 5.3 数据处理
    df_corr[eis_features] = df_corr[eis_features].apply(pd.to_numeric, errors='coerce')
    df_corr['SOH'] = pd.to_numeric(df_corr['SOH'], errors='coerce')
    df_corr = df_corr.dropna().loc[:, df_corr.apply(pd.Series.nunique) != 1]  # 删除常数列和缺失值

    # 5.4 计算 Kendall 相关系数（唯一修改点）
    corr_series = df_corr[eis_features].corrwith(df_corr['SOH'], method='kendall')

    # 5.5 存储结果
    corr_results[f'SOC={soc}%'] = corr_series

# 6. 打印结果
print(corr_results)

# 7. 可视化热图
plt.figure(figsize=(6, 12))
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

# 8. 保存图像
save_dir = r"C:\Users\12561\Desktop\EIS_data\EIS_DRT_data\Cell 9\allEIS\EIS_frequency\correlation"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

save_path = os.path.join(save_dir, "Cell9_Kendall_Per_SOC_1-12.png")  # 修改文件名
try:
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    print(f"图像已成功保存至: {save_path}")
except Exception as e:
    print(f"保存图像时出错: {e}")