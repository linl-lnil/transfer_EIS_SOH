import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# 1. 读取 Excel 中的数据（假设同一张表里已经包含 EIS 频率列、SOC、SOH 等）
file_path = r'C:\Users\12561\Desktop\EIS_data\EIS_DRT_data\Cell 9\allEIS\Cell9_EIS_DRT_correlation_divided\Cell9_EIS_DRT_correlation13-16.xlsx'
df_merged = pd.read_excel(file_path)

# 2. 需要的 EIS 特征列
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
    # 'peakTime_5', 'peakValue_5', 'peakArea_5', 'leftHalfWidthTime_5', 'rightHalfWidthTime_5', 'l_r_difference_5',
    'peakDifferences_1', 'peakDifferences_2', 'peakDifferences_3',
    # 'peakDifferences_4'
]

# 3. 定义需要分析的 SOC 水平
soc_levels = [0, 10, 30, 50, 70, 90, 100]

# 4. 初始化一个空的 DataFrame 来存储相关系数
corr_results = pd.DataFrame(index=eis_features, columns=[f'SOC={soc}%' for soc in soc_levels])

# 5. 遍历每个 SOC 水平，计算 EIS 特征与 SOH 的 Spearman 相关系数
for soc in soc_levels:
    # 5.1 过滤出当前 SOC 的数据
    df_soc = df_merged[df_merged['SOC'] == soc].copy()

    # 5.2 选择需要计算相关性的列
    cols_for_corr = eis_features + ['SOH']
    df_corr = df_soc[cols_for_corr].copy()

    # 5.3 数据处理步骤
    # a. 确保所有特征列都是数值类型
    df_corr[eis_features] = df_corr[eis_features].apply(pd.to_numeric, errors='coerce')
    df_corr['SOH'] = pd.to_numeric(df_corr['SOH'], errors='coerce')

    # b. 删除所有常数列（标准差为零）以及含有缺失值的行
    df_corr = df_corr.dropna().loc[:, df_corr.apply(pd.Series.nunique) != 1]

    # 5.4 计算 Spearman 相关系数
    corr_series = df_corr[eis_features].corrwith(df_corr['SOH'], method='spearman')

    # 5.5 将结果存储到 corr_results 中
    corr_results[f'SOC={soc}%'] = corr_series

# 6. 打印相关系数结果
# print("各 SOC 下 EIS 特征与 SOH 的 Spearman 相关系数:")
print(corr_results)

# 7. 可视化相关系数矩阵

# plt.figure(figsize=(20, max(10, len(eis_features) * 0.3)))  # 根据特征数量调整图形高度
plt.figure(figsize=(6, 12))

# 定义颜色映射
cmap = sns.diverging_palette(240, 10, as_cmap=True)

# 创建热图
ax = sns.heatmap(
    corr_results,
    annot=True,
    fmt=".2f",
    cmap=cmap,
    cbar=True,
    vmin=-1, vmax=1,
    # linewidths=0.5,
    # linecolor='gray',
    square=False,
    annot_kws={"size": 6, "fontname": "Arial"}
)

# 设置标题
plt.title("Spearman correlation coefficient", fontsize=12, fontname="Arial")

# 设置轴标签的字体
plt.xticks(fontname="Arial", fontsize=8, rotation=45, ha='right')
plt.yticks(fontname="Arial", fontsize=8, rotation=0)

plt.tight_layout()
# plt.show()

# 8. 保存图像
save_dir = r"C:\Users\12561\Desktop\EIS_data\EIS_DRT_data\Cell 9\allEIS\EIS_frequency\correlation"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

save_path = os.path.join(save_dir, "Cell9_Spearman_Per_SOC_11-16.png")
try:
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    print(f"图像已成功保存至: {save_path}")
except Exception as e:
    print(f"保存图像时出错: {e}")