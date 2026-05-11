import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import numpy as np
import matplotlib.font_manager as fm

# 1. 读取 Excel 中的数据（假设同一张表里已经包含 EIS 频率列、SOC、SOH 等）
file_path = r'C:\Users\12561\Desktop\EIS_data\EIS_DRT_data\Cell 10\allEIS\Cell10_EIS_DRT_correlation.xlsx'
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

# 3. 表中既有 `SOC` 又有 `SOH`
#    先只选择 SOC=100 的行
df_50 = df_merged[df_merged['SOC'] ==100].copy()

# 4. 我们想做相关性的列 = EIS 特征 + ['SOH']
cols_for_corr = eis_features + ['SOH']
df_corr = df_50[cols_for_corr].copy()

# 数据处理步骤
# a. 确保所有特征列都是数值类型
df_corr[eis_features] = df_corr[eis_features].apply(pd.to_numeric, errors='coerce')
# b. 删除所有常数列（标准差为零）
df_corr = df_corr.loc[:, df_corr.apply(pd.Series.nunique) != 1]

# # 5.1 计算 Pearson 相关系数矩阵
# corr_matrix = df_corr.corr()

# 5.2 计算 Spearman 相关系数矩阵
corr_matrix = df_corr.corr(method='spearman')

# 将除对角线外，相关系数为 1 或 -1 的值设为 NaN
# 首先，创建一个布尔矩阵，标识哪些值需要被设为 NaN
lower_tri_mask = np.tril(np.ones(corr_matrix.shape, dtype=bool), k=0)  # 不包括对角线
# 使用掩码过滤相关系数矩阵，只处理下三角部分
lower_tri = corr_matrix.where(lower_tri_mask)
# 创建一个布尔矩阵，标识下三角（不包括对角线）中相关系数为 1 或 -1 的位置
off_diag_mask = (lower_tri == 1) | (lower_tri == -1)
# 排除对角线上的 1
diag_mask = np.eye(corr_matrix.shape[0], dtype=bool)
threshold = 1e-20
off_diag_mask = ((lower_tri > 1 - threshold) | (lower_tri < -1 + threshold)) & ~diag_mask
corr_matrix = corr_matrix.mask(off_diag_mask)

# 6. 提取与 SOH 的相关系数（除去 SOH 自身）
corr_with_soh = corr_matrix['SOH'].drop('SOH')
print(corr_with_soh)

# 7. 可视化相关系数矩阵

# 创建上三角掩码，只隐藏上三角部分（不包括对角线）
mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

plt.figure(figsize=(12, 10))

# 定义颜色映射并设置 NaN 的颜色
cmap = sns.color_palette("PuOr", as_cmap=True)
cmap.set_bad(color=(1, 1, 1, 0))  # 设置为透明

# 创建热图
ax = sns.heatmap(
    corr_matrix,
    mask=mask,  # 仅隐藏上三角（保留下三角和对角线）
    annot=True,
    fmt=".2f",
    cmap='coolwarm',
    annot_kws={"size":6, "fontname": "Arial"},  # 设置注释的字体
    cbar=True,
    vmin=-1, vmax=1,
    square=True
)

# 设置标题
plt.title("Cell10_SOC=100%", fontsize=10, fontname="Arial")

# 遍历热图中的所有文本对象，调整字体和位置
for text in ax.texts:
    text.set_fontname("Arial")
    text.set_fontsize(6)
    # # 如果值为 NaN，不显示文本
    # if text.get_text() in ['1.00', '-1.00']:
    #     text.set_text('')

# 调整轴标签的字体
plt.xticks(fontname="Arial", fontsize=8, rotation=45, ha='right')
plt.yticks(fontname="Arial", fontsize=8, rotation=0)

plt.tight_layout()
# plt.show()

# 8. 保存图像
save_dir = r"C:\Users\12561\Desktop\EIS_data\EIS_DRT_data\Cell 10\allEIS\EIS_frequency\correlation"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

save_path = os.path.join(save_dir, "Cell10_Spearman_100SOC.png")
try:
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    print(f"图像已成功保存至: {save_path}")
except Exception as e:
    print(f"保存图像时出错: {e}")
