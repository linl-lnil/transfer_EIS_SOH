import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# 1. 读取 Excel 中的数据（假设同一张表里已经包含 EIS 频率列、SOC、SOH 等）
file_path = r'C:\Users\12561\Desktop\EIS_data\EIS_DRT_data\Cell 9\allEIS\Cell9_EIS_DRT_correlation.xlsx'
df_merged = pd.read_excel(file_path)

# 2. 需要的 EIS 特征列
eis_features = [
    'f1_Freq', 'f1_Real', 'f1_Imag',
    'f2_Freq', 'f2_Real', 'f2_Imag',
    'f3_Freq', 'f3_Real', 'f3_Imag',
    'f4_Freq', 'f4_Real', 'f4_Imag',
    'f5_Freq', 'f5_Real', 'f5_Imag'
]

# 3. 表中既有 `SOC` 又有 `SOH`
#    先只选择 SOC=50 的行
df_50 = df_merged[df_merged['SOC'] == 100].copy()

# 4. 我们想做相关性的列 = EIS 特征 + ['SOH']
cols_for_corr = eis_features + ['SOH']
df_corr = df_50[cols_for_corr].copy()

# 如果有可能存在空值或数据类型问题，可在此处清洗或转换
# df_corr.dropna(inplace=True)
# df_corr[eis_features] = df_corr[eis_features].astype(float)

# # 5.1 计算 Pearson 相关系数矩阵
# corr_matrix = df_corr.corr()

# 5.2 计算 Spearman 相关系数矩阵
corr_matrix = df_corr.corr(method='spearman')

# 6. 提取与 SOH 的相关系数（除去 SOH 自身）
corr_with_soh = corr_matrix['SOH'].drop('SOH')
# print("与 SOH 的 Pearson 相关系数：")
# print("与 SOH 的 Spearman 相关系数：")
print(corr_with_soh)

# 7. 可视化相关系数矩阵
plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='PuOr', fmt=".2f")  #colormaps(coolwarm/BuPu/PuOr/twilight_shifted)
plt.title("Cell9_SOC=100%")
plt.show()

# # 8. 保存图像
# save_dir = r"C:\Users\12561\Desktop\EIS_data\EIS_DRT_data\Cell 9\allEIS\EIS_frequency\correlation"
# if not os.path.exists(save_dir):
#     os.makedirs(save_dir)
#
# save_path = os.path.join(save_dir, "Cell9_Spearman_100SOC.png")
# try:
#     plt.savefig(save_path, dpi=300, bbox_inches='tight')
#     print(f"图像已成功保存至: {save_path}")
# except Exception as e:
#     print(f"保存图像时出错: {e}")
