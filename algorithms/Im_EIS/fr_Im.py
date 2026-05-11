import matplotlib.pyplot as plt
import pandas as pd
import tkinter as tk
from tkinter import filedialog

# 初始化tkinter界面
root = tk.Tk()
root.withdraw()  # 隐藏主窗口

# 手动选择16个CSV文件
file_paths = filedialog.askopenfilenames(filetypes=[("CSV Files", "*.csv")])

# 创建一个绘图窗口
plt.figure(figsize=(14, 10.5))

# 使用coolwarm渐变色，从橙色到蓝色
colors = plt.cm.coolwarm([i / 6 for i in range(7)])  # 使用coolwarm色系，颜色从橙色到蓝色
##labels = [f'Cycle {i+1}' for i in range(16)]
##labels = ['0% SOC', '10% SOC', '30% SOC', '50% SOC', '70% SOC', '90% SOC', '100% SOC']
labels = ['']

for i, file_path in enumerate(file_paths):
    # 读取数据文件
    data = pd.read_csv(file_path)

    # 假设文件有两列，分别为频率和阻抗数据
    freq = data.iloc[:, 0]
    zim = data.iloc[:, 1]

    # 绘制曲线
    plt.plot(freq, zim, marker='o', color=colors[i], linestyle='-', linewidth=2, label=labels[i])

# 设置对数刻度、标签和标题
plt.xscale('log')
plt.xlabel('Frequency (Hz)', fontname='Arial', fontsize=22)
plt.ylabel('Imaginary Impedance (Zim)', fontname='Arial', fontsize=22)
plt.title('Cell10_15', fontname='Arial', fontsize=22)
plt.legend(prop={'family': 'Arial'}, fontsize=22)
plt.show()