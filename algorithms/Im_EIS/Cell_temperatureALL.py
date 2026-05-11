import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from joypy import joyplot
from scipy.signal import find_peaks

# Path to the folder containing the data files
folder_path = r'C:\Users\12561\Desktop\Cell9_cycledata'

# Initialize an empty list to store temperature data and corresponding time data
temperature_data = []
time_data = []
file_labels = []

# 用于记录已处理的文件总数
file_count = 0

# 获取所有可能的 .xlsx 文件，排除临时文件 ~$
xlsx_files = [f for f in os.listdir(folder_path) if f.endswith('.xlsx') and not f.startswith('~$')]
xlsx_files.sort()  # 如需特定顺序，这里可以根据文件名进行排序

# Iterate through all valid .xlsx files in the folder
for i, file_name in enumerate(xlsx_files):
    # 打印正在处理的文件（第几个）
    print(f"正在处理第 {i + 1} 个数据文件: {file_name}")

    file_path = os.path.join(folder_path, file_name)
    try:
        # 读入 Excel 文件
        df = pd.read_excel(file_path, header=0)

        # 假设 time_column 对应第 3 列(C列,下标2)，temp_column 对应第 10 列(J列,下标9)
        time_column = df.iloc[:, 2]  # Column C
        temp_column = df.iloc[:, 9]  # Column J

        if time_column.empty or temp_column.empty:
            print(f"Warning: 空的时间列或温度列，跳过 {file_name}。")
            continue

        # 转换为 datetime
        parsed_time = pd.to_datetime(time_column)
        temperature_values = temp_column.values

        time_data.append(parsed_time)
        temperature_data.append(temperature_values)
        file_labels.append(file_name.replace('.xlsx', ''))

        file_count += 1

    except Exception as e:
        print(f"读取文件 {file_name} 出错: {e}")

# 若没有任何有效数据则退出
if len(time_data) == 0 or len(temperature_data) == 0:
    print("没有读取到有效数据，请检查文件格式或内容。")
else:
    # ==========================#
    # 图像 1：多重折线总览图   #
    # ==========================#
    plt.figure(figsize=(12, 6))
    for i, (t, temp) in enumerate(zip(time_data, temperature_data)):
        # 以与初始时间差(秒)作为 x 坐标
        time_diff = (t - t.iloc[0]).dt.total_seconds()
        plt.plot(time_diff, temp, label=file_labels[i])

    plt.title('Temperature vs Data Points (Multi-layer Line Plot)', fontsize=22)
    plt.xlabel('Time (seconds)', fontsize=18)
    plt.ylabel('Temperature (°C)', fontsize=18)
    plt.legend(title='Cycle', loc='upper right', fontsize=14)
    plt.tight_layout()
    plt.savefig('picture1.png')  # Save the plot as picture1.png
    plt.show()

    # ============================================#
    # 图像 1-子图版本：分别以 8×2 子图呈现各 RPT   #
    # ============================================#
    # 若数据文件数不超过16，则只画到实际数量即可；若超过16，可自行决定逻辑
    n_plots = len(temperature_data)
    max_plots = 16  # 最多显示16个子图
    n_plots = min(n_plots, max_plots)

    fig, axes = plt.subplots(8, 2, figsize=(24, 6), sharey=True)  # 2 行, 8 列
    axes = axes.flatten()  # 将 (2,8) 的数组拍平成一维方便遍历
    for i in range(n_plots):
        # 计算时间差
        time_diff = (time_data[i] - time_data[i].iloc[0]).dt.total_seconds()
        axes[i].plot(time_diff, temperature_data[i], label=file_labels[i])
        axes[i].set_title(f'{file_labels[i]}', fontsize=10)
        axes[i].set_xlabel('Time (s)', fontsize=8)
        axes[i].set_ylabel('Temp (°C)', fontsize=8)
        axes[i].legend(fontsize=8)

    # 对可能没有数据的子图隐藏坐标轴
    for j in range(n_plots, len(axes)):
        axes[j].axis('off')

    plt.suptitle('Temperature vs Data Points (Subplots: 1st ~ 16th)', fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('picture1_subplots.png')  # 保存子图形式的图
    plt.show()

    # ====================================================#
    # 图像 2：Ridgeline Plot（各循环温度分布的岭形图）    #
    # ====================================================#
    fig, axes = plt.subplots(figsize=(10, 6))
    joyplot(
        data=temperature_data,  # Temperature data for all cycles
        labels=file_labels,  # Labels for each distribution
        fade=True,
        ax=axes
    )
    plt.title('Temperature Distribution for Each Cycle (Ridgeline Plot)', fontsize=22)
    plt.xlabel('Temperature (°C)', fontsize=18)
    plt.ylabel('Density', fontsize=18)
    plt.tight_layout()
    plt.savefig('picture2.png')  # Save the ridgeline plot as picture2.png
    plt.show()
