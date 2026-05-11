import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import tkinter as tk
from tkinter import filedialog
import os

# 绘制公开数据集的DRT峰值划分和特征提取图，需要手动选择DRT文件（单个）

# --- 1. 全局字体与绘图风格设置 ---
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['xtick.major.width'] = 1.5
plt.rcParams['ytick.major.width'] = 1.5
plt.rcParams['lines.linewidth'] = 2.0

# --- 2. 配色方案 ---
COLORS = {
    'line_black': '#000000',
    'grid_grey': '#D4D4D4',

    # Pair 1: Yellow/Orange (对应峰 1)
    'p1_dark': '#F6AF3A',
    'p1_light': '#F9EBA8',

    # Pair 2: Pink/Red (对应峰 2)
    'p2_dark': '#EB4A59',
    'p2_light': '#F5BFCB',

    # Pair 3: Blue (对应峰 3, 4)
    'p3_dark': '#70B2DA',
    'p3_light': '#CBE7F0',

    # Pair 4: Purple (对应峰 5, 6)
    'p4_dark': '#8982BB',
    'p4_light': '#C8C4E0'
}

PEAK_COLORS = [
    {'dark': COLORS['p1_dark'], 'light': COLORS['p1_light']},  # Index 0
    {'dark': COLORS['p2_dark'], 'light': COLORS['p2_light']},  # Index 1
    {'dark': COLORS['p3_dark'], 'light': COLORS['p3_light']},  # Index 2
    {'dark': COLORS['p4_dark'], 'light': COLORS['p4_light']}  # Index 3
]


def analyze_visualize_save_final():
    # --- 3. 文件选择 ---
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="Select DRT Data",
        filetypes=[("Data Files", "*.txt *.csv"), ("All Files", "*.*")]
    )

    if not file_path:
        print("No file selected.")
        return

    # --- 4. 数据读取 ---
    try:
        data = pd.read_csv(file_path, skiprows=3, header=None, sep=',', engine='python')
        data = data.iloc[:, :2].apply(pd.to_numeric, errors='coerce').dropna()
        time = data.iloc[:, 0].values
        signal = data.iloc[:, 1].values
    except Exception as e:
        print(f"Error reading file: {e}")
        return

    # --- 5. 寻峰 ---
    peaks, _ = find_peaks(signal, prominence=0.01)
    if len(peaks) == 0:
        print("No peaks found.")
        return

    # --- 6. 绘图初始化 ---
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5), constrained_layout=True)

    # 计算数据范围
    y_data_min, y_data_max = min(signal), max(signal)
    x_data_min, x_data_max = min(time), max(time)

    # 计算 Y 轴显示的上下限（添加 10% 边距）
    y_range = y_data_max - y_data_min
    y_view_min = y_data_min - y_range * 0.05
    y_view_max = y_data_max + y_range * 0.15

    # 计算 X 轴显示的上下限（Log scale 边距）
    x_view_min = x_data_min * 0.8
    x_view_max = x_data_max * 1.2

    # 子图基础设置
    for ax in axes:
        # 主曲线
        ax.semilogx(time, signal, '-', color=COLORS['line_black'], linewidth=2.5, label='DRT Signal', zorder=2)

        # 标签
        ax.set_xlabel(r"$\tau$ / s", fontweight='bold', fontsize=12)
        ax.set_ylabel(r"$\gamma(\tau)\;/\;\Omega$", fontweight='bold', fontsize=12)

        # 边框
        for spine in ax.spines.values():
            spine.set_color('black')
            spine.set_visible(True)

        # 设置带有边距的坐标轴范围
        ax.set_ylim(bottom=y_view_min, top=y_view_max)
        ax.set_xlim(left=x_view_min, right=x_view_max)

    # 获取当前视图的 X 轴左边界 (用于画垂线相交到轴)
    current_xlim_left = x_view_min
    current_ylim_bottom = y_view_min

    # --- 7. 特征可视化循环 ---
    # 定义颜色索引映射：
    # 峰索引 i: 0 -> 颜色0
    # 峰索引 i: 1 -> 颜色1
    # 峰索引 i: 2, 3 -> 颜色2
    # 峰索引 i: 4, 5 -> 颜色3
    color_map_indices = [0, 1, 2, 2, 3, 3]

    for i, peak_idx in enumerate(peaks):
        # === 核心修改：自定义颜色分配逻辑 ===
        if i < len(color_map_indices):
            c_idx = color_map_indices[i]
            color_pair = PEAK_COLORS[c_idx]
        else:
            # 如果峰的数量超过6个，超出部分按默认循环处理，防止报错
            color_pair = PEAK_COLORS[i % len(PEAK_COLORS)]

        c_dark = color_pair['dark']
        c_light = color_pair['light']

        peak_val = signal[peak_idx]
        peak_t = time[peak_idx]

        # 寻找边界
        left_idx = 0
        for k in range(peak_idx - 1, 0, -1):
            if signal[k] <= signal[k - 1] and signal[k] <= signal[k + 1]:
                left_idx = k
                break
        right_idx = len(signal) - 1
        for k in range(peak_idx + 1, len(signal) - 1):
            if signal[k] <= signal[k - 1] and signal[k] <= signal[k + 1]:
                right_idx = k
                break
        t_left, y_left = time[left_idx], signal[left_idx]
        t_right, y_right = time[right_idx], signal[right_idx]

        first = (i == 0)

        # === 子图 1: 峰值 + 垂线 ===
        axes[0].vlines(x=peak_t, ymin=current_ylim_bottom, ymax=peak_val, colors=c_dark,
                       linestyles='--', linewidth=1.5, alpha=0.8, zorder=3)
        axes[0].hlines(y=peak_val, xmin=current_xlim_left, xmax=peak_t, colors=c_dark,
                       linestyles='--', linewidth=1.5, alpha=0.8, zorder=3)

        axes[0].plot(peak_t, peak_val, 'o', color=c_dark, markersize=14,
                     label='Peak Max' if first else "", zorder=5)

        # === 子图 2: 边界 (加粗增强) ===
        axes[1].plot(t_left, y_left, 'x', color=c_dark, markersize=14, markeredgewidth=5,
                     label='Minima Bounds' if first else "", zorder=5)
        axes[1].plot(t_right, y_right, 'x', color=c_dark, markersize=14, markeredgewidth=5, zorder=5)
        # 辅助线延伸到两端
        axes[1].hlines(y_left, x_view_min, t_left, colors=c_dark, linestyles=':', linewidth=1.5, alpha=0.8)
        axes[1].hlines(y_right, t_right, x_view_max, colors=c_dark, linestyles=':', linewidth=1.5, alpha=0.8)

        # === 子图 3: 宽度 ===
        axes[2].plot([t_left, t_right], [y_left, y_right], '--', color=c_dark, linewidth=2.0,
                     label='Base Width' if first else "", zorder=4)
        axes[2].vlines(peak_t, min(y_left, y_right), peak_val, colors=c_dark, linestyles='-', linewidth=1.5, zorder=4)

        # === 子图 4: 面积 ===
        area_indices = range(left_idx, right_idx + 1)
        axes[3].fill_between(time[area_indices], signal[area_indices], color=c_light, alpha=0.9,
                             label='Polarization Area' if first else "", zorder=3)
        axes[3].plot(time[area_indices], signal[area_indices], color=c_dark, linewidth=1.5, zorder=4)

    # --- 8. 图例差异化设置 ---
    for j, ax in enumerate(axes):
        if j == 0:
            # 子图1：保持下移，避开垂线
            ax.legend(loc='upper left', bbox_to_anchor=(0.02, 0.85),
                      frameon=False, fontsize=10, handletextpad=0.6)
        else:
            # 其他子图：恢复到左上角
            ax.legend(loc='upper left', bbox_to_anchor=(0.02, 0.98),
                      frameon=False, fontsize=10, handletextpad=0.6)

    # --- 9. 保存图形 ---
    file_dir = os.path.dirname(file_path)
    file_name = os.path.basename(file_path).split('.')[0]
    save_dir = os.path.join(file_dir, "Process_Results")
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    save_base = os.path.join(save_dir, f"{file_name}_Final")

    plt.savefig(f"{save_base}.jpg", dpi=600, bbox_inches='tight', format='jpg')
    print(f"Saved JPG: {save_base}.jpg")

    plt.savefig(f"{save_base}.svg", format='svg', bbox_inches='tight')
    print(f"Saved SVG: {save_base}.svg")

    plt.show()


if __name__ == "__main__":
    analyze_visualize_save_final()