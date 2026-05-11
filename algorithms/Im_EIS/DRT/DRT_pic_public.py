import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import matplotlib as mpl
# --- 修改1：引入 colorsys 和 mcolors ---
import colorsys
import matplotlib.colors as mcolors

# -------------------------------------

# # 设置颜色映射（根据老化程度）
# cmap = plt.cm.cividis  # 使用 Viridis 色带
# normalize = Normalize(vmin=1, vmax=261)  # 假设总共有 261 轮
mpl.rcParams['font.weight'] = 'bold'
mpl.rcParams['axes.labelweight'] = 'bold'
mpl.rcParams['axes.titleweight'] = 'bold'

plt.rcParams.update({
    'font.size': 12,  # 默认字体大小
    'axes.titlesize': 12,  # 标题大小
    'axes.labelsize': 12,  # 坐标轴标签大小
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'font.family': 'Arial',
})

# 保持原路径不变
save_dir = r"C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\DRT-data\figure\final"
# 自动创建目录（如果不存在）
if not os.path.exists(save_dir):
    try:
        os.makedirs(save_dir)
    except OSError:
        pass  # 如果无法创建（如父目录不存在），后续保存可能会报错，但保持原逻辑


# --- 修改2：添加创建 HSL 鲜艳渐变的函数 (对应图中的 HSL Space Interpolation) ---
def create_vibrant_cmap(color_start_hex, color_end_hex, n_steps=256):
    """
    在 HSL 空间中插值，生成鲜艳的过渡色（避免中间发灰）。
    """
    # 1. Hex 转 RGB
    rgb_start = mcolors.hex2color(color_start_hex)
    rgb_end = mcolors.hex2color(color_end_hex)

    # 2. RGB 转 HSL
    hls_start = colorsys.rgb_to_hls(*rgb_start)
    hls_end = colorsys.rgb_to_hls(*rgb_end)

    h1, l1, s1 = hls_start
    h2, l2, s2 = hls_end

    # 3. 调整色相 Hue 路径 (寻找最短路径，确保经过鲜艳区域)
    if abs(h1 - h2) > 0.5:
        if h1 > h2:
            h2 += 1.0
        else:
            h1 += 1.0

    # 4. 生成插值
    h_steps = np.linspace(h1, h2, n_steps) % 1.0
    l_steps = np.linspace(l1, l2, n_steps)
    s_steps = np.linspace(s1, s2, n_steps)

    # 5. HSL 转回 RGB 并创建 colormap
    rgb_colors = [colorsys.hls_to_rgb(h, l, s) for h, l, s in zip(h_steps, l_steps, s_steps)]
    return mcolors.LinearSegmentedColormap.from_list("vibrant_hsl", rgb_colors)


# -------------------------------------------------------------------------

def select_files():
    """手动选择多个文件"""
    Tk().withdraw()  # 隐藏Tk窗口
    files = filedialog.askopenfilenames(
        title="Select CSV files",
        filetypes=[("CSV files", "*.csv")],
    )
    return list(files)


def plot_drt_curves(files):
    """批量绘制 DRT 曲线"""
    fig, ax = plt.subplots(figsize=(6, 4.5))  # 创建图形和轴对象
    # 初始化存储轮次的列表
    round_numbers = []

    # 第一遍遍历文件：提取所有轮次编号
    for file in files:
        filename = os.path.basename(file)
        try:
            round_number = int(filename.split('_')[1].split('.')[0])
            round_numbers.append(round_number)
        except (IndexError, ValueError):
            continue

    # 动态设置颜色映射范围
    if not round_numbers:
        print("No valid round numbers found!")
        return

    vmin, vmax = min(round_numbers), max(round_numbers)

    # --- 修改3：应用图片中的配色方案 ---
    # 方案 A: 黄色 -> 紫色 (对应图中 #F9EBA8 到 #8982BB)
    color_start = "#F9EBA8"
    color_end = "#8982BB"

    # 如果你想用那个蓝色的方案 (图 image_5686ca)，请取消下面两行的注释：
    # color_start = "#CBE7F0"
    # color_end = "#8982BB"

    cmap = create_vibrant_cmap(color_start, color_end)
    # -------------------------------

    normalize = Normalize(vmin=vmin, vmax=vmax)

    for file in files:
        # 提取轮次编号
        filename = os.path.basename(file)
        try:
            round_number = int(filename.split('_')[1].split('.')[0])  # 提取轮次编号
        except (IndexError, ValueError):
            print(f"Skipping file: {filename}, unable to extract round number")
            continue

        # 读取CSV文件
        try:
            data = pd.read_csv(file)
        except Exception as e:
            print(f"Skipping file: {filename}, failed to read: {e}")
            continue

        # 确保文件包含有效的 DRT 数据
        if 'Column1' not in data.columns or 'Column2' not in data.columns:
            print(f"Skipping file: {filename}, missing 'Column1' or 'Column2' column")
            continue

        # 提取频率和 DRT 值
        time = data['Column1']
        drt = data['Column2']

        # 绘制曲线，使用颜色表示轮次（老化程度）
        color = cmap(normalize(round_number))
        ax.plot(time, drt, label=f"{round_number}th", color=color, alpha=0.8)

    # 添加颜色条
    sm = ScalarMappable(cmap=cmap, norm=normalize)
    sm.set_array([])  # 设置可映射数据为空（仅用于显示颜色条）
    cbar = fig.colorbar(sm, ax=ax, orientation="vertical", pad=0.02)
    cbar.set_label("number of cycles", fontsize=12)

    # 图形美化
    ax.set_xscale('log')  # 时间通常使用对数坐标
    ax.set_xlabel(r"$\tau$ / s", fontsize=12) # 横坐标：时间，单位秒
    ax.set_ylabel(r"$\gamma(\ln\tau)$ / $\Omega$", fontsize=12)  # 纵坐标：DRT，单位欧姆
    # ax.set_title("DRT Curves", fontsize=14)  # 图标题
    # ax.grid(True, linestyle='--', alpha=0.6)

    fig.tight_layout()
    fig_path_base = os.path.join(save_dir, "public_521")

    # 添加保存时的错误处理，防止路径不存在报错
    try:
        fig.savefig(fig_path_base + ".tif", dpi=600, bbox_inches='tight')
        fig.savefig(fig_path_base + ".svg", bbox_inches='tight')
        fig.savefig(fig_path_base + ".png", dpi=600, bbox_inches='tight')
        print(f"图像保存成功：{fig_path_base}.tif 和 .svg")
    except Exception as e:
        print(f"保存图像失败: {e}")

    fig.tight_layout()
    plt.show()


def main():
    print("Please select CSV files...")
    files = select_files()
    if not files:
        print("No files selected, exiting.")
        return

    print(f"{len(files)} files selected. Starting to plot...")
    plot_drt_curves(files)
    print("Plotting completed!")


if __name__ == "__main__":
    main()