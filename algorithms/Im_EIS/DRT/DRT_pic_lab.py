import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import matplotlib as mpl
# --- 修改 1: 引入 colorsys 库 ---
import colorsys
import matplotlib.colors as mcolors

# -------------------------------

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

# 请确保该目录存在，或者修改为你希望保存的路径
save_dir = r"C:\Users\12561\Desktop\EIS_data\EIS_DRT_data\figure\final"
# 如果目录不存在，创建它
if not os.path.exists(save_dir):
    os.makedirs(save_dir)


# --- 修改 2: 添加创建自定义 HSL 鲜艳色图的函数 ---
def create_vibrant_cmap(color_start_hex, color_end_hex, n_steps=256):
    """
    通过在 HSL 空间中插值，创建两个十六进制颜色之间的鲜艳渐变色图。
    它会自动选择色环上的最短路径，以避免浑浊的中间色。
    """
    # 1. 将 Hex 转换为 RGB (0-1 范围)
    rgb_start = mcolors.hex2color(color_start_hex)
    rgb_end = mcolors.hex2color(color_end_hex)

    # 2. 将 RGB 转换为 HSL (Hue, Saturation, Lightness)
    hls_start = colorsys.rgb_to_hls(*rgb_start)
    hls_end = colorsys.rgb_to_hls(*rgb_end)

    # 提取分量
    h1, l1, s1 = hls_start
    h2, l2, s2 = hls_end

    # --- 关键步骤：处理色相 (Hue) 插值的方向 ---
    # 我们希望走最短路径。如果两个颜色的色相角度相差超过 0.5 (即 180度)，
    # 我们就需要把其中一个角度加或减 1 (即 360度)，让它们靠得更近，确保跨越 0度线。
    if abs(h1 - h2) > 0.5:
        if h1 > h2:
            h2 += 1.0
        else:
            h1 += 1.0

    # 3. 生成插值步骤
    # 在调整后的 H, L, S 之间创建线性梯度
    h_steps = np.linspace(h1, h2, n_steps)
    # 对 Hue 取模 1.0，确保它回到 0-1 的范围内
    h_steps = h_steps % 1.0

    l_steps = np.linspace(l1, l2, n_steps)
    s_steps = np.linspace(s1, s2, n_steps)

    # 4. 将插值后的 HSL转换回 RGB
    rgb_colors = []
    for h, l, s in zip(h_steps, l_steps, s_steps):
        rgb_colors.append(colorsys.hls_to_rgb(h, l, s))

    # 5. 从 RGB 列表创建 Matplotlib 色图
    cmap = mcolors.LinearSegmentedColormap.from_list("vibrant_hsl", rgb_colors)
    return cmap


# ---------------------------------------------------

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
    round_numbers = []

    # 第一遍遍历文件：提取所有轮次编号
    for file in files:
        filename = os.path.basename(file)
        try:
            # 假设文件名格式为 "prefix_123.csv"，提取 "123"
            round_number = int(filename.split('_')[1].split('.')[0])
            round_numbers.append(round_number)
        except (IndexError, ValueError):
            continue

    if not round_numbers:
        print("No valid round numbers found!")
        return

    # 动态设置颜色映射范围
    vmin, vmax = min(round_numbers), max(round_numbers)

    # --- 修改 3: 使用自定义的 HSL 色图替换原有的 coolwarm ---
    # 定义起始和结束颜色
    COLOR_START = "#CBE7F0"
    COLOR_END = "#8982BB"
    # 创建自定义色图
    cmap = create_vibrant_cmap(COLOR_START, COLOR_END)
    # 原代码: cmap = plt.cm.coolwarm
    # -------------------------------------------------------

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

        # 确保文件包含有效的 DRT 数据 (假设列名为 'Column1' 和 'Column2')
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
    cbar.set_label("RPT", fontsize=12)

    # 图形美化
    ax.set_xscale('log')  # 时间通常使用对数坐标
    ax.set_xlabel(r"$\tau$ / s", fontsize=12)  # 横坐标：时间，单位秒
    ax.set_ylabel(r"$\gamma(\ln\tau)$ / $\Omega$", fontsize=12)  # 纵坐标：DRT，单位欧姆

    fig.tight_layout()
    # 确保 save_dir 存在后再拼接路径
    if not os.path.exists(save_dir):
        print(f"Error: Save directory '{save_dir}' does not exist.")
        return

    fig_path_base = os.path.join(save_dir, "lab_cell1_100")

    try:
        fig.savefig(fig_path_base + ".tif", dpi=600, bbox_inches='tight')
        fig.savefig(fig_path_base + ".svg", bbox_inches='tight')
        fig.savefig(fig_path_base + ".png", dpi=600, bbox_inches='tight')
        print(f"图像保存成功：{fig_path_base}.tif, .svg 和 .png")
    except Exception as e:
        print(f"Error saving figures: {e}")

    # fig.tight_layout() # 前面已经调用过一次，这里可以注释掉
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