import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import matplotlib as mpl
import colorsys
import matplotlib.colors as mcolors

# 公开数据集EIS数据可视化，修改文件路径+手动选择需要可视化的一个或多个EIS文件

# --- 1. 全局字体与样式设置 ---
mpl.rcParams['font.weight'] = 'bold'
mpl.rcParams['axes.labelweight'] = 'bold'
mpl.rcParams['axes.titleweight'] = 'bold'

plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 12,
    'axes.labelsize': 12,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'font.family': 'Arial',
    'mathtext.fontset': 'custom',
    'mathtext.rm': 'Arial',
    'mathtext.it': 'Arial:italic',
    'mathtext.bf': 'Arial:bold',
})

save_dir = r"C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\reshaped-EIS-data\511_EIS_state_V_25C01"
if not os.path.exists(save_dir):
    try:
        os.makedirs(save_dir)
    except OSError:
        pass


# --- 2. HSL 鲜艳渐变色图生成函数 ---
def create_vibrant_cmap(color_start_hex, color_end_hex, n_steps=256):
    """在 HSL 空间中插值，生成鲜艳的过渡色"""
    rgb_start = mcolors.hex2color(color_start_hex)
    rgb_end = mcolors.hex2color(color_end_hex)

    hls_start = colorsys.rgb_to_hls(*rgb_start)
    hls_end = colorsys.rgb_to_hls(*rgb_end)

    h1, l1, s1 = hls_start
    h2, l2, s2 = hls_end

    if abs(h1 - h2) > 0.5:
        if h1 > h2:
            h2 += 1.0
        else:
            h1 += 1.0

    h_steps = np.linspace(h1, h2, n_steps) % 1.0
    l_steps = np.linspace(l1, l2, n_steps)
    s_steps = np.linspace(s1, s2, n_steps)

    rgb_colors = [colorsys.hls_to_rgb(h, l, s) for h, l, s in zip(h_steps, l_steps, s_steps)]
    return mcolors.LinearSegmentedColormap.from_list("vibrant_hsl", rgb_colors)


def select_files():
    Tk().withdraw()
    files = filedialog.askopenfilenames(title="Select EIS CSV files", filetypes=[("CSV files", "*.csv")])
    return list(files)


def plot_eis_nyquist(files):
    # ================= User Configuration (在此处修改范围) =================
    # 设置横坐标范围 [最小值, 最大值]，例如 [0, 2.5]
    # 如果设为 None，则自动根据数据调整
    xlim_settings = None  # [0.3, 1.65]

    # 设置纵坐标范围 [最小值, 最大值]，例如 [0, 1.5]
    # 如果设为 None，则自动调整 (建议 min 设为 0)
    ylim_settings = None  # [0, 0.37]
    # ======================================================================

    # 初始化画布
    fig, ax = plt.subplots(figsize=(6, 4.5))

    round_numbers = []

    # --- 第一次循环：获取轮次 ---
    for file in files:
        filename = os.path.basename(file)
        try:
            round_number = int(filename.split('_')[1].split('.')[0])
            round_numbers.append(round_number)
        except:
            continue

    if not round_numbers:
        print("未找到有效的轮次编号。")
        return

    vmin, vmax = min(round_numbers), max(round_numbers)

    # 配色方案
    color_start = "#F9EBA8"
    color_end = "#8982BB"
    cmap = create_vibrant_cmap(color_start, color_end)
    normalize = Normalize(vmin=vmin, vmax=vmax)

    # --- 第二次循环：绘图 ---
    for file in files:
        try:
            filename = os.path.basename(file)
            round_number = int(filename.split('_')[1].split('.')[0])
            data = pd.read_csv(file, header=None)

            if data.shape[1] < 3: continue

            z_real = data.iloc[:, 1]
            z_imag = data.iloc[:, 2]
            plot_y = -z_imag

            color = cmap(normalize(round_number))
            ax.plot(z_real, plot_y, label=f"{round_number}th", color=color, alpha=0.8, linewidth=1.5)
        except:
            continue

    # --- 3. 图形样式与范围设置 ---

    # # 保持等比例显示 (EIS 图的核心要求)
    # # 使用 'datalim' 模式，这样当我们手动设置 xlim/ylim 时，图形会尽量填满画布而不是留白
    # ax.set_aspect('equal', adjustable='datalim')

    # 应用用户定义的坐标轴范围
    if xlim_settings is not None:
        ax.set_xlim(xlim_settings)

    if ylim_settings is not None:
        ax.set_ylim(ylim_settings)
    # else:
    #     # 如果用户没有设置 Y 轴范围，默认从 0 开始 (隐藏感性部分)
    #     ax.set_ylim(bottom=0)

    # 标签
    ax.set_xlabel(r"$Z' \ (\Omega)$", fontsize=12)
    ax.set_ylabel(r"$-Z'' \ (\Omega)$", fontsize=12)

    # Colorbar
    sm = ScalarMappable(cmap=cmap, norm=normalize)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation="vertical", pad=0.02)
    cbar.set_label("number of cycles", fontsize=12)

    # 紧凑布局
    fig.tight_layout()

    fig_path_base = os.path.join(save_dir, "eis_public_521")
    try:
        fig.savefig(fig_path_base + ".tif", dpi=600, bbox_inches='tight')
        fig.savefig(fig_path_base + ".svg", bbox_inches='tight')
        fig.savefig(fig_path_base + ".png", dpi=600, bbox_inches='tight')
        print(f"图像保存成功：{fig_path_base}")
    except Exception as e:
        print(f"保存失败: {e}")

    plt.show()


def main():
    print("Please select EIS CSV files...")
    files = select_files()
    if not files: return
    plot_eis_nyquist(files)


if __name__ == "__main__":
    main()