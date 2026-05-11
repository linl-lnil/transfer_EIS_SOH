import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import colorsys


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


# 定义颜色
COLOR_START = "#F5BFCB"
COLOR_END = "#A8855F"

# 创建自定义的鲜艳色图 (使用 HSL 空间)
vibrant_cmap = create_vibrant_cmap(COLOR_START, COLOR_END)

# --- 绘图部分 (保持不变) ---
# 创建数据
gradient_data = np.linspace(0, 1, 512)
gradient_data = np.vstack((gradient_data, gradient_data))

fig, ax = plt.subplots(figsize=(10, 3))

# 使用新的色图
ax.imshow(gradient_data, aspect='auto', cmap=vibrant_cmap)

# 添加文本标签
ax.text(0.02, 0.5, COLOR_START + "\n(Start)", transform=ax.transAxes,
        color='white', fontsize=12, fontweight='bold', va='center', ha='left',
        bbox=dict(facecolor='black', alpha=0.2, edgecolor='none'))
ax.text(0.98, 0.5, COLOR_END + "\n(End)", transform=ax.transAxes,
        color='white', fontsize=12, fontweight='bold', va='center', ha='right',
        bbox=dict(facecolor='black', alpha=0.2, edgecolor='none'))

ax.text(0.5, 0.5, "HSL Space Interpolation\n(Vibrant Route)", transform=ax.transAxes,
        color='white', fontsize=10, va='center', ha='center',
        bbox=dict(facecolor='black', alpha=0.3, edgecolor='none'))

ax.set_axis_off()
plt.title("Cleaner Gradient (HSL Shortest Path)", fontsize=14, pad=10)

# 保存并显示
plt.savefig('cleaner_gradient_hsl.png', bbox_inches='tight', dpi=120)
plt.show()