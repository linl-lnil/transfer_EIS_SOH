import matplotlib.pyplot as plt
import numpy as np


def plot_colormaps(show_reversed=False):
    """
    批量可视化 Matplotlib 中所有可用的 colormap。
    参数 show_reversed=True 时，会同时展示带 '_r' 后缀的反转色图。
    """
    # 1. 获取 colormap 名单（可以按名称排序，或自定义过滤）
    cmap_list = plt.colormaps()

    # 如果不想展示反转版本，可以过滤掉结尾为 '_r' 的
    if not show_reversed:
        cmap_list = [c for c in cmap_list if not c.endswith('_r')]

    cmap_list = sorted(cmap_list)  # 按字母顺序排序，便于查找

    # 2. 为每个 colormap 画一条渐变带
    num_maps = len(cmap_list)
    # 准备一个简单的 0~1 区间渐变数组
    gradient = np.linspace(0, 1, 256)
    gradient = np.vstack((gradient, gradient))

    # 3. 创建一个 figure，大致让每个色条占据一些空间
    fig, axes = plt.subplots(
        nrows=num_maps, ncols=1,
        figsize=(6, num_maps * 0.25),  # 适当调节高度
        dpi=100
    )

    # 如果只有一个 colormap，需要把 axes 包装成列表，避免索引出错
    if num_maps == 1:
        axes = [axes]

    # 4. 循环绘制每个 colormap
    for ax, cmap_name in zip(axes, cmap_list):
        ax.imshow(gradient, aspect='auto', cmap=plt.get_cmap(cmap_name))

        # 在左侧加一个文本标签，注明 colormap 名
        pos = ax.get_position()  # 返回 (x0, y0, width, height)
        ax.text(
            pos.x0 - 0.01,  # 略微左移一点，避免与图重叠
            pos.y0 + pos.height / 2,  # 垂直居中
            cmap_name,
            va='center',
            ha='right',
            fontsize=10
        )

        # 隐藏坐标轴刻度
        ax.set_axis_off()

    plt.subplots_adjust(left=0.2, right=0.95, top=0.99, bottom=0.01)
    plt.show()


if __name__ == "__main__":
    # 默认只显示不带 '_r' 的 colormap
    plot_colormaps(show_reversed=False)

    # 如果想同时展示反转版本，可改为：
    # plot_colormaps(show_reversed=True)
