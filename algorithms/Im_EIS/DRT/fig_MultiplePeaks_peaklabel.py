import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 公开数据集和实验数据集通用的DRT某一个peak提取出的参数随老化变化的可视化，需要提前分离出单独某个peak的DRT数据

# ==========================================
# 1. 核心配色 (保持不变)
# ==========================================
color_palette_dark = [
    '#70B2DA', '#EB4A59', '#6FB076', '#8982BB',
    '#F6AF3A', '#A8855F', '#637899', '#4DADAD'
]

# ==========================================
# 2. 读取数据（公开数据集合实验数据集通用，修改文件路径和文件名）
# ==========================================
file_path = r"C:\Users\12561\Desktop\TYL-Battery\【EIS和容量数据】使用机器学习从阻抗谱中识别锂离子电池的退化模式\DRT-data\511_DRT_state_V_25C01\processed_results\DRT_MultiplePeaks_peaklabel_1_5.csv"
# file_path = r"C:\Users\12561\Desktop\EIS_data\EIS_DRT_data\Cell 1\Cell1_Lab_DRT_MultiplePeaks_SOC100_peaklabel_4.csv"

if not os.path.exists(file_path):
    print(f"错误：找不到文件，请检查路径：\n{file_path}")
else:
    df = pd.read_csv(file_path)

    if 'RPT' in df.columns:
        df = df.sort_values(by='RPT')

    # ==========================================
    # 3. 绘图配置 (仅保留列名，不再需要标题)
    # ==========================================
    plot_configs = [
        {'col': 'peakTime_1_5'},
        {'col': 'peakValue_1_5'},
        {'col': 'peakArea_1_5'},
        {'col': 'leftHalfWidthTime_1_5'},
        {'col': 'rightHalfWidthTime_1_5'},
        {'col': 'l_r_difference_1_5'},
        {'col': 'leftBaseline_1_5'},
        {'col': 'rightBaseline_1_5'}
    ]
    # suffix = 1  # peak选择
    # plot_configs = [
    #     {'col': f"{name}_{suffix}"}
    #     for name in [
    #         'peakTime', 'peakValue', 'peakArea',
    #         'leftHalfWidthTime', 'rightHalfWidthTime',
    #         'l_r_difference', 'leftBaseline', 'rightBaseline'
    #     ]
    # ]

    # ==========================================
    # 4. 全局字体与样式设置 (字号改为12)
    # ==========================================
    sns.set_style("white")

    # 字体设置：Arial, Bold, 字号12
    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['font.weight'] = 'bold'
    plt.rcParams['font.size'] = 12

    plt.rcParams['axes.labelweight'] = 'bold'
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['xtick.labelsize'] = 12
    plt.rcParams['ytick.labelsize'] = 12
    plt.rcParams['legend.fontsize'] = 12

    # 边框加粗
    plt.rcParams['axes.linewidth'] = 2

    # 创建画布 (调整figsize以适应1:1比例的排列)
    # 2行4列，保证整体看起来协调
    fig, axes = plt.subplots(nrows=2, ncols=4, figsize=(18, 9), dpi=300)
    axes_flat = axes.flatten()

    for i, config in enumerate(plot_configs):
        ax = axes_flat[i]
        col_name = config['col']
        color = color_palette_dark[i % len(color_palette_dark)]

        # 强制关闭网格
        ax.grid(False)

        # 强制子图比例为 1:1 (正方形)
        ax.set_box_aspect(1)

        if col_name in df.columns:
            ax.plot(df['RPT'], df[col_name],
                    color=color,
                    marker='o',
                    markersize=12,
                    linewidth=2,
                    label=col_name)

            # 无标题
            # ax.set_title(...) -> 已删除

            ax.set_xlabel('number of cycles')
            ax.set_ylabel(col_name)

            # 刻度字体加粗 (保险起见)
            for label in (ax.get_xticklabels() + ax.get_yticklabels()):
                label.set_fontsize(12)
                label.set_fontweight('bold')

            # 图例：去除边框 (frameon=False)
            ax.legend(loc='best', frameon=False)

            # 坐标轴边框加粗
            for spine in ax.spines.values():
                spine.set_linewidth(1.5)

        else:
            ax.text(0.5, 0.5, 'Missing', ha='center', va='center')

    # ==========================================
    # 5. 调整布局与保存
    # ==========================================
    plt.tight_layout(pad=1.0, w_pad=1.0, h_pad=1.0)

    # --- 保存图片逻辑 ---
    # 获取源文件所在目录
    base_dir = os.path.dirname(file_path)
    # 创建子文件夹
    save_dir = os.path.join(base_dir, "HighRes_Figures")
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 定义文件名
    save_name_jpg = os.path.join(save_dir, "DRT_Parameters_Visualization.jpg")
    save_name_svg = os.path.join(save_dir, "DRT_Parameters_Visualization.svg")  # 替代 emf

    print(f"正在保存图片到: {save_dir} ...")

    # 保存 JPG (300 dpi)
    plt.savefig(save_name_jpg, dpi=300, bbox_inches='tight')

    # 保存 SVG (矢量图，可无限放大，PPT/Word均支持)
    # Matplotlib 已取消对 emf 的原生支持，svg 是目前的最佳替代方案
    plt.savefig(save_name_svg, format='svg', bbox_inches='tight')

    print("保存完成！")

    plt.show()