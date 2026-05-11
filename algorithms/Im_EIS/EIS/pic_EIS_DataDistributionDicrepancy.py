# ==========================================
# 功能: EIS数据迁移对比可视化 (PCA & t-SNE 双模式)
# 特性: 自定义渐变色、无网格、Arial Bold 8pt、图例自适应
# ==========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import tkinter as tk
from tkinter import filedialog
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import os

# --- 0. 全局绘图风格设置 ---
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['font.size'] = 8
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['svg.fonttype'] = 'none'


def create_custom_colormaps():
    """
    根据上传图片创建自定义渐变色
    """
    # 1. 源域 (SOH): 上半部分颜色
    # 图片显示: Start(Yellow #F9EBA8) -> End(Purple #8982BB)
    # 逻辑映射: SOH高 (Start of life) -> Yellow; SOH低 (End of life) -> Purple
    # Matplotlib 默认映射 Min->0.0, Max->1.0。
    # 我们希望 Max(SOH=100) 是 Yellow，Min(SOH=low) 是 Purple。
    # 所以列表顺序应该是 [Purple, Yellow]
    # colors_source = ["#8982BB", "#F9EBA8"]
    colors_source = ["#F9EBA8", "#8982BB"]
    cmap_source = mcolors.LinearSegmentedColormap.from_list("custom_source", colors_source)

    # 2. 目标域 (SOC): 下半部分颜色
    # 图片显示: Start(Blue #CBE7F0) -> End(Purple #8982BB)
    # 逻辑映射: SOC低 (0%) -> Blue; SOC高 (100%) -> Purple
    # 列表顺序: [Blue, Purple]
    colors_target = ["#CBE7F0", "#8982BB"]
    cmap_target = mcolors.LinearSegmentedColormap.from_list("custom_target", colors_target)

    return cmap_source, cmap_target


def plot_visualization(method_name, X_2d, df, file_dir, file_name, cmap_src, cmap_tgt):
    """
    通用绘图函数，用于分别绘制 PCA 和 t-SNE
    """
    mask_src = df['Domain'] == 'Source'
    mask_tgt = df['Domain'] == 'Target'

    # 创建画布 (宽一点以容纳两个子图)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=600)

    # ---------------------------
    # 左图: 源域内部 SOH 分布
    # ---------------------------
    ax1 = axes[0]
    if mask_src.any():
        # 绘制散点
        sc1 = ax1.scatter(X_2d[mask_src, 0], X_2d[mask_src, 1],
                          c=df.loc[mask_src, 'SOH'], cmap=cmap_src,
                          s=60, alpha=0.9, edgecolors='none', linewidth=0.3,
                          label='Source Data')

        # Colorbar
        cb1 = plt.colorbar(sc1, ax=ax1)
        cb1.set_label('Source SOH (True Aging)')
        cb1.ax.tick_params(labelsize=8)

        # 图例 (loc='best' 自动寻找不遮挡数据的位置)
        ax1.legend(loc='best', frameon=False, fontsize=8)
    else:
        ax1.text(0.5, 0.5, "No Source Data", ha='center')

    # ax1.set_title(f"{method_name} - Source Domain: Aging Evolution")
    ax1.set_xlabel("PC 1")
    ax1.set_ylabel("PC 2")
    ax1.grid(False)  # 去除网格

    # ---------------------------
    # 右图: 域漂移 (Source vs Target)
    # ---------------------------
    ax2 = axes[1]

    # 画源域 (背景，浅灰色，作为参考)
    if mask_src.any():
        ax2.scatter(X_2d[mask_src, 0], X_2d[mask_src, 1],
                    c='#E0E0E0', label='Source (Ref)',  # 浅灰
                    s=40, alpha=0.4, edgecolors='none')

    # 画目标域 (按 SOC 上色)
    if mask_tgt.any():
        sc2 = ax2.scatter(X_2d[mask_tgt, 0], X_2d[mask_tgt, 1],
                          c=df.loc[mask_tgt, 'SOC'], cmap=cmap_tgt,
                          s=60, alpha=0.9, edgecolors='none', linewidth=0.3,
                          label='Target Domain')

        # Colorbar
        cb2 = plt.colorbar(sc2, ax=ax2)
        cb2.set_label('Target SOC (%)')
        cb2.ax.tick_params(labelsize=8)

    # ax2.set_title(f"{method_name} - Domain Shift: SOC Impact")
    ax2.set_xlabel("PC 1")
    ax2.set_ylabel("PC 2")

    # 图例设置 (无边框，自动位置)
    ax2.legend(loc='best', frameon=False, fontsize=8)
    ax2.grid(False)  # 去除网格

    plt.tight_layout()

    # 保存
    save_name_jpg = f"{file_name}_{method_name}.jpg"
    save_name_svg = f"{file_name}_{method_name}.svg"

    plt.savefig(os.path.join(file_dir, save_name_jpg), dpi=600, format='jpg', bbox_inches='tight')
    plt.savefig(os.path.join(file_dir, save_name_svg), format='svg', bbox_inches='tight')
    print(f"已保存: {save_name_jpg}")

    # 关闭当前图形防止内存堆积，但在最后可以不用 close 以便 plt.show()
    # 这里为了展示效果，我们不 close，但在大批量处理时建议 close
    return fig


def run_viz():
    # 1. 选择文件
    root = tk.Tk()
    root.withdraw()
    csv_path = filedialog.askopenfilename(title="选择 CSV 数据", filetypes=[("CSV", "*.csv")])
    if not csv_path: return

    file_dir = os.path.dirname(csv_path)
    file_name = os.path.splitext(os.path.basename(csv_path))[0]

    # 2. 读取数据
    df = pd.read_csv(csv_path)
    feat_cols = [c for c in df.columns if c.startswith('Feat_')]
    if not feat_cols:  # 容错
        feat_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    X = df[feat_cols].values

    # 获取自定义颜色
    cmap_src, cmap_tgt = create_custom_colormaps()

    # 3. 计算降维
    print("正在进行数据标准化...")
    X_scaled = StandardScaler().fit_transform(X)

    # --- A. 绘制 PCA ---
    print("正在计算并绘制 PCA...")
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    plot_visualization("PCA", X_pca, df, file_dir, file_name, cmap_src, cmap_tgt)

    # --- B. 绘制 t-SNE ---
    print("正在计算并绘制 t-SNE (可能需要几秒钟)...")
    perp = 30 if len(df) > 80 else 10
    tsne = TSNE(n_components=2, perplexity=perp, random_state=42)
    X_tsne = tsne.fit_transform(X_scaled)
    plot_visualization("t-SNE", X_tsne, df, file_dir, file_name, cmap_src, cmap_tgt)

    print("所有绘图完成！")
    plt.show()


if __name__ == "__main__":
    run_viz()