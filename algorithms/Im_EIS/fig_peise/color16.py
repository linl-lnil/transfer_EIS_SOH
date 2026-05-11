import matplotlib.pyplot as plt
import matplotlib.patches as patches

# --- 1. 设置绘图风格 (Arial, Bold) ---
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.weight'] = 'bold'

# --- 2. 定义完整的16色配色方案 ---
COLORS_16 = {
    # Row 1: 基础与常用扩展 (1-8)
    '1. Orange': ['#F6AF3A', '#F9EBA8'],
    '2. Red': ['#EB4A59', '#F5BFCB'],
    '3. Blue': ['#70B2DA', '#CBE7F0'],
    '4. Purple': ['#8982BB', '#C8C4E0'],
    '5. Green': ['#6FB076', '#D2EAD5'],
    '6. Teal': ['#4DADAD', '#C4EAEA'],
    '7. Slate': ['#637899', '#CDD6E3'],
    '8. Brown': ['#A8855F', '#E3D6C5'],

    # Row 2: 进阶扩展 (9-16)
    '9. Lime': ['#9EA830', '#E6EBA9'],
    '10. Indigo': ['#5C6BC0', '#C5CAE9'],
    '11. Berry': ['#C06C84', '#F8D7DA'],
    '12. Turquoise': ['#2E9E95', '#B8EBE6'],
    '13. Gold': ['#D4AC0D', '#FCF3CF'],
    '14. Coral': ['#F08065', '#FAD7CD'],
    '15. Olive': ['#827717', '#E6EE9C'],
    '16. Lavender': ['#9575CD', '#D1C4E9']
}


def draw_color_palette():
    # 设置画布大小
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 4.5)
    ax.axis('off')  # 隐藏坐标轴

    keys = list(COLORS_16.keys())
    values = list(COLORS_16.values())

    # 圆形参数
    radius = 0.35

    # 循环绘制 16 组颜色
    for i in range(8):
        # --- 第一排 (1-8) ---
        x = i + 0.5
        c1_dark, c1_light = values[i]

        # 绘制浅色圆 (Light) - 位于上方
        circle_light = patches.Circle((x, 3.4), radius, color=c1_light, zorder=1)
        ax.add_patch(circle_light)

        # 绘制深色圆 (Dark) - 位于下方，叠加
        circle_dark = patches.Circle((x, 3.0), radius, color=c1_dark, zorder=2)
        ax.add_patch(circle_dark)

        # 添加 HEX 标注 (Bold, Arial)
        ax.text(x, 3.9, c1_light, ha='center', va='bottom', fontsize=11, fontweight='bold', color='black')  # Light Code
        ax.text(x, 2.5, c1_dark, ha='center', va='top', fontsize=11, fontweight='bold', color='black')  # Dark Code
        # 添加序号/名称 (可选)
        ax.text(x, 2.2, keys[i].split('.')[0], ha='center', va='top', fontsize=10, color='#666666')

        # --- 第二排 (9-16) ---
        c2_dark, c2_light = values[i + 8]

        # 绘制浅色圆
        circle_light_2 = patches.Circle((x, 1.4), radius, color=c2_light, zorder=1)
        ax.add_patch(circle_light_2)

        # 绘制深色圆
        circle_dark_2 = patches.Circle((x, 1.0), radius, color=c2_dark, zorder=2)
        ax.add_patch(circle_dark_2)

        # 添加 HEX 标注
        ax.text(x, 1.9, c2_light, ha='center', va='bottom', fontsize=11, fontweight='bold', color='black')
        ax.text(x, 0.5, c2_dark, ha='center', va='top', fontsize=11, fontweight='bold', color='black')
        # 添加序号
        ax.text(x, 0.2, keys[i + 8].split('.')[0], ha='center', va='top', fontsize=10, color='#666666')

    plt.tight_layout()

    # 保存图片
    save_name = '16_Color_Palette_With_Codes'
    plt.savefig(f"{save_name}.jpg", dpi=300, bbox_inches='tight')
    plt.savefig(f"{save_name}.svg", format='svg', bbox_inches='tight')

    print(f"Color palette saved as {save_name}.jpg and .svg")
    plt.show()


if __name__ == "__main__":
    draw_color_palette()