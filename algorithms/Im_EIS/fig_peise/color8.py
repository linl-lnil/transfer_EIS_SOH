import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 设置绘图
fig, ax = plt.subplots(figsize=(16, 8))
ax.set_xlim(0, 8)
ax.set_ylim(0, 4)
ax.axis('off')

# 定义配色方案
# 格式: Name: [Dark_Hex, Light_Hex]
palette = {
    # --- 原有配色 (Original) ---
    'Original 1\n(Yellow/Orange)': ['#F6AF3A', '#F9EBA8'],
    'Original 2\n(Pink/Red)': ['#EB4A59', '#F5BFCB'],
    'Original 3\n(Blue)': ['#70B2DA', '#CBE7F0'],
    'Original 4\n(Purple)': ['#8982BB', '#C8C4E0'],

    # --- 新增配色 (Extended) ---
    'New 5\n(Green)': ['#6FB076', '#D2EAD5'],  # 柔和的草绿色，补充绿色系
    'New 6\n(Teal)': ['#4DADAD', '#C4EAEA'],  # 蓝绿色/青色，增加清新感
    'New 7\n(Slate/Indigo)': ['#637899', '#CDD6E3'],  # 灰蓝色/岩石蓝，增加稳重感，区别于纯蓝
    'New 8\n(Brown/Bronze)': ['#A8855F', '#E3D6C5']  # 大地色/古铜色，作为暖色中性补充
}

# 绘制色卡
circle_radius = 0.35
x_offset = 1.0

for i, (name, colors) in enumerate(palette.items()):
    dark_color = colors[0]
    light_color = colors[1]

    # 计算圆心位置
    x_center = i + 0.5
    y_center_light = 2.2
    y_center_dark = 1.8

    # 绘制浅色圆 (Light) - 位于上方
    circle_light = patches.Circle((x_center, y_center_light), circle_radius, color=light_color, zorder=1)
    ax.add_patch(circle_light)

    # 绘制深色圆 (Dark) - 位于下方，部分重叠
    circle_dark = patches.Circle((x_center, y_center_dark), circle_radius, color=dark_color, zorder=2)
    ax.add_patch(circle_dark)

    # 添加文字标签
    # Light Hex
    ax.text(x_center, 2.7, light_color, ha='center', va='bottom', fontsize=12, fontweight='bold', fontfamily='Arial')
    # Dark Hex
    ax.text(x_center, 1.3, dark_color, ha='center', va='top', fontsize=12, fontweight='bold', fontfamily='Arial')
    # Name
    # ax.text(x_center, 1.0, name, ha='center', va='top', fontsize=10, color='#555555')

plt.tight_layout()
plt.show()