import pandas as pd
import matplotlib.pyplot as plt
import os

# Set global font to Arial
plt.rcParams['font.family'] = 'Arial'

# Load the data from Excel
file_path = r'C:\Users\12561\Desktop\EIS_data\EIS_DRT_data\Cell 10\allEIS\Cell10_EIS_Frequency_Results.xlsx'
data = pd.read_excel(file_path)

# User-defined RPT for analysis
specific_rpt = 16  # Modify this value to analyze a different RPT cycle

# Filter data for the specific RPT
filtered_data = data[data['RPT'] == specific_rpt]

# List of frequency and impedance parameters to compare
frequency_columns = ['f1_Freq', 'f2_Freq', 'f3_Freq', 'f4_Freq', 'f5_Freq']
real_columns = ['f1_Real', 'f2_Real', 'f3_Real', 'f4_Real', 'f5_Real']
imag_columns = ['f1_Imag', 'f2_Imag', 'f3_Imag', 'f4_Imag', 'f5_Imag']

# Create subplots for Frequency, Real, and Imaginary parts
fig, axes = plt.subplots(7, 1, figsize=(9, 12), sharex=True, constrained_layout=True, gridspec_kw={'height_ratios': [0.8, 0.8, 0.8, 0.8, 0.8, 5, 5]})

# Set up color cycle to differentiate RPT points
colors = plt.get_cmap('tab20', len(frequency_columns))  #colormaps(tab10/tab20/coolwarm/viridis/plasma/inferno)

# Define font properties
font_properties = {'family': 'Arial', 'weight': 'normal', 'size': 10}

# Plot Frequency Data for different SOCs
for i, col in enumerate(frequency_columns):
    axes[i].plot(
        filtered_data['SOC'],  # Use SOC as the x-axis
        filtered_data[col],
        marker='o',
        linestyle='-',
        color=colors(i),
        label=f'{col} (Hz)'
    )
    axes[i].set_title(f'Variation of Frequency (RPT={specific_rpt} Cycle)', fontname='Arial',fontsize=10)
    axes[i].legend(fontsize=8, prop=font_properties)
    axes[i].grid(True)  # Enable grid for the first subplot

# Set a single ylabel for the first five subplots (adjusted to first five instead of four)
axes[2].set_ylabel('Frequency (Hz)', fontname='Arial', fontsize=10)

# Plot Real Part Data for different SOCs
for i, col in enumerate(real_columns):
    axes[5].plot(
        filtered_data['SOC'],  # Use SOC as the x-axis
        filtered_data[col],
        marker='o',
        linestyle='-',
        color=colors(i),
        label=f'{col} (Ohm)'
    )

axes[5].set_title(f'Variation of Real Part (RPT={specific_rpt} Cycle)', fontname='Arial',fontsize=10)
axes[5].set_ylabel('Real Part (Ohm)', fontname='Arial',fontsize=10)
axes[5].legend(fontsize=8, prop=font_properties)
axes[5].grid(True)  # Enable grid for the second subplot

# Plot Imaginary Part Data for different SOCs
for i, col in enumerate(imag_columns):
    axes[6].plot(
        filtered_data['SOC'],  # Use SOC as the x-axis
        filtered_data[col],
        marker='o',
        linestyle='-',
        color=colors(i),
        label=f'{col} (Ohm)'
    )

axes[6].set_title(f'Variation of Imaginary Part (RPT={specific_rpt} Cycle)', fontname='Arial',fontsize=10)
axes[6].set_ylabel('Imaginary Part (Ohm)', fontname='Arial',fontsize=10)
axes[6].legend(fontsize=8, prop=font_properties)
axes[6].grid(True)  # Enable grid for the third subplot

# Set x-axis label for all subplots
axes[6].set_xlabel('SOC (%)', fontname='Arial',fontsize=10)

# Adjust tick label fonts for all axes
for ax in axes:
    ax.tick_params(axis='both', which='major', labelsize=10)

# 保存图像
save_dir = r"C:\Users\12561\Desktop\EIS_data\EIS_DRT_data\Cell 10\allEIS\EIS_frequency\differSOC"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# 指定保存路径和文件名
save_path = os.path.join(save_dir, "Cell10_16.png")
try:
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"图像已成功保存至: {save_path}")
except Exception as e:
    print(f"保存图像时出错: {e}")

# Show the plot
# plt.show()
