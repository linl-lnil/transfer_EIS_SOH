import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog
import matplotlib.cm as cm

# Define function to load and process data
def load_data(file_path):
    data = pd.read_csv(file_path, comment='#')
    frequency = data.iloc[:, 0]
    impedance = data.iloc[:, 1]
    phase_angle = data.iloc[:, 2]
    log_frequency = np.log10(frequency)
    log_impedance = np.log10(impedance)
    negative_phase_angle = -phase_angle
    return log_frequency, log_impedance, negative_phase_angle

# File selection dialog to choose multiple CSV files
Tk().withdraw()  # Hide root window
file_paths = filedialog.askopenfilenames(title="Select CSV files for RPT data", filetypes=[("CSV files", "*.csv")])

# Define colors for gradients
blue_gradient = cm.Blues(np.linspace(0.3, 0.9, len(file_paths)))
orange_gradient = cm.Oranges(np.linspace(0.3, 0.9, len(file_paths)))

# RPT labels for legend
rpt_labels = ['1st RPT', '6th RPT', '13th RPT', '16th RPT']

# Plotting
fig, ax1 = plt.subplots(figsize=(14, 10.5))
ax2 = ax1.twinx()

# Plot each file with gradient color
for i, file_path in enumerate(file_paths):
    log_frequency, log_impedance, negative_phase_angle = load_data(file_path)

    # Plot log(|Z|) on the left y-axis with blue gradient
    ax1.plot(log_frequency, log_impedance, color=blue_gradient[i], marker='o', linewidth=2, label=f'log(|Z|) - {rpt_labels[i]}')

    # Plot -θ on the right y-axis with orange gradient
    ax2.plot(log_frequency, negative_phase_angle, color=orange_gradient[i], marker='o', linestyle='--', linewidth=2, label=f'-θ - {rpt_labels[i]}')

# Labels and title
ax1.set_xlabel('log(f) / Hz', fontname='Arial', fontsize=22)
ax1.set_ylabel('log(|Z|) / Ω cm²', fontname='Arial', fontsize=22)
ax2.set_ylabel('-θ / deg', fontname='Arial', fontsize=22)
ax1.tick_params(axis='both', labelsize=22)
ax2.tick_params(axis='y', labelsize=22)

# 去除右侧重复刻度
ax2.yaxis.set_major_locator(plt.MaxNLocator(prune='both'))

# Combine legends from both y-axes
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower left', prop={'family': 'Arial', 'size': 14})

# Title
plt.title('Cell1_Im&Phase_Fr', fontname='Arial', fontsize=22)

plt.show()
