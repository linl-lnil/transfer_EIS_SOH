import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog

# Select CSV file
Tk().withdraw()  # Hide root window
file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])

# Load data
data = pd.read_csv(file_path, comment='#')

# Extract columns
frequency = data.iloc[:, 0]
impedance = data.iloc[:, 1]
phase_angle = data.iloc[:, 2]

# Calculate log values
log_frequency = np.log10(frequency)
log_impedance = np.log10(impedance)
negative_phase_angle = -phase_angle

# Plotting
fig, ax1 = plt.subplots(figsize=(14, 10.5))

# Plot log(|Z|) on the left y-axis
line1, = ax1.plot(log_frequency, log_impedance, color='#FF6F61', marker='o', linewidth=2, label='log(|Z|)')
ax1.set_xlabel('log(f) / Hz', fontname='Arial', fontsize=22)
ax1.set_ylabel('log(|Z|) / Ω cm²', fontname='Arial', fontsize=22)
ax1.tick_params(axis='both', labelsize=22)

# Plot -θ on the right y-axis
ax2 = ax1.twinx()
line2, = ax2.plot(log_frequency, negative_phase_angle, color='#6A5ACD', marker='o', linewidth=2, label='-θ')
ax2.set_ylabel('-θ / deg', fontname='Arial', fontsize=22)
ax2.tick_params(axis='y', labelsize=22)

# Add legends
lines = [line1, line2]
labels = [line.get_label() for line in lines]
ax1.legend(lines, labels, loc='lower left', prop={'family': 'Arial', 'size': 22})

# Title
plt.title('Cell9_16_Im&Phase_Fr', fontname='Arial', fontsize=22)

plt.show()