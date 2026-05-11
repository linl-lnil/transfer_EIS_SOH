import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load the data
file_path = r'C:\Users\12561\Desktop\EIS_data\EIS_DRT_data\Cell 9\DRT_MultiplePeaks.csv'
data = pd.read_csv(file_path)

# User-defined SOC for aging analysis
specific_soc = 70  # Modify this value to analyze a different SOC

# Filter data for the specific SOC
filtered_data = data[data['SOC'] == specific_soc]

# List of parameters to analyze (the ones to plot as subplots)
subplot_parameters = ['peakTime', 'peakArea', 'leftHalfWidthTime', 'rightHalfWidthTime', 'l_r_difference']

# List of parameters to plot as individual graphs (original style)
individual_parameters = ['peakValue', 'baseline']

# Loop through each parameter in the subplot list and create subplots for each peaknum
for param in subplot_parameters:
    unique_peaks = filtered_data['peaknum'].unique()

    # Create a figure with subplots (one per peaknum)
    fig, axes = plt.subplots(len(unique_peaks), 1, figsize=(10, 5 * len(unique_peaks)), sharex=True)
    if len(unique_peaks) == 1:
        axes = [axes]  # Ensure axes is iterable if there's only one peak

    # Set up color cycle to differentiate peaks
    colors = plt.get_cmap('tab10', len(unique_peaks))  # Use the new colormap API

    for i, peaknum in enumerate(unique_peaks):
        ax = axes[i]
        peak_data = filtered_data[filtered_data['peaknum'] == peaknum]
        if param in peak_data.columns:
            ax.plot(
                peak_data['RPT'],
                peak_data[param],
                marker='o',
                linestyle='-',
                color=colors(i),  # Assign a different color to each peak
                label=f'Peak {peaknum}'
            )
        ax.set_ylabel(param, fontsize=14)
        ax.legend()

    # Set the main title for the entire figure
    fig.suptitle(f'Effect of Aging (RPT) on {param} (SOC={specific_soc}%)', fontsize=16)

    # Set x-axis label only on the bottom subplot
    axes[-1].set_xlabel('RPT Cycle', fontsize=14)

    # Adjust the layout to prevent overlap
    plt.tight_layout(rect=[0, 0, 1, 0.96])  # Adjust to make space for suptitle
    plt.show()

# Plot the remaining parameters as individual graphs (original style)
# Modify this section to plot peakDifferences_1, peakDifferences_2, peakDifferences_3, peakDifferences_4 as subplots in a 2x2 grid
param_set = ['peakDifferences_1', 'peakDifferences_2', 'peakDifferences_3', 'peakDifferences_4']
fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)

# Define distinct colors for each subplot to differentiate the 'peakDifferences' parameters
color_set = ['#FF6347', '#4682B4', '#32CD32', '#FFD700', '#8A2BE2']  # Tomato, SteelBlue, LimeGreen, Gold, BlueViolet

# Loop through each peakDifference parameter and plot it in the respective subplot
for i, param in enumerate(param_set):
    ax = axes[i // 2, i % 2]  # Determine position in the 2x2 grid
    unique_peaks = filtered_data['peaknum'].unique()

    # Loop through each peaknum and plot its data with a different color for each parameter
    for j, peaknum in enumerate(unique_peaks):
        peak_data = filtered_data[filtered_data['peaknum'] == peaknum]
        if param in peak_data.columns:
            ax.plot(
                peak_data['RPT'],
                peak_data[param],
                marker='o',
                linestyle='-',
                color=color_set[i],  # Use unique colors from color_set for each subplot
            )
    ax.set_title(f'{param} (SOC={specific_soc}%)', fontsize=16)
    ax.set_ylabel(param, fontsize=14)

# Set x-axis label for the bottom subplot
axes[1, 0].set_xlabel('RPT Cycle', fontsize=14)
axes[1, 1].set_xlabel('RPT Cycle', fontsize=14)

# Adjust layout for the 2x2 grid
plt.tight_layout(rect=[0, 0, 1, 0.96])  # Adjust to make space for suptitle
plt.show()

# Plot each individual parameter in a separate figure
for param in individual_parameters:
    fig, ax = plt.subplots(figsize=(10, 6))
    unique_peaks = filtered_data['peaknum'].unique()

    # Loop through each peaknum and plot its data
    for j, peaknum in enumerate(unique_peaks):
        peak_data = filtered_data[filtered_data['peaknum'] == peaknum]
        if param in peak_data.columns:
            ax.plot(
                peak_data['RPT'],
                peak_data[param],
                marker='o',
                linestyle='-',
                color=color_set[j % len(color_set)],  # Use a distinct color for each peak
                # label=f'Peak {peaknum}'
            )

    ax.set_title(f'{param} (SOC={specific_soc}%)', fontsize=16)
    ax.set_ylabel(param, fontsize=14)
    ax.set_xlabel('RPT Cycle', fontsize=14)
    ax.legend()

    # Adjust layout for the individual plot
    plt.tight_layout()
    plt.show()
