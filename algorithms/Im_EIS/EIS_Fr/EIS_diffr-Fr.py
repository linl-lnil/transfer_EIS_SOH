import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tkinter import filedialog, Tk
from matplotlib import font_manager


def plot_nyquist_v3(file_paths, frequencies_to_mark):
    # Define colors for SOC levels using a gradient
    colors = plt.cm.coolwarm(np.linspace(0, 1, len(file_paths)))

    # Markers for specific frequencies
    markers = ['o', 's', '^', 'x', 'D', '*']

    # Initialize the plot
    fig, ax = plt.subplots(figsize=(14, 10.5))

    # Iterate through the files and plot each one
    for i, file_path in enumerate(file_paths):
        # Load the data
        data = pd.read_excel(file_path)

        # Extract relevant columns
        freq = data["Freq(Hz)"]
        Z_real = data["Zre(2)(mΩ)"] / 1000  # Convert mΩ to Ω
        Z_imag = data["-Zim(2)(mΩ)"] / 1000  # Convert mΩ to Ω

        # Plot the Nyquist curve
        ax.plot(Z_real, Z_imag, label=f"SOC File {i + 1}", color=colors[i], linewidth=2)

        # Highlight specific frequency points with different markers
        for j, f in enumerate(frequencies_to_mark):
            idx = np.argmin(np.abs(freq - f))  # Find the closest frequency index
            ax.scatter(
                Z_real[idx], Z_imag[idx],
                marker=markers[j % len(markers)],  # Cycle through marker styles
                color=colors[i],
                s = 150  # Marker size
            )
    font = font_manager.FontProperties(family='Arial', size=22)
    ax.tick_params(axis='both', which='major', labelsize=22)
    for label in ax.get_xticklabels():
        label.set_fontproperties(font)
    for label in ax.get_yticklabels():
        label.set_fontproperties(font)
    # Set labels and title
    ax.set_xlabel(r"$Z'$ $(\Omega)$", fontname='Arial', fontsize=22)
    ax.set_ylabel(r"$-Z''$ $(\Omega)$", fontname='Arial', fontsize=22)
    ax.set_title("Cell9_EIS", fontname='Arial', fontsize=22)

    # Add legend for SOC curves
    soc_legend = ax.legend(loc="lower right", title="SOC Levels", title_fontsize=16, prop={'family': 'Arial', 'size': 16})
    ax.add_artist(soc_legend)  # Add SOC legend separately

    # Add legend for frequencies
    freq_legend_labels = [f"{f} Hz" for f in frequencies_to_mark]
    freq_legend_markers = [plt.Line2D([0], [0], color='black', marker=markers[i % len(markers)],
                                      linestyle='None', markersize=12) for i in range(len(frequencies_to_mark))]
    freq_legend = ax.legend(freq_legend_markers, freq_legend_labels, loc="lower right", bbox_to_anchor=(0.82, 0),
                            title="Frequencies", title_fontsize=16, prop={'family': 'Arial', 'size': 16})

    plt.tight_layout()
    plt.show()


# Main execution block
if __name__ == "__main__":
    # File paths to input data
    Tk().withdraw()  # Hide root window
    file_paths = filedialog.askopenfilenames(title="Select Excel files for RPT data",
                                             filetypes=[("xlsx files", "*.xlsx")])

    if not file_paths:
        print("No files selected. Exiting.")
    else:
        # Frequencies to mark (Hz)
        frequencies_to_mark = [0.1, 1, 10, 100, 1000, 10000]

        # Plot the Nyquist curves with the specified files and frequencies
        plot_nyquist_v3(file_paths, frequencies_to_mark)
