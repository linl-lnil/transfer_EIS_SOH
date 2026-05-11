import pandas as pd
import matplotlib.pyplot as plt

# Load the data
file_path = r'C:\Users\12561\Desktop\EIS_data\EIS_DRT_data\Cell 9\DRT_MultiplePeaks.csv'
data = pd.read_csv(file_path)

# User-defined SOC for analysis
specific_soc = 50  # Modify this value to analyze a different SOC

# Filter data for the specific SOC and the first peak
filtered_data = data[(data['SOC'] == specific_soc) & (data['peaknum'] == 1)]

# Plot the aging-related changes for the first peak
plt.figure()
plt.errorbar(filtered_data['RPT'], filtered_data['peakValue'], fmt='o-', label='Peak Value')
plt.title(f'First Peak Value vs Aging (RPT) (SOC={specific_soc}%)', fontsize=16)
plt.xlabel('RPT Cycle', fontsize=14)
plt.ylabel('Peak Value', fontsize=14)
plt.grid(True)
plt.legend()
#plt.savefig(f'C:\\Users\\12561\\Desktop\\FirstPeak_vs_Aging_SOC{specific_soc}.png')
plt.show()