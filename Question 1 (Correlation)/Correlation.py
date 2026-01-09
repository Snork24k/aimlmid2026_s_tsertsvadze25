import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

# points collected from the graph

x = np.array([-10, -5, -3, -1, 1, 1, 3, 5, 7])
y = np.array([-10, -5, -5, -3, -2, -1, 1, 2, 3])

#  Calculate Pearson's correlation coefficient
corr_coef, p_value = pearsonr(x, y)
print(f"Pearson's Correlation Coefficient: {corr_coef:.4f}")

#  Visualization
plt.figure(figsize=(8, 6))
plt.scatter(x, y, color='blue', label='Data Points (Blue Dots)')
m, b = np.polyfit(x, y, 1)
plt.plot(x, m*x + b, color='red', linestyle='--', label=f'Regression Line (r = {corr_coef:.4f})')
plt.title(f'Correlation Analysis (Pearson r = {corr_coef:.4f})')
plt.xlabel('X Coordinate')
plt.ylabel('Y Coordinate')
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend()
plt.savefig('correlation_Saba.png')
plt.show()