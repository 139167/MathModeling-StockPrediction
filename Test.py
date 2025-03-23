import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy import stats

# Define the range of x values (0 to 2*pi)
x = np.linspace(0, 2 * np.pi, 500)

# Compute the sine and cosine values
y_sin = np.sin(x)
y_cos = np.cos(x)

# Reshape the arrays to 2D (required for cosine similarity calculation)
y_sin_reshaped = y_sin.reshape(1, -1)
y_cos_reshaped = y_cos.reshape(1, -1)

# Compute the cosine similarity
similarity1 = cosine_similarity(y_sin_reshaped, y_cos_reshaped)

# Compute the Spearman correlation (use 1D arrays)
similarity2 = stats.spearmanr(y_sin, y_cos)

# Print the results
print(f"Cosine similarity between sine and cosine: {similarity1[0, 0]:.4f}")
print(f"Spearman correlation between sine and cosine: {similarity2.correlation:.4f}")
