# Cosine Similarity
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns

Arr_1 = [[1, 1], [4, 2], [-3, 3], [-1, 4], [5, 5]]
Arr_2 = [[0, 1], [-4, 3], [-6, 5], [8, -7], [10, 9]]

similarity = cosine_similarity(Arr_1, Arr_2)

# Plot the cosine similarity heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(similarity, annot=True, cmap='coolwarm', xticklabels=[f'Arr_2_{i+1}' for i in range(len(Arr_2))], yticklabels=[f'Arr_1_{i+1}' for i in range(len(Arr_1))])
plt.title('Cosine Similarity Heatmap')
plt.xlabel('Arr_2')
plt.ylabel('Arr_1')
plt.show()

# Plot the vectors
plt.figure(figsize=(8, 6))
for i, (a1, a2) in enumerate(zip(Arr_1, Arr_2)):
    plt.plot([0, a1[0]], [0, a1[1]], label=f'Arr_1_{i+1}', marker='o')
    plt.plot([0, a2[0]], [0, a2[1]], label=f'Arr_2_{i+1}', marker='x')

plt.title('Vectors Plot')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.grid(True)
plt.show()
