import numpy as np

inputs = np.array([0.2, 0.5, 1.0])
weights = np.array([2.0, -1.0, 0.5])

print(inputs.shape)
print(weights.shape)
print(inputs * weights)
print(np.sum(inputs*weights))
print(inputs @ weights)

batch = np.array([
    [0.2, 0.5, 1.0],
    [1.0, 0.0, 0.2],
    ])

print(batch @ weights)
