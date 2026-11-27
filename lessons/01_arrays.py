import numpy as np

pixels = np.array([[0, 128, 255], [255, 64, 0]]) # v2ike mustvalge pilt
print(pixels)
print(pixels.shape)
print(pixels[0, 1])

normalized = pixels/255
print(normalized)
print(normalized.shape)


