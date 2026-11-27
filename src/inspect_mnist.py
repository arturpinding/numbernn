import gzip
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from network import forward

data_dir = Path(__file__).resolve().parent.parent / "data"

with gzip.open(data_dir / "train-images-idx3-ubyte.gz", "rb") as f:
    images = np.frombuffer(
            f.read(), dtype = np.uint8, offset = 16
    ).reshape(60000, 28, 28)

with gzip.open(data_dir / "train-labels-idx1-ubyte.gz", "rb") as f:
    labels = np.frombuffer(
            f.read(), dtype = np.uint8, offset = 8
    )

print("Images:", images.shape)
print("Labels:", labels.shape)

# seni gzip.open avab faili, np.uint8 käsitleb igat baiti kahekohalise hex arvuna ja 
#   offset on vajalik, et mitte lugeda headereid. reshape paigutab nad: 6e4 pilti, 28x28 pikslit.

#-------------------------#

#Vaatame esimest pilti:
plt.imshow(images[0], cmap="gray", vmin=0, vmax=255)
plt.title(f"Correct digit: {labels[0]}")
plt.savefig("mnist_sample.png")


"""
input_layer = np.zeros((1, 784))
for i in range(28):
    for j in range(28):
        input_layer[0, 28*i +j] = images[0][i, j]

input_layer /= 255
"""

# lihtsam viis
input_layer = images[0].reshape(1, 784) / 255.0
output = forward(input_layer)

print(output)
print(f"Highest-activation digit: {np.argmax(output[0])}")
print(f"Correct label: {labels[0]}")

def cost(output, sample):
    res = 0.0
    for i in range(10):
        res += (output[0][i] - sample[0][i])**2

    return res


sample = np.zeros((1, 10))
sample[0][labels[0]] = 1.0

print(f"Cost: {cost(output, sample)}")

delta3 = output_delta(output, sample)
