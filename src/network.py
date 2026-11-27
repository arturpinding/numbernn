import numpy as np

rng = np.random.default_rng(42)

w1 = rng.standard_normal((784, 16)) / np.sqrt(784)
b1 = np.zeros(16)
w2 = rng.standard_normal((16, 16)) / np.sqrt(16)
b2 = np.zeros(16)
w3 = rng.standard_normal((16, 10)) / np.sqrt(16)
b3 = np.zeros(10)


def sigmoid(z):
    return 1/(1 + np.exp(-1*z))


def forward(x):
    """
    a1 = w1*x + b1
    a2 = w2*a1 +b2
    a3 = w3*a2 + b3
    """
    a1 = sigmoid(x @ w1 + b1)
    a2 = sigmoid(a1 @ w2 + b2)
    a3 = sigmoid(a2 @ w3 + b3)

    return a3


def output_delta(output, target):
    return 2*(output-target)*output*(1-output)








if __name__ == "__main__":
    x = np.zeros((1, 784))

    output = forward(x)
    print(output)
    print("Output shape:", output.shape)
    print("Highest-activation digit:", np.argmax(output[0]))


    

