"""Classic sanity check: XOR is not linearly separable, so a network
needs at least one hidden layer (and therefore needs backprop to train
it) to solve it.
"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backprop import Dense, NeuralNetwork, Tanh, Sigmoid, MSELoss


def main():
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([[0], [1], [1], [0]], dtype=float)

    net = NeuralNetwork(
        [Dense(2, 8, seed=0), Tanh(), Dense(8, 1, seed=1), Sigmoid()],
        MSELoss(),
    )

    lr = 0.5
    epochs = 3000
    for epoch in range(epochs):
        loss = net.train_step(x, y, lr)
        if epoch % 500 == 0 or epoch == epochs - 1:
            print(f"epoch {epoch:5d}  loss {loss:.6f}")

    print("\nPredictions:")
    preds = net.predict(x)
    for inputs, target, pred in zip(x, y, preds):
        print(f"  {inputs.astype(int)} -> target {int(target[0])}, "
              f"pred {pred[0]:.4f} ({'correct' if round(pred[0]) == target[0] else 'WRONG'})")


if __name__ == "__main__":
    main()
