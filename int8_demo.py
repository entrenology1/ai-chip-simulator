"""
int8_demo.py
------------
Why AI chips use 8-bit numbers instead of 32-bit ones.

The script builds a small neural-network layer (a weight matrix times a batch
of inputs) and runs it twice:

  1. In 32-bit floating point, the "exact" way.
  2. In 8-bit integers, the way TPUs and Trainium run it: every number is
     squeezed into a whole number from -127 to 127, multiplied as integers,
     added up in a 32-bit total, and scaled back at the very end.

Then it compares the two answers and the memory each one needs.

Run:  python int8_demo.py
"""

import numpy as np


def quantize(x):
    """Map floats onto whole numbers from -127 to 127 with one shared scale."""
    scale = np.abs(x).max() / 127.0
    q = np.clip(np.round(x / scale), -127, 127).astype(np.int8)
    return q, scale


def int8_matmul(W, X):
    """Multiply two float matrices the way an 8-bit AI chip does."""
    Wq, w_scale = quantize(W)
    Xq, x_scale = quantize(X)
    # 8-bit times 8-bit, added up in 32 bits so the total never overflows
    acc = Wq.astype(np.int32) @ Xq.astype(np.int32)
    return acc.astype(np.float32) * (w_scale * x_scale), Wq, Xq


def main(seed=7):
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.05, size=(256, 512)).astype(np.float32)   # layer weights
    X = rng.normal(0, 1.0, size=(512, 64)).astype(np.float32)     # 64 inputs

    exact = W @ X
    approx, Wq, Xq = int8_matmul(W, X)

    rel_error = np.abs(approx - exact).mean() / np.abs(exact).mean()
    same_winner = (approx.argmax(axis=0) == exact.argmax(axis=0)).mean()

    print("\nOne neural-network layer: 256 x 512 weights, 64 inputs\n")
    print(f"  Memory for the weights in 32-bit: {W.nbytes:>9,} bytes")
    print(f"  Memory for the weights in 8-bit:  {Wq.nbytes:>9,} bytes  (4x smaller)")
    print(f"\n  Average difference from the exact answer: {rel_error:.2%}")
    print(f"  Inputs where the top output is the same:  {same_winner:.0%}")
    print("\n  The 8-bit layer moves a quarter of the data and its answers stay within a")
    print("  few percent of the exact ones, which is why AI chips are built around it.\n")
    return rel_error, same_winner, W.nbytes, Wq.nbytes


if __name__ == "__main__":
    main()
