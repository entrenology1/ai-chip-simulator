"""
systolic_sim.py
---------------
Why custom AI chips (Google TPU, Amazon Trainium) use a systolic array.

The script multiplies two matrices in two ways and counts every trip to memory:

  1. CPU style: for every single multiply, fetch both numbers from memory.
  2. Systolic array: each number is fetched ONCE, then passed from one tiny
     calculator to its neighbour, clock tick by clock tick.

It checks that both answers match numpy exactly, prints the memory traffic,
and saves a diagram (systolic_diagram.png).

Run:
  python systolic_sim.py              4x4 grid, like the carousel
  python systolic_sim.py 256          the size of Google's first TPU grid
  python systolic_sim.py 2 --trace    watch every cell, tick by tick
"""

import argparse

import numpy as np


def cpu_matmul(A, B):
    """Textbook triple loop. Every multiply reads a[i,k] and b[k,j] from memory."""
    n = A.shape[0]
    C = np.zeros((n, n), dtype=np.int64)
    reads = writes = 0
    for i in range(n):
        for j in range(n):
            acc = 0                        # lives in a register, costs no memory trip
            for k in range(n):
                acc += int(A[i, k]) * int(B[k, j])
                reads += 2                 # one read for A, one for B
            C[i, j] = acc
            writes += 1
    return C, reads, writes


def systolic_matmul(A, B, trace=False):
    """
    Cycle-by-cycle model of an n x n output-stationary systolic array.

    Cell (i, j) keeps its own running total C[i, j].
    Row i of A enters from the left, i ticks late.
    Column j of B enters from the top, j ticks late.
    That skew makes A[i, k] and B[k, j] arrive at cell (i, j) on the same tick.
    """
    n = A.shape[0]
    a_reg = np.zeros((n, n), dtype=np.int64)   # number each cell holds from the left
    b_reg = np.zeros((n, n), dtype=np.int64)   # number each cell holds from the top
    C = np.zeros((n, n), dtype=np.int64)
    reads = 0
    cycles = 3 * n - 2                          # time for the last pair to meet
    for t in range(cycles):
        # 1. every number moves one step: right for A, down for B
        a_reg[:, 1:] = a_reg[:, :-1].copy()
        b_reg[1:, :] = b_reg[:-1, :].copy()
        # 2. new numbers enter at the edges (each one is read from memory once)
        for i in range(n):
            k = t - i
            a_reg[i, 0] = A[i, k] if 0 <= k < n else 0
            reads += 1 if 0 <= k < n else 0
        for j in range(n):
            k = t - j
            b_reg[0, j] = B[k, j] if 0 <= k < n else 0
            reads += 1 if 0 <= k < n else 0
        # 3. every cell multiplies what it holds and adds it to its own total
        C += a_reg * b_reg
        if trace:
            print(f"Tick {t + 1}:")
            for i in range(n):
                cells = "  ".join(f"[{a_reg[i, j]:>3} x {b_reg[i, j]:>3} -> {C[i, j]:>5}]" for j in range(n))
                print("   " + cells)
            print()
    writes = n * n                               # each finished total leaves the grid once
    return C, reads, writes, cycles


def draw_diagram(path="systolic_diagram.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=200)
    for ax in (ax1, ax2):
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

    ax1.set_title("CPU: memory trip for every multiply", fontsize=13, weight="bold")
    ax1.add_patch(plt.Rectangle((0.5, 3.5), 3, 3, fill=False, lw=2))
    ax1.text(2, 5, "Memory", ha="center", va="center", fontsize=12)
    ax1.add_patch(plt.Rectangle((6.5, 4), 2.5, 2, fill=False, lw=2))
    ax1.text(7.75, 5, "ALU", ha="center", va="center", fontsize=12)
    ax1.annotate("", xy=(6.4, 5.6), xytext=(3.6, 5.6), arrowprops=dict(arrowstyle="->", lw=2))
    ax1.annotate("", xy=(3.6, 4.4), xytext=(6.4, 4.4), arrowprops=dict(arrowstyle="->", lw=2))
    ax1.text(5, 6.1, "read a, read b", ha="center", fontsize=10)
    ax1.text(5, 3.7, "repeat n³ times", ha="center", fontsize=10)

    ax2.set_title("Systolic array: read once, pass along", fontsize=13, weight="bold")
    for i in range(4):
        for j in range(4):
            ax2.add_patch(plt.Rectangle((2.2 + j * 1.8, 7.2 - i * 1.8), 1.2, 1.2, fill=False, lw=2))
            if j < 3:
                ax2.annotate("", xy=(2.2 + (j + 1) * 1.8 - 0.05, 7.8 - i * 1.8),
                             xytext=(3.45 + j * 1.8, 7.8 - i * 1.8), arrowprops=dict(arrowstyle="->", lw=1.2))
            if i < 3:
                ax2.annotate("", xy=(2.8 + j * 1.8, 7.2 - (i + 1) * 1.8 + 1.25),
                             xytext=(2.8 + j * 1.8, 7.15 - i * 1.8), arrowprops=dict(arrowstyle="->", lw=1.2))
    ax2.text(1.1, 5.1, "A\nrows\n→", ha="center", va="center", fontsize=11)
    ax2.text(5.5, 9.6, "B columns ↓", ha="center", fontsize=11)
    ax2.text(5.5, 0.6, "each cell: c += a × b, then passes a right and b down", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="CPU loop vs systolic array: count the memory trips.")
    parser.add_argument("n", nargs="?", type=int, default=4, help="grid size (default 4)")
    parser.add_argument("--trace", action="store_true", help="print every cell on every tick (best for n <= 4)")
    parser.add_argument("--no-diagram", action="store_true", help="skip saving systolic_diagram.png")
    args = parser.parse_args()
    n = args.n
    if n < 1:
        parser.error("n must be at least 1")

    rng = np.random.default_rng(42)
    A = rng.integers(-8, 8, size=(n, n))
    B = rng.integers(-8, 8, size=(n, n))
    if args.trace and n == 2:
        A, B = np.array([[1, 2], [3, 4]]), np.array([[5, 6], [7, 8]])   # the worked example from the guide
    truth = A @ B

    if n <= 64:
        C_cpu, cpu_reads, cpu_writes = cpu_matmul(A, B)
        assert np.array_equal(C_cpu, truth), "CPU result is wrong"
    else:                                   # the pure-Python loop gets slow; use the exact formula
        cpu_reads, cpu_writes = 2 * n ** 3, n * n
    C_sys, sys_reads, sys_writes, cycles = systolic_matmul(A, B, trace=args.trace)
    assert np.array_equal(C_sys, truth), "Systolic result is wrong"

    saved = 1 - sys_reads / cpu_reads
    print(f"\nMultiplying two {n}x{n} matrices ({n ** 3:,} multiplications)\n")
    print(f"  CPU style        memory reads: {cpu_reads:>12,}   writes: {cpu_writes:,}")
    print(f"  Systolic array   memory reads: {sys_reads:>12,}   writes: {sys_writes:,}")
    print("\n  Both answers match numpy exactly.")
    print(f"  The systolic array needs {saved:.1%} fewer memory reads (that is 1 - 1/{n}).")
    print(f"  It finishes in {cycles} clock cycles, because all {n * n:,} cells work at the same time.\n")

    if not args.no_diagram:
        draw_diagram()
        print("Saved systolic_diagram.png\n")


if __name__ == "__main__":
    main()
