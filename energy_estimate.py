"""
energy_estimate.py
------------------
A back-of-the-envelope energy bill for one matrix multiplication.

It uses the energy per operation measured on a 45 nm chip
(M. Horowitz, "Computing's Energy Problem", ISSCC 2014):

  8-bit integer multiply ............   0.2 pJ
  32-bit float multiply .............   3.7 pJ
  read 32 bits from main memory .....   640 pJ   (DRAM)

It compares a CPU-style loop in 32-bit floats, which reads both numbers from
main memory for every multiply, against a systolic array in 8-bit integers,
which reads every number once. Real chips have caches and other tricks, so
treat the result as an illustration of where the energy goes, not a benchmark.

Run:  python energy_estimate.py          (n = 256)
      python energy_estimate.py 1024
"""

import sys

PJ_MULT_FP32 = 3.7
PJ_MULT_INT8 = 0.2
PJ_DRAM_READ_32BIT = 640.0


def estimate(n):
    mults = n ** 3
    # CPU style: two 32-bit reads from DRAM for every multiply
    cpu_math = mults * PJ_MULT_FP32
    cpu_memory = 2 * mults * PJ_DRAM_READ_32BIT
    # Systolic array in int8: each of the 2n^2 numbers read once; four 8-bit
    # numbers fit in every 32-bit read
    sys_math = mults * PJ_MULT_INT8
    sys_memory = (2 * n * n / 4) * PJ_DRAM_READ_32BIT
    return cpu_math, cpu_memory, sys_math, sys_memory


def fmt(pj):
    for unit, size in (("J", 1e12), ("mJ", 1e9), ("uJ", 1e6), ("nJ", 1e3)):
        if pj >= size:
            return f"{pj / size:,.2f} {unit}"
    return f"{pj:,.1f} pJ"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    cpu_math, cpu_mem, sys_math, sys_mem = estimate(n)
    cpu_total, sys_total = cpu_math + cpu_mem, sys_math + sys_mem
    print(f"\nEnergy for one {n}x{n} matrix multiplication (rough 45 nm figures)\n")
    print(f"  CPU loop, 32-bit       math {fmt(cpu_math):>12}   memory {fmt(cpu_mem):>12}   total {fmt(cpu_total):>12}")
    print(f"  Systolic array, 8-bit  math {fmt(sys_math):>12}   memory {fmt(sys_mem):>12}   total {fmt(sys_total):>12}")
    print(f"\n  On the CPU, {cpu_mem / cpu_total:.1%} of the energy goes on moving data, not on math.")
    print(f"  The systolic array uses about {cpu_total / sys_total:,.0f} times less energy in this model.\n")


if __name__ == "__main__":
    main()
