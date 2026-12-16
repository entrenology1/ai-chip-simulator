"""
Checks every number this repo and the free guide promise.
Run:  python tests/test_all.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import energy_estimate  # noqa: E402
import int8_demo  # noqa: E402
from systolic_sim import cpu_matmul, systolic_matmul  # noqa: E402


def check(label, ok):
    print(("PASS  " if ok else "FAIL  ") + label)
    if not ok:
        sys.exit(1)


# 1. the worked example from the free guide
C, reads, writes, cycles = systolic_matmul(np.array([[1, 2], [3, 4]]), np.array([[5, 6], [7, 8]]))
check("2x2 example gives [[19, 22], [43, 50]] in 4 ticks", C.tolist() == [[19, 22], [43, 50]] and cycles == 4)

# 2. both methods are exact, and the memory counts follow 2n^3 vs 2n^2
rng = np.random.default_rng(0)
for n in (1, 3, 4, 8, 17, 32):
    A, B = rng.integers(-128, 128, (n, n)), rng.integers(-128, 128, (n, n))
    Cc, cr, _ = cpu_matmul(A, B)
    Cs, sr, sw, cyc = systolic_matmul(A, B)
    check(f"{n}x{n}: exact, {cr} vs {sr} reads, {cyc} ticks",
          np.array_equal(Cc, A @ B) and np.array_equal(Cs, A @ B)
          and cr == 2 * n ** 3 and sr == 2 * n ** 2 and sw == n * n and cyc == 3 * n - 2)

# 3. the 8-bit layer stays close to the exact one and uses 4x less memory
err, same, big, small = int8_demo.main()
check(f"int8: average error {err:.2%} under 3%, top output kept {same:.0%}", err < 0.03 and same > 0.9)
check("int8: weights are exactly 4x smaller", big == 4 * small)

# 4. energy model: memory dominates the CPU bill
cm, cmem, sm, smem = energy_estimate.estimate(256)
check("energy: over 99% of the CPU energy is memory traffic", cmem / (cm + cmem) > 0.99)

# 5. the command-line programs run from a clean start
for cmd in (["systolic_sim.py", "--no-diagram"], ["systolic_sim.py", "256", "--no-diagram"],
            ["systolic_sim.py", "2", "--trace", "--no-diagram"], ["int8_demo.py"], ["energy_estimate.py"]):
    r = subprocess.run([sys.executable, str(ROOT / cmd[0]), *cmd[1:]], capture_output=True, text=True)
    check("runs: python " + " ".join(cmd), r.returncode == 0)
out = subprocess.run([sys.executable, str(ROOT / "systolic_sim.py"), "--no-diagram"], capture_output=True, text=True).stdout
check("4x4 prints 128 vs 32 reads and 75.0%", "128" in out and "32" in out and "75.0%" in out)

print("\nAll checks passed.")
