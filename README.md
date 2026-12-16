# AI Chip Simulator

**Why Google and Amazon build their own AI chips, explained with three small Python programs you can run in two minutes.**

This repository goes with the Entrenology post *"How Amazon and Google build their own AI chips to stop paying Nvidia billions."* Each program shows one of the three ideas that make custom AI chips like Google's TPU and Amazon's Trainium so much more efficient than ordinary processors. All three check their own answers, so you can trust every number they print.

| Program | The idea it shows |
|---------|-------------------|
| `systolic_sim.py` | A grid of tiny calculators that reads each number from memory **once** and passes it along, instead of fetching it again for every multiplication. |
| `int8_demo.py` | AI runs almost as accurately on **8-bit** numbers as on 32-bit ones, while moving four times less data. |
| `energy_estimate.py` | Where the energy actually goes: on an ordinary processor, **over 99%** of it is spent moving data, not doing math. |

## Start in two minutes

You need Python 3.9 or newer.

```bash
git clone https://github.com/entrenology1/ai-chip-simulator.git
cd ai-chip-simulator
pip install -r requirements.txt
python systolic_sim.py
```

## 1. The systolic array: read once, pass along

```bash
python systolic_sim.py
```

```
Multiplying two 4x4 matrices (64 multiplications)

  CPU style        memory reads:          128   writes: 16
  Systolic array   memory reads:           32   writes: 16

  Both answers match numpy exactly.
  The systolic array needs 75.0% fewer memory reads (that is 1 - 1/4).
  It finishes in 10 clock cycles, because all 16 cells work at the same time.
```

The ordinary loop does n × n × n multiplications and fetches two numbers for each one, so it reads memory 2n³ times. The grid reads every number once, which is 2n² reads. The saving is therefore 1 − 1/n, and it grows with the size of the grid.

Try the size of the grid inside Google's first TPU:

```bash
python systolic_sim.py 256
```

```
  CPU style        memory reads:   33,554,432   writes: 65,536
  Systolic array   memory reads:      131,072   writes: 65,536
  The systolic array needs 99.6% fewer memory reads (that is 1 - 1/256).
  It finishes in 766 clock cycles, because all 65,536 cells work at the same time.
```

### Watch every cell, tick by tick

```bash
python systolic_sim.py 2 --trace
```

This runs the worked example from the free guide, A = [[1, 2], [3, 4]] times B = [[5, 6], [7, 8]], and prints what every cell holds on every clock tick. Each cell shows `[number from the left x number from the top -> running total]`:

```
Tick 2:
   [  2 x   7 ->    19]  [  1 x   6 ->     6]
   [  3 x   5 ->    15]  [  0 x   0 ->     0]
```

After four ticks the grid holds the answer, [[19, 22], [43, 50]]. The script also saves `systolic_diagram.png`, a picture of the two ways data moves.

## 2. Smaller numbers: 8-bit instead of 32-bit

```bash
python int8_demo.py
```

```
One neural-network layer: 256 x 512 weights, 64 inputs

  Memory for the weights in 32-bit:   524,288 bytes
  Memory for the weights in 8-bit:    131,072 bytes  (4x smaller)

  Average difference from the exact answer: 1.39%
  Inputs where the top output is the same:  97%
```

Every number is squeezed into a whole number from −127 to 127, multiplied as integers, added up in a 32-bit total, and scaled back at the end. That is the same recipe AI chips use, and it keeps the answers within a couple of percent while moving a quarter of the data.

## 3. Where the energy goes

```bash
python energy_estimate.py
```

```
  CPU loop, 32-bit       math     62.08 uJ   memory     21.47 mJ   total     21.54 mJ
  Systolic array, 8-bit  math      3.36 uJ   memory     20.97 uJ   total     24.33 uJ

  On the CPU, 99.7% of the energy goes on moving data, not on math.
```

The estimate uses the energy per operation measured on a 45 nm chip by Mark Horowitz (ISSCC 2014): about 0.2 pJ for an 8-bit multiply, 3.7 pJ for a 32-bit float multiply and 640 pJ to read 32 bits from main memory. Real processors have caches that soften the CPU number, so read it as a picture of where the energy goes, not as a benchmark.

## Check everything yourself

```bash
python tests/test_all.py
```

The tests confirm the worked example, check six grid sizes against numpy, verify the memory-read formulas, the 8-bit accuracy and the energy split, and run every program from a clean start. They also run automatically on GitHub for Python 3.9 and 3.12 on every push.

## Go further

The free guide explains every idea here in plain English. To go from these simulations to designing your own real chip in Verilog, see [Silicon From Scratch](https://entrenology.gumroad.com/l/silicon-from-scratch).

## Sources

- N. Jouppi et al., *In-Datacenter Performance Analysis of a Tensor Processing Unit*, ISCA 2017.
- M. Horowitz, *Computing's Energy Problem (and what we can do about it)*, ISSCC 2014.

## Licence

MIT. Use it, change it, teach with it.
