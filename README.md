# CUDA RMSNorm on NVIDIA Tesla T4

A CUDA C++ microbenchmark comparing two ways to parallelize FP32 root mean square normalization for transformer inference. At 2,048 rows, assigning a block to each row was **8.2–10.2× faster** than assigning a thread to each row. This measures kernel latency only.

## Results

Median time per launch in milliseconds. Each row uses the same inputs for both kernels.

| Rows | Width | Thread per row | Block per row | Speedup |
|---:|---:|---:|---:|---:|
| 128 | 768 | 0.403814 | 0.006358 | 63.509× |
| 128 | 2048 | 0.931155 | 0.007104 | 131.075× |
| 128 | 4096 | 1.495229 | 0.014723 | 101.556× |
| 2048 | 768 | 0.578320 | 0.056694 | 10.201× |
| 2048 | 2048 | 1.448957 | 0.148867 | 9.733× |
| 2048 | 4096 | 2.829312 | 0.345456 | 8.190× |

![Median latency by shape on a logarithmic scale](latency.png)

The largest speedup comes from an underutilized baseline. At 128 rows the baseline launches only one 256-thread block, with 128 threads doing useful work. At 2,048 rows it launches eight blocks. Neither comparison measures gains over an optimized framework or a whole transformer.

## Kernel design

For each row, compute `y[j] = x[j] * w[j] / sqrt(mean(x²) + 1e-5)`.

- **serialRow** assigns one row to a thread. The thread scans that row twice.
- **blockRow** assigns 256 threads to a row. Adjacent lanes access adjacent values. Warp shuffles reduce partial sums, then the first warp combines eight sums through shared memory. All threads reuse the resulting scale.

## Reproduce

Use a CUDA-capable GPU and a recent CUDA toolkit. Run the following from the repository root or upload [the notebook](RMSNorm_GPU.ipynb) to Colab and select a GPU runtime.

```bash
nvcc -O3 -std=c++17 -arch=native rmsnorm.cu -o bench
./bench > local.csv 2> local.log
```

CPU reference checks only, without a GPU

```bash
g++ -std=c++17 -Wall -Wextra -Werror -DCPU_ONLY -x c++ rmsnorm.cu -o check
./check
```

## Validation and timing

Both kernels passed elementwise checks against a CPU reference with double-precision accumulation across five edge cases and six timed shapes. The acceptance threshold is `1e-5 + 1e-4 * abs(reference)`. The largest absolute block-kernel error in the six timed shapes was below 5e-7.

CUDA events time nine batches of ten launches per kernel after five warmups. Batch order alternates. The table reports the median batch duration divided by ten. Transfers and allocations are excluded.

[Source](rmsnorm.cu) · [Raw results](results.csv) · [Run log](run.log) · [Environment](environment.txt)
