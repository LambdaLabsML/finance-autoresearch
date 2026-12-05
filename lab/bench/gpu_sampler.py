"""Sample the job's GPU, or its MIG slice, every interval through NVML, the same way on the B200 and the GH200.

  uv run --no-project --with nvidia-ml-py==13.615.71 python -I gpu_sampler.py OUT.csv [INTERVAL_S]

Writes one row per interval: time, device, memory used (MiB), and NVML's GPU performance counters over the interval
(GPM, Hopper and later): SM activity, SM occupancy, tensor-core activity and memory-bandwidth use, in percent.
Inside a MIG slice the counters and memory are the slice's own; power is always the whole GPU's (NVML has no
per-slice power), so on a MIG node it includes the other slice's work.
The device is the one CUDA_VISIBLE_DEVICES names (an index, a GPU UUID or a MIG UUID), else GPU 0.
"""
import csv
import os
import sys
import time

import pynvml as n

METRICS = {"sm_active_pct": n.NVML_GPM_METRIC_SM_UTIL, "sm_occupancy_pct": n.NVML_GPM_METRIC_SM_OCCUPANCY,
           "tensor_active_pct": n.NVML_GPM_METRIC_ANY_TENSOR_UTIL, "dram_bw_pct": n.NVML_GPM_METRIC_DRAM_BW_UTIL}


def device():
    """(handle for memory, function taking a GPM sample, label, handle for power or None)."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    if visible.startswith(("GPU-", "MIG-")):
        handle = n.nvmlDeviceGetHandleByUUID(visible)
    else:
        handle = n.nvmlDeviceGetHandleByIndex(int(visible))
    if visible.startswith("MIG-"):
        parent = n.nvmlDeviceGetDeviceHandleFromMigDeviceHandle(handle)
        instance = n.nvmlDeviceGetGpuInstanceId(handle)
        return handle, lambda s: n.nvmlGpmMigSampleGet(parent, instance, s), f"{n.nvmlDeviceGetName(handle)}", parent
    return handle, lambda s: n.nvmlGpmSampleGet(handle, s), n.nvmlDeviceGetName(handle), handle


def counters(first, second) -> dict:
    get = n.c_nvmlGpmMetricsGet_t()
    get.version = n.NVML_GPM_METRICS_GET_VERSION
    get.numMetrics = len(METRICS)
    get.sample1, get.sample2 = first, second
    for i, metric in enumerate(METRICS.values()):
        get.metrics[i].metricId = metric
    n.nvmlGpmMetricsGet(get)
    return {name: round(get.metrics[i].value, 1) for i, name in enumerate(METRICS)}


def main(out: str, interval: float) -> None:
    n.nvmlInit()
    handle, sample, label, power_handle = device()
    mig = power_handle is not handle
    previous, current = n.nvmlGpmSampleAlloc(), n.nvmlGpmSampleAlloc()
    sample(previous)
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "device", "memory_used_mib", *METRICS, "power_w" if not mig else "whole_gpu_power_w"])
        while True:
            time.sleep(interval)
            sample(current)
            values = counters(previous, current)
            memory = n.nvmlDeviceGetMemoryInfo(handle).used / 2**20
            try:
                power = n.nvmlDeviceGetPowerUsage(power_handle) / 1000
            except n.NVMLError:  # e.g. not readable from inside a MIG slice
                power = "NA"
            writer.writerow([round(time.time(), 1), label, round(memory), *values.values(), power])
            f.flush()
            previous, current = current, previous


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1.0)
