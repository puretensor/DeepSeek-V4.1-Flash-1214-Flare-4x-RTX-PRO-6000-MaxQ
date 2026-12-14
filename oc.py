#!/usr/bin/env python3
"""Set or reset volatile NVML clock offsets and fan speeds on 4x RTX PRO 6000 Blackwell Max-Q.

Usage (root):
  oc.py show
  oc.py set CORE_MHZ MEM_MHZ
  oc.py fan PERCENT
  oc.py fan auto
  oc.py reset

WARNING: Never combine nvidia-smi -lgc minimum-clock locks with positive NVML core V/F offsets.
Stacking them on a GPU hosting a desktop session can halt the PMU (NVRM Xid 62) and require a
cold power cycle. Always step offsets gradually and reset to 0/0 + auto fans after benchmarking.
"""
import ctypes
import sys

import pynvml as n

CORE_CAP, MEM_CAP = 450, 5250
n.nvmlInit()
H = [n.nvmlDeviceGetHandleByIndex(i) for i in range(n.nvmlDeviceGetCount())]


def get(h, t):
    info = n.c_nvmlClockOffset_t()
    info.version = n.nvmlClockOffset_v1
    info.type = t
    info.pstate = 0
    n.nvmlDeviceGetClockOffsets(h, ctypes.byref(info))
    return info.clockOffsetMHz


def put(h, t, mhz):
    info = n.c_nvmlClockOffset_t()
    info.version = n.nvmlClockOffset_v1
    info.type = t
    info.pstate = 0
    info.clockOffsetMHz = mhz
    n.nvmlDeviceSetClockOffsets(h, ctypes.byref(info))


def show():
    for i, h in enumerate(H):
        fans = [n.nvmlDeviceGetFanSpeed_v2(h, f) for f in range(n.nvmlDeviceGetNumFans(h))]
        print(
            f"gpu{i} core {get(h, 0):+d} mem {get(h, 2):+d} MHz  fan {fans} %  "
            f"temp {n.nvmlDeviceGetTemperature(h, 0)} C  "
            f"gr {n.nvmlDeviceGetClockInfo(h, 0)} MHz  "
            f"mem {n.nvmlDeviceGetClockInfo(h, 2)} MHz  "
            f"{n.nvmlDeviceGetPowerUsage(h) / 1000:.0f} W"
        )


cmd = sys.argv[1] if len(sys.argv) > 1 else "show"
if cmd == "set":
    core, mem = int(sys.argv[2]), int(sys.argv[3])
    if not (0 <= core <= CORE_CAP and 0 <= mem <= MEM_CAP):
        sys.exit(f"refused: core 0..{CORE_CAP}, mem 0..{MEM_CAP}")
    for h in H:
        put(h, 0, core)
        put(h, 2, mem)
elif cmd == "reset":
    for h in H:
        put(h, 0, 0)
        put(h, 2, 0)
elif cmd == "fan":
    for h in H:
        for f in range(n.nvmlDeviceGetNumFans(h)):
            if sys.argv[2] == "auto":
                n.nvmlDeviceSetDefaultFanSpeed_v2(h, f)
            else:
                n.nvmlDeviceSetFanSpeed_v2(h, f, max(30, min(100, int(sys.argv[2]))))
else:
    if cmd != "show":
        sys.exit("usage: oc.py show | set CORE_MHZ MEM_MHZ | fan PERCENT|auto | reset")
show()
