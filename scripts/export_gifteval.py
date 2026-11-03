#!/usr/bin/env python3
"""Export GIFT-Eval (HuggingFace `Salesforce/GiftEval`, Arrow directories) to flat `CFSERIE1` files.

This is the exporter `src/cast/gift.rs` documents.  It copies values verbatim (float32 -> float64,
an exact widening), performs no imputation / resampling / rescaling, and expands multivariate
entries to univariate series exactly as the official loader does (`item_id + "_dim" + i`).

The split constants are transcribed from the official loader,
https://github.com/SalesforceAIResearch/gift-eval/blob/main/src/gift_eval/data.py :

    TEST_SPLIT = 0.1 ; MAX_WINDOW = 20
    PRED_LENGTH_MAP     = {"M": 12, "W": 8, "D": 30, "H": 48, "T": 48, "S": 60}
    M4_PRED_LENGTH_MAP  = {"A": 6, "Q": 8, "M": 18, "W": 13, "D": 14, "H": 48}
    term multiplier     = {short: 1, medium: 10, long: 15}
    prediction_length   = multiplier * map[norm_freq]
    windows             = 1 for M4 datasets, else min(max(1, ceil(TEST_SPLIT * min_series_length / prediction_length)), 20)

Usage:
    export_gifteval.py --raw ~/gifteval_raw --out ~/gifteval_data --all
    export_gifteval.py --raw ~/gifteval_raw --out ~/gifteval_data --task solar/H/short
"""
import argparse
import math
import os
import re
import struct
import sys

import numpy as np
import pyarrow as pa

TEST_SPLIT = 0.1
MAX_WINDOW = 20
M4_PRED_LENGTH_MAP = {"A": 6, "Q": 8, "M": 18, "W": 13, "D": 14, "H": 48}
PRED_LENGTH_MAP = {"M": 12, "W": 8, "D": 30, "H": 48, "T": 48, "S": 60}
MULT = {"short": 1, "medium": 10, "long": 15}
DEPRECATED = {"Y": "A", "YE": "A", "QE": "Q", "ME": "M", "h": "H", "min": "T", "s": "S", "us": "U"}

# The 97 leaderboard rows (same strings as `gift::OFFICIAL_TASKS`).
OFFICIAL_TASKS = """
bitbrains_fast_storage/H/short bitbrains_fast_storage/5T/short bitbrains_fast_storage/5T/medium
bitbrains_fast_storage/5T/long solar/H/short solar/H/medium solar/H/long solar/W/short solar/D/short
solar/10T/short solar/10T/medium solar/10T/long m_dense/D/short m_dense/H/short m_dense/H/medium
m_dense/H/long ett2/H/short ett2/H/medium ett2/H/long ett2/D/short ett2/W/short ett2/15T/short
ett2/15T/medium ett2/15T/long ett1/H/short ett1/H/medium ett1/H/long ett1/D/short ett1/W/short
ett1/15T/short ett1/15T/medium ett1/15T/long electricity/15T/short electricity/15T/medium
electricity/15T/long electricity/W/short electricity/H/short electricity/H/medium electricity/H/long
electricity/D/short bitbrains_rnd/H/short bitbrains_rnd/5T/short bitbrains_rnd/5T/medium
bitbrains_rnd/5T/long loop_seattle/H/short loop_seattle/H/medium loop_seattle/H/long
loop_seattle/5T/short loop_seattle/5T/medium loop_seattle/5T/long loop_seattle/D/short
bizitobs_application/10S/short bizitobs_application/10S/medium bizitobs_application/10S/long
bizitobs_service/10S/short bizitobs_service/10S/medium bizitobs_service/10S/long bizitobs_l2c/5T/short
bizitobs_l2c/5T/medium bizitobs_l2c/5T/long bizitobs_l2c/H/short bizitobs_l2c/H/medium
bizitobs_l2c/H/long temperature_rain/D/short saugeen/W/short saugeen/M/short saugeen/D/short
covid_deaths/D/short us_births/D/short us_births/M/short us_births/W/short m4_weekly/W/short
m4_quarterly/Q/short m4_daily/D/short m4_hourly/H/short m4_yearly/A/short m4_monthly/M/short
car_parts/M/short sz_taxi/H/short sz_taxi/15T/short sz_taxi/15T/medium sz_taxi/15T/long hospital/M/short
jena_weather/10T/short jena_weather/10T/medium jena_weather/10T/long jena_weather/D/short
jena_weather/H/short jena_weather/H/medium jena_weather/H/long kdd_cup_2018/D/short kdd_cup_2018/H/short
kdd_cup_2018/H/medium kdd_cup_2018/H/long restaurant/D/short hierarchical_sales/D/short
hierarchical_sales/W/short
""".split()

# leaderboard key -> HuggingFace directory name
HF_DIR = {
    "saugeen": "saugeenday",
    "kdd_cup_2018": "kdd_cup_2018_with_missing",
    "temperature_rain": "temperature_rain_with_missing",
    "car_parts": "car_parts_with_missing",
    "loop_seattle": "LOOP_SEATTLE",
    "m_dense": "M_DENSE",
    "sz_taxi": "SZ_TAXI",
}


def norm_freq(freq: str) -> str:
    """`norm_freq_str(to_offset(freq).name)` + `maybe_reconvert_freq`, without pandas version drift."""
    f = freq.split("-")[0]  # drop anchors: A-DEC, W-SUN, Q-DEC
    f = re.sub(r"^\d+", "", f)
    return DEPRECATED.get(f, f)


def open_table(path):
    with pa.memory_map(path) as src:
        try:
            return pa.ipc.open_stream(src).read_all()
        except pa.ArrowInvalid:
            return pa.ipc.open_file(src).read_all()


def find_arrow(raw, key, freq):
    d = HF_DIR.get(key, key)
    for cand in (os.path.join(raw, d, freq), os.path.join(raw, d)):
        if os.path.isdir(cand):
            files = sorted(f for f in os.listdir(cand) if f.endswith(".arrow"))
            if files:
                return [os.path.join(cand, f) for f in files]
    raise FileNotFoundError(f"no arrow for {key}/{freq} under {raw}")


def read_series(paths):
    """Yield (item_id, freq, float64 values) with multivariate -> `<id>_dim<i>` expansion."""
    for p in paths:
        t = open_table(p)
        ids = t.column("item_id").to_pylist()
        freqs = t.column("freq").to_pylist()
        tgt = t.column("target")
        nested = pa.types.is_fixed_size_list(tgt.type) or (
            pa.types.is_list(tgt.type) and pa.types.is_list(tgt.type.value_type)
        )
        for i in range(t.num_rows):
            cell = tgt[i]
            if nested:
                for d, variate in enumerate(cell.values):
                    yield f"{ids[i]}_dim{d}", freqs[i], variate.values.to_numpy(zero_copy_only=False).astype("<f8")
            else:
                yield ids[i], freqs[i], cell.values.to_numpy(zero_copy_only=False).astype("<f8")


def put_str(f, s):
    b = s.encode()
    f.write(struct.pack("<I", len(b)))
    f.write(b)


def export_task(task, raw, out):
    key, freq, term = task.split("/")
    series = list(read_series(find_arrow(raw, key, freq)))
    if not series:
        raise RuntimeError(f"{task}: empty dataset")
    f_norm = norm_freq(series[0][1])
    base = (M4_PRED_LENGTH_MAP if "m4" in key else PRED_LENGTH_MAP)[f_norm]
    pred = MULT[term] * base
    min_len = min(len(v) for _, _, v in series)
    if "m4" in key:
        # Official `Dataset.windows` returns 1 unconditionally for M4 (data.py, `if "m4" in self.name`).
        windows = 1
    else:
        windows = min(max(1, math.ceil(TEST_SPLIT * min_len / pred)), MAX_WINDOW)
    path = os.path.join(out, f"{key}_{freq}_{term}.cfseries")
    with open(path, "wb") as f:
        f.write(b"CFSERIE1")
        f.write(struct.pack("<IIII", 1, len(series), pred, windows))
        put_str(f, f"{key}/{freq}")
        put_str(f, series[0][1])
        for name, _, v in series:
            put_str(f, name)
            f.write(struct.pack("<Q", len(v)))
            f.write(v.tobytes())
    return path, len(series), pred, windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    tasks = OFFICIAL_TASKS if a.all else a.task
    if not tasks:
        sys.exit("give --all or --task dataset/freq/term")
    os.makedirs(a.out, exist_ok=True)
    assert len(OFFICIAL_TASKS) == 97, len(OFFICIAL_TASKS)
    for t in tasks:
        path, n, p, w = export_task(t, a.raw, a.out)
        print(f"{t}: series={n} P={p} W={w} -> {path}", flush=True)


if __name__ == "__main__":
    main()
