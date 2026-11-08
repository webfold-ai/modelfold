"""OlmoEarth-v1.3-Base features for the eo_probe chips.

Input: 12-band S2 L2A chips dumped by `eo_probe --dump-s2-12` (DN, 10 m, [band][row][col]).
Output: per chip, per 16 px patch (row-major, 8x8 per chip), the student location tokens
(128-d, and the 64-d Matryoshka prefix), averaged over the 4x4 encoder tokens in each patch.
"""
import json, os, sys, time
import numpy as np
import torch
from olmoearth_pretrain.model_loader import load_model_from_path
from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue

S2 = sys.argv[1]
OUT = sys.argv[2]
CKPT = sys.argv[3]
CHIP, PATCH_SIZE, PPS = 128, 4, 8          # encoder token = 4 px = 40 m; 16 px patch = 4x4 tokens
BATCH = 8
DATES = {"train": (15, 5, 2024), "test": (7, 6, 2024)}   # (day, zero-indexed month, year)
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(4)

model = load_model_from_path(CKPT, load_weights=True).eval()
enc = model.encoder
print("loaded encoder", flush=True)

for split in ["train", "test"]:
    meta = json.load(open(f"{S2}/pats_{split}.json"))
    n = meta["chips"]
    assert meta["bands"] == ["B02","B03","B04","B08","B05","B06","B07","B8A","B11","B12","B01","B09"], meta["bands"]
    x = np.fromfile(f"{S2}/s2_12_{split}.f32", dtype="<f4").reshape(n, 12, CHIP, CHIP)
    x = x / 10000.0                                        # predefined min 0, max 10000 per band
    f128 = np.zeros((n, PPS * PPS, 128), np.float32)
    f64 = np.zeros((n, PPS * PPS, 64), np.float32)
    ts_one = torch.tensor([DATES[split]], dtype=torch.long)
    t0 = time.time()
    for i in range(0, n, BATCH):
        xb = torch.from_numpy(x[i:i + BATCH]).permute(0, 2, 3, 1)[:, :, :, None, :].float()
        b = xb.shape[0]
        mask = torch.full((b, CHIP, CHIP, 1, 3), MaskValue.ONLINE_ENCODER.value, dtype=torch.long)
        sample = MaskedOlmoEarthSample(
            timestamps=ts_one.repeat(b, 1, 1),
            sentinel2_l2a=xb,
            sentinel2_l2a_mask=mask,
        )
        with torch.no_grad():
            out = enc(sample, patch_size=PATCH_SIZE)
        st = out["student_location_tokens"]                 # [b, 32, 32, 128]
        tok = CHIP // PATCH_SIZE
        k = tok // PPS                                      # tokens per patch side = 4
        pooled = st.reshape(b, PPS, k, PPS, k, 128).mean(dim=(2, 4))   # [b, 8, 8, 128]
        f128[i:i + b] = pooled.reshape(b, PPS * PPS, 128).numpy()
        f64[i:i + b] = pooled[..., :64].reshape(b, PPS * PPS, 64).numpy()
        if (i // BATCH) % 5 == 0:
            print(f"{split} {i + b}/{n} chips, {time.time() - t0:.0f}s", flush=True)
    f128.astype("<f4").tofile(f"{OUT}/olmo_{split}_olmo_student128.f32")
    f64.astype("<f4").tofile(f"{OUT}/olmo_{split}_olmo_student64.f32")
    print(f"{split}: wrote {n} chips in {time.time() - t0:.0f}s", flush=True)
print("done", flush=True)
