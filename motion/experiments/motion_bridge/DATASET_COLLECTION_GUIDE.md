# SheGuard_AI — Real Smartphone IMU Dataset Collection Guide

> **Status:** No real smartphone IMU CSV recordings are currently present in this repository.  
> **Privacy rule:** Do **NOT** record personal location (GPS), audio, video, names, emails, or identifying metadata.

---

## 1. Recommended Recording Categories (~15–30 seconds each)

| # | Category ID | Placement | Description |
|---|---|---|---|
| 1 | `stationary_desk` | Flat on desk | Phone completely still, screen up |
| 2 | `walking_normal` | Pocket or hand (record placement) | Steady normal walking pace |
| 3 | `light_jogging` | Pocket or hand (record placement) | Light jogging on flat ground |
| 4 | `walking_pocket` | Front trouser/jacket pocket | Normal walking while carried in pocket |
| 5 | `walking_hand` | Held naturally in hand | Normal walking while holding phone |
| 6 | `pocket_handling` | Pocket / hand transition | Ordinary taking out, putting back, fidgeting |

*(Do **NOT** perform unsafe real falls for this pilot dataset.)*

---

## 2. Metadata to Record per Clip

For each exported CSV, record only non-identifying technical metadata:
- `recording_id` (opaque, e.g., `imu_walk_001`)
- `category` (one of the 6 category IDs above)
- `placement` (`desk`, `pocket`, `hand`, `bag`, etc.)
- `device_model` (optional, e.g., `Pixel 7` or `UNKNOWN`)
- `target_sample_rate_hz` (aim for **`50 Hz`**)
- `timestamp_unit` (`s`, `ms`, or `ns` — **hardware monotonic clock**, not wall clock)
- `accel_unit` (`m/s^2` / `m/s2` or `g`)
- `gyro_unit` (`rad/s` or `deg/s`, if recorded)
- `duration_sec` (target `15–30 s`)
- `notes` (optional non-PII notes)

---

## 3. Expected CSV Schema

Required columns (custom vendor column names can be mapped with `column_map`):
- `timestamp`
- `ax`, `ay`, `az`

Optional columns (leave blank or omit if sensor is unavailable — **never fill with `0`**):
- `gx`, `gy`, `gz` (gyroscope)
- `lx`, `ly`, `lz` (linear acceleration)
- `roll`, `pitch`, `yaw` (orientation)
- `source_id` (opaque device label)

---

## 4. How to Run Offline Validation Once Real CSVs Are Exported

```powershell
.\venv\Scripts\python.exe -m motion.experiments.motion_bridge.dataset_validator `
  --csv path\to\recording.csv `
  --category stationary_desk `
  --placement desk `
  --timestamp-unit ns `
  --accel-unit "m/s^2" `
  --gyro-unit "rad/s" `
  --real-data
```

All outputs remain explicitly **uncalibrated heuristic indicators** (`is_calibrated=False`). Do not change detector thresholds or claim real-world accuracy from a small pilot set.
