# Data

All files are raw recordings from `recorder/record.py`, 100 Hz, one row per sample. They have not been edited.

## Columns

| Column | Unit | Description |
|---|---|---|
| `label` | | Take name given to the recorder |
| `t_us` | microseconds | Board time from `micros()` (32-bit, wraps; the analysis unwraps it) |
| `thumb_adc`, `index_adc`, `middle_adc`, `ring_adc` | ADC counts (0-4095) | 12-bit reading of each FSR divider, uncalibrated |
| `ax_g`, `ay_g`, `az_g` | g | IMU acceleration |
| `gx_dps`, `gy_dps`, `gz_dps` | degrees/s | IMU angular velocity |

## Recordings

| File | Purpose | Block order (T thumb, I index, M middle, R ring) |
|---|---|---|
| `pluck_train_01_v3.csv` | Training | T-I-M-R |
| `pluck_train_02.csv` | Training | I-T-R-M |
| `pluck_train_03_v2.csv` | Training | M-I-T-R |
| `pluck_train_04.csv` | Training | R-M-I-T |
| `pluck_test_01.csv` | Test | T-R-M-I |
| `pluck_test_02.csv` | Test | I-T-R-M |
| `pluck_test_03.csv` | Test | M-I-T-R |
| `pluck_test_04.csv` | Test | R-M-I-T |
| `rest_start.csv`, `rest_end.csv` | Hand at rest, start and end of session | none |
| `song_01.csv` ... `song_04.csv` | Four performances of the same short piece | none (no note labels) |
| `superseded/pluck_train_01.csv` | Earlier version of training take 01, replaced and not analysed | T-I-M-R |

Each pluck take has four blocks of ten intended plucks with one finger per block. Finger labels are assigned from this
block order. Only blocks in which the detector found exactly ten candidates are scored (26 of 32 blocks).
Block orders were reviewed by the performer after recording; individual plucks were not verified against video.

Total analysed data: 14 recordings, 1240.2 s, 124,041 rows (`results/data_inventory.csv`).
