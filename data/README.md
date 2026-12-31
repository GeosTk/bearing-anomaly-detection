# Source manifest

Each column is a nominal motor load. Entries are CWRU MATLAB file IDs.

| Condition | 0 hp | 1 hp | 2 hp | 3 hp |
|---|---:|---:|---:|---:|
| [Normal](https://engineering.case.edu/bearingdatacenter/normal-baseline-data) |97|98|99|100|
| [Inner race](https://engineering.case.edu/bearingdatacenter/48k-drive-end-bearing-fault-data) |109|110|111|112|
| Ball |122|123|124|125|
| Outer race at 6 o'clock |135|136|137|138|

The last three rows come from the same 48 kHz table for 0.007-inch defects. See the [test apparatus](https://engineering.case.edu/bearingdatacenter/apparatus-and-procedures) for background.

Run `python -m src.download_data` from the root. The downloader appends each filename in [sha256.txt](sha256.txt) to https://engineering.case.edu/sites/default/files/ and verifies the bytes before caching them in data/raw. If a hash changes, inspect the upstream file before replacing the manifest. The [recording audit](../results/recordings.csv) identifies the exact channels and sample counts. Raw recordings belong to their respective owners and are excluded from the code license.

## Phase 2 additional fault data

The [48 kHz source table](https://engineering.case.edu/bearingdatacenter/48k-drive-end-bearing-fault-data) supplies 22 additional drive-end files. The mil column in the predictions measures defect diameter in thousandths of an inch. See the [second checksum manifest](phase2_sha256.txt).

| Diameter | Fault | 0 hp | 1 hp | 2 hp | 3 hp |
|---|---|---:|---:|---:|---:|
| 0.014 in | Inner race | excluded | excluded | 176 | 177 |
| 0.014 in | Ball | 189 | 190 | 191 | 192 |
| 0.014 in | Outer race at 6 | 201 | 202 | 203 | 204 |
| 0.021 in | Inner race | 213 | 214 | 215 | 217 |
| 0.021 in | Ball | 226 | 227 | 228 | 229 |
| 0.021 in | Outer race at 6 | 238 | 239 | 240 | 241 |

File 174 contains X173_DE_time with only 63,788 samples. File 175 contains X217_DE_time. Both lack their expected channel and are excluded. File 217 contains two drive-end channels and only X217_DE_time is used. Each accepted file supplies 40 windows. These recordings never enter model fitting or threshold calibration.
