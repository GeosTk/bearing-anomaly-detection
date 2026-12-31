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
