"""Cache the exact MATLAB inputs, verifying each against the committed manifest."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BASE = "https://engineering.case.edu/sites/default/files/"
STARTS = {"Healthy": 97, "Inner race": 109, "Ball": 122, "Outer race": 135}


def download(manifest="sha256.txt"):
    RAW.mkdir(exist_ok=True)
    for line in (ROOT / "data" / manifest).read_text().splitlines():
        expected, name = line.split()
        path = RAW / name
        if path.exists():
            content = path.read_bytes()
        else:
            with urlopen(BASE + name, timeout=90) as response:
                content = response.read()
        if sha256(content).hexdigest() != expected:
            raise ValueError(f"Check source or cache for {name}: SHA-256 mismatch")
        if not path.exists():
            path.write_bytes(content)


if __name__ == "__main__":
    download()
