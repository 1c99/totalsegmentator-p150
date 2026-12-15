"""Extract TotalSegmentator v1 label maps from the pinned TotalSegmentator 1.5.7 wheel (Apache-2.0).

  python code/scripts/extract_v1_labels.py   ->  code/tt_totalseg/variants/v1_labels.json

nnU-Net v1 plans only hold integer class ids; names live in TotalSegmentator 1.x map_to_binary.py.
"""
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

WHEEL_URL = ("https://files.pythonhosted.org/packages/20/d2/68efa93ef52c477c3e6dd60c0f33f036221a116431d88c102dfa5247b47a/"
             "TotalSegmentator-1.5.7-py3-none-any.whl")
WHEEL_SHA256 = "089f83d4fd614782465562e1711d765d93fdfc6ccdf55929f930b8dc28184da9"
OUT = Path(__file__).resolve().parents[1] / "tt_totalseg" / "variants" / "v1_labels.json"


def main() -> None:
    blob = urllib.request.urlopen(WHEEL_URL).read()
    assert hashlib.sha256(blob).hexdigest() == WHEEL_SHA256, "wheel sha256 mismatch"
    src = zipfile.ZipFile(io.BytesIO(blob)).read("totalsegmentator/map_to_binary.py").decode()
    ns: dict = {}
    exec(compile(src, "map_to_binary.py", "exec"), ns)
    parts = {k: v for k, v in ns["class_map_5_parts"].items() if k != "test"}
    out = {
        "source": {"wheel": WHEEL_URL, "sha256": WHEEL_SHA256, "file": "totalsegmentator/map_to_binary.py", "license": "Apache-2.0"},
        "total": {str(k): v for k, v in ns["class_map"]["total"].items()},
        "parts": {p: {str(k): v for k, v in m.items()} for p, m in parts.items()},
        "taskid_to_part": {str(k): v for k, v in ns["map_taskid_to_partname"].items() if v != "test"},
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {OUT}: total {len(out['total'])} classes, parts {[len(m) for m in out['parts'].values()]}")


if __name__ == "__main__":
    main()
