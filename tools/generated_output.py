"""Output flags shared by the evidence generators. Nothing is written unless asked:

    (no flag)        write nothing; the caller prints its result
    --write          write the committed file
    --out PATH       write PATH instead
    --check          read-only: exit 1 unless the committed file (or --out PATH) equals the generated text
"""
from pathlib import Path


def add_output_args(ap, committed: Path):
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help=f"read-only; exit 1 unless {committed.name} is current")
    mode.add_argument("--write", action="store_true", help=f"write {committed.name}")
    ap.add_argument("--out", type=Path, help="write (or with --check, compare) this path instead of the committed file")


def emit(a, text: str, committed: Path) -> int:
    target = a.out or committed
    if a.check:
        fresh = target.is_file() and target.read_text() == text
        print(f"check: {target} {'is current' if fresh else 'is stale'}")
        return 0 if fresh else 1
    if a.write or a.out:
        target.write_text(text)
        print(f"wrote {target}")
    return 0
