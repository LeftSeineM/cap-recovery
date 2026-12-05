"""Search the CAP catalog without importing any robotics runtime."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8-sig"))


def locate(entry):
    node = ast.parse((ROOT / entry["source"]).read_bytes())
    for name in entry["symbol"].split("."):
        node = next(n for n in node.body if getattr(n, "name", None) == name)
    return node


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="*", help="All terms must match")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    entries = read("catalog.json")
    seen = set()
    for entry in entries:
        if not args.check and not all(
            term.casefold() in " ".join(entry.values()).casefold() for term in args.query
        ):
            continue
        key = (entry["source"], entry["symbol"])
        if key in seen:
            raise ValueError(f"duplicate: {key}")
        seen.add(key)
        try:
            node = locate(entry)
        except StopIteration:
            raise ValueError(f"symbol missing: {key}") from None
        if not args.check:
            print(f'{entry["family"]} · {entry["label"]} [{entry["level"]}]')
            print(f'  {entry["source"]}:{node.lineno}  {entry["symbol"]}({ast.unparse(node.args)})')
            print(f'  {entry["requires"]}')
    if args.check:
        hashes = 0
        for record in read("worker-sources.json").values():
            for source, expected in record["source_files_sha256"].items():
                if hashlib.sha256((ROOT / source).read_bytes()).hexdigest() != expected:
                    raise ValueError(f"checksum mismatch: {source}")
                hashes += 1
        print(f"{len(seen)} symbols, {hashes} source checksums OK")


if __name__ == "__main__":
    main()
