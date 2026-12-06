#!/usr/bin/env python3
"""Download two real, public AntiFold example complexes for local smoke tests."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request


SOURCES = {
    "3hfm": {
        "url": "https://raw.githubusercontent.com/oxpig/AntiFold/master/data/antibody_antigen/3hfm.pdb",
        "chains": {"H": "VH", "L": "VL", "Y": "antigen"},
        "git_blob_sha1": "0e1d939e18ab6198cb8eefc90c2dafa0db5561ae",
    },
    "9hzj": {
        "url": "https://raw.githubusercontent.com/oxpig/AntiFold/master/data/nanobody/nanobody_antigen_9hzj_imgt.pdb",
        "chains": {"B": "VHH", "A": "antigen"},
        "git_blob_sha1": "21dff22ecf9d0d8df049d26f1383f92e4760f228",
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("tests/data"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    provenance = {}
    for pdb_id, source in SOURCES.items():
        destination = args.output_dir / f"{pdb_id}.pdb"
        if not destination.exists() or args.overwrite:
            request = urllib.request.Request(source["url"], headers={"User-Agent": "antibody-pairing-smoke/0.1"})
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            if not any(line.startswith(b"ATOM  ") for line in data.splitlines()):
                raise ValueError(f"Source did not return PDB coordinates: {source['url']}")
            blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
            if blob != source["git_blob_sha1"]:
                raise ValueError(f"Upstream fixture changed: {source['url']}; review before updating smoke expectations")
            temporary = destination.with_suffix(".pdb.tmp")
            temporary.write_bytes(data)
            temporary.replace(destination)
        data = destination.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if blob != source["git_blob_sha1"]:
            raise ValueError(f"Cached fixture differs from the verified upstream bytes: {destination}")
        provenance[pdb_id] = {**source, "file": destination.name,
                              "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}
        print(f"{destination}: {len(data)} bytes")
    (args.output_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
