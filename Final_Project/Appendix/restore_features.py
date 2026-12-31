"""Restore the four original feature tables without overwriting local edits."""
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

root = Path(__file__).resolve().parent
archive = root / "features"
for digest, paths in json.loads((archive / "index.json").read_text()).items():
    for rel in paths:
        target = root / rel
        checksum = hashlib.sha256()
        if target.exists():
            with target.open("rb") as src:
                for block in iter(lambda: src.read(1048576), b""):
                    checksum.update(block)
            if checksum.hexdigest() != digest:
                raise FileExistsError(f"Modified file, refusing to overwrite {target}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=target.parent, delete=False) as out:
                tmp = Path(out.name)
                for part in sorted(archive.glob(digest[:12] + ".*.gz")):
                    with gzip.open(part) as src:
                        for block in iter(lambda: src.read(1048576), b""):
                            checksum.update(block)
                            out.write(block)
            if checksum.hexdigest() != digest:
                tmp.unlink()
                raise ValueError(f"Archive checksum failed for {rel}")
            tmp.rename(target)
        print("Verified", rel)
