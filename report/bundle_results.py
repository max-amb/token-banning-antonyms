"""Package saved results and verify every member without extracting it."""

import argparse
import gzip
import hashlib
import io
import os
import tarfile
import tempfile
from pathlib import Path

DIRECTORIES = ("data", "report", "src", "tests")
ROOT_FILES = ("README.md", "pyproject.toml", "uv.lock", "flake.nix", "flake.lock", ".python-version")
CHECKSUMS = "BUNDLE-SHA256SUMS"
DEFAULT_BUNDLE = Path("report/results-data.tar.gz")


def member_paths(root, output):
    excluded = {output.resolve(), output.with_name(output.name + ".sha256").resolve()}
    paths = [root / name for name in ROOT_FILES if (root / name).is_file()]
    for name in DIRECTORIES:
        paths.extend(path for path in (root / name).rglob("*") if (
            path.is_file() and not path.is_symlink()
            and not any(part.startswith(".") or part == "__pycache__" for part in path.relative_to(root).parts)
            and path.suffix != ".pyc" and path.resolve() not in excluded
            and not path.name.startswith("results-data.tar")
        ))
    return sorted(paths)


def member(name, size, mode=0o644):
    item = tarfile.TarInfo(name)
    item.size, item.mode = size, mode
    return item


def build(root, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    paths = member_paths(root, output)
    sums = []
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as temp:
        try:
            with (
                gzip.GzipFile(filename="", fileobj=temp, mode="wb", mtime=0, compresslevel=3) as gz,
                tarfile.open(fileobj=gz, mode="w|") as archive,
            ):
                for path in paths:
                    name = path.relative_to(root).as_posix()
                    mode = 0o755 if os.access(path, os.X_OK) else 0o644
                    with path.open("rb") as stream:
                        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
                        stream.seek(0)
                        archive.addfile(member(name, path.stat().st_size, mode), stream)
                    sums.append(f"{checksum}  {name}\n")
                contents = "".join(sums).encode("utf-8")
                archive.addfile(member(CHECKSUMS, len(contents)), io.BytesIO(contents))
            temp.close()
            Path(temp.name).replace(output)
        finally:
            Path(temp.name).unlink(missing_ok=True)
    with output.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    output.with_name(output.name + ".sha256").write_text(f"{checksum}  {output.name}\n", encoding="utf-8")
    return len(paths)


def verify(bundle):
    hashes = {}
    recorded = None
    with tarfile.open(bundle, "r|gz") as archive:
        for item in archive:
            if not item.isfile() or item.name in hashes or (item.name == CHECKSUMS and recorded is not None):
                raise ValueError(f"unexpected bundle member {item.name!r}")
            if item.name.startswith("/") or ".." in Path(item.name).parts:
                raise ValueError(f"invalid bundle path {item.name!r}")
            with archive.extractfile(item) as stream:
                if item.name == CHECKSUMS:
                    recorded = dict(line.split("  ", 1)[::-1] for line in stream.read().decode().splitlines())
                else:
                    digest = hashlib.sha256()
                    for block in iter(lambda: stream.read(1 << 20), b""):
                        digest.update(block)
                    hashes[item.name] = digest.hexdigest()
    if not recorded or hashes != recorded:
        raise ValueError("bundle members do not match their SHA-256 manifest")
    sidecar = bundle.with_name(bundle.name + ".sha256")
    if sidecar.is_file():
        with bundle.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if sidecar.read_text(encoding="utf-8").split() != [actual, bundle.name]:
            raise ValueError("bundle does not match its external checksum")
    return len(hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not args.verify_only:
        build(args.root, args.output)
    print(f"Verified {verify(args.output)} files in {args.output}")
