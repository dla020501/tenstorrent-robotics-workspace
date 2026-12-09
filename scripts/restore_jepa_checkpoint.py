"""Rebuild a VLA-JEPA policy directory from the public base and one experiment delta."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

FILES = {
    "config.json", "model.safetensors", "policy_preprocessor.json",
    "policy_postprocessor.json", "policy_preprocessor_step_3_normalizer_processor.safetensors",
    "policy_postprocessor_step_2_unnormalizer_processor.safetensors",
}
CHUNK = 1024 * 1024


def restore_file(base_path, output_path, row, archive):
    blocks = {offset: (length, member) for offset, length, member in row["blocks"]}
    if len(blocks) != len(row["blocks"]):
        raise ValueError("Duplicate block offsets")
    base_hash = hashlib.sha256()
    result_hash = hashlib.sha256()
    with base_path.open("rb") as source, output_path.open("xb") as dest:
        for offset in range(0, row["size"], CHUNK):
            size = min(CHUNK, row["size"] - offset)
            data = source.read(size)
            base_hash.update(data)
            data = data.ljust(size, b"\0")
            if offset in blocks:
                length, member = blocks.pop(offset)
                if length != size or archive.getinfo(member).file_size != size:
                    raise ValueError(f"Invalid update length at offset {offset}")
                change = archive.read(member)
                data = (int.from_bytes(data, "little") ^ int.from_bytes(change, "little")).to_bytes(size, "little")
            dest.write(data)
            result_hash.update(data)
        for tail in iter(lambda: source.read(CHUNK), b""):
            base_hash.update(tail)
    if blocks or base_hash.hexdigest() != row["base_sha256"] or result_hash.hexdigest() != row["sha256"]:
        raise ValueError(f"Checksum or offset mismatch for {base_path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream_directory", type=Path)
    parser.add_argument("delta_zip", type=Path)
    parser.add_argument("new_directory", type=Path)
    args = parser.parse_args()
    if args.new_directory.exists() or args.new_directory.is_symlink():
        parser.error("Choose a new directory for the restored checkpoint")
    args.new_directory.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.delta_zip) as archive, tempfile.TemporaryDirectory(dir=args.new_directory.parent) as temp:
        policy = Path(temp) / "policy"
        policy.mkdir()
        index = json.loads(archive.read("index.json"))
        if set(index["files"]) != FILES:
            raise ValueError("Expected six checkpoint and processor files")
        for name, row in index["files"].items():
            restore_file(args.upstream_directory / name, policy / name, row, archive)
        policy.rename(args.new_directory)
    print(f"{index['variant']}: six files verified; model SHA-256 {index['files']['model.safetensors']['sha256']}")


if __name__ == "__main__":
    main()
