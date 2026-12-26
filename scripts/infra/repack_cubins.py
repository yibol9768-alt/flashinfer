"""Build the release wheel from a payload-only ZIP and fresh package metadata.

Run from a clean flashinfer-cubin checkout. The workflow falls back to the
regular build on any miss, including a damaged or obsolete cache.
"""

import base64
import csv
import hashlib
import io
import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

PREFIX = "flashinfer_cubin/cubins/"


def _record(name, digest, size):
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return name, "sha256=" + encoded, size


def assemble(payload, metadata, expected, output_dir):
    """Retain only verified kernel files. Regenerate every other member."""
    if not expected:
        raise ValueError("Empty artifact manifest")
    records = []
    output_dir.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output_dir) as tmp:
        wheel = Path(tmp) / metadata.name
        shutil.copyfile(payload, wheel)
        with ZipFile(wheel, "a", compression=ZIP_DEFLATED) as output:
            files = output.infolist()
            if len(files) != len(expected) or set(output.namelist()) != {
                PREFIX + name for name in expected
            }:
                raise ValueError("Cached payload inventory differs from current pins")
            for info in files:
                name = info.filename
                if (
                    info.orig_filename != name
                    or "\\" in name
                    or ".." in PurePosixPath(name).parts
                    or not stat.S_ISREG(info.external_attr >> 16)
                    or info.compress_type != ZIP_DEFLATED
                ):
                    raise ValueError(f"Unexpected ZIP member: {name}")
                with output.open(info) as src:
                    digest = hashlib.file_digest(src, "sha256")
                if digest.hexdigest() != expected[name[len(PREFIX) :]]:
                    raise ValueError(f"Bad checksum: {name}")
                records.append(_record(name, digest.digest(), info.file_size))

            with ZipFile(metadata) as fresh:
                (record,) = [
                    n for n in fresh.namelist() if n.endswith(".dist-info/RECORD")
                ]
                for info in fresh.infolist():
                    name = info.filename
                    if name == record:
                        continue
                    if name.startswith(PREFIX):
                        raise ValueError("Metadata build unexpectedly contained cubins")
                    data = fresh.read(info)
                    output.writestr(info, data)
                    records.append(
                        _record(name, hashlib.sha256(data).digest(), len(data))
                    )

                # Match setuptools' RECORD order (package files, data, dist-info).
                records.sort(
                    key=lambda row: (
                        1
                        if row[0].startswith(PREFIX)
                        else 2
                        if ".dist-info/" in row[0]
                        else 0
                    )
                )
                content = io.StringIO()
                rows = csv.writer(content, lineterminator="\n")
                rows.writerows(records)
                rows.writerow([record, "", ""])
                output.writestr(fresh.getinfo(record), content.getvalue())
        wheel.replace(output_dir / wheel.name)
    print(f"Reused {len(expected)} verified artifacts in {metadata.name}")


def main(payload):
    if Path("flashinfer_cubin/cubins").exists() or Path("build").exists():
        raise ValueError("Repacking requires a clean package directory")
    with tempfile.TemporaryDirectory() as tmp:
        # Keep downloaded checksum manifests outside the metadata-only wheel.
        os.environ["FLASHINFER_CUBIN_DIR"] = tmp
        sys.path.insert(0, str(Path.cwd()))
        import build_backend  # noqa: F401 - writes this checkout's _build_meta.py
        from flashinfer.artifacts import CheckSumHash, get_subdir_file_list
        from setuptools import build_meta

        expected = dict(get_subdir_file_list())
        for path, digest in CheckSumHash.map_checksums.items():
            if (
                path in expected
                and hashlib.sha256((Path(tmp) / path).read_bytes()).hexdigest()
                != digest
            ):
                raise ValueError(f"Bad manifest checksum: {path}")
        # Use the same backend as the regular wheel, before staging any payload.
        metadata = Path(tmp) / build_meta.build_wheel(tmp)
        assemble(payload, metadata, expected, Path("dist"))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
