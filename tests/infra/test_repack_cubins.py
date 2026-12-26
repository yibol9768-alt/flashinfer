import base64
import csv
import hashlib
import io
import stat
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "infra"))
from repack_cubins import PREFIX, assemble  # noqa: E402

KERNEL = "pin/foo.cubin"
DATA = b"kernel"
DIGEST = hashlib.sha256(DATA).hexdigest()


def metadata(tmp_path, version):
    metadata = tmp_path / f"flashinfer_cubin-{version}-py3-none-any.whl"
    info = f"flashinfer_cubin-{version}.dist-info/"
    with ZipFile(metadata, "w", ZIP_DEFLATED) as wheel:
        wheel.writestr("flashinfer_cubin/_build_meta.py", f'__version__ = "{version}"')
        wheel.writestr(info + "METADATA", f"Version: {version}\n")
        wheel.writestr(info + "RECORD", b"old content")
    return metadata


def payload(tmp_path, entries):
    p = tmp_path / "payload.zip"
    with ZipFile(p, "w") as z:
        for key, data, kind in entries:
            info = ZipInfo(key)
            info.external_attr = (kind | 0o644) << 16
            z.writestr(info, data, compress_type=ZIP_DEFLATED)
    return p


def test_same_payload_new_versions_and_current_record(tmp_path):
    cache = payload(tmp_path, [(PREFIX + KERNEL, DATA, stat.S_IFREG)])
    original = cache.read_bytes()
    for version in ("1.2.3", "1.2.3.dev20261225"):
        current = metadata(tmp_path, version)
        out = tmp_path / "dist"
        assemble(cache, current, {KERNEL: DIGEST}, out)
        with ZipFile(out / current.name) as z:
            assert z.testzip() is None
            assert z.read(PREFIX + KERNEL) == DATA
            assert version.encode() in z.read("flashinfer_cubin/_build_meta.py")
            record = f"flashinfer_cubin-{version}.dist-info/RECORD"
            rows = list(csv.reader(io.StringIO(z.read(record).decode())))
            assert [record, "", ""] == rows[-1]
            assert len(rows) == len(z.namelist()) == 4
            assert {row[0] for row in rows} == set(z.namelist())
            for name, digest, length in rows[:-1]:
                data = z.read(name)
                encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest())
                assert digest == "sha256=" + encoded.decode().rstrip("=")
                assert len(data) == int(length)
    assert cache.read_bytes() == original


@pytest.mark.parametrize(
    "entries",
    [
        [],
        [(PREFIX + KERNEL, b"corrupt", stat.S_IFREG)],
        [(PREFIX + KERNEL, DATA, stat.S_IFLNK)],
        [(PREFIX + "old", DATA, stat.S_IFREG)],
        [(PREFIX + KERNEL, DATA, stat.S_IFREG), ("stale.py", DATA, stat.S_IFREG)],
    ],
)
def test_bad_cache_never_publishes_a_wheel(tmp_path, entries):
    cache = payload(tmp_path, entries)
    out = tmp_path / "dist"
    with pytest.raises(ValueError):
        assemble(cache, metadata(tmp_path, "1.0"), {KERNEL: DIGEST}, out)
    assert not list(out.iterdir())
