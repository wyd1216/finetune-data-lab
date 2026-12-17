"""Read selected reference JPEGs from USC's public Digital Hand Atlas ZIP."""

import hashlib
import io
import re
from collections import Counter
from pathlib import PurePosixPath
from zipfile import ZipFile

import httpx
from PIL import Image

from .rrg import file_sha, require
from .rrg_run import TransferLedger

PAGE = "https://ipilab.usc.edu/research/baaweb/"
ARCHIVE = "https://drive.usercontent.google.com/download?id=1dVkT4EgxTtgJtUDh28bkHR_aWd8tESO5&export=download&confirm=t"
SIZE = 7_270_275_966
REVISION = "Sat, 08 Sep 2018 00:40:35 GMT"
MAX_RANGE = 12 * 1024 ** 2


class ArchiveRanges(io.RawIOBase):
    def __init__(self, client, ledger):
        self.client = client
        self.ledger = ledger
        self.position = 0

    def seek(self, offset, whence=0):
        self.position = offset + {0: 0, 1: self.position, 2: SIZE}[whence]
        if self.position < 0:
            raise OSError("Negative ZIP offset")
        return self.position

    def tell(self):
        return self.position

    def read(self, count=-1):
        count = min(count if count >= 0 else SIZE, SIZE - self.position)
        if count <= 0:
            return b""
        require(count <= MAX_RANGE, "Atlas ZIP range too large")
        start, end = self.position, self.position + count - 1
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        with (self.ledger.transfer(f"{start}-{end}", count) as consume,
              self.client.stream("GET", ARCHIVE, headers=headers) as response):
            require(response.status_code == 206
                    and response.headers.get("content-range") == f"bytes {start}-{end}/{SIZE}"
                    and response.headers.get("content-encoding", "identity").lower() == "identity"
                    and response.headers.get("last-modified") == REVISION, "Atlas ZIP range or revision differs")
            body = bytearray()
            for chunk in response.iter_raw():
                consume(len(chunk))
                require(len(body) + len(chunk) <= count, "Atlas ZIP range body exceeds expectation")
                body.extend(chunk)
        require(len(body) == count, "Truncated Atlas ZIP range")
        self.position += count
        return bytes(body)


def select(archive, *, target=24):
    """Choose unique public image IDs, balanced across the published age strata."""
    jpegs = [row for row in archive.infolist() if row.filename.lower().endswith(".jpg")]
    dicoms = [row for row in archive.infolist() if row.filename.lower().endswith(".dcm")]
    jpg_ids = Counter(PurePosixPath(row.filename).stem for row in jpegs)
    dcm_ids = {PurePosixPath(row.filename).stem: row for row in dicoms}
    require(len(dcm_ids) == len(jpegs) == len(dicoms) == 1390 and set(jpg_ids) <= set(dcm_ids),
            "Atlas JPEG/DICOM identifier inventory differs")
    strata = [[] for _ in range(3)]
    for item in jpegs:
        path = PurePosixPath(item.filename)
        dicom = dcm_ids[path.stem]
        if jpg_ids[path.stem] != 1 or PurePosixPath(dicom.filename).parts[2:-1] != path.parts[2:-1]:
            continue
        age = re.search(r"(\d\d)$", path.parent.name)
        require(age and re.fullmatch(r"\d+", path.stem), "Unexpected Atlas cohort member")
        age = int(age[1])
        strata[min(age // 6, 2)].append((item, dicom))
    selected = []
    for index, pool in enumerate(strata):
        pool.sort(key=lambda pair: hashlib.sha256(f"42:{pair[0].filename}".encode()).digest())
        selected.extend(pool[:target // 3 + (index < target % 3)])
    return selected


def acquire(output):
    import pydicom

    output.mkdir(parents=True, exist_ok=True)
    ledger = TransferLedger(output.parent / "atlas-transfer", {"url": ARCHIVE, "size": SIZE, "revision": REVISION},
                            max_requests=180, max_bytes=36 * 1024 ** 2)
    with httpx.Client(timeout=25, follow_redirects=True) as client:
        source = ArchiveRanges(client, ledger)
        with ZipFile(source) as archive:
            selected = select(archive)
            evidence = []
            for item, dicom in selected:
                require(0 < item.file_size <= MAX_RANGE, "Invalid Atlas JPEG member size")
                key = PurePosixPath(item.filename).stem
                with archive.open(dicom) as stream:
                    header = stream.read(8192)
                subject = pydicom.dcmread(io.BytesIO(header), specific_tags=["PatientID"],
                                          stop_before_pixels=True).get("PatientID")
                require(isinstance(subject, str) and subject.strip(), "Missing Atlas source patient identifier")
                subject = subject.strip()
                path = output / f"dha-{key}.png"
                jpeg = archive.read(item)
                with Image.open(io.BytesIO(jpeg)) as image:
                    require(image.format == "JPEG" and min(image.size) >= 128
                            and image.getexif().get(274) in (None, 1), "Invalid Atlas source radiograph or orientation")
                    # Keep the full image field and omit source JPEG metadata.
                    display = image.convert("L")
                    display.info.clear()
                    display.save(path)
                evidence.append({"source_key": key, "member": item.filename, "crc32": f"{item.CRC:08x}",
                                 "bytes": item.file_size, "image": path.name, "image_sha256": file_sha(path),
                                 "jpeg_sha256": hashlib.sha256(jpeg).hexdigest(),
                                 "patient_group": "DHA:" + hashlib.sha256(f"Digital Hand Atlas:{subject}".encode()).hexdigest()})
            require(len({row["patient_group"] for row in evidence}) == len(evidence) == len(selected),
                    "Atlas sample repeats a source patient")
    stats = ledger.stats
    return {"records": evidence, "requests": stats["requests"], "body_bytes": stats["body_bytes_read"],
            "source": PAGE, "archive_bytes": SIZE, "archive_last_modified": REVISION}
