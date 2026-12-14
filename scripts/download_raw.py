"""Download the restricted Zenodo records into data/, for the GitHub Actions workflow.

Needs the environment variable ZENODO_TOKEN (a Zenodo personal access token of an account with access).
Two records: the raw data (REQUIRED_FILES of pipeline.py, into data/raw/) and the MDT02 sheets of Albacete
(into data/external/mdt02/albacete/). Each file is matched by its name with the files of the record,
including the ones inside a zip.
"""

import io
import json
import os
from pathlib import Path
import sys
from urllib.parse import quote
from urllib.request import Request, urlopen
import zipfile

from urban_accessibility_ml.config import EXTERNAL_DATA_DIR
from urban_accessibility_ml.data.pipeline import REQUIRED_FILES, ZENODO_RECORD_URL

MDT02_RECORD_URL = "https://zenodo.org/records/25189159"
MDT02_FILES = tuple(
    EXTERNAL_DATA_DIR / "mdt02" / "albacete" / f"MDT02-ETRS89-HU30-{sheet}-COB2.tif"
    for sheet in ("0715-4", "0765-4", "0766-3", "0790-2", "0791-1")
)


def request(url: str, token: str):
    return urlopen(Request(url, headers={"Authorization": f"Bearer {token}"}), timeout=120)


def download(record_url: str, required: tuple[Path, ...], token: str) -> None:
    api = f"https://zenodo.org/api/records/{record_url.rstrip('/').rsplit('/', 1)[-1]}"
    with request(f"{api}/files", token) as response:
        entries = json.load(response).get("entries", [])

    # file name -> content, from the loose files and from inside the zips of the record
    contents: dict[str, bytes] = {}
    for entry in entries:
        with request(f"{api}/files/{quote(entry['key'])}/content", token) as response:
            data = response.read()
        if entry["key"].endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                contents.update({Path(n).name: zf.read(n) for n in zf.namelist() if not n.endswith("/")})
        else:
            contents[Path(entry["key"]).name] = data

    missing = [f.name for f in required if f.name not in contents]
    if missing:
        sys.exit(f"Not in the Zenodo record: {missing}. Files seen: {sorted(contents)}")

    for file in required:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(contents[file.name])
        print(f"{file.name}: {file.stat().st_size} bytes")


def main() -> None:
    token = os.environ.get("ZENODO_TOKEN")
    if not token:
        sys.exit("ZENODO_TOKEN is not set (repository secret).")
    download(ZENODO_RECORD_URL, REQUIRED_FILES, token)
    download(MDT02_RECORD_URL, MDT02_FILES, token)


if __name__ == "__main__":
    main()
