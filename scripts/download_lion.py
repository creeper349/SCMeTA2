"""Download Molenaar et al.'s original LION OBO (File S1, GigaScience 2019).

Article and data: https://doi.org/10.1093/gigascience/giz061
License: https://creativecommons.org/licenses/by/4.0/
"""

from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

SOURCE = "https://pmc-oa-opendata.s3.amazonaws.com/PMC6541037.1/giz061_supplemental_files.zip"
TARGET = Path(__file__).resolve().parents[1] / "lib" / "LION.obo"


def download_lion(target=TARGET):
    if target.exists():
        return target
    with urlopen(SOURCE, timeout=120) as response, ZipFile(BytesIO(response.read())) as archive:
        data = archive.read("Supplemental File 1 LION.obo")
    target.parent.mkdir(exist_ok=True, parents=True)
    with target.open("xb") as output:
        output.write(data)
    return target


if __name__ == "__main__":
    print(download_lion())
