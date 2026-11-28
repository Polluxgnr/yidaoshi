"""Download the freely licensed photos of Chinese number gestures used by Wikipedia.

They are the only *real* photos of 7 and 9 we found under a free licence: one hand per number,
so they are a sanity check, not a benchmark. Licence and author of every file are saved next to
it (data/external/wiki/SOURCES.json) and repeated in the README.
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request

from yidaoshi.config import DATA

FILES = {
    "Chinesische.Zahl.Eins.jpg": 1, "Chinesische.Zahl.Zwei.jpg": 2, "Chinesische.Zahl.Drei.jpg": 3,
    "Chinese number three.jpg": 3, "Chinesische.Zahl.Vier.jpg": 4, "Chinesische.Zahl.Fuenf.jpg": 5,
    "Chinesische.Zahl.Sechs.jpg": 6, "Chinesische.Zahl.Sieben.jpg": 7,
    "Gesture of number 7 in coastal South China.jpg": 7, "Chinesische.Zahl.Acht.jpg": 8,
    "Gesture of number 8 in coastal South China.jpg": 8, "Chinesische.Zahl.Neun.jpg": 9,
    "Chinesische.Zahl.Zehn.jpg": 10,
}  # fmt: skip
API = "https://commons.wikimedia.org/w/api.php"
UA = {
    "User-Agent": "yidaoshi-research/0.1 (portfolio project; https://github.com/Polluxgnr/yidaoshi)"
}


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def main() -> None:
    out = DATA / "external" / "wiki"
    out.mkdir(parents=True, exist_ok=True)
    sources = {}
    for name, number in FILES.items():
        q = urllib.parse.urlencode({"action": "query", "titles": f"File:{name}", "prop": "imageinfo",
                                    "iiprop": "url|extmetadata", "iiurlwidth": 1024,
                                    "format": "json"})  # fmt: skip
        page = next(iter(json.loads(_get(f"{API}?{q}"))["query"]["pages"].values()))
        info = page["imageinfo"][0]
        meta = info.get("extmetadata", {})
        clean = lambda k, meta=meta: re.sub("<[^>]+>", "", meta.get(k, {}).get("value", "")).strip()  # noqa: E731
        local = out / re.sub(r"[^A-Za-z0-9._-]", "_", name)
        local.write_bytes(_get(info.get("thumburl") or info["url"]))
        sources[local.name] = {"number": number, "title": name, "page": info["descriptionurl"],
                               "licence": clean("LicenseShortName"), "author": clean("Artist")}  # fmt: skip
        print(
            f"{number:2d}  {name}  [{sources[local.name]['licence']}]  {sources[local.name]['author']}"
        )
        time.sleep(1.0)
    (out / "SOURCES.json").write_text(json.dumps(sources, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
