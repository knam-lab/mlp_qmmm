"""Generate two offline tools using the package presets and local timing record."""

from pathlib import Path
import json
from ..contracts.models import IDS
from ..contracts.plugins import trainers
from ..config.options import preset


def generate():
    root = Path(__file__).parent
    configs = {k: [preset(k, l) for l in range(1, 6)] for k in IDS}
    configs["legacy"] = [preset("dpmm-static", l, True) for l in range(1, 6)]
    specs = {
        k: dict(layouts=v.layouts, defaults=v.defaults, recovery=v.recovery)
        for k, v in trainers().items()
    }
    bench = json.loads((root.parent / "presets/benchmark.json").read_text())
    for page in ("trainer", "tester"):
        html = (
            (root / "template.txt")
            .read_text()
            .replace("PAGE_NAME", page.title())
            .replace(
                "APP_DATA",
                json.dumps(
                    dict(profiles=configs, specs=specs, bench=bench),
                    separators=(",", ":"),
                ).replace("</", "<\\/"),
            )
        )
        (root / (page + ".html")).write_text(html)


if __name__ == "__main__":
    generate()
