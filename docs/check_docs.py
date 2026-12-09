"""Check documentation links, page markup, and supplementary checksums.

Run with python docs/check_docs.py (Python 3.10+, standard library only).
External URLs, browser rendering, and GPU execution are outside this check.
"""
from collections import Counter
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
# The Pages workflow (.github/workflows/pages.yml) copies these directories into the site, so the page
# refers to them by their site path while the files live elsewhere in the repository.
SITE_ALIASES = {ROOT / "docs/static/videos": ROOT / "supplementary/movies"}
DOCUMENTS = (
    ROOT / "README.md",
    ROOT / "docs/REPRODUCIBILITY.md",
    ROOT / "docs/RESULTS.md",
    ROOT / "docs/index.html",
    ROOT / "benchmark/README.md",
    ROOT / "supplementary/README.md",
    ROOT / ".github/CONTRIBUTING.md",
    ROOT / ".github/SECURITY.md",
    ROOT / ".github/PULL_REQUEST_TEMPLATE.md",
    ROOT / "licenses/NOTICE.md",
)


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.ids = []
        self.urls = []
        self.errors = []
        self.silent_videos = []
        self.video_toggles = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get("id"):
            self.ids.append(attrs["id"])
        for key in ("href", "src"):
            if attrs.get(key):
                self.urls.append(attrs[key])
        if tag == "img" and "alt" not in attrs:
            self.errors.append("image missing alt attribute")
        if attrs.get("data-video-toggle"):
            self.video_toggles.add(attrs["data-video-toggle"])
        if tag == "video" and "controls" not in attrs:
            # A video without native controls must be muted and paired with a pause button.
            if "muted" not in attrs or not attrs.get("id"):
                self.errors.append("video missing playback controls")
            else:
                self.silent_videos.append(attrs["id"])

    handle_startendtag = handle_starttag


def parse_html(text):
    parser = PageParser()
    parser.feed(text)
    for video in parser.silent_videos:
        if video not in parser.video_toggles:
            parser.errors.append(f"video #{video} has no controls and no data-video-toggle pause button")
    return parser


def parse_markdown(text):
    visible = re.sub(r"(?ms)^[ \t]*```.*?\n.*?^[ \t]*```[ \t]*$", "", text)
    headings = set()
    counts = Counter()
    for title in re.findall(r"(?m)^#{1,6}\s+(.+)$", visible):
        slug = re.sub(r"[^\w -]", "", unescape(title.strip()).lower()).replace(" ", "-")
        index = counts[slug]
        counts[slug] += 1
        headings.add(f"{slug}-{index}" if index else slug)
    parser = parse_html(visible)
    return re.findall(r"\]\(([^)\s]+)\)", visible) + parser.urls, headings.union(parser.ids)


def anchors(path):
    if path.suffix.lower() == ".md":
        return parse_markdown(path.read_text(encoding="utf-8"))[1]
    if path.suffix.lower() == ".html":
        return set(parse_html(path.read_text(encoding="utf-8")).ids)
    return None


def main():
    errors = []
    count = 0
    for source in DOCUMENTS:
        content = source.read_text(encoding="utf-8")
        if source.suffix == ".html":
            parsed = parse_html(content)
            links = parsed.urls
            errors.extend(f"{source.relative_to(ROOT)}: {issue}" for issue in parsed.errors)
            for anchor, n in Counter(parsed.ids).items():
                if n > 1:
                    errors.append(f"{source.relative_to(ROOT)}: duplicate id {anchor}")
        else:
            links, _ = parse_markdown(content)

        for link in links:
            parts = urlsplit(link)
            if parts.scheme or parts.netloc or not (parts.path or parts.fragment):
                continue
            target = (source.parent / unquote(parts.path)).resolve() if parts.path else source
            for site, real in SITE_ALIASES.items():
                if target.is_relative_to(site):
                    target = real / target.relative_to(site)
            count += 1
            if not target.is_relative_to(ROOT) or not target.exists():
                errors.append(f"{source.relative_to(ROOT)}: unresolved local link {link}")
                continue
            if parts.fragment and target.is_file():
                known = anchors(target)
                if known is not None and unquote(parts.fragment) not in known:
                    errors.append(f"{source.relative_to(ROOT)}: unresolved anchor {link}")

    script = ROOT / "docs/static/js/main.js"
    for link in re.findall(r'src:\s*"([^"]+)"', script.read_text(encoding="utf-8")):
        target = (ROOT / "docs" / link).resolve()
        for site, real in SITE_ALIASES.items():
            if target.is_relative_to(site):
                target = real / target.relative_to(site)
        count += 1
        if not target.is_file():
            errors.append(f"docs/static/js/main.js: unresolved local link {link}")

    directory = ROOT / "supplementary"
    manifest = json.loads((directory / "MANIFEST.json").read_text(encoding="utf-8"))
    files = manifest["movies"] + manifest["tables"]
    for entry in files:
        path = directory / entry["path"]
        if not path.is_file():
            errors.append(f"Missing supplementary file: {entry['path']}")
            continue
        data = path.read_bytes()
        if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
            errors.append(f"Checksum mismatch: {entry['path']}")

    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"Documentation checks passed ({count} local references; page markup and supplementary checksums).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
