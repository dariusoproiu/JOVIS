"""Publish immutable globe images so local browser thumbnails follow the current render."""
import hashlib
from html.parser import HTMLParser
from pathlib import Path
import re

# Both gallery pages use relative paths to the same observation images.
GLOBE_URL = re.compile(r'((?:\.\./observed_gallery/)?)(?:planet|planet_versions)/(JNCR_[A-Za-z0-9_]+)(?:\.[0-9a-f]{64})?\.png')

class PreviewLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.anchor = None
        self.previews = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'a':
            self.anchor = attrs.get('href')
        elif tag == 'img':
            if attrs.get('src') != self.anchor or not self.anchor:
                raise ValueError('Gallery image and click target differ')
            self.previews.append(self.anchor)

    def handle_endtag(self, tag):
        if tag == 'a':
            self.anchor = None

def publish(page, gallery):
    versions = gallery / 'planet_versions'
    versions.mkdir(exist_ok=True)
    urls = {}
    def replace(match):
        prefix, pair = match.groups()
        if pair not in urls:
            content = (gallery/'planet'/(pair+'.png')).read_bytes()
            version = versions/(pair+'.'+hashlib.sha256(content).hexdigest()+'.png')
            if not version.exists() or version.read_bytes() != content:
                temporary = version.with_suffix('.partial')
                temporary.write_bytes(content)
                temporary.replace(version)
            urls[pair] = 'planet_versions/'+version.name
        return prefix+urls[pair]

    document = GLOBE_URL.sub(replace,page.read_text(encoding='utf-8'))
    check = PreviewLinks()
    check.feed(document)
    expected = {p.stem for p in (gallery/'planet').glob('*.png')}
    if set(urls) != expected or len(check.previews) != len(expected) or len(set(check.previews)) != len(expected):
        raise ValueError('Gallery preview inventory differs from rendered globes')
    tmp = page.with_suffix('.partial.html')
    tmp.write_text(document,encoding='utf-8')
    tmp.replace(page)
