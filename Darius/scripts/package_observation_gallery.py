"""Verify the offline gallery, then publish the portable photo archive."""
from gallery_image_versions import publish
from pathlib import Path
import csv
import shutil
import zipfile
from html.parser import HTMLParser
from PIL import Image, ImageDraw

project = Path(__file__).resolve().parents[1]
base = project / "data/image_review"
gallery = base / "observed_gallery"
class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = set()
    def handle_starttag(self, tag, attrs):
        self.paths.update(v for k,v in attrs if k in ("src","href"))

def package():
    with (gallery/"verification.csv").open() as f:
        rows = list(csv.DictReader(f))
    ids = {r["pair"] for r in rows}
    assert len(rows)==len(ids)==169
    ordered = sorted(ids)
    for kind in ("detail","planet","screen"):
        assert {p.stem for p in (gallery/kind).glob("*.png")}==ids
        for offset in range(0,len(ordered),48):
            sheet = Image.new("RGB",(1240,928),"white")
            draw = ImageDraw.Draw(sheet)
            for i,p in enumerate(ordered[offset:offset+48]):
                with Image.open(gallery/kind/(p+".png")) as im:
                    im.load()
                    if kind=="screen":
                        assert im.size==(640,640)
                        continue
                    im.thumbnail((151,124))
                    x,y=i%8*155,i//8*154
                    sheet.paste(im,(x,y))
                    draw.text((x,y+125),p.split("__")[0].split("_")[2],fill="black")
            if kind!="screen":
                sheet.save(gallery/f"{kind}_overview_{offset}.jpg",quality=91)
    index=gallery/"index.html"
    doc=index.read_text(encoding="utf-8")
    note='<p id="pj12">PJ12 M00078 has a bright region recorded in the source. Independent framelets provide in-range candidates for 1,048 of its 528,467 bright map pixels. This observation is excluded from the checked training set. <a href="diagnostics/PJ12_contrast.png">Before and after</a> | <a href="diagnostics/PJ12_overlap.json">Overlap counts</a> | <a href="diagnostics/PJ12_alternates.tif">Candidate values and source framelets (GeoTIFF)</a></p>'
    if 'id="pj12"' not in doc:
        index.write_text(doc.replace("<main>",note+"<main>"),encoding="utf-8")
    landing=base/"index.html"
    old=base/"coverage_gallery_historical.html"
    if not old.exists():
        shutil.copyfile(landing,old)
    landing.write_text('<!doctype html><meta charset="utf-8"><title>JOVIS observations</title><meta http-equiv="refresh" content="0;url=observed_gallery/index.html"><a href="observed_gallery/index.html">Open the verified JOVIS gallery</a>',encoding="utf-8")
    repair_page=base/"restored_window_review/index.html"
    pages=[landing,index,base/"cut_review/index.html"]
    if repair_page.exists():
        pages.append(repair_page)
        link='<p><a href="../restored_window_review/index.html">Seam repairs and reconstruction window checks</a></p>'
        for page in (index,base/"cut_review/index.html"):
            doc=page.read_text(encoding="utf-8")
            if link not in doc:doc=doc.replace("<main>",link+"<main>",1)
            import re
            def repair_link(match):
                card=match.group(0)
                pair=re.search(r"(JNCR_[0-9]+_[0-9]+M[0-9]+_V[0-9]+__JNCR_[0-9]+_[0-9]+C[0-9]+_V[0-9]+)",card)
                if pair:
                    name=pair[1]+"_detail.png"
                    url="../restored_window_review/seams/"+name
                    if url not in card and (page.parent/url).exists():
                        return card.replace("</article>",f' | <a href="{url}">Seam-adjusted native detail</a></article>')
                return card
            page.write_text(re.sub(r"<article>.*?</article>",repair_link,doc,flags=re.S),encoding="utf-8")
    publish(index,gallery)
    publish(base/"cut_review/index.html",gallery)
    listing = {landing,index,gallery/"verification.csv",*gallery.glob("*_overview_*.jpg")}
    for page in pages:
        parser=Links()
        parser.feed(page.read_text(encoding="utf-8"))
        for link in parser.paths:
            target=(page.parent/link).resolve()
            assert target.is_relative_to(base) and target.is_file(), target
            listing.add(target)
    archive=project.parent/"JOVIS_PHOTOS_CUT_REVIEW_2026-11-27.zip"
    temp=archive.with_suffix(".zip.partial")
    with zipfile.ZipFile(temp,"w",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(listing):
            z.write(p,p.relative_to(base).as_posix())
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None and len(z.namelist())==len(listing)
    temp.replace(archive)
    print(len(listing),archive,archive.stat().st_size)

if __name__=="__main__":
    package()
