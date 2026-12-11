"""Download pinned Stage 4 upstream code and weights into the D: tools directory."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.request

TOOLS=Path(r"D:\Work\Development\Tools\JOVIS-Stage4")
HEADERS={"User-Agent":"JOVIS-Stage4/1"}


def get(url):
    return urllib.request.urlopen(urllib.request.Request(url,headers=HEADERS),timeout=120)


def metadata(url):
    with get(url) as response:
        return json.load(response)


def fetch(name,url,expected=None):
    target=TOOLS/name
    tmp=target.with_suffix(target.suffix+".part")
    if not target.exists():
        digest=hashlib.sha256()
        with get(url) as response,tmp.open("wb") as to:
            while chunk:=response.read(1<<20):
                digest.update(chunk)
                to.write(chunk)
        actual=digest.hexdigest()
        if expected and actual!=expected:
            raise ValueError(f"{name}: digest mismatch {actual} vs {expected}")
        tmp.replace(target)
    with target.open("rb") as file:
        sha=hashlib.file_digest(file,"sha256").hexdigest()
    if expected and sha!=expected:
        raise ValueError(f"{name}: cached digest mismatch")
    print(name,sha,flush=True)
    return dict(name=name,url=url,sha256=sha,bytes=target.stat().st_size)


def git(repo,source,name):
    commit=metadata(f"https://api.github.com/repos/{repo}/commits?path={source}&per_page=1")[0]["sha"]
    return fetch(name,f"https://raw.githubusercontent.com/{repo}/{commit}/{source}")


def hf(repo,source,name,revision=None):
    suffix=f"/revision/{revision}" if revision else ""
    info=metadata(f"https://huggingface.co/api/models/{repo}{suffix}?blobs=true")
    digest=next(row["lfs"]["sha256"] for row in info["siblings"] if row["rfilename"]==source)
    return fetch(name,f"https://huggingface.co/{repo}/resolve/{info['sha']}/{source}",digest)


def main():
    TOOLS.mkdir(exist_ok=True,parents=True)
    tasks=[
        (git,("microsoft/torchgeo","torchgeo/models/dofa.py","upstream_dofa.py")),
        (git,("VCIP-RGBD/DFormer","models/encoders/DFormerv2.py","upstream_dformer.py")),
        (hf,("torchgeo/dofa","dofa_base_patch16_224-a0275954.pth","dofa_base.pth","b8db318b64a90b9e085ec04ba8851233c5893666")),
        (hf,("timm/vit_small_patch14_reg4_dinov2.lvd142m","model.safetensors","dinov2_reg.safetensors")),
        (hf,("bbynku/DFormerv2","DFormerv2/pretrained/DFormerv2_Small_pretrained.pth","dformerv2_small.pth")),
    ]
    assets=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        futures=[pool.submit(fn,*args) for fn,args in tasks]
        for future in futures:
            assets.append(future.result())
    (TOOLS/"provenance.json").write_text(json.dumps(assets,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()

