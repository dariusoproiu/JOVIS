"""Split the verified full ZIP for FAT32 transfer, preserving the original ZIP."""
from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[1]
def main():
    archive=ROOT.parent/"JOVIS_PROJECT_2026-11-26.zip"
    dest=ROOT.parent/"JOVIS_PROJECT_USB_2026-11-26"
    dest.mkdir(exist_ok=False)
    digest=hashlib.sha256();parts=[]
    with archive.open("rb") as src:
        while src.tell()<archive.stat().st_size:
            name=f"{archive.name}.part{len(parts)+1:03}"
            size=0;h=hashlib.sha256()
            with (dest/name).open("xb") as out:
                while size<2**31:
                    buf=src.read(min(2**20,2**31-size))
                    if not buf:break
                    out.write(buf);digest.update(buf);h.update(buf);size+=len(buf)
            with (dest/name).open("rb") as check:
                assert hashlib.file_digest(check,"sha256").digest()==h.digest()
            parts.append(dict(name=name,size=size,sha256=h.hexdigest()))
    (dest/"parts.json").write_text(json.dumps(dict(archive=archive.name,sha256=digest.hexdigest(),parts=parts),indent=2))
    (dest/"Join-Jovis.ps1").write_text("""param([string]$DestinationDirectory = 'D:\\Work\\Development\\ROSPIN')
$ErrorActionPreference = 'Stop'
$info = Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'parts.json') | ConvertFrom-Json
$dir = (Resolve-Path -LiteralPath $DestinationDirectory).Path
$out = Join-Path $dir 'JOVIS_PROJECT_2026-11-26.zip'
if (Test-Path -LiteralPath $out) {throw "Destination ZIP already exists"}
$tmp = "$out.$([guid]::NewGuid()).partial"
$stream = [IO.File]::Open($tmp, [IO.FileMode]::CreateNew)
try {
    foreach ($part in $info.parts) {
        $p = Join-Path $PSScriptRoot $part.name
        if ((Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash -ne $part.sha256) {throw "Part checksum mismatch $p"}
        $reader = [IO.File]::OpenRead($p)
        try {$reader.CopyTo($stream)} finally {$reader.Dispose()}
    }
} finally {$stream.Dispose()}
if ((Get-FileHash -LiteralPath $tmp -Algorithm SHA256).Hash -ne $info.sha256) {throw "Combined checksum mismatch"}
[IO.File]::Move($tmp, $out)
Write-Output "Verified $out"
""",encoding="utf-8")
    print(len(parts),digest.hexdigest(),dest)
if __name__=="__main__":main()
