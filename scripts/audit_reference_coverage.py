"""Inventory exact source identifiers for the independent mission maps on retained flybys."""
import re
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from revise_observed_corpus import ROOT,OUT,rows,table
def main():
    raw={int(r["orbit"]):r["methane_rdr_label_url"].split("/DATA/")[0]+"/DATA/GLOBAL_MAPS/" for r in rows(ROOT/"phase3b_training_candidates.csv")}
    pairs={r["pair"]:int(r["orbit"]) for r in rows(OUT/"phase5_dataset_manifest.csv")}
    def inspect(o):
        url=raw[o]
        listing=urllib.request.urlopen(url,timeout=40).read().decode()
        names=sorted(set(re.findall(fr'href="(JNCR_\d+_{o:02d}[HP]00000_V\d+\.LBL)"',listing,re.I)))
        found={}
        for n in names:
            meta=urllib.request.urlopen(url+n,timeout=40).read().decode()
            field=re.search(r'SOURCE_PRODUCT_ID\s*=\s*(\(.*?\)|"[^"]+")',meta,re.S)
            ids=set(re.findall(r'\d{7}_\d+[MC]\d+',field[1])) if field else set()
            found[n.split("_")[2][2]]=ids
        return o,found
    orbits=dict(ThreadPoolExecutor(max_workers=4).map(inspect,sorted(set(pairs.values()))))
    rr=[]
    for pair,o in pairs.items():
        a,b=pair.split("__")
        def ident(s):return re.search(r'\d{7}_\d+[MC]\d+',s)[0]
        h=orbits[o].get("H",set());p=orbits[o].get("P",set())
        rr.append(dict(pair=pair,orbit=o,methane_listed=int(ident(a) in h),rgb_listed=int(ident(b) in p),methane_map_sources=" ".join(sorted(h)),rgb_map_sources=" ".join(sorted(p))))
    table(OUT/"reference_source_coverage.csv",rr)
    print("pairs",len(rr),"direct methane",sum(r["methane_listed"] for r in rr),"direct RGB",sum(r["rgb_listed"] for r in rr),"both",sum(r["rgb_listed"]*r["methane_listed"] for r in rr))
if __name__=="__main__":main()
