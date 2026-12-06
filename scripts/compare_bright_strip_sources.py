"""Project the matching unscreened strips to identify independent overlapping samples."""
import subprocess
from concurrent.futures import ThreadPoolExecutor
from check_bright_strip_overlaps import project
def redo(done):
    item=done.parent;work=item.parent;src=work/(item.name+".cub")
    with (item/"unscreened.log").open("w") as log:
        subprocess.run(["cam2map",f"from={src}",f"to={item/'unscreened.cub'}",f"map={work/'shared.map'}","pixres=map","defaultrange=camera","interp=bilinear"],cwd=item,stdout=log,stderr=subprocess.STDOUT,check=True)
if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(redo,project.BASE.glob("*/*/success")))
