"""Test the raw bright-tail mask before resampling on an isolated workspace."""
import sys
import reproject_methane_geometry as project
project.BASE=project.ROOT/"data/image_review/strip_recovery_work"
if __name__=="__main__":
    for pair in sys.argv[1:]:
        project.correct(pair,preserve_native_camera=True,mask_high_tail=True)
