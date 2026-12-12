"""Evaluate newly reconstructed CNN checkpoints; never overwrite archived results."""
import runpy
import sys
from pathlib import Path
if __name__=='__main__':
    if '--phase' in sys.argv:raise SystemExit('Use 00_train_cnns.py for phase selection.')
    sys.argv[1:]=['--phase','test',*sys.argv[1:]]
    runpy.run_path(str(Path(__file__).with_name('00_train_cnns.py')),run_name='__main__')
