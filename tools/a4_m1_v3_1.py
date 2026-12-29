"""A4 M1 V3.1 keeps only the Region correction after Blocks 7 and 43."""
from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import a4_m1_v3 as v3

SPEC = deepcopy(v3.SPEC)
SPEC.update(model_name='A4M1V31', variant_version='a4-m1-v3-1-region-only-mid-deep', display_version='V3.1')
SPEC['options']['M1'].update(gate_paths=[2, 2, 2],
                             stage_paths=[['keep', 'detail'], ['keep', 'region'], ['keep', 'region']])


if __name__ == '__main__':
    v3.main(SPEC)
