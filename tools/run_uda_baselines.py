"""Plan, register, diagnose, lock, test and archive UDA comparisons."""
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uda.baselines import main


if __name__ == '__main__':
    main()
