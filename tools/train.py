"""Single-GPU iteration training from a SAM2-UNet direction file."""

import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uda.train_config import parser, resolve


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        task, cfg = resolve(args)
    except (ValueError, SyntaxError, OSError) as error:
        cli.error(str(error))
    if args.plan:
        print(json.dumps(dict(cfg, action='plan', runtime_checked=False), ensure_ascii=False, allow_nan=False))
        return
    from uda.runner import run
    run(task, cfg)


if __name__ == '__main__':
    main()
