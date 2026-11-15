"""TV3 portable replay for TV2: intake and evaluation only, never training."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.training.replay_tv1_r7 import BEST_SHA, intake, replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    p = subs.add_parser('intake')
    p.add_argument('--zip', required=True)
    p.add_argument('--output', required=True)
    p = subs.add_parser('evaluate')
    p.add_argument('--intake-root', required=True, help='Unmodified verified TV1 handoff root')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--checkpoint-sha256', required=True, help='Independent TV2 SHA, not computed from input at invocation')
    p.add_argument('--manifest-root', help='Root containing data/processed and reports/tv2 receipt; default intake root')
    p.add_argument('--data-root', required=True, help='Root containing data/images/... from original manifest')
    p.add_argument('--vendor', required=True, help='Clean DINOv3 Git checkout at original commit')
    p.add_argument('--output', required=True, help='New directory outside intake root')
    p.add_argument('--evaluator', required=True, help='For independent review use TV2')
    p.add_argument('--booking', required=True, help='Actual device/date/time booking for separate evaluation accounting')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--split', choices=('train', 'val', 'both'), default='both')
    p.add_argument('--allow-runtime-difference', action='store_true', help='Measure actual deltas; leaves acceptance pending')
    p.add_argument('--max-seconds', type=float, default=3600)
    args = parser.parse_args()
    if args.command == 'intake':
        result = intake(args.zip, args.output)
    else:
        import math
        if not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
            parser.error('--max-seconds must be finite and positive')
        result = replay(args)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
