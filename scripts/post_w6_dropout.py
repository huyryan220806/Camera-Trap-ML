"""TV3 dropout p=0.1 comparison against TV1 R7: CPU check, smoke, 11 epochs, reload, package."""
import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.training import post_w6_dropout as d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('preflight','smoke','train','reload','package'))
    p.add_argument('--config', default=str(ROOT/'configs/post_w6/R8.dropout01.json'))
    p.add_argument('--intake-root', default=str(ROOT/'outputs/tv3_r7_replay_20261115/intake'))
    p.add_argument('--data-root', default=str(ROOT))
    p.add_argument('--vendor', default=str(ROOT/'outputs/tv3_w5/vendor/dinov3'))
    p.add_argument('--campaign', default=str(ROOT/'outputs/post_w6_dropout'))
    p.add_argument('--receipt', help='New evidence folder; defaults to preflight01 or reload01')
    p.add_argument('--booking', default='')
    p.add_argument('--accept-gpu-cap-hours', type=float, help='For train: confirm agreed 3.75h INCLUDING smoke/reload')
    p.add_argument('--resume', action='store_true', help='Continue same incomplete attempt with saved optimizer/RNG; no new attempt')
    p.add_argument('--allow-runtime-difference', action='store_true', help='Reload only: measure/disclose, do not auto-accept')
    p.add_argument('--replay-output', help='Independent reload only: new separate directory and 1h evaluation ledger; inputs remain read-only')
    p.add_argument('--evaluator', default='TV3', help='Use TV2 for independent replay')
    args = p.parse_args()
    args.receipt = args.receipt or ('preflight01' if args.action == 'preflight' else 'reload01')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.receipt) or args.receipt in (d.EXPERIMENT,'smoke01'):
        p.error('Invalid/reserved receipt name')
    if args.resume and args.action != 'train':
        p.error('--resume is only for train')
    if args.allow_runtime_difference and args.action != 'reload':
        p.error('--allow-runtime-difference is only for reload')
    if args.replay_output and args.action != 'reload':
        p.error('--replay-output is only for reload')
    if args.action in ('smoke','train','reload') and not args.booking.strip():
        p.error('Actual --booking is required')
    dict(preflight=d.preflight, smoke=d.smoke, train=d.train, reload=d.reload_run, package=d.package)[args.action](args)


if __name__ == '__main__':
    main()
