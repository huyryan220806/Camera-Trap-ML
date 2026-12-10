"""Run a member's existing tests and persist the complete output for review."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    repo, output = args.repo.resolve(), args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    import torch
    torch.set_num_threads(2)
    started = time.perf_counter()
    with output.with_suffix('.txt').open('w', encoding='utf-8') as stream:
        with redirect_stdout(stream), redirect_stderr(stream):
            suite = unittest.defaultTestLoader.discover(str(repo / 'tests'))
            result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    payload = {'date': '2026-10-16', 'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
               'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
               'skipped': len(result.skipped), 'passed': result.wasSuccessful(),
               'elapsed_seconds': round(time.perf_counter() - started, 3),
               'python': sys.version, 'torch': str(torch.__version__), 'torch_threads': 2,
               'details': [(test.id(), error) for test, error in result.failures + result.errors]}
    output.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(payload, indent=2))
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
