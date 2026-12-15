#!/usr/bin/env python3
"""Run a command with UTF-8 console/file output, bypassing shell text pipelines.

Example: python scripts/run_utf8_logged.py --log prepare.log -- python -u job.py
This wrapper is outside the V3 foundation frozen source set. It never edits recipes.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', required=True, type=Path)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command
    if command[:1] == ['--']:
        command = command[1:]
    if not command:
        parser.error('a command is required after --')
    # On Windows an attached console uses Python's Unicode console writer.
    # Do not pipe this wrapper through Tee-Object: it owns both destinations.
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
    args.log.parent.mkdir(parents=True, exist_ok=True)
    # Append keeps earlier evidence; separate invocations are explicitly marked.
    with args.log.open('a', encoding='utf-8', newline='') as log:
        log.write('\n=== UTF-8 command: ' + repr(command) + ' ===\n')
        log.flush()
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf-8', errors='replace', env=env) as proc:
            try:
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    sys.stdout.write(line)
                    sys.stdout.flush()
                code = proc.wait()
            except BaseException:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise
            log.write(f'=== exit code: {code} ===\n')
            return code


if __name__ == '__main__':
    raise SystemExit(main())
