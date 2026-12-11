"""Linux Qwen4 decode soak. Sample anonymous RSS separately from mmap pages."""
import argparse
import os
import pathlib
import subprocess
import time

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('binary')
p.add_argument('model')
p.add_argument('--tokens', type=int, default=256)
p.add_argument('--expert-mb', type=int, default=0)
p.add_argument('--reserve-mb', type=int, default=1024)
p.add_argument('--timeout', type=int, default=600)
a = p.parse_args()
if min(a.tokens, a.timeout, a.reserve_mb) <= 0 or a.expert_mb < 0:
    p.error('invalid token count, timeout or memory budget')

def mib(path, key):
    for line in pathlib.Path(path).read_text().splitlines():
        if line.startswith(key + ':'):
            return int(line.split()[1]) / 1024
    return 0

start = time.monotonic()
peak = 0
low = mib('/proc/meminfo', 'MemAvailable')
if low < a.reserve_mb:
    raise SystemExit('not enough free memory to start')
cmd = [a.binary, 'qwen4', a.model, '-p', 'Once upon a time', '-n', str(a.tokens),
       '--ctx', str(a.tokens + 128), '--expert-cache-mb', str(a.expert_mb)]
with subprocess.Popen(cmd, env=dict(os.environ, SPILE_PROFILE='1')) as child:
    try:
        while child.poll() is None:
            low = min(low, mib('/proc/meminfo', 'MemAvailable'))
            try:
                peak = max(peak, mib(f'/proc/{child.pid}/status', 'RssAnon'))
            except (FileNotFoundError, ProcessLookupError):
                child.wait()
                break
            if low < a.reserve_mb or time.monotonic() - start > a.timeout:
                raise SystemExit('soak stopped: memory reserve or timeout reached')
            time.sleep(0.25)
    finally:
        if child.poll() is None:
            child.kill()
        child.wait()
        print(f'\nexit={child.returncode} elapsed={time.monotonic()-start:.1f}s peak_anon={peak:.1f} MiB min_available={low:.1f} MiB')
    raise SystemExit(child.returncode)
