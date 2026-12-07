"""One isolated wheel checker per qualification action, with synchronous receipts."""

import json
from pathlib import Path
import selectors
import subprocess
import sys

from agenticdd import admission
from agenticdd.contract import encoded


def serve():
    spec, site = json.loads(sys.stdin.buffer.readline())
    checker = admission._entry(Path(site), spec["name"], admission.CHECKERS)
    for line in sys.stdin.buffer:
        result = checker(spec, json.loads(line))
        sys.stdout.buffer.write(encoded(result) + b"\n")
        sys.stdout.buffer.flush()


class Checker:
    def __init__(self, resources, spec, site):
        self.resources = resources
        self.spec = spec
        self.site = site
        self.process = None

    def __call__(self, obj):
        if self.process is None:
            code = (
                "import sys; sys.path.insert(0,sys.argv[1]); "
                "from agenticdd.sampling.checker import serve; serve()"
            )
            source = str(Path(admission.__file__).resolve().parents[1])
            self.process = subprocess.Popen(
                [sys.executable, "-I", "-u", "-c", code, source],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            self.resources.callback(self.close)
            self.process.stdin.write(encoded([self.spec, self.site]) + b"\n")
        self.process.stdin.write(encoded(obj) + b"\n")
        self.process.stdin.flush()
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            if not selector.select(60):
                raise TimeoutError("independent qualification checker timed out")
        line = self.process.stdout.readline()
        if not line:
            raise ValueError(
                "independent qualification checker exited without a receipt"
            )
        return json.loads(line)

    def close(self):
        self.process.stdin.close()
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()
