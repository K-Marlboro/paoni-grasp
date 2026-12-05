"""Reuse a headless Isaac Sim process across independent trials."""

import json
import subprocess
import time


class IsaacWorker:
    """Keep Kit running across independent episodes and recycle it periodically."""

    def __init__(self, log):
        self.log = log
        self.process = None
        self.requests = 0

    def __call__(self, cmd, trial_log):
        # The command begins with python -m paoni_grasp.scene FRAME.
        if self.process is None or self.process.poll() is not None or self.requests >= 32:
            self.close()
            with self.log.open("a") as output:
                self.process = subprocess.Popen([*cmd[:4], "--headless", "--batch-worker"], stdin=subprocess.PIPE,
                                                stdout=output, stderr=subprocess.STDOUT, text=True)
            self.requests = 0
        response = trial_log.with_suffix(".worker_response")
        request = dict(argv=cmd[3:], response=str(response), log=str(trial_log))
        try:
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
        except BrokenPipeError:
            return self.cold_launch(cmd, trial_log)
        self.requests += 1
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if response.is_file():
                status = int(response.read_text())
                response.unlink()
                if status and trial_log.is_file():
                    output = trial_log.read_text(errors="replace")
                    if ("out of memory" in output.lower()
                            or "Failed to get soft body simulation mesh nodal positions" in output
                            or "Failed to create simulation view backend" in output):
                        return self.cold_launch(cmd, trial_log)
                return status
            if self.process.poll() is not None:
                break
            time.sleep(.05)
        return self.cold_launch(cmd, trial_log)

    def cold_launch(self, cmd, trial_log):
        print("Isaac worker unavailable. Restarting this episode in a fresh process.", flush=True)
        self.close()
        with trial_log.open("a") as log:
            return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=120).returncode

    def close(self):
        if self.process is None:
            return
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.process.wait(timeout=18)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process = None
