"""Sequential request-directory IPC for isolated, episode-scoped model workers."""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Callable, Mapping


_SHUTDOWN_TIMEOUT = 30
_TERMINATE_TIMEOUT = 5


class WorkerSession:
    """Load a worker lazily; wait for its exit before the next GPU phase."""

    def __init__(self, command: list[str], *, env: Mapping[str, str] | None = None, cwd: str | None = None):
        self.command = command
        self.env = env
        self.cwd = cwd
        self._process: subprocess.Popen | None = None
        self._stderr = None
        self._closed = False

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Cannot reopen a closed model worker session")
        return self

    def _diagnostics(self) -> str:
        if self._stderr is None:
            return ""
        self._stderr.seek(0, os.SEEK_END)
        self._stderr.seek(max(0, self._stderr.tell() - 8192))
        return self._stderr.read().decode("utf-8", errors="replace")

    def run(self, directory: str | Path) -> None:
        if self._closed:
            raise RuntimeError("Cannot submit to a closed model worker session")
        if self._process is None:
            self._stderr = tempfile.TemporaryFile(mode="w+b")
            try:
                # Inherit the controller's group so GPU-job cancellation reaches us.
                self._process = subprocess.Popen(
                    self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=self._stderr, text=True, bufsize=1, env=self.env, cwd=self.cwd,
                )
            except BaseException:
                self.close()
                raise
        process = self._process
        try:
            process.stdin.write(json.dumps({"directory": str(directory)}) + "\n")
            process.stdin.flush()
            line = process.stdout.readline()
        except (BrokenPipeError, OSError) as error:
            raise RuntimeError(f"Model worker connection failed.\n{self._diagnostics()}") from error
        if not line:
            raise RuntimeError(f"Model worker exited without acknowledging the request.\n{self._diagnostics()}")
        try:
            response = json.loads(line)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"Invalid model worker response: {line[:512]}\n{self._diagnostics()}") from error
        if not isinstance(response, dict) or response.get("ok") is not True:
            raise RuntimeError(f"Model worker request failed: {response}\n{self._diagnostics()}")

    def _stop(self) -> None:
        self._process.terminate()
        try:
            self._process.wait(timeout=_TERMINATE_TIMEOUT)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()

    def close(self) -> None:
        """Request shutdown, drain output and reap before allowing another phase.

        EOF alone is not a shutdown command: an inherited/duplicated stdin writer
        can keep it open. Waiting without draining stdout can also deadlock on
        native-library output during teardown. A shutdown acknowledgment AND a
        zero exit status are required; acknowledged requests alone are not enough.
        """
        if self._closed:
            return
        self._closed = True
        process = self._process
        failure = None
        try:
            if process is not None:
                try:
                    process.stdin.write(json.dumps({"shutdown": True}) + "\n")
                    process.stdin.flush()
                except (BrokenPipeError, OSError) as error:
                    failure = f"Model worker shutdown connection failed: {error}"
                finally:
                    try:
                        process.stdin.close()
                    except (BrokenPipeError, OSError):
                        pass
                    # communicate() must not try to flush an already closed file.
                    process.stdin = None
                try:
                    output, _ = process.communicate(timeout=_SHUTDOWN_TIMEOUT)
                except subprocess.TimeoutExpired:
                    failure = "Model worker shutdown timed out"
                    self._stop()
                else:
                    if process.returncode != 0:
                        failure = f"Model worker exited with status {process.returncode}"
                    elif failure is None:
                        try:
                            response = json.loads(output.split("\n", 1)[0])
                        except json.JSONDecodeError:
                            response = None
                        if response != {"ok": True, "shutdown": True}:
                            failure = "Model worker exited without acknowledging shutdown"
        finally:
            try:
                if process is not None:
                    try:
                        if process.poll() is None:
                            self._stop()
                    finally:
                        if process.poll() is None:
                            process.kill()
                        process.wait()
                        process.stdout.close()
                if failure is not None:
                    failure += f".\n{self._diagnostics()}"
            finally:
                if self._stderr is not None:
                    self._stderr.close()
                    self._stderr = None
        if failure is not None:
            raise RuntimeError(failure)

    def __exit__(self, exc_type, exc_value, traceback_value):
        if exc_type is None:
            self.close()
        else:
            # Reap on a request/body error without replacing its traceback with
            # a secondary shutdown/protocol failure.
            with contextlib.suppress(RuntimeError):
                self.close()
        return False


def serve(handler: Callable[[str], None]) -> None:
    """Serve requests until explicit shutdown (or EOF for a disconnected parent)."""
    output = sys.stdout
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request == {"shutdown": True}:
                output.write(json.dumps({"ok": True, "shutdown": True}) + "\n")
                output.flush()
                return
            with contextlib.redirect_stdout(sys.stderr):
                handler(request["directory"])
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            output.write(json.dumps({"ok": False, "error": f"{type(error).__name__}: {error}"}) + "\n")
            output.flush()
            raise SystemExit(1) from error
        output.write(json.dumps({"ok": True}) + "\n")
        output.flush()
