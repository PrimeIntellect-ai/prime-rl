"""``python -m prime_rl.utils.log_copy <file>``: copy stdin to ``<file>`` and to stdout until every writer closes it.

``prime_rl.utils.startup.write_own_log`` runs it under a component process, which points its stdout and stderr at
its stdin. It imports nothing heavy, so it starts fast.
"""

import os
import sys


def write_all(fd: int, data: bytes) -> None:
    while data:
        data = data[os.write(fd, data) :]


def main() -> None:
    to_stdout = True
    log = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    while chunk := os.read(0, 1 << 16):
        write_all(log, chunk)
        if to_stdout:
            try:
                write_all(1, chunk)
            except OSError:
                # A closed stdout must not stop the log.
                to_stdout = False


if __name__ == "__main__":
    main()
