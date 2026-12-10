import os
import sys

roots = [
    os.path.expanduser("~/AI/candidates/hibana-20261114/hf"),
    os.path.expanduser("~/AI/candidates/hibana-20261114/results/w3-checkpoints"),
]
n = 0
mtp_w = os.environ.get("HIBANA_MTP_WEIGHTS")
if mtp_w and os.path.isfile(mtp_w):
    try:
        fd = os.open(mtp_w, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            n += 1
        finally:
            os.close(fd)
    except OSError:
        pass
for root in roots:
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            p = os.path.join(dirpath, name)
            try:
                fd = os.open(p, os.O_RDONLY)
            except OSError:
                continue
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                n += 1
            except OSError:
                pass
            finally:
                os.close(fd)
print("fadvise DONTNEED on", n, "files")
