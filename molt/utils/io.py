import errno
import logging
import os
import re
import time
import uuid


logger = logging.getLogger(__name__)


def storage_destinations(path):
    """Map an original output path to each configured storage root, in order."""
    path = os.path.abspath(path)
    active = os.environ.get("MOLT_RUN_ACTIVE_ROOT")
    original = os.environ.get("MOLT_RUN_ORIGINAL_ROOT")
    if active and original and (path == active or path.startswith(active + os.sep)):
        path = original + path[len(active):]
    roots = os.environ.get(
        "MOLT_CKPT_FALLBACK_ROOT",
        "/mnt/shared-storage-gpfs2/ai4sgi-gpfs2/scientific_reasoning_and_research/yangqingyu/molt_checkpoints"
        ":/mnt/shared-storage-user/yangqingyu/molt_checkpoints",
    ).split(os.pathsep)
    return list(dict.fromkeys([path] + [
        os.path.join(os.path.abspath(root), path.lstrip(os.sep)) for root in roots if root
    ]))


def write_file(path, data, *, serializer=None, append=False, start=0):
    """Persist a complete file or append, retrying every configured disk on quota errors."""
    paths = storage_destinations(path)
    if serializer is None:
        data = data.encode("utf-8") if isinstance(data, str) else data
    while True:
        for index in list(range(start, len(paths))) + list(range(start)):
            destination = paths[index]
            temporary = destination if append else destination + "." + uuid.uuid4().hex + ".tmp"
            try:
                os.makedirs(os.path.dirname(destination), exist_ok=True)
                with open(temporary, "ab" if append else "wb", buffering=0 if append or serializer is None else -1) as stream:
                    offset = stream.tell()
                    try:
                        if serializer is None:
                            pending = memoryview(data)
                            while pending:
                                written = stream.write(pending)
                                if not written:
                                    raise OSError(errno.EIO, "File write made no progress")
                                pending = pending[written:]
                        else:
                            serializer(data, stream)
                        stream.flush()
                        os.fsync(stream.fileno())
                    except OSError:
                        if append:
                            stream.truncate(offset)
                        raise
                if not append:
                    os.replace(temporary, destination)
                logger.info("File saved: %s", destination)
                return destination
            except Exception as exc:
                if not is_storage_full(exc):
                    raise
                logger.warning("Storage full at %s; trying next disk: %s", destination, exc)
            finally:
                if not append and os.path.exists(temporary):
                    os.unlink(temporary)
        logger.error("All storage destinations full for %s; retaining data and retrying in 30s", path)
        time.sleep(30)


def is_storage_full(exc):
    # PyTorch's ZIP finalizer can mask EDQUOT/ENOSPC with "unexpected pos".
    # Inspect the preserved exception chain, without retrying unrelated errors.
    seen = set()
    error = exc
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if (isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT)) or re.search(
            r"\[Errno (28|122)\]|no space left on device|disk quota exceeded", str(error), re.I
        ):
            return True
        error = error.__cause__ if error.__cause__ is not None else error.__context__
    nested = getattr(exc, "failures", None)
    errors = [failure[0] for failure in nested.values()] if nested else [exc]
    return all(
        (isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT))
        or bool(re.search(r"\[Errno (28|122)\]|no space left on device|disk quota exceeded", str(error), re.I))
        for error in errors
    )


def retry_on_storage_full(operation, target, *, retry_interval=30):
    """Retry a write forever when storage is full; propagate all other errors."""
    attempt = 0
    while True:
        try:
            return operation()
        except Exception as exc:
            if not is_storage_full(exc):
                raise
            attempt += 1
            logger.error(
                "Storage full while saving %s; retry %d in %ds after space is available: %s",
                target,
                attempt,
                retry_interval,
                exc,
            )
            time.sleep(retry_interval)


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3 or sys.argv[1] != "--tee":
        raise SystemExit("Usage: io.py --tee PATH")
    destinations = storage_destinations(sys.argv[2])
    index = 0
    for chunk in iter(lambda: os.read(sys.stdin.fileno(), 65536), b""):
        sys.stdout.buffer.write(chunk)
        sys.stdout.buffer.flush()
        saved = write_file(sys.argv[2], chunk, append=True, start=index)
        index = destinations.index(saved)
