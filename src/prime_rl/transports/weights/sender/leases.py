import time

import grpc
from modelexpress_rl import ModelExpressTrainerClient, WeightVersionRef


def release_once_unread(trainer: ModelExpressTrainerClient, version: WeightVersionRef, timeout: float) -> None:
    """Release a deleted version once the engines that still read it are done. One that died does not renew its lease, so
    only engines that go on reading take long. Raises ``TimeoutError`` after ``timeout`` seconds."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            return trainer.release_version(version=version)
        except grpc.RpcError as error:
            # ModelExpress itself tries for 30 seconds, every 50 ms, and its last request can run out of time
            is_leased = error.details() == "weight version has an active lease"
            if not is_leased and error.code() is not grpc.StatusCode.DEADLINE_EXCEEDED:
                raise
    raise TimeoutError(f"Engines still read version {version.version_id} after {timeout}s")
