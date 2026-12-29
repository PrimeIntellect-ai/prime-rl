import gc

from prime_rl.orchestrator.gc import GarbageCollector


def test_full_collection_waits_for_a_rollout_checkpoint(monkeypatch):
    collector = GarbageCollector(interval=5)
    collected = []

    def collect():
        collected.append(step)
        return 0

    monkeypatch.setattr(gc, "collect", collect)
    # Resume at step 7. The orchestrator skips run() while a checkpoint writer is active.
    for step in (7, 8, 9, 11, 12, 15, 19, 26, 27, 30):
        collector.run(step)

    assert collected == [11, 15, 26, 30]
