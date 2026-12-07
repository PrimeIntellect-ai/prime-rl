import asyncio
from pathlib import Path

from prime_rl.orchestrator.draft import DraftLoader


class FakeAdminPlane:
    def __init__(self, broken: set[Path], split: set[Path]):
        self.broken, self.split = broken, split
        self.loaded: list[Path] = []

    async def update_draft_weights(self, weight_dir: Path) -> None:
        self.loaded.append(weight_dir)
        if weight_dir in self.broken:
            raise RuntimeError("load failed")

    async def draft_digests(self) -> list[str]:
        return ["a", "b"] if self.loaded[-1] in self.split else ["a", "a"]


def test_failed_draft_loads_restore_the_last_good_draft():
    v1, v2, v3, v4 = (Path(f"/drafts/v{i}") for i in range(1, 5))
    admin = FakeAdminPlane(broken={v2}, split={v3})
    loader = DraftLoader(admin, served=v1, draft=v1)
    asyncio.run(loader.sync())
    assert admin.loaded == []

    for rejected in (v2, v3):
        loader.draft = rejected
        asyncio.run(loader.sync())
        assert admin.loaded[-2:] == [rejected, v1]
        assert (loader.served, loader.draft, loader.take_rejected()) == (v1, v1, rejected)
    assert loader.take_rejected() is None

    loader.draft = v4
    asyncio.run(loader.sync())
    assert (loader.served, loader.good) == (v4, v4)
    assert (loader.loads, loader.failures) == (3, 2)


class FakePullingEngines:
    """Workers that load the draft they were asked for at their next switch, as servers that pull their weights do."""

    def __init__(self, broken: set[Path]):
        self.broken = {draft.as_posix() for draft in broken}
        self.states = [{"desired": None, "served": None, "rejected": None} for _ in range(2)]

    async def request_pulled_draft(self, weight_dir: Path) -> None:
        for state in self.states:
            state["desired"] = weight_dir.as_posix()

    async def pulled_draft_states(self) -> list[dict]:
        return [dict(state) for state in self.states]

    async def draft_digests(self) -> list[str]:
        return ["a", "a"]

    def switch(self) -> None:
        for state in self.states:
            if state["desired"] not in (state["served"], state["rejected"]):
                state["rejected" if state["desired"] in self.broken else "served"] = state["desired"]


def test_engines_that_pull_load_a_draft_at_their_switch_and_a_failed_draft_is_reverted():
    v1, v2, v3 = (Path(f"/drafts/v{i}") for i in range(1, 4))
    engines = FakePullingEngines(broken={v3})
    loader = DraftLoader(engines, served=v1, draft=v1)
    asyncio.run(loader.sync_pulled(1))
    assert engines.states[0]["desired"] is None

    loader.draft = v2
    asyncio.run(loader.sync_pulled(2))
    # Asked; the engines load it at their next switch
    assert (engines.states[0]["desired"], loader.served, loader.loads) == ("/drafts/v2", v1, 0)
    engines.switch()
    asyncio.run(loader.sync_pulled(3))
    assert (loader.served, loader.good, loader.loads) == (v2, v2, 1)

    loader.draft = v3
    asyncio.run(loader.sync_pulled(4))
    engines.switch()
    asyncio.run(loader.sync_pulled(5))
    assert (loader.draft, loader.take_rejected(), loader.failures) == (v2, v3, 1)
    # The engines are asked for the last good draft again, which they still serve
    asyncio.run(loader.sync_pulled(6))
    assert engines.states[0]["desired"] == "/drafts/v2"
    assert (loader.served, loader.loads) == (v2, 2)
