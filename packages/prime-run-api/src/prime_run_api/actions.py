"""Drive an action from its persisted component receipts, one transition at a time."""

from hashlib import sha256

import httpx

from .state import RunState


class ActionConflict(Exception):
    pass


async def advance(state: RunState, client: httpx.AsyncClient, targets: dict[str, str]) -> None:
    action = state.data["action"]
    if not action or action["state"] != "pending":
        return
    key = action["id"]
    payload, _ = state.action(key)
    if action["type"] == "update_config":
        result = await _submit(client, targets["orchestrator"], key, payload, action.get("orchestrator"))
        state.update(action=action | {"orchestrator": result, "state": result["state"]})
        return

    trainer = action.get("trainer")
    if not trainer or trainer["state"] == "pending":
        trainer = await _submit(client, targets["trainer"], key, payload, trainer)
        state.update(action=action | {"trainer": trainer})
        return
    step = trainer.get("step")
    if step is None:
        return
    orchestrator = action.get("orchestrator")
    if "orchestrator" in targets and (not orchestrator or orchestrator["state"] != "committed"):
        orchestrator = await _submit(client, targets["orchestrator"], key, payload | {"step": step}, orchestrator)
        if orchestrator.get("step") not in (None, step):
            raise ActionConflict("Orchestrator acknowledged a different step")
        state.update(action=action | {"orchestrator": orchestrator})
        return
    if trainer["state"] != "committed":
        result = await _submit(client, targets["trainer"], key, payload, trainer)
        if result.get("step") != step:
            raise ActionConflict("Trainer checkpoint step changed")
        state.update(action=action | {"trainer": result})
        return
    if not any(c["step"] == step and c["phase"] == "ready" for c in state.data["checkpoints"]):
        return
    changes = {"state": "paused"} if action["type"] == "pause" else {}
    state.update(action=action | {"state": "committed", "step": step}, **changes)


def enqueue(state: RunState, key: str, payload: dict) -> dict:
    existing = state.action(key)
    if existing:
        if existing[0] != payload:
            raise ActionConflict("Idempotency-Key already used with different arguments")
        return existing[1]
    current = state.data["action"]
    if current and current["state"] == "pending":
        raise ActionConflict("Another action is pending")
    if state.data["state"] != "running":
        raise ActionConflict("Run is not accepting actions")
    action = {"id": key, "type": payload["type"], "state": "pending"}
    changes = {"state": "pausing"} if payload["type"] == "pause" else {}
    state.update(action=action, payload=payload, **changes)
    return action


async def _submit(client: httpx.AsyncClient, url: str, key: str, payload: dict, receipt: dict | None) -> dict:
    if receipt:
        response = await client.get(f"{url}/v1/actions/{receipt['id']}")
    else:
        headers = {"Idempotency-Key": sha256(key.encode()).hexdigest()}
        response = await client.post(f"{url}/v1/actions", headers=headers, json=payload)
    if response.status_code in (404, 409, 422):
        raise ActionConflict(f"Component rejected {payload['type']} (HTTP {response.status_code})")
    response.raise_for_status()
    result = response.json()
    return {k: result[k] for k in ("id", "state", "step") if k in result}
