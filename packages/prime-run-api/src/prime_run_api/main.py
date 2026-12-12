import os
from pathlib import Path

import uvicorn

from .app import create_app
from .checkpoints import CheckpointStore
from .state import RunState
from .supervisor import Supervisor


def main() -> None:
    state = RunState(Path(os.environ["RUN_API_DB"]), os.environ["RUN_ID"])
    targets = {"trainer": os.environ["TRAINER_URL"]}
    if orchestrator := os.getenv("ORCHESTRATOR_URL"):
        targets["orchestrator"] = orchestrator
    store = CheckpointStore(os.environ["CHECKPOINT_URL"], os.environ["R2_ENDPOINT"], Path(os.environ["R2_CREDS_DIR"]))
    app = create_app(Supervisor(state, store, targets), os.environ["RUN_API_TOKEN"])
    uvicorn.run(app, host="0.0.0.0", port=8080, access_log=False, timeout_graceful_shutdown=5)
