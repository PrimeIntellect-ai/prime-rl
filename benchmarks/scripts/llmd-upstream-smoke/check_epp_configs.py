import argparse
import subprocess
from pathlib import Path

import yaml

from prime_rl.components.router import is_disaggregated, llmd_commands
from prime_rl.configs.components.router import LlmdRouterConfig, RouterConfig

parser = argparse.ArgumentParser()
parser.add_argument("output_dir", type=Path)
args = parser.parse_args()

configs = {
    "pd": RouterConfig(
        router=LlmdRouterConfig(),
        prefill_urls=["http://127.0.0.1:18100"],
        decode_urls=["http://127.0.0.1:18200"],
        decode_port=18200,
    ),
    "colocated": RouterConfig(
        router=LlmdRouterConfig(),
        worker_urls=["http://127.0.0.1:8100"],
        intra_node_data_parallel_size=2,
        host="127.0.0.1",
    ),
}
for name, config in configs.items():
    directory = args.output_dir / name
    directory.mkdir(parents=True)
    assert is_disaggregated(config) == (name == "pd")
    epp, _ = llmd_commands(config, directory)
    epp[0] = str(Path("third_party/llmd/bin") / epp[0])
    for flag, port in [("--grpc-port", "19002"), ("--grpc-health-port", "19013"), ("--metrics-port", "19090")]:
        epp[epp.index(flag) + 1] = port
    plugins = yaml.safe_load((directory / "epp.yaml").read_text())["plugins"]
    print(name, [plugin["type"] for plugin in plugins], flush=True)
    with (directory / "epp.log").open("w") as log:
        process = subprocess.Popen(epp, stdout=log, stderr=subprocess.STDOUT)
        try:
            raise SystemExit(f"{name}: epp exited with {process.wait(timeout=20)}, see {directory / 'epp.log'}")
        except subprocess.TimeoutExpired:
            print(name, "epp alive after 20s", flush=True)
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=15)
