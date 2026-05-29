import logging
import os
import random
import shutil
import socket
import time
from typing import TYPE_CHECKING, List

import numpy as np
import ray
import torch
from ray.util.placement_group import PlacementGroup, placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

if TYPE_CHECKING:
    from codehack_baselines.trainers.ppo_trainer import PPOTrainer

log = logging.getLogger(__name__)


def _bytes_to_gb(num_bytes: float) -> float:
    return round(num_bytes / (1024**3), 2)


def _log_local_resource_snapshot():
    """Log node-local shared resources that often cause cross-job interference."""
    try:
        tmp_usage = shutil.disk_usage("/tmp")
        shm_usage = shutil.disk_usage("/dev/shm")
        log.info(
            "Local resource snapshot: /tmp free=%sGB total=%sGB, /dev/shm free=%sGB total=%sGB",
            _bytes_to_gb(tmp_usage.free),
            _bytes_to_gb(tmp_usage.total),
            _bytes_to_gb(shm_usage.free),
            _bytes_to_gb(shm_usage.total),
        )
    except Exception:
        log.exception("Unable to read /tmp or /dev/shm usage.")


def _ray_worker_registration_smoke_test() -> None:
    """Force a trivial worker launch to detect post-init Raylet instability quickly."""

    @ray.remote(num_cpus=0)
    def _ray_smoke_task():
        return os.getpid()

    worker_pid = ray.get(_ray_smoke_task.remote(), timeout=30)
    log.info("Ray worker registration smoke test succeeded (worker pid=%s).", worker_pid)


def init_ray_with_retry(ray_init_kwargs: dict, max_attempts: int = 3, base_delay_s: float = 5, max_delay_s: float = 30):
    for attempt in range(1, max_attempts + 1):
        try:
            ray.init(**ray_init_kwargs)
            return
        except Exception as exc:
            if attempt == max_attempts:
                raise
            delay_cap_s = min(max_delay_s, base_delay_s * (2 ** (attempt - 1)))
            delay_s = random.uniform(0, delay_cap_s)
            log.warning(
                "ray.init failed on attempt %d/%d: %s. Retrying in %.1fs (jitter cap %.1fs)",
                attempt,
                max_attempts,
                exc,
                delay_s,
                delay_cap_s,
            )
            ray.shutdown()
            time.sleep(delay_s)


def setup_ray():
    # NOTE: could potentially set "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"
    # For multi-node: connect to existing Ray cluster if RAY_ADDRESS is set
    ray_address = os.environ.get("RAY_ADDRESS", None)

    # Environment variables for NCCL multi-node communication
    nccl_env_vars = {
        "NCCL_CUMEM_ENABLE": "0",
        # The following can help with multi-node NCCL debugging if needed:
        # "NCCL_DEBUG": "INFO",  # Uncomment for NCCL debug info
        # "NCCL_IB_DISABLE": "0",  # Enable InfiniBand if available
    }

    if ray_address:
        log.info(f"Connecting to existing Ray cluster at {ray_address}")
        init_ray_with_retry(
            {
                "address": ray_address,
                "runtime_env": {
                    "env_vars": nccl_env_vars,
                },
            }
        )
        log.info(f"Connected to Ray cluster. Resources: {ray.cluster_resources()}")
    else:
        log.info("Starting local Ray instance")
        ray_init_kwargs = {
            "include_dashboard": os.environ.get("DEBUG") == "1",
            "runtime_env": {
                "env_vars": nccl_env_vars,
            },
        }
        ray_tmp_dir = os.environ.get("RAY_TMPDIR")
        if ray_tmp_dir:
            os.makedirs(ray_tmp_dir, exist_ok=True)
            ray_init_kwargs["_temp_dir"] = ray_tmp_dir
        _log_local_resource_snapshot()
        init_ray_with_retry(ray_init_kwargs)
        log.info("Ray cluster resources after init: %s", ray.cluster_resources())
        _ray_worker_registration_smoke_test()


def create_pg(config) -> PlacementGroup:
    pg = None
    bundles = [
        {"GPU": actor_num_gpus, "CPU": actor_num_gpus * 8} for actor_num_gpus in config.ray.trainer_num_gpus_per_node
    ]
    pg = placement_group(bundles, strategy="STRICT_SPREAD")

    return pg


class ModelGroup:
    def __init__(
        self,
        pg: PlacementGroup,
        ray_process_cls: "PPOTrainer",
        num_gpus_per_node: List[int],
        config,
        total_grad_steps=None,
    ):
        self.pg = pg
        self.ray_process_cls = ray_process_cls
        self.num_gpus_per_node = num_gpus_per_node
        self.num_gpus_per_actor = 1
        self.num_cpus_per_actor = 4
        self.models = []
        world_size = sum(self.num_gpus_per_node)
        master_policy = ray_process_cls.options(
            num_cpus=self.num_cpus_per_actor,
            num_gpus=self.num_gpus_per_actor,
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=self.pg, placement_group_bundle_index=0
            ),
        ).remote(world_size, 0, 0, None, None, config, total_grad_steps)

        self.models.append(master_policy)
        master_addr, master_port = ray.get(master_policy.get_master_addr_port.remote())

        def get_bundle_index(rank, num_gpus_per_node):
            """given a rank and a list of num_gpus_per_node, return the index of the bundle that the rank belongs to"""
            bundle_idx = 0
            while rank >= num_gpus_per_node[bundle_idx]:
                rank -= num_gpus_per_node[bundle_idx]
                bundle_idx += 1
            return bundle_idx

        assert get_bundle_index(0, [7, 8, 4]) == 0
        assert get_bundle_index(1, [7, 8, 4]) == 0
        assert get_bundle_index(7, [7, 8, 4]) == 1
        assert get_bundle_index(8, [7, 8, 4]) == 1
        assert get_bundle_index(9, [7, 8, 4]) == 1
        assert get_bundle_index(16, [7, 8, 4]) == 2

        # Setup worker models
        for rank in range(1, world_size):
            print(f"{rank=}, {world_size=}, {rank=}, {master_addr=}, {master_port=}")
            scheduling_strategy = PlacementGroupSchedulingStrategy(
                placement_group=self.pg,
                placement_group_bundle_index=get_bundle_index(rank, self.num_gpus_per_node),
            )
            worker_policy = ray_process_cls.options(
                num_cpus=self.num_cpus_per_actor,
                num_gpus=self.num_gpus_per_actor,
                scheduling_strategy=scheduling_strategy,
            ).remote(world_size, rank, 0, master_addr, master_port, config, total_grad_steps)
            self.models.append(worker_policy)


class RayProcess:
    def __init__(self, world_size, rank, local_rank, master_addr, master_port):
        logging.basicConfig(
            format="%(asctime)s %(levelname)-8s %(message)s",
            level=logging.INFO,
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        self.world_size = world_size
        self.rank = rank
        self.local_rank = local_rank
        self.master_addr = master_addr if master_addr else self.get_current_node_ip()
        self.master_port = master_port if master_port else self.get_free_port()
        os.environ["MASTER_ADDR"] = self.master_addr
        os.environ["MASTER_PORT"] = str(self.master_port)
        os.environ["WORLD_SIZE"] = str(self.world_size)
        os.environ["RANK"] = str(self.rank)
        # # NOTE: Ray will automatically set the CUDA_VISIBLE_DEVICES
        # # environment variable for each actor, so always set device to 0
        # # os.environ["LOCAL_RANK"] = str(self._local_rank)
        os.environ["LOCAL_RANK"] = "0"
        random.seed(self.rank)
        np.random.seed(self.rank)
        torch.manual_seed(self.rank)

    @staticmethod
    def get_current_node_ip():
        address = ray._private.services.get_node_ip_address()
        # strip ipv6 address
        return address.strip("[]")

    @staticmethod
    def get_free_port():
        with socket.socket() as sock:
            sock.bind(("", 0))
            return sock.getsockname()[1]

    def get_master_addr_port(self):
        return self.master_addr, self.master_port

    def empty_cache(self) -> None:
        torch.cuda.empty_cache()
