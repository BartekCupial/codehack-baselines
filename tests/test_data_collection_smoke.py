import asyncio

from codehack_baselines.agents import AgentFactory
from codehack_baselines.rollout_orchestrator import RolloutWorker
from tests.helpers import SmokeLLMBackend, make_smoke_config


def test_random_agent_rollout_worker_collects_one_step(tmp_path):
    config = make_smoke_config(tmp_path)
    worker = RolloutWorker(
        AgentFactory(SmokeLLMBackend(), config),
        env_name="codehack",
        task_list=["NetHackScore-v0"],
        worker_id=0,
        config=config,
    )

    collected, episodic_stats, total_env_steps = asyncio.run(worker.collect_data(1, break_on_done=True))

    assert len(collected) == 2
    assert len(collected[0]) == 6
    assert isinstance(collected[0][0], list)
    assert isinstance(collected[0][1], list)
    assert episodic_stats == []
    assert total_env_steps >= 1

    output_dir = tmp_path / "codehack" / "NetHackScore-v0"
    assert list(output_dir.glob("*.csv"))
    assert list(output_dir.glob("*.jsonl"))
