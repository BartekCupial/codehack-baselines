import logging

import omegaconf

from codehack_baselines.utils.utils import retry

log = logging.getLogger(__name__)


def init_wandb(cfg, time_stamp: str):
    """
    Must call initialization of Wandb before training starts.
    """

    if cfg.common.wandb_unique_id is None:
        # if we're going to restart the experiment, this will be saved to a json file
        cfg.common.wandb_unique_id = f"{cfg.common.experiment}_{time_stamp}"

    if not cfg.common.with_wandb:
        print("Weights and Biases integration disabled")
        return

    wandb_unique_id = cfg.common.wandb_unique_id
    wandb_group = f"{cfg.envs.train_env_names}" if cfg.common.wandb_group is None else cfg.common.wandb_group

    print(
        "Weights and Biases integration enabled. Project: %s, user: %s, group: %s, unique_id: %s",
        cfg.common.wandb_project,
        cfg.common.wandb_user,
        cfg.common.wandb_group,
        wandb_unique_id,
    )

    import wandb

    resolved_config = omegaconf.OmegaConf.to_container(cfg, resolve=True, throw_on_missing=False)

    # this can fail occasionally, so we try a couple more times
    @retry(3, exceptions=(Exception,))
    def init_wandb_func():
        wandb.init(
            project=cfg.common.wandb_project,
            entity=cfg.common.wandb_user,
            sync_tensorboard=False,
            id=wandb_unique_id,
            name=cfg.common.experiment,
            group=wandb_group,
            job_type=cfg.common.wandb_job_type,
            tags=cfg.common.wandb_tags,
            resume="allow",
            settings=wandb.Settings(start_method="fork"),
            config=resolved_config,
        )

    log.info("Initializing WandB...")
    try:
        init_wandb_func()
    except Exception as exc:
        log.info(f"Could not initialize WandB! {exc}")
        raise

    # wandb.config.update(
    #     omegaconf.OmegaConf.to_container(cfg, resolve=True, throw_on_missing=False), allow_val_change=True
    # )


def finish_wandb(cfg):
    if cfg.common.with_wandb:
        import wandb

        wandb.run.finish()
