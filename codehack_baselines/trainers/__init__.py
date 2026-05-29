def get_trainer(config):
    if config.train.algorithm == "ppo":
        from .ppo_trainer import PPOTrainer

        return PPOTrainer.options(num_gpus=config.ray.trainer_num_gpus_per_node[0]).remote(config)
