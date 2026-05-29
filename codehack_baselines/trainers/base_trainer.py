class BaseTrainer:
    """Base class for trainer"""

    def __init__(self, rl_config, model, ref_model, reward_model, tokenizer):
        self.config = rl_config
        self.model = model
        self.ref_model = ref_model
        self.reward_model = reward_model
        self.tokenizer = tokenizer

    def train_step(self, rollouts):
        raise NotImplementedError
