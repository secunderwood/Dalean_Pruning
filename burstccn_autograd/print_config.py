from hydra import initialize, compose
from omegaconf import OmegaConf

# load from your "configs" dir, same as train.py
initialize(config_path="configs", version_base=None)
cfg = compose(config_name="mnist_burstccn_dales_with_pruning")
print(OmegaConf.to_yaml(cfg, resolve=True))
