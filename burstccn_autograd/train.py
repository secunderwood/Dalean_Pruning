import random

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf, DictConfig

from burstccn.triggers import Trigger
from burstccn.utils import flatten_dict, unflatten_dict

import wandb

from burstccn.datasets import DatasetFactory
from burstccn.model_inspector import ModelInspector
from burstccn.model_trainers import ModelTrainer
from burstccn.models.model_factory import ModelFactory
from burstccn.wandb_logger import WandbLogger


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build_trigger_event_map_from_config(trigger_cfgs):
    from hydra.utils import instantiate

    triggers = [instantiate(cfg) for cfg in trigger_cfgs]

    event_names = [
        "on_epoch_start", "on_epoch_end",
        "on_batch_start", "on_batch_end",
        "on_batch_pre_update"
    ]
    triggers_by_event = {event: [] for event in event_names}

    for trig in triggers:
        for event in event_names:
            try:
                trig_func = getattr(type(trig), event)
                base_func = getattr(Trigger, event)
            except AttributeError:
                continue

            if callable(trig_func) and trig_func is not base_func:
                triggers_by_event[event].append(trig)

    return triggers_by_event


def setup_and_train(config):
    # Your training logic here.
    print("Training config:", config.training)
    print("Training with dataset:", config.dataset)
    print("Training with model:", config.model)
    # print("Training with optimiser:", config.optimiser)

    set_seed(config.training.seed)

    # print(config.training.triggers)

    train_loader, val_loader, test_loader = DatasetFactory.get_dataset(config.dataset,
                                                                       train_batch_size=config.training.batch_size,
                                                                       test_batch_size=config.training.test_batch_size)

    if config.training.require_gpu and not torch.cuda.is_available():
        raise RuntimeError("GPU required by config but not available.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    model = ModelFactory.create_model(config.model)
    parallel_model = model.to(device)

    if config.training.save_initial_model:
        save_file = "saved_models/test.pt"
        print(f"Saving model: {save_file}")
        torch.save(model.state_dict(), save_file)

    optimiser = model.create_optimiser()

    wandb_logger = WandbLogger(log_interval=config.training.log_interval)
    model_inspector = ModelInspector(model)

    trigger_cfgs = getattr(config.training, "triggers", [])
    trigger_event_map = build_trigger_event_map_from_config(trigger_cfgs)

    model_trainer = ModelTrainer(model, parallel_model, optimiser, train_loader, val_loader, test_loader,
                                 config.dataset.task_type, config.model.loss_type, wandb_logger, model_inspector,
                                 max_stagnant_epochs=config.training.get('max_stagnant_epochs', None),
                                 save_models=config.training.get("save_models", False),
                                 model_output_dir=wandb.run.dir if wandb.run else "./",
                                 trigger_event_map=trigger_event_map)

    model_trainer.train_with_evaluation(config.training.n_epochs)
    wandb.finish()


def save_code():
    import __main__
    artifact = wandb.Artifact("code", type="code")
    artifact.add_dir(f"./burstccn", name="burstccn")
    artifact.add_dir(f"./configs", name="configs")
    artifact.add_file(__main__.__file__)
    wandb.log_artifact(artifact)


@hydra.main(config_path="configs", version_base=None)
def main(cfg: DictConfig):
    if not cfg:
        raise ValueError("You must provide a config name via --config-name.")

    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    flat_cfg = flatten_dict(cfg_dict)

    project = "burstccn_withpruning"
    entity = None

    def init_setup_and_train():
        print(">>> W&B using entity/project =", entity, project)
        with wandb.init(project=project, entity=entity, config=flat_cfg) as run:
            save_code()

            config_dict = unflatten_dict(dict(wandb.config))
            config = OmegaConf.create(config_dict)
            print(">>> Resolved dataset.standardise_inputs =", config.dataset.standardise_inputs)


            run.name = config.get("run_name", run.name)
            setup_and_train(config)

    init_setup_and_train()


if __name__ == "__main__":
    OmegaConf.register_new_resolver("eval", eval)
    main()