from pathlib import Path

from hydra import compose, initialize_config_dir

from scripts.config import ROOT, SCALES, config
from train import overrides


def test_recipes():
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        for scale in SCALES:
            for method in config(scale)["methods"]:
                args = overrides(scale, method, Path("train.parquet"), Path("models"), Path("out"), None)
                cfg = compose(config_name="ppo_trainer", overrides=args)
                actor = cfg.actor_rollout_ref.actor
                assert cfg.data.shuffle == (scale != "1.5b")
                assert cfg.data.train_batch_size == 2 * actor.ppo_mini_batch_size
                assert cfg.trainer.total_training_steps == (100 if scale == "7b" else 150)
                assert cfg.trainer.test_freq == 0 and not cfg.data.val_files
                assert cfg.actor_rollout_ref.rollout.n == 2
                assert actor.layerwise_opd_dynamic_selection == (not method.startswith(("mopd", "router")))
                assert cfg.reward_model.expertalign_enabled == (not method.startswith("mopd"))
                assert actor.layerwise_opd_num_selected_layers == 3
                assert actor.layerwise_opd_expertalign_weighting == "probability_weighted_direction"
                assert cfg.reward_model.expertalign_weighting == "cosine"
