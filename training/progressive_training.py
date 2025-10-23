"""
Progressive training that grows model capacity while trying to respect tight memory budgets (e.g. 4GB M1).
 - Stage configs should start small (few layers / heads) and increase gradually.
 - Weight transfer uses strict=False to allow shape differences.
 - Automatically reduces batch size if OOMs occur.
"""
from typing import List, Dict
import torch
import time


def _safe_to_device(model, device):
    try:
        model.to(device)
    except Exception:
        pass


class ProgressiveTrainer:
    def __init__(self, model_manager, env_factory, device: Optional[torch.device] = None, min_batch_size: int = 4):
        self.model_manager = model_manager
        self.env_factory = env_factory
        self.stages: List[Dict] = []
        self.device = device or (torch.device("mps") if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")))
        self.min_batch_size = min_batch_size

    def add_stage(self, model_config: Dict, train_config: Dict):
        self.stages.append({"model_config": model_config, "train_config": train_config})

    def _attempt_training(self, model, env, epochs: int, initial_batch_size: int = 16):
        batch_size = initial_batch_size
        while batch_size >= self.min_batch_size:
            try:
                if hasattr(model, "fit"):
                    model.fit(env=env, epochs=epochs, batch_size=batch_size)
                else:
                    for e in range(epochs):
                        model.train_on_env(env, epoch=e, device=self.device, batch_size=batch_size)
                return True
            except RuntimeError as e:
                # Catch OOMs and try smaller batch size
                msg = str(e).lower()
                if "out of memory" in msg or "mps" in msg or "cuda" in msg:
                    batch_size = max(self.min_batch_size, batch_size // 2)
                    print(f"[Progressive] OOM detected, reducing batch size to {batch_size} and retrying")
                    # try to free cache
                    try:
                        if self.device.type == "cuda":
                            torch.cuda.empty_cache()
                        # no unified API to clear MPS cache; sleep briefly
                        time.sleep(0.2)
                    except Exception:
                        time.sleep(0.2)
                    continue
                else:
                    # unexpected error, re-raise
                    raise
        return False

    def run(self, resume_from: int = 0):
        for i, stage in enumerate(self.stages):
            if i < resume_from:
                continue
            print(f"[Progressive] Stage {i} — model_config={stage['model_config']} — device={self.device}")
            model = self.model_manager.create_model(stage["model_config"]) 
            # attempt weight transfer
            if i > 0:
                try:
                    prev = self.model_manager.get_previous_model()
                    # best-effort load with strict=False if available
                    if hasattr(model, "load_state_dict") and hasattr(prev, "state_dict"):
                        try:
                            model.load_state_dict(prev.state_dict(), strict=False)
                        except Exception:
                            pass
                    else:
                        self.model_manager.load_weights_into(model, prev, strict=False)
                except Exception:
                    pass
            self.model_manager.set_current_model(model)
            _safe_to_device(model, self.device)
            env = self.env_factory(stage["train_config"].get("env_config", {}))
            epochs = stage["train_config"].get("epochs", 3)
            initial_batch = stage["train_config"].get("batch_size", 8)
            success = self._attempt_training(model, env, epochs, initial_batch_size=initial_batch)
            if not success:
                print(f"[Progressive] Stage {i} failed due to memory constraints")
            self.model_manager.save_checkpoint(tag=f"progressive_stage_{i}")

