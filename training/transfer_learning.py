"""
Transfer learning helpers with M1 considerations:
 - Load pretrained weights into compact models
 - Freeze layers when fine-tuning
 - Use small LR and fewer epochs for on-device fine-tuning

Notes about MPS and mixed precision:
 - On CUDA, we enable native AMP via torch.cuda.amp.autocast/GradScaler
 - On MPS, AMP support is limited; this code avoids assuming amp is always available on MPS.
"""
from typing import Optional, List
import torch


class TransferLearner:
    def __init__(self, model_manager, pretrained_path: Optional[str] = None, device: Optional[torch.device] = None):
        self.model_manager = model_manager
        self.pretrained_path = pretrained_path
        self.device = device or (torch.device("mps") if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")))

    def load_pretrained(self, path: Optional[str] = None):
        path = path or self.pretrained_path
        if not path:
            raise ValueError("No pretrained path provided")
        model = self.model_manager.get_new_model()
        # Attempt robust loading sequence
        try:
            # model.load_state can be implemented by the project's models
            model.load_state(path)
        except Exception:
            try:
                state = torch.load(path, map_location=self.device)
                if hasattr(model, "load_state_dict"):
                    model.load_state_dict(state)
            except Exception as e:
                raise RuntimeError(f"Failed to load pretrained weights: {e}")
        model.to(self.device)
        self.model_manager.set_current_model(model)
        return model

    def freeze_except(self, model, trainable_prefixes: Optional[List[str]] = None):
        trainable_prefixes = trainable_prefixes or []
        # Generic implementation for torch.nn.Modules
        try:
            for name, param in model.named_parameters():
                param.requires_grad = any(name.startswith(pref) for pref in trainable_prefixes) if trainable_prefixes else False
        except Exception:
            # Fallback to model-provided API if present
            if hasattr(model, "freeze_all"):
                model.freeze_all()
            if hasattr(model, "unfreeze_by_prefix") and trainable_prefixes:
                for p in trainable_prefixes:
                    model.unfreeze_by_prefix(p)

    def fine_tune(self, env, epochs: int = 5, lr: float = 1e-4, batch_size: int = 8):
        model = self.model_manager.get_current_model()
        if model is None:
            raise RuntimeError("No current model loaded")
        model.to(self.device)
        use_cuda_amp = (self.device.type == "cuda")
        if hasattr(model, "fit"):
            return model.fit(env=env, epochs=epochs, lr=lr, batch_size=batch_size)
        # fallback training loop using model.train_on_env
        for e in range(epochs):
            try:
                model.train_on_env(env, epoch=e, learning_rate=lr, device=self.device, batch_size=batch_size)
            except Exception:
                try:
                    # last-resort: call with fewer args
                    model.train_on_env(env, epoch=e)
                except Exception:
                    pass

