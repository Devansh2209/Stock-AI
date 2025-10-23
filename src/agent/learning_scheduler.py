"""
Learning Scheduler - controls learning pace and hyper-schedule for training

Design goals:
 - Maximize productive learning pace while being conservative on a 4 GB M1 device.
 - Provide adaptive learning-rate scheduling, batch-size control, gradient accumulation,
   exploration / epsilon schedule for RL agents, and safety fallbacks (reduce batch size on OOM).
 - Lightweight, no heavy dependencies. Integrates with typical PyTorch / custom training loops.
"""

import time
import math
import logging
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

class LearningScheduler:
    """
    LearningScheduler exposes:
  - get_lr(step_or_epoch)
  - get_batch_size(step_or_epoch)
  - get_grad_accum_steps()
  - get_epsilon(step_or_epoch)  # for RL exploration decay
  - step(metrics)  # informs scheduler of recent training metrics (loss / reward)
  - on_oom()  # called by training loop when an OOM occurs, reduces batch size / raises flags

    Defaults are aggressive (fast decay warmup) to reach max productivity, but include:
      - small base batch size (M1 4GB friendly)
      - gradient accumulation to simulate larger batches
      - automatic cooldown if loss explodes or OOMs occur
    """

    def __init__(self,
                 total_steps: int = 200_000,
                 base_lr: float = 3e-4,
                 min_lr: float = 1e-6,
                 max_lr: float = 1e-3,
                 base_batch_size: int = 8,
                 max_batch_size: int = 32,
                 grad_accum_steps: int = 2,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 0.05,
                 epsilon_decay_steps: int = 50_000,
                 warmup_steps: int = 1000):
        # schedule params
        self.total_steps = int(total_steps)
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.max_lr = max_lr
        self.base_batch_size = int(base_batch_size)
        self.max_batch_size = int(max_batch_size)
        self.grad_accum_steps = int(grad_accum_steps)
        self.warmup_steps = int(warmup_steps)
        self.step_count = 0

        # adaptive control
        self.smoothed_loss = None
        self.smoothed_reward = None
        self.loss_ema_alpha = 0.05
        self.reward_ema_alpha = 0.05

        # exploration schedule for RL
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = int(epsilon_decay_steps)

        # safety and resource control
        self.min_batch_size = 2
        self.oom_count = 0
        self.oom_backoff_factor = 0.5  # reduce batch size by this factor on OOM
        self.last_oom_time = None
        self.cooldown_until = 0

        # dynamic lr multiplier (increases/decreases with metrics)
        self.dynamic_lr_mult = 1.0

        # telemetry
        self.history = []

    # ---------------------------
    # Scheduling helpers
    # ---------------------------
    def _linear_warmup(self, step: int) -> float:
        if self.warmup_steps <= 0:
            return 1.0
        return min(1.0, float(step) / float(self.warmup_steps))

    def _cosine_anneal(self, step: int) -> float:
        """Return multiplier [0,1] using cosine annealing across total_steps"""
        if self.total_steps <= 1:
            return 1.0
        progress = min(1.0, float(step) / float(self.total_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    def get_lr(self, step: Optional[int] = None) -> float:
        step = step if step is not None else self.step_count
        warm = self._linear_warmup(step)
        anneal = self._cosine_anneal(step)
        lr = self.base_lr * warm * anneal * self.dynamic_lr_mult
        lr = max(self.min_lr, min(self.max_lr, lr))
        return float(lr)

    def get_batch_size(self, step: Optional[int] = None) -> int:
        """Return tuned batch size. We start small and increase gently; OOM reduces it."""
        step = step if step is not None else self.step_count
        # grow batch size slowly with progress but cap at max_batch_size
        progress = min(1.0, float(step) / max(1.0, self.total_steps))
        desired = int(self.base_batch_size + (self.max_batch_size - self.base_batch_size) * progress)
        # if OOMs occurred, reduce desired
        if self.oom_count > 0:
            desired = max(self.min_batch_size, int(desired * (self.oom_backoff_factor ** self.oom_count)))
        return max(self.min_batch_size, desired)

    def get_grad_accum_steps(self) -> int:
        """Return gradient accumulation steps to effectively increase batch size while saving memory"""
        # Try to keep effective batch size ~ base_batch_size * grad_accum_steps near ~32 for productivity
        batch = self.get_batch_size()
        eff_target = 32
        accum = max(1, int(math.ceil(float(eff_target) / float(batch))))
        # clamp accum to a reasonable max so we don't slow down too much
        accum = min(accum, 16)
        return accum

    def get_epsilon(self, step: Optional[int] = None) -> float:
        """Epsilon decay for RL exploration"""
        step = step if step is not None else self.step_count
        decay_progress = min(1.0, float(step) / max(1, self.epsilon_decay_steps))
        return float(self.epsilon_start + (self.epsilon_end - self.epsilon_start) * decay_progress)

    # ---------------------------
    # Interaction API
    # ---------------------------
    def step(self, metrics: Optional[Dict[str, float]] = None) -> None:
        """
        Notify scheduler of latest metrics (loss, reward).
        Metrics example: {'loss': 0.123, 'reward': 12.3}
        This updates EMAs and will slightly nudge learning rate if learning stalls or diverges.
        """
        self.step_count += 1
        now = time.time()
        if metrics is None:
            metrics = {}

        loss = metrics.get('loss')
        reward = metrics.get('reward')

        if loss is not None:
            if self.smoothed_loss is None:
                self.smoothed_loss = loss
            else:
                self.smoothed_loss = (1 - self.loss_ema_alpha) * self.smoothed_loss + self.loss_ema_alpha * loss

        if reward is not None:
            if self.smoothed_reward is None:
                self.smoothed_reward = reward
            else:
                self.smoothed_reward = (1 - self.reward_ema_alpha) * self.smoothed_reward + self.reward_ema_alpha * reward

        # adapt lr multiplier: if loss rising quickly => reduce lr, if reward plateauing => small lr bump
        if self.smoothed_loss is not None and loss is not None:
            # measure instantaneous change
            # if loss increased more than 10% relative to smoothed_loss, dampen
            if loss > 1.1 * self.smoothed_loss:
                self.dynamic_lr_mult = max(0.3, self.dynamic_lr_mult * 0.8)
                logger.info(f"Reducing dynamic LR multiplier to {self.dynamic_lr_mult:.3f} due to rising loss")
        if self.smoothed_reward is not None and reward is not None:
            # if reward improves steadily, slightly increase learning aggressiveness
            if reward > 1.01 * self.smoothed_reward:
                self.dynamic_lr_mult = min(2.0, self.dynamic_lr_mult * 1.02)

        # cooldown logic: if recently experienced OOMs and not yet cooled down, avoid raising lr
        if self.cooldown_until > self.step_count:
            self.dynamic_lr_mult = min(self.dynamic_lr_mult, 1.0)

        # record history for debugging / plotting
        self.history.append({
            'step': self.step_count,
            'loss': loss,
            'reward': reward,
            'lr': self.get_lr(),
            'batch_size': self.get_batch_size(),
            'grad_accum': self.get_grad_accum_steps(),
            'epsilon': self.get_epsilon()
        })

    def on_oom(self) -> None:
        """
        Called by training loop when an OOM (OutOfMemory) occurs.
        Action: increment oom_count, shrink batch size (via oom_backoff_factor), set short cooldown.
        """
        self.oom_count += 1
        self.last_oom_time = time.time()
        # reduce dynamic lr multiplier to stabilize
        self.dynamic_lr_mult = max(0.2, self.dynamic_lr_mult * 0.6)
        # cooldown a bit (in scheduler steps)
        self.cooldown_until = self.step_count + 500
        logger.warning(f"OOM encountered. oom_count={self.oom_count}. dynamic_lr_mult={self.dynamic_lr_mult:.3f}. cooldown until step {self.cooldown_until}")

    # ---------------------------
    # Utilities
    # ---------------------------
    def reset_dynamic_adaptation(self):
        """Reset adaptive multipliers and OOM counters (useful after a checkpoint restart)"""
        self.dynamic_lr_mult = 1.0
        self.oom_count = 0
        self.smoothed_loss = None
        self.smoothed_reward = None
        self.history = []
        logger.info("LearningScheduler adaptive state reset")

    def state_dict(self) -> Dict[str, Any]:
        """Return a serializable state for saving/resuming"""
        return {
            'step_count': self.step_count,
            'dynamic_lr_mult': self.dynamic_lr_mult,
            'oom_count': self.oom_count,
            'smoothed_loss': self.smoothed_loss,
            'smoothed_reward': self.smoothed_reward,
            'cooldown_until': self.cooldown_until
        }

    def load_state_dict(self, s: Dict[str, Any]) -> None:
        """Load scheduler state previously saved"""
        self.step_count = s.get('step_count', self.step_count)
        self.dynamic_lr_mult = s.get('dynamic_lr_mult', self.dynamic_lr_mult)
        self.oom_count = s.get('oom_count', self.oom_count)
        self.smoothed_loss = s.get('smoothed_loss', self.smoothed_loss)
        self.smoothed_reward = s.get('smoothed_reward', self.smoothed_reward)
        self.cooldown_until = s.get('cooldown_until', self.cooldown_until)
        logger.info("LearningScheduler state loaded")
