import torch
import torch.nn.functional as F
from hftrainer.registry import TRAINERS
from hftrainer.trainers.base_trainer import BaseTrainer


@TRAINERS.register_module()
class EdenLiveTrainer(BaseTrainer):
    """Conditional flow matching on aligned, cached EdenLive latents."""

    def train_step(self, batch):
        clean = batch["latents"]
        noise = torch.randn_like(clean)
        sigma = torch.rand(clean.shape[0], device=clean.device)
        mixed = torch.lerp(clean, noise, sigma[:, None, None, None, None].to(clean))
        if "clip" in batch:
            velocity = self.bundle.transformer(mixed, sigma * 1000, batch["text"], batch["proxy"], batch["first"], batch["clip"])
            return {"loss": F.mse_loss(velocity.float(), (noise - clean).float())}
        velocity = self.bundle.transformer(
            mixed, sigma * 1000, batch["text"], batch["proxy"], batch.get("first", clean[:, :, :1])
        )
        return {
            "loss": F.mse_loss(
                velocity[:, :, 1:].float(), (noise - clean)[:, :, 1:].float()
            )
        }

    @torch.no_grad()
    def val_step(self, batch):
        return self.train_step(batch)
