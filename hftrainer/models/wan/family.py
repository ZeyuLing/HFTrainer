"""Training and inference components for original Wan checkpoint directories."""

import html

import torch
from torch import nn

from hftrainer.models.base_model_bundle import ModelBundle
from hftrainer.registry import MODEL_BUNDLES
from .releases import RELEASES


class TextTokenizer:
    def __init__(self, path):
        import sentencepiece as spm

        self.processor = spm.SentencePieceProcessor(model_file=str(path))

    def __call__(self, prompt, **kwargs):
        import ftfy

        text = ' '.join(html.unescape(html.unescape(ftfy.fix_text(prompt))).split())
        tokens = self.processor.encode(text)[:511] + [self.processor.eos_id()]
        ids = torch.zeros(1, 512, dtype=torch.long)
        ids[0, : len(tokens)] = torch.tensor(tokens)
        mask = torch.arange(512)[None] < len(tokens)
        return ids, mask.long()


class Denoiser(nn.Module):
    """One distributed forward boundary around the selected expert and its adapter."""

    def __init__(self, dit, low_noise, vace, animate_adapter, boundary):
        super().__init__()
        self.dit = dit
        self.low_noise = low_noise
        self.vace = vace
        self.animate_adapter = animate_adapter
        self.boundary = boundary

    def forward(self, timestep=None, samples=None, **inputs):
        if samples is not None:
            return [self.predict(t, condition) for t, condition in samples]
        return self.predict(timestep, inputs)

    def predict(self, timestep, inputs):
        from .native.denoise import model_fn_wan_video

        dit = self.dit
        if self.low_noise is not None and timestep.item() < self.boundary * 1000:
            dit = self.low_noise
        return model_fn_wan_video(
            dit,
            timestep=timestep.to(inputs['latents']),
            vace=self.vace,
            animate_adapter=self.animate_adapter,
            **inputs,
        )


@MODEL_BUNDLES.register_module()
class WanFamilyBundle(ModelBundle):
    def __init__(self, release, checkpoint_dir=None, dtype='bf16', relighting=False, revision=None):
        super().__init__()
        from . import official_weights as weights
        from .native.wan_video_image_encoder import WanImageEncoder
        from .native.wan_video_text_encoder import WanTextEncoder
        from .native.wan_video_vae import WanVideoVAE, WanVideoVAE38
        from .native.wav2vec import WanS2VAudioEncoder

        self.release_name = release
        self.release = RELEASES[release]
        if relighting and self.release.task != 'animate':
            raise ValueError('The relighting adapter belongs to Wan2.2-Animate-14B')
        root = weights.checkpoint_root(
            self.release, checkpoint_dir, relighting=relighting, revision=revision
        )
        self.checkpoint_dir = root
        dtype = self._DTYPE_ALIASES[dtype]
        files = self.release.assets
        self.tokenizer = TextTokenizer(root / files['tokenizer'])
        vae_cls = WanVideoVAE38 if self.release.task == 'ti2v' else WanVideoVAE
        classes = dict(
            text_encoder=WanTextEncoder,
            vae=vae_cls,
            image_encoder=WanImageEncoder,
            audio_encoder=WanS2VAudioEncoder,
        )
        for name, cls in classes.items():
            if name not in files:
                setattr(self, name, None)
                continue
            state = weights.read_weights([root / files[name]])
            if name in ('vae', 'image_encoder', 'audio_encoder'):
                state = {
                    'model.' + k: v
                    for k, v in state.items()
                    if name != 'image_encoder' or not k.startswith('textual.')
                }
            if name == 'audio_encoder':
                for old, new in [
                    ('weight_g', 'parametrizations.weight.original0'),
                    ('weight_v', 'parametrizations.weight.original1'),
                ]:
                    key = 'model.wav2vec2.encoder.pos_conv_embed.conv.'
                    if key + old in state:
                        state[key + new] = state.pop(key + old)
            module = weights.materialize(cls, state, dtype)
            setattr(self, name, module.eval().requires_grad_(False))
            self._frozen_modules.append(name)
            del state
        patterns = self.release.weights
        dit, adapter = weights.load_dit(root, self.release, patterns[0], dtype)
        if relighting:
            weights.merge_relighting(dit, root / 'relighting_lora')
        low = (
            weights.load_dit(root, self.release, patterns[1], dtype)[0]
            if self.release.boundary
            else None
        )
        self.attach_trainable_module(
            'denoiser',
            Denoiser(
                dit,
                low,
                adapter if self.release.task == 'vace' else None,
                adapter if self.release.task == 'animate' else None,
                self.release.boundary,
            ),
        )
        self._save_ckpt_modules.append('denoiser')

    def save_pretrained(self, save_directory, **kwargs):
        from .official_weights import export_weights

        return export_weights(self, save_directory)
