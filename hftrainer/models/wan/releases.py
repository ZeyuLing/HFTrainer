"""First-party Wan checkpoints. Revisions refer to the original Wan weight layout."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Release:
    repo: str
    revision: str
    task: str
    height: int = 480
    width: int = 832
    fps: float = 16
    steps: int = 50
    shift: float = 5
    guidance: float = 5
    boundary: float = 0
    low_guidance: float | None = None
    frames: int = 81

    @property
    def uses_clip(self):
        return (
            self.task in {'i2v', 'flf2v', 'animate', 'animate2', 'distilled', 'global', 'local'}
            and not self.boundary
        )

    @property
    def weights(self):
        if self.task in ('animate2', 'distilled'):
            suffix = '_distillation' if self.task == 'distilled' else ''
            return (f'wan_animate_2/wan_animate_2_bf16{suffix}.safetensors',)
        if self.task in ('global', 'local'):
            return (f'{self.task}_model.safetensors',)
        dit = 'diffusion_pytorch_model*.safetensors'
        if self.boundary:
            return tuple(f'{expert}_noise_model/{dit}' for expert in ('high', 'low'))
        return (dit,)

    @property
    def assets(self):
        nested = self.task in ('animate2', 'distilled')
        prefix = 'videomodel/Wan-AI/' if nested else ''
        vae = 'Wan2.2_VAE.pth' if self.task == 'ti2v' else 'Wan2.1_VAE.pth'
        files = dict(
            vae=prefix + 'vae.pth' if nested else vae,
            text_encoder=prefix + 'models_t5_umt5-xxl-enc-bf16.pth',
            tokenizer=(prefix if nested else 'google/') + 'umt5-xxl/spiece.model',
        )
        if self.uses_clip:
            files['image_encoder'] = prefix + 'models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth'
        if self.task == 's2v':
            files['audio_encoder'] = 'wav2vec2-large-xlsr-53-english/model.safetensors'
        return files


RELEASES = {
    'Wan2.1-T2V-1.3B': Release(
        'Wan-AI/Wan2.1-T2V-1.3B',
        '37ec512624d61f7aa208f7ea8140a131f93afc9a',
        't2v',
        shift=3,
    ),
    'Wan2.1-T2V-14B': Release(
        'Wan-AI/Wan2.1-T2V-14B',
        'a064a6c71f5be440641209c07bf2a5ce7a2ff5e4',
        't2v',
    ),
    'Wan2.1-I2V-14B-480P': Release(
        'Wan-AI/Wan2.1-I2V-14B-480P',
        '6b73f84e66371cdfe870c72acd6826e1d61cf279',
        'i2v',
        shift=3,
        steps=40,
    ),
    'Wan2.1-I2V-14B-720P': Release(
        'Wan-AI/Wan2.1-I2V-14B-720P',
        '8823af45fcc58a8aa999a54b04be9abc7d2aac98',
        'i2v',
        height=720,
        width=1280,
        steps=40,
    ),
    'Wan2.1-FLF2V-14B-720P': Release(
        'Wan-AI/Wan2.1-FLF2V-14B-720P',
        'c8db168d95d3ebeb63430b3b6d264885cb8a0df3',
        'flf2v',
        height=720,
        width=1280,
        steps=50,
    ),
    'VACE-Wan2.1-1.3B-Preview': Release(
        'ali-vilab/VACE-Wan2.1-1.3B-Preview',
        'c76cda849bfb74d563b95f3db039421e9df2a570',
        'vace',
    ),
    'Wan2.1-VACE-1.3B': Release(
        'Wan-AI/Wan2.1-VACE-1.3B',
        '574e6a744642ce3bee319afc31496b88bde8aac4',
        'vace',
    ),
    'Wan2.1-VACE-14B': Release(
        'Wan-AI/Wan2.1-VACE-14B',
        '539c162b1387eac9dc4c20bd3f74671309e76a4c',
        'vace',
    ),
    'Wan2.2-T2V-A14B': Release(
        'Wan-AI/Wan2.2-T2V-A14B',
        'c8c270b13ee05bfa474194ac9fb07a5868a97cea',
        't2v',
        height=720,
        width=1280,
        steps=40,
        shift=12,
        guidance=4,
        boundary=0.875,
        low_guidance=3,
    ),
    'Wan2.2-I2V-A14B': Release(
        'Wan-AI/Wan2.2-I2V-A14B',
        '206a9ee1b7bfaaf8f7e4d81335650533490646a3',
        'i2v',
        height=720,
        width=1280,
        steps=40,
        guidance=3.5,
        boundary=0.9,
    ),
    'Wan2.2-TI2V-5B': Release(
        'Wan-AI/Wan2.2-TI2V-5B',
        '921dbaf3f1674a56f47e83fb80a34bac8a8f203e',
        'ti2v',
        height=704,
        width=1280,
        fps=24,
        frames=121,
    ),
    'Wan2.2-S2V-14B': Release(
        'Wan-AI/Wan2.2-S2V-14B',
        'dab4e9c55bbe4c8c4d03db1c2c98c7f0ac9c454b',
        's2v',
        height=480,
        width=832,
        steps=40,
        shift=3,
        guidance=4.5,
    ),
    'Wan2.2-Animate-14B': Release(
        'Wan-AI/Wan2.2-Animate-14B',
        'cb93a225fbaf1ca100f54e79da8f994995b689b3',
        'animate',
        height=720,
        width=1280,
        fps=30,
        steps=20,
        guidance=1,
    ),
    'Wan2.2-Animate-2-14B': Release(
        'Wan-AI/Wan2.2-Animate-2-14B',
        '6e8f1973bf0abc2aafd517992e8b6d88c3c46e69',
        'animate2',
        height=1280,
        width=720,
        fps=24,
        steps=40,
        guidance=3,
    ),
    'Wan2.2-Animate-2-14B-Distilled': Release(
        'Wan-AI/Wan2.2-Animate-2-14B',
        '6e8f1973bf0abc2aafd517992e8b6d88c3c46e69',
        'distilled',
        height=1280,
        width=720,
        fps=24,
        steps=10,
        guidance=1,
    ),
    'Wan-Dancer-14B-Global': Release(
        'Wan-AI/Wan-Dancer-14B',
        '85ce88dd8d025459dcf0fe93982d6da8b9002957',
        'global',
        height=1280,
        width=720,
        fps=7.5,
        frames=149,
    ),
    'Wan-Dancer-14B-Local': Release(
        'Wan-AI/Wan-Dancer-14B',
        '85ce88dd8d025459dcf0fe93982d6da8b9002957',
        'local',
        height=1280,
        width=720,
        fps=30,
        frames=149,
    ),
}
