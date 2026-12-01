"""Image-conditioned assistant-label supervision on the public Beans splits."""
import json
from pathlib import Path

import torch
from torch.nn.functional import pad
from torch.utils.data import Dataset

from hftrainer.registry import DATASETS, MODEL_BUNDLES
from hftrainer.tokenization import LocalTokenizer


@DATASETS.register_module()
class BeansImageSFTDataset(Dataset):
    """Use class names from the pinned Beans manifest and the bundle's own image formatter."""

    prompt = ("Classify the bean leaf in the image. Answer with one label: "
              "angular leaf spot, bean rust, or healthy.")

    def __init__(self, data_root, checkpoint, bundle_type, max_length=4096):
        self.root = Path(data_root)
        self.rows = [json.loads(line) for line in (self.root / "metadata.jsonl").read_text().splitlines()
                     if line.strip()]
        if not self.rows:
            raise ValueError("The Beans split has no examples")
        checkpoint = Path(checkpoint)
        self.config = json.loads((checkpoint / "config.json").read_text())
        processor = checkpoint / "preprocessor_config.json"
        self.processor = json.loads(processor.read_text()) if processor.is_file() else {}
        self.tokenizer = LocalTokenizer.from_pretrained(checkpoint)
        self.format_prompt = MODEL_BUNDLES.get(bundle_type).image_sft_prompt
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        label = row["class_name"].replace("_", " ")
        if label not in {"angular leaf spot", "bean rust", "healthy"}:
            raise ValueError(f"Unknown Beans class {label!r}")
        image = str(self.root / row["image"])
        prompt, media = self.format_prompt(self.config, self.processor, self.tokenizer, self.prompt, [image])
        answer = self.tokenizer.encode(label, add_special_tokens=False)
        eos = self.tokenizer.eos_token_id
        if not answer or eos is None:
            raise ValueError("An image-SFT target requires label tokens and an EOS token")
        answer.append(eos)
        ids = torch.tensor(prompt + answer)
        if ids.numel() > self.max_length:
            raise ValueError(f"Image-SFT sample {index} exceeds the {self.max_length}-token context")
        labels = ids.clone()
        labels[:len(prompt)] = -100
        if "vision_token_types" in media:
            media["vision_token_types"] = pad(media["vision_token_types"], (0, len(answer)), value=-1)
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels, **media,
                    image_paths=image, input_prompts=self.prompt, output_texts=label)

    @staticmethod
    def collate_fn(batch):
        # The current DeepSeek multimodal decoder accepts a single image trajectory.
        if len(batch) != 1:
            raise ValueError("The image-SFT recipe requires batch_size=1; use gradient accumulation")
        row = dict(batch[0])
        for name in ("input_ids", "attention_mask", "labels"):
            row[name] = row[name].unsqueeze(0)
        for name in ("image_paths", "input_prompts", "output_texts"):
            row[name] = [row[name]]
        return row
