"""Check every official shard header and decode one real block of each weight format.

Run from the checkout with python -m tests.reference.probe_deepseek_v41_checkpoint,
or install HFTrainer and run this file. The JSON on stdout records the result.
Only byte ranges from the pinned release are requested.
"""

import hashlib
import json
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.error import URLError
from urllib.request import Request, urlopen

import torch

from hftrainer.models.deepseek_v41 import checkpoint


URL = "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/" + checkpoint.OFFICIAL_REVISION
PROBES = (
    ("layers.0.ffn.experts.0.w1.weight", 5),
    ("layers.0.attn.wq_a.weight", 33),
    ("layers.1.engram.embed.weight", 33),
)


def read_range(shard, start, size, query=None):
    # Vary the request URL as well as Range to work with range-insensitive caches.
    end = start + size - 1
    query = query or f"probe={start}-{end}"
    request = Request(f"{URL}/{shard}?{query}", headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=30) as response:
                if response.status != 206 or not response.headers["Content-Range"].startswith(f"bytes {start}-{end}/"):
                    raise RuntimeError(f"Server did not honor requested byte range for {shard}")
                data = response.read(size)
            break
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    if len(data) != size:
        raise RuntimeError(f"Short byte range for {shard}")
    return data


def shard_header(shard):
    raw = read_range(shard, 0, 1 << 20, "hftrainer_header=1")
    length = int.from_bytes(raw[:8], "little")
    if not 0 < length <= len(raw) - 8:
        raise ValueError(f"Invalid safetensors header length {length}")
    header = json.loads(raw[8:8 + length])
    header.pop("__metadata__", None)
    return shard, length + 8, header


def reference_fp8(bits):
    exponent, mantissa = (bits >> 3) & 15, bits & 7
    if exponent == 15 and mantissa == 7:
        return float("nan")
    if exponent:
        value = math.ldexp(1.0 + mantissa / 8, exponent - 7)
    else:
        value = math.ldexp(mantissa / 8, -6)
    return -value if bits & 128 else value


def probe_block(name, row, shard, payload_start, header):
    tensor = header[name]
    packed = tensor["dtype"] == "I8"
    width = 16 if packed else 32
    group = 1
    start = payload_start + tensor["data_offsets"][0] + row * tensor["shape"][1] + group * width
    raw = read_range(shard, start, width)
    scale = header[name.removesuffix(".weight") + ".scale"]
    scale_row = row if packed or "engram.embed" in name else row // 32
    start = payload_start + scale["data_offsets"][0] + scale_row * scale["shape"][1] + group
    scale_raw = read_range(shard, start, 1)

    raw_tensor = torch.tensor(list(raw), dtype=torch.uint8)
    dtype = torch.int8 if packed else torch.float8_e4m3fn
    scale_tensor = torch.tensor(list(scale_raw), dtype=torch.uint8)
    actual = checkpoint._dequantize(name, raw_tensor.view(dtype)[None, :], scale_tensor[None, :], row, torch.float32)
    if packed:
        values = []
        for byte in raw:
            for nibble in (byte & 15, byte >> 4):
                val = (0., .5, 1., 1.5, 2., 3., 4., 6.)[nibble & 7]
                values.append(-val if nibble & 8 else val)
    else:
        values = [reference_fp8(byte) for byte in raw]
    expected = torch.tensor(values) * math.ldexp(1.0, scale_raw[0] - 127)
    torch.testing.assert_close(actual[0], expected, rtol=0, atol=0)
    return dict(parameter=name, row=row, column=group * 32, values=len(expected),
                max_abs_error=(actual[0] - expected).abs().max().item(),
                source_block_sha256=hashlib.sha256(raw + scale_raw).hexdigest())



def compare_linear_block(name, first_row, shard, payload_start, header):
    """Compare 4 x 64 real weights, dynamic FP8 activations, GEMM and STE gradients."""
    from hftrainer.models.deepseek_v41.network.quantization import quantize_linear_input

    info = header[name]
    scales = header[name.removesuffix(".weight") + ".scale"]
    packed = info["dtype"] == "I8"
    rows, width = 4, 64
    size = width // 2 if packed else width
    raw_start = payload_start + info["data_offsets"][0] + first_row * info["shape"][1]
    raw = read_range(shard, raw_start, (rows-1) * info["shape"][1] + size)
    first_scale = first_row if packed else first_row // 32
    count = rows if packed else (first_row + rows-1) // 32 - first_scale + 1
    scale_start = payload_start + scales["data_offsets"][0] + first_scale * scales["shape"][1]
    raw_scales = read_range(shard, scale_start, (count-1) * scales["shape"][1] + width // 32)
    stored = torch.tensor([list(raw[i*info["shape"][1]:i*info["shape"][1]+size]) for i in range(rows)],
                          dtype=torch.uint8)
    scale_bytes = torch.tensor([list(raw_scales[i*scales["shape"][1]:i*scales["shape"][1]+2])
                                for i in range(count)], dtype=torch.uint8)
    native_w = checkpoint._dequantize(name, stored.view(torch.int8 if packed else torch.float8_e4m3fn),
                                      scale_bytes, first_row, torch.bfloat16).requires_grad_()
    values = []
    for i, encoded in enumerate(stored.tolist()):
        scale = scale_bytes[i if packed else (first_row+i)//32-first_scale].tolist()
        decoded = []
        for byte in encoded:
            if packed:
                for nibble in (byte & 15, byte >> 4):
                    value = (0., .5, 1., 1.5, 2., 3., 4., 6.)[nibble & 7]
                    decoded.append(-value if nibble & 8 else value)
            else:
                decoded.append(reference_fp8(byte))
        values.append([math.ldexp(v, scale[j//32]-127) for j,v in enumerate(decoded)])
    oracle_w = torch.tensor(values, dtype=torch.float64)
    torch.testing.assert_close(native_w.double(), oracle_w, atol=0, rtol=0)
    base = torch.randn(3, width, generator=torch.Generator().manual_seed(41), dtype=torch.bfloat16)
    # Break homogeneity across rows and scale groups.
    base[:, 32:] *= .015625
    native_x = base.requires_grad_()
    actual_x = quantize_linear_input(native_x)
    representable = [reference_fp8(bits) for bits in range(127)]
    independent = []
    for row in base.tolist():
        rounded = []
        for start in range(0, width, 32):
            group = row[start:start+32]
            factor = 2 ** math.ceil(math.log2(max(max(map(abs,group)), 1e-4)/448))
            for value in group:
                target = min(abs(value)/factor,448)
                bits = min(range(127), key=lambda n: (abs(representable[n]-target), n % 2))
                rounded.append(math.copysign(representable[bits] * factor, value))
        independent.append(rounded)
    oracle_x = torch.tensor(independent, dtype=torch.float64)
    torch.testing.assert_close(actual_x.double(), oracle_x, atol=0, rtol=0)
    actual = torch.nn.functional.linear(actual_x, native_w)
    gradients = torch.randn(actual.shape, generator=torch.Generator().manual_seed(72), dtype=torch.bfloat16)
    dx, dw = torch.autograd.grad(actual, (native_x,native_w), gradients)
    expected = [(oracle_x @ oracle_w.T), gradients.double() @ oracle_w, gradients.T.double() @ oracle_x]
    errors = {}
    for label, got, target in zip(("forward", "input_ste_grad", "dense_weight_grad"), (actual,dx,dw), expected):
        bf16 = target.to(torch.bfloat16)
        torch.testing.assert_close(got, bf16, atol=0, rtol=0)
        errors[label+"_bf16_max_abs"] = (got.float()-bf16.float()).abs().max().item()
        errors[label+"_rounding_vs_fp64_max_abs"] = (got.double()-target).abs().max().item()
    return dict(parameter=name,first_row=first_row,shape=[rows,width],activation_max_abs=0.,
                raw_weight_sha256=hashlib.sha256(stored.numpy().tobytes()+scale_bytes.numpy().tobytes()).hexdigest(),
                **errors)


def main():
    with urlopen(f"{URL}/model.safetensors.index.json", timeout=60) as response:
        index = response.read()
    if hashlib.sha256(index).hexdigest() != checkpoint.INDEX_SHA256:
        raise ValueError("Official index hash mismatch")
    weight_map = json.loads(index)["weight_map"]
    schema = {}
    blocks = []
    linears = []
    shards = sorted(set(weight_map.values()))
    with ThreadPoolExecutor(max_workers=6) as pool:
        for shard, start, header in pool.map(shard_header, shards):
            if header.keys() != {name for name, file in weight_map.items() if file == shard}:
                raise ValueError(f"Header and index differ for {shard}")
            schema.update({name: [h["dtype"], h["shape"]] for name, h in header.items()})
            for name, row in PROBES:
                if name in header:
                    blocks.append(probe_block(name, row, shard, start, header))
                    if "engram.embed" not in name:
                        linears.append(compare_linear_block(name, row, shard, start, header))
    digest = checkpoint._digest_mapping(schema)
    if digest != checkpoint.HEADER_SCHEMA_SHA256 or len(blocks) != len(PROBES):
        raise ValueError("Pinned header schema or block probe coverage mismatch")
    from hftrainer.models.deepseek_v41.network import DeepSeekV41ForCausalLM
    with urlopen(f"{URL}/config.json", timeout=60) as response:
        raw_config = response.read()
    if hashlib.sha256(raw_config).hexdigest() != checkpoint.CONFIG_SHA256:
        raise ValueError("Official config hash mismatch")
    with torch.device("meta"):
        model = DeepSeekV41ForCausalLM(json.loads(raw_config))
    slots = checkpoint._backbone_slots(model, schema)
    parameters = list(model.parameters())
    print(json.dumps(dict(revision=checkpoint.OFFICIAL_REVISION, real_linear_probes=linears, shard_count=len(shards),
                          dense_backbone_slots=len(slots),
                          dense_parameter_count=sum(p.numel() for p in parameters),
                          dense_parameter_bytes=sum(p.numel() * p.element_size() for p in parameters),
                          tensor_count=len(schema), header_schema_sha256=digest,
                          dtype_counts=Counter(dtype for dtype, _ in schema.values()),
                          block_probes=blocks), indent=2))


if __name__ == "__main__":
    main()
