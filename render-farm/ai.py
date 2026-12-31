"""영상 생성 AI: 요청 문장(한글·영문) -> 장면 구성(Qwen3.5 9B) -> 장면별 5초 영상(Wan2.2 A14B, 270억 파라미터) -> 프레임 보간(RIFE).
  조정자: 장면 구성, 문장 인코딩   /   모든 노드: 장면 영상 생성 (RTX 50 시리즈, VRAM 8GB)
"""
import gc, hashlib, json, os, re, shutil, subprocess, sys, threading, time, urllib.error, urllib.request
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1"); os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
WAN = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"                                    # 공식 저장소: 디코더, 문장 인코더 설정
A14B = [("lightx2v/LightWan2.2-A14B", f"Wan2.2-T2V-A14B_NVFP4_Sparse_{k}_comfy.safetensors") for k in ("high", "low")]
TAE = ("lightx2v/Autoencoders", "lighttaew2_1_v2.safetensors")
RIFE = ("https://github.com/EutropicAI/ccvfi/releases/download/model_zoo/RIFE_IFNet_v426_heavy.pkl", "4cc518e172156ad6207b9c7a43364f518832d83a4325d484240493a9e2980537")
MUSIC = "ACE-Step/acestep-v15-xl-turbo-diffusers"                            # 배경음악(MIT)
CACHE = Path(os.getenv("AI_CACHE", "/tmp/ai-cache"))
ENC = ("city96/umt5-xxl-encoder-gguf", "umt5-xxl-encoder-Q8_0.gguf")
LLM = os.getenv("LLM", "qwen3.5:9b"); OLLAMA = "http://127.0.0.1:11434"
FPS, FRAMES = 32, 81                        # 장면 하나 = 5초. 초당 16장으로 만들고 32장으로 보간
LAYERS, HEADS, QUANT_INPUT = 40, 40, True
SIGMAS = tuple(5 * s / (1 + 4 * s) for s in (1, .75, .5, .25)) + (0.0,)   # 4단계 일정 (shift 5)


# ---------- 모델 내려받기: 파이썬 기본 기능만 써서, 라이브러리를 설치하는 동안에도 받을 수 있다 ----------
def installed(name):                        # start.sh가 뒤에서 하는 설치가 끝났는지. 직접 설치한 경우에는 늘 참
    d = os.getenv("SETUP_DIR"); return not d or (Path(d) / name).exists()


def pull(url, path, tell=lambda n: None):
    """끊겨도 받던 곳부터 이어받는다. 회선이 느리거나 노드가 다시 시작돼도 처음으로 돌아가지 않는다."""
    part = path.with_name(path.name + ".part"); path.parent.mkdir(parents=True, exist_ok=True)
    for k in range(200):
        if path.exists(): return path
        try:
            have = part.stat().st_size if part.exists() else 0
            r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={have}-", "User-Agent": "farm"} if have else {"User-Agent": "farm"}), timeout=30)
            if have and r.status != 206: have = 0
            size = r.headers["Content-Length"]; total = have + int(size) if size else None; last = 0
            with open(part, "ab" if have else "wb") as out:
                while data := r.read(2**20):
                    out.write(data); have += len(data)
                    if time.time() - last > 2: last = time.time(); tell(have)
            if total and have != total: raise OSError(f"{have}/{total}바이트에서 끊김")
            part.rename(path); return path
        except OSError as e:
            if getattr(e, "code", 0) == 416: part.unlink(missing_ok=True)              # 받아 둔 조각이 원본과 맞지 않음
            print("내려받기 재시도:", str(e)[:200], flush=True); time.sleep(min(20, 2 * (k + 1)))
    raise RuntimeError(f"내려받지 못했습니다: {url}")


def after_blender(limit=90):                 # 작은 Blender부터 회선을 다 쓰게 해서 3D 렌더를 먼저 열어 준다. 전체 시간은 그대로다
    t = time.time()
    while not installed("zstd") and time.time() - t < limit: time.sleep(1)


def grab(repo, f, tell=lambda n: None): return pull(f"https://huggingface.co/{repo}/resolve/main/{f}", CACHE / repo / f, tell)


def fetch(role, say, base=0, whole=0):
    """role: work(영상 모델) / direct(문장 인코더) / song(배경음악 모델). say(문자열, 받은 바이트, 전체 바이트)로 진행 상황을 알린다."""
    jobs = [(WAN, "vae/config.json", 0), (WAN, "vae/diffusion_pytorch_model.safetensors", .5), (*TAE, 0)] + [(*f, 8.4) for f in A14B]
    if role == "song":
        listing = json.loads(pull(f"https://huggingface.co/api/models/{MUSIC}?blobs=true", CACHE / "music.json").read_text())
        jobs = [(MUSIC, f["rfilename"], (f.get("size") or 0) / 1e9) for f in listing["siblings"] if f["rfilename"].endswith((".json", ".safetensors", ".txt", ".jinja", ".pt"))]
    if role == "direct":
        jobs = [(WAN, "text_encoder/config.json", 0)] + [(WAN, "tokenizer/" + f, 0) for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "spiece.model")] + [(*ENC, 6.0)]
    name = dict(work="영상 모델", direct="문장 인코더", song="배경음악 모델")[role]; total = sum(s for *_, s in jobs); done = 0
    tell = lambda n: say(f"{name} 받는 중 {min(done + n / 1e9, total):.1f}/{total:.1f}GB", base + min(done * 1e9 + n, total * 1e9), whole or total * 1e9)
    if role == "work" and not (CACHE / "rife.pkl").exists():
        data = pull(RIFE[0], CACHE / "rife.download").read_bytes()
        if hashlib.sha256(data).hexdigest() != RIFE[1]: (CACHE / "rife.download").unlink(); raise RuntimeError("보간 모델 파일이 원본과 다름")
        (CACHE / "rife.download").rename(CACHE / "rife.pkl")
    for repo, f, size in jobs: tell(0); grab(repo, f, tell); done += size


def has_song(): return (CACHE / MUSIC / "vae/diffusion_pytorch_model.safetensors").exists()      # 이름순으로 받으므로 마지막 파일이 있으면 다 받은 것


def local(repo, f): return str(CACHE / repo / f)


# ---------- 8비트 모델 읽기: 원본의 절반 크기로 들고 있다가 계산할 때만 푼다 ----------
def read_q8(path, want):
    """GGUF에서 텐서를 읽는다. want(이름, 크기)가 참이면 (int8, 배율) 그대로, 아니면 float32로 푼다."""
    import numpy as np, torch
    from gguf import GGMLQuantizationType as T, GGUFReader
    raw = {}
    for t in GGUFReader(path).tensors:
        dims = [int(d) for d in reversed(t.shape)]
        if t.tensor_type == T.Q8_0:                                      # 32개마다 배율(float16) 하나 + int8 32개
            b = np.asarray(t.data).reshape(*dims[:-1], -1, 34)
            s, q = torch.from_numpy(b[..., :2].copy().view(np.float16)), torch.from_numpy(b[..., 2:].view(np.int8).copy())
            raw[t.name] = (q, s) if want(t.name, dims) else (q * s.float()).reshape(dims)
        else: raw[t.name] = torch.from_numpy(np.array(t.data, copy=True)).float().reshape(dims)
    return raw


def q8(pair, bias=None, embedding=False):
    import torch
    class Q8(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.register_buffer("q", pair[0]); self.register_buffer("s", pair[1]); self.register_buffer("bias", bias)
            self.weight = torch.empty(0)                                 # 일부 코드가 weight.dtype을 들여다본다

        def forward(self, x):
            if embedding: return (self.q[x] * self.s[x].float()).flatten(-2)
            w = (self.q.to(self.s.dtype) * self.s).flatten(-2).to(x.dtype)
            return torch.nn.functional.linear(x, w, None if self.bias is None else self.bias.to(x.dtype))
    return Q8()


def put(model, path, module):
    parent, leaf = path.rsplit(".", 1); setattr(model.get_submodule(parent), leaf, module)


def load_encoder(dtype):
    """문장 인코더(UMT5-XXL): 영상 모델이 알아듣는 숫자로 문장을 바꾼다."""
    import re, torch
    from transformers import UMT5Config, UMT5EncoderModel
    raw = read_q8(local(*ENC), lambda n, d: len(d) == 2); names = dict(attn_q="0.SelfAttention.q", attn_k="0.SelfAttention.k", attn_v="0.SelfAttention.v", attn_o="0.SelfAttention.o",
        attn_rel_b="0.SelfAttention.relative_attention_bias", attn_norm="0.layer_norm", ffn_gate="1.DenseReluDense.wi_0", ffn_up="1.DenseReluDense.wi_1", ffn_down="1.DenseReluDense.wo", ffn_norm="1.layer_norm")
    with torch.device("meta"): m = UMT5EncoderModel(UMT5Config.from_pretrained(str(Path(local(WAN, "text_encoder/config.json")).parent)))
    m.encoder.embed_tokens = q8(raw.pop("token_embd.weight"), embedding=True); m.shared = m.encoder.embed_tokens
    sd = {"encoder.final_layer_norm.weight": raw.pop("enc.output_norm.weight")}
    for n, v in raw.items():
        i, k = re.fullmatch(r"enc\.blk\.(\d+)\.(\w+)\.weight", n).groups(); path = f"encoder.block.{i}.layer.{names[k]}"
        if isinstance(v, tuple): put(m, path, q8(v))
        else: sd[path + ".weight"] = v
    miss, extra = m.load_state_dict({k: v.to(dtype) for k, v in sd.items()}, strict=False, assign=True)
    left = [k for k in miss if not k.endswith((".q", ".s"))] + list(extra) + [k for k, p in m.named_parameters() if p.is_meta]
    if left: raise RuntimeError(f"문장 인코더 구조가 맞지 않음: {left[:4]}")
    return m.eval().requires_grad_(False)


def encode(tok, enc, prompt, device):
    i = tok(" ".join(prompt.split()), max_length=512, truncation=True, return_tensors="pt")
    return enc(input_ids=i["input_ids"].to(device), attention_mask=i["attention_mask"].to(device))[0][0].float().cpu()


# ---------- 영상 모델: Wan2.2 A14B (140억 파라미터 전문가 2개, 4비트) ----------
class Expert:
    """전문가 모델 하나. 8.4GB 파일을 메모리에 다 올리지 않고, 층(약 210MB)을 하나씩 GPU로 보내 계산하고 버린다.
    파일은 운영체제가 RAM에 캐시하므로 두 번째부터는 디스크를 읽지 않는다."""
    def __init__(self, path):
        import mmap, struct
        f = open(path, "rb"); n = struct.unpack("<Q", f.read(8))[0]; head = json.loads(f.read(n)); head.pop("__metadata__", None)
        self.data, self.layers, self.rest = memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))[8 + n:], [[] for _ in range(LAYERS)], []
        for name, t in head.items():
            if name.endswith("comfy_quant"): continue
            m = re.fullmatch(r"blocks\.(\d+)\.(.+)", name)
            (self.layers[int(m[1])] if m else self.rest).append((m[2] if m else name, t["dtype"], t["shape"], *t["data_offsets"]))

    def read(self, items, buf):             # 여러 텐서를 버퍼 하나에 모은다. GPU로 한 번에 보내기 위해서다
        at, plan = 0, []
        for name, dtype, shape, a, b in items:
            buf[at:at + b - a] = self.data[a:b]; plan.append((name, dtype, shape, at, b - a)); at += (b - a + 255) // 256 * 256
        return plan

    def size(self, items): return sum((b - a + 255) // 256 * 256 for *_, a, b in items)


def preload():
    """쉬는 동안 두 모델 파일을 한 번 읽어 RAM(페이지 캐시)에 올려 둔다. 디스크가 느린 노드에서 첫 장면이 몇 배 빨라진다."""
    for f in A14B:
        with open(local(*f), "rb", buffering=0) as h:
            buf = bytearray(2**24)
            while h.readinto(buf): pass


def unpack(raw, plan):
    import torch
    kind = {"U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32, "BF16": torch.bfloat16}
    return {name: raw[at:at + size].view(kind[dtype]).view(shape) for name, dtype, shape, at, size in plan}


def pieces(n, size=8192): return ((i, min(i + size, n)) for i in range(0, n, size))      # 긴 계산을 나눠 VRAM 최대치를 낮춘다


def linear(w, name, x):
    """4비트 행렬곱. RTX 50 시리즈는 이 형식을 하드웨어로 계산한다."""
    import comfy_kitchen as ck, torch
    s, ws = w[name + ".input_scale"], w[name + ".weight_scale_2"]; q, qs = ck.quantize_nvfp4(x.contiguous(), s, pad_16x=True)
    if x.is_cuda: return ck.scaled_mm_nvfp4(q, w[name + ".weight"], s, ws, qs, w[name + ".weight_scale"], bias=w[name + ".bias"], alpha=s * ws)[:len(x)]
    full = lambda a, k, b: ck.dequantize_nvfp4(a, k, b, torch.float32)                     # GPU가 없을 때의 검산용
    return torch.nn.functional.linear(full(q, s, qs)[:len(x)] if QUANT_INPUT else x.float(), full(w[name + ".weight"], ws, w[name + ".weight_scale"]), w[name + ".bias"].float()).to(x.dtype)


def shifted(x, shift, scale):               # 층 정규화 + 시간 단계에 따른 이동과 배율
    import torch
    y = torch.empty_like(x)
    for a, b in pieces(len(x)): y[a:b] = torch.nn.functional.layer_norm(x[a:b].float(), (x.shape[1],), eps=1e-6) * (1 + scale) + shift
    return y


def rms(x, w):
    for a, b in pieces(len(x)): p = x[a:b].float(); x[a:b] = p * p.square().mean(-1, keepdim=True).add(1e-6).rsqrt() * w
    return x


def rotate(x, f):                           # 위치 정보(시간, 세로, 가로)를 회전으로 섞는다
    import torch
    for a, b in pieces(len(x)): x[a:b] = torch.view_as_real(torch.view_as_complex(x[a:b].float().view(b - a, HEADS, -1, 2)) * f[a:b, None]).flatten(1)
    return x


def positions(t, h, w, device):
    import torch
    axis = lambda n, d: torch.polar(torch.ones(1), torch.outer(torch.arange(n).double(), 1e4 ** (-torch.arange(0, d, 2).double() / d)).float())
    a, b, c = axis(t, 44), axis(h, 42), axis(w, 42)
    return torch.cat([a[:, None, None].expand(t, h, w, -1), b[None, :, None].expand(t, h, w, -1), c[None, None].expand(t, h, w, -1)], -1).reshape(t * h * w, -1).to(device)


def layer(w, x, e, text, f, keep):
    """트랜스포머 한 층. keep: 픽셀 묶음끼리 볼 때 남길 비율(증류 때와 같은 10%). 전부 보는 계산보다 훨씬 빠르다."""
    import comfy_kitchen as ck, torch
    sdpa, n = torch.nn.functional.scaled_dot_product_attention, len(x); e = (w["modulation"].float()[0] + e).unbind(0)
    h = shifted(x, e[0], e[1]); split = lambda y: y.view(1, -1, HEADS, y.shape[1] // HEADS)
    q = split(rotate(rms(linear(w, "self_attn.q", h), w["self_attn.norm_q.weight"].float()), f))
    k = split(rotate(rms(linear(w, "self_attn.k", h), w["self_attn.norm_k.weight"].float()), f)); v = split(linear(w, "self_attn.v", h)); del h
    for a, b in pieces(HEADS, 10):          # 헤드를 나눠 계산하고 결과는 다 쓴 q 자리에 덮어쓴다
        z = [y[:, :, a:b] for y in (q, k, v)]; q[:, :, a:b] = ck.sol_attn(*z, topk_ratio=keep, tail=False) if keep < 1 else sdpa(*(y.transpose(1, 2) for y in z)).transpose(1, 2)
    del k, v, z; y = linear(w, "self_attn.o", q.view(n, -1)); del q; x.addcmul_(y, e[2].to(x.dtype)); del y
    h = torch.empty_like(x)
    for a, b in pieces(n): h[a:b] = torch.nn.functional.layer_norm(x[a:b].float(), (x.shape[1],), w["norm3.weight"].float(), w["norm3.bias"].float(), 1e-6)
    q = split(rms(linear(w, "cross_attn.q", h), w["cross_attn.norm_q.weight"].float())); del h
    k = split(rms(linear(w, "cross_attn.k", text), w["cross_attn.norm_k.weight"].float())); v = split(linear(w, "cross_attn.v", text))
    y = sdpa(*(z.transpose(1, 2) for z in (q, k, v))).transpose(1, 2).reshape(n, -1); del q, k, v; y = linear(w, "cross_attn.o", y); x += y; del y
    h = shifted(x, e[3], e[4])
    for a, b in pieces(n, 16384): x[a:b].addcmul_(linear(w, "ffn.2", torch.nn.functional.gelu(linear(w, "ffn.0", h[a:b]), approximate="tanh")), e[5].to(x.dtype))
    return x


def predict(m, x, t, text, f, bufs, pool, tick, keep=.1, layers=None, stay=0, home=None):
    """노이즈가 섞인 영상 x를 보고 어느 쪽으로 고쳐야 하는지 예측한다. x: (16, 시간, 세로, 가로)"""
    import torch
    F, dt, dev = torch.nn.functional, torch.bfloat16, x.device; layers = layers or LAYERS
    raw = torch.empty(m.size(m.rest), dtype=torch.uint8); plan = m.read(m.rest, raw.numpy()); w = unpack(raw.to(dev), plan); g = lambda k: w[k].float()
    lin = lambda k, y: F.linear(y, g(k + ".weight"), g(k + ".bias")); half = torch.arange(128, dtype=torch.float64)
    a = (t * 1e4 ** (-half / 128)).float().to(dev); time_ = lin("time_embedding.2", F.silu(lin("time_embedding.0", torch.cat([a.cos(), a.sin()])[None])))
    e = lin("time_projection.1", F.silu(time_)).view(6, -1); pad = F.pad(text.to(dev).float(), (0, 0, 0, 512 - len(text)))
    text = lin("text_embedding.2", F.gelu(lin("text_embedding.0", pad), approximate="tanh")).to(dt)
    y = F.conv3d(x[None].float(), g("patch_embedding.weight"), g("patch_embedding.bias"), stride=(1, 2, 2))[0]; _, T, H, W = y.shape; y = y.flatten(1).T.to(dt).contiguous()
    head = {k: v.clone() for k, v in w.items() if k.startswith("head.")}; del w, raw
    home = {} if home is None else home                                    # 처음 stay개 층은 GPU에 남겨 다음 단계에 다시 쓴다
    load = lambda i: None if i in home else m.read(m.layers[i], bufs[i % 2].numpy()); nxt = pool.submit(load, 0)      # 계산하는 동안 다음 층을 미리 읽는다
    for i in range(layers):
        plan = nxt.result(); w = home[i] if i in home else unpack(bufs[i % 2].to(dev, copy=True), plan)
        if i < stay: home[i] = w
        if i + 1 < layers: nxt = pool.submit(load, i + 1)
        y = layer(w, y, e, text, f, keep); del w; tick()
    s = (head["head.modulation"].float()[0] + time_).unbind(0); y = shifted(y, s[0], s[1])
    y = F.linear(y.float(), head["head.head.weight"].float(), head["head.head.bias"].float())
    return y.view(T, H, W, 2, 2, 16).permute(5, 0, 1, 3, 2, 4).reshape(16, T, H * 2, W * 2)


def sample(experts, text, w, h, frames, seed, device, tick=lambda: None, keep=.1):
    """4단계: 앞 두 단계는 구도와 움직임 담당(high), 뒤 두 단계는 세부 묘사 담당(low) 전문가가 맡는다."""
    import torch
    from concurrent.futures import ThreadPoolExecutor
    x = torch.randn((16, (frames - 1) // 4 + 1, h // 8, w // 8), generator=torch.Generator("cpu").manual_seed(seed)).to(device); f = positions(x.shape[1], h // 16, w // 16, device)
    size = max(m.size(l) for m in experts for l in m.layers); bufs = [torch.empty(size, dtype=torch.uint8, pin_memory=device == "cuda") for _ in range(2)]
    room = min(torch.cuda.mem_get_info()[0], .95 * torch.cuda.mem_get_info()[1]) if device == "cuda" else 0
    stay = max(0, min(LAYERS, int((room - 4.6 * 2**30 * len(f) / 75600 - .6 * 2**30) / size)))      # 계산 공간(720p에서 약 4.1GB)을 뺀 나머지에 들어가는 층 수
    with ThreadPoolExecutor(1) as pool:
        for i, (s, nxt) in enumerate(zip(SIGMAS, SIGMAS[1:])):
            if i % 2 == 0: home = {}                                       # 전문가가 바뀌면 비운다
            x = x + (nxt - s) * predict(experts[i // 2], x, s * 1000, text, f, bufs, pool, tick, keep, None, stay, home)
    return x


# ---------- 디코더: 압축된 결과를 화면으로 푼다 ----------
def load_vae(dtype):
    from diffusers import AutoencoderKLWan
    vae = AutoencoderKLWan.from_pretrained(str(Path(local(WAN, "vae/config.json")).parent), torch_dtype=dtype)
    return vae.eval().requires_grad_(False)


def spread(vae, x):                         # 영상 모델의 값 범위를 디코더의 값 범위로 되돌린다
    import torch
    mean, std = (torch.tensor(v).view(-1, 1, 1, 1).to(x) for v in (vae.config.latents_mean, vae.config.latents_std))
    return (x * std + mean)[None]


def decode(vae, x):
    h, w = (416, 480) if x.shape[2] < x.shape[3] else (480, 416)           # 8GB에 맞춘 조각 크기. 48픽셀씩 겹쳐 이음새를 없앤다
    vae.enable_tiling(tile_sample_min_height=h, tile_sample_min_width=w, tile_sample_stride_height=h - 48, tile_sample_stride_width=w - 48)
    y = vae.decode(spread(vae, x).to(vae.dtype), return_dict=False)[0][0]
    return ((y.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 3, 0).cpu().numpy()


def load_tiny():
    """가벼운 디코더(LightTAE, 구조는 madebyollin/taehv, MIT): 공식 VAE를 닮도록 학습한 45MB 모델이라 몇 초면 끝난다."""
    import torch
    from safetensors.torch import load_file
    from torch import nn
    C = lambda a, b, bias=True: nn.Conv2d(a, b, 3, padding=1, bias=bias)

    class Mem(nn.Module):                                                # 바로 앞 시점의 특징을 함께 본다
        def __init__(self, n): super().__init__(); self.conv = nn.Sequential(C(2 * n, n), nn.ReLU(), C(n, n), nn.ReLU(), C(n, n))
        def forward(self, x, past): return torch.relu(self.conv(torch.cat([x, past], 1)) + x)

    class Grow(nn.Module):                                               # 시간 방향으로 프레임을 늘린다
        def __init__(self, n, k): super().__init__(); self.conv = nn.Conv2d(n, n * k, 1, bias=False)
        def forward(self, x): return self.conv(x).reshape(-1, *x.shape[1:])

    f, layers = [256, 128, 64, 64], [nn.Identity(), C(16, 256), nn.ReLU()]
    for i, k in enumerate((1, 2, 2)): layers += [Mem(f[i]), Mem(f[i]), Mem(f[i]), nn.Upsample(scale_factor=2), Grow(f[i], k), C(f[i], f[i + 1], False)]
    net = nn.Sequential(*layers, nn.ReLU(), C(64, 3))
    net.load_state_dict({k[8:]: v for k, v in load_file(local(*TAE)).items() if k.startswith("decoder.")})
    return net.eval().requires_grad_(False)


def decode_tiny(net, x):
    import torch
    x = torch.tanh(x[0].permute(1, 0, 2, 3).to(net[1].weight.dtype) / 3) * 3; past, out = {}, []
    for t in range(len(x)):                                              # 한 시점씩 풀어 메모리를 아낀다
        y = x[t:t + 1]
        for i, layer in enumerate(net):
            if type(layer).__name__ != "Mem": y = layer(y); continue
            prev = past.get(i, torch.zeros_like(y[:1])); past[i] = y[-1:]; y = layer(y, torch.cat([prev, y[:-1]]))
        out.append((y.float().clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu())
    return torch.cat(out)[3:].numpy()


# ---------- 부드럽게: 프레임 사이를 채워 초당 16장을 32장으로 ----------
def load_rife():
    """RIFE 4.26 heavy (MIT, hzwer/Practical-RIFE). 두 프레임의 움직임을 추정해 가운데 프레임을 그린다."""
    import torch
    from torch import nn
    F = nn.functional; act = lambda: nn.LeakyReLU(.2, True); conv = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, 2, 1), act()); size = lambda x, k: F.interpolate(x, scale_factor=k, mode="bilinear")

    class Res(nn.Module):
        def __init__(self, c): super().__init__(); self.conv = nn.Conv2d(c, c, 3, 1, 1); self.beta = nn.Parameter(torch.ones(1, c, 1, 1))
        def forward(self, x): return F.leaky_relu(self.conv(x) * self.beta + x, .2)

    class Block(nn.Module):
        def __init__(self, n, c):
            super().__init__(); self.conv0 = nn.Sequential(conv(n, c // 2), conv(c // 2, c)); self.convblock = nn.Sequential(*[Res(c) for _ in range(8)])
            self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, 52, 4, 2, 1), nn.PixelShuffle(2))
        def forward(self, x, flow, k):
            x = size(x, 1 / k); x = x if flow is None else torch.cat([x, size(flow, 1 / k) / k], 1)
            y = size(self.lastconv(self.convblock(self.conv0(x))), k); return y[:, :4] * k, y[:, 4:5], y[:, 5:]

    class Rife(nn.Module):
        def __init__(self):
            super().__init__(); self.encode = nn.ModuleDict(dict(cnn0=nn.Conv2d(3, 16, 3, 2, 1), cnn1=nn.Conv2d(16, 16, 3, 1, 1), cnn2=nn.Conv2d(16, 16, 3, 1, 1), cnn3=nn.ConvTranspose2d(16, 16, 4, 2, 1)))
            for i, c in enumerate((192, 128, 96, 64, 32)): setattr(self, f"block{i}", Block(52 if i else 39, c))
        def feat(self, x):
            for k in ("cnn0", "cnn1", "cnn2"): x = F.leaky_relu(self.encode[k](x), .2)
            return self.encode["cnn3"](x)
        def forward(self, a, b, fa, fb):
            h, w = a.shape[2:]; grid = torch.stack(torch.meshgrid(torch.linspace(-1, 1, w, device=a.device), torch.linspace(-1, 1, h, device=a.device), indexing="xy"))[None]; unit = torch.tensor([(w - 1) / 2, (h - 1) / 2], device=a.device).view(1, 2, 1, 1)
            warp = lambda x, d: F.grid_sample(x.float(), (grid + d.float() / unit).permute(0, 2, 3, 1), padding_mode="border", align_corners=True).to(x.dtype)
            half = torch.full_like(a[:, :1], .5); flow, mask, more = self.block0(torch.cat([a, b, fa, fb, half], 1), None, 16)
            for i, k in enumerate((8, 4, 2, 1), 1):
                x = torch.cat([warp(a, flow[:, :2]), warp(b, flow[:, 2:]), warp(fa, flow[:, :2]), warp(fb, flow[:, 2:]), half, mask, more], 1)
                d, mask, more = getattr(self, f"block{i}")(x, flow, k); flow = flow + d
            m = torch.sigmoid(mask); return warp(a, flow[:, :2]) * m + warp(b, flow[:, 2:]) * (1 - m)

    net = Rife(); net.load_state_dict({k.removeprefix("module."): v for k, v in torch.load(CACHE / "rife.pkl", map_location="cpu", weights_only=True).items() if k.removeprefix("module.") in net.state_dict()})
    return net.eval().requires_grad_(False)


def smooth(net, y, device, dtype):
    import numpy as np, torch
    n, h, w, _ = y.shape; out = np.empty((n * 2 - 1, h, w, 3), np.uint8); out[::2] = y; last = None
    for i in range(n):
        x = torch.nn.functional.pad(torch.from_numpy(y[i]).to(device).permute(2, 0, 1)[None].to(dtype) / 255, (0, -w % 64, 0, -h % 64), "replicate"); now = (x, net.feat(x))
        if last: out[i * 2 - 1] = (net(last[0], now[0], last[1], now[1])[0, :, :h, :w].float().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
        last = now
    return out


def write_mp4(path, video, crf=14):
    import imageio_ffmpeg
    n, h, w, _ = video.shape
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-movflags", "+faststart", path], input=video.tobytes(), check=True)


def stream(m, blocks, device):
    """GPU에 자리가 있는 만큼은 층을 올려 두고, 나머지만 하나씩 올렸다 버린다. 원본은 파일에 연결된 채라 RAM에 복사본이 생기지 않는다."""
    import torch
    inside = {id(t) for t in [*blocks.parameters(), *blocks.buffers()]}
    for t in [*m.parameters(), *m.buffers()]:
        if id(t) not in inside: t.data = t.data.to(device)
    for b in blocks:
        home = [(t, t.data) for t in [*b.parameters(), *b.buffers()]]
        def load(*_, home=home):
            for t, d in home:
                if t.device.type == "cpu": t.data = d.to(device)
        def drop(*_, home=home):
            if torch.cuda.mem_get_info()[0] > 1.6 * 2**30: return        # 여유가 있으면 그대로 둔다
            for t, d in home: t.data = d
        b.register_forward_pre_hook(load); b.register_forward_hook(drop)


def compose(prompt, seconds):
    """배경음악(ACE-Step 1.5 XL): 층을 나눠 GPU에 올려 8GB 안에서 만든다. WAV 바이트를 돌려준다."""
    import io, torch, wave
    from diffusers import AceStepPipeline
    gpu = torch.device("cuda"); p = AceStepPipeline.from_pretrained(str(CACHE / MUSIC), torch_dtype=torch.bfloat16)
    p.transformer.requires_grad_(False); stream(p.transformer, p.transformer.layers, gpu)
    for k in ("condition_encoder", "text_encoder", "vae"): getattr(p, k).to(gpu)
    type(p)._execution_device = property(lambda _: gpu)                    # 층이 CPU에 있어도 계산은 GPU에서
    y = p(prompt=prompt, lyrics="[Instrumental]", audio_duration=max(15., seconds + 8), num_inference_steps=8, guidance_scale=1.0).audios[0].float().cpu()
    y = (y / y.abs().max().clamp(min=1e-4) * .8 * 32767).short(); b = io.BytesIO()
    with wave.open(b, "wb") as f: f.setnchannels(len(y)); f.setsampwidth(2); f.setframerate(p.sample_rate); f.writeframes(y.T.contiguous().numpy().tobytes())
    return b.getvalue()


def clipper(conn):
    """장면 영상을 만드는 프로세스. GPU에는 지금 계산하는 모델만 올려 8GB 안에서 끝낸다."""
    import io, numpy as np, torch
    from PIL import Image
    dt = torch.bfloat16; free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(max(.5, (free - 250 * 2**20) / total))      # VRAM을 넘겨 느린 공유 메모리로 새지 않게 막는다
    experts, vae, tiny, rife = [Expert(local(*f)) for f in A14B], load_vae(dt), load_tiny().to(dt), load_rife().half(); conn.send({})
    while True:
        t = conn.recv(); t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                if t["kind"] == "music":
                    wav = compose(t["prompt"], t["seconds"]); gc.collect(); torch.cuda.empty_cache()
                    print(f"배경음악 완성: {time.perf_counter() - t0:.1f}초, 최대 VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f}GB: {t['prompt']}", file=sys.stderr, flush=True)
                    conn.send(("ok", time.perf_counter() - t0, wav)); continue
                text = torch.from_numpy(np.load(io.BytesIO(t["embed"]))); step = [0]; torch.cuda.reset_peak_memory_stats()
                def tick(): step[0] += 1; conn.send(("p", step[0] / (LAYERS * 4) * .8))
                x = sample(experts, text, t["w"], t["h"], t["n"], t["seed"], "cuda", tick); torch.cuda.synchronize(); t1 = time.perf_counter()
                torch.cuda.empty_cache(); net = tiny if t["fast"] else vae; net.to("cuda")
                y = decode_tiny(tiny, spread(vae, x)) if t["fast"] else decode(vae, x); net.to("cpu"); del x; torch.cuda.empty_cache(); t2 = time.perf_counter()
                conn.send(("p", .93)); y = smooth(rife.to("cuda"), y, "cuda", torch.half); rife.to("cpu"); torch.cuda.empty_cache()
            t3 = time.perf_counter(); write_mp4(t["path"], y)
            im = Image.fromarray(y[len(y) // 2]); im.thumbnail((480, 480)); b = io.BytesIO(); im.save(b, "JPEG", quality=85); thumb = b.getvalue()
            print(f"장면 완성: 생성 {t1 - t0:.1f}초, 디코딩 {t2 - t1:.1f}초, 보간 {t3 - t2:.1f}초, 최대 VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f}GB", file=sys.stderr, flush=True)
            conn.send(("ok", time.perf_counter() - t0, len(thumb).to_bytes(4, "big") + thumb + Path(t["path"]).read_bytes()))
        except Exception as e:
            for m in (vae, tiny, rife): m.to("cpu")
            gc.collect(); torch.cuda.empty_cache(); conn.send(("err", f"{type(e).__name__}: {str(e)[:200]}"))


# ---------- 장면 구성: 요청을 읽고 콘티를 짠다 (조정자 전용) ----------
RULES = """You are a film director writing a storyboard for a text-to-video model. The model has no memory: it sees each shot description alone, understands only English, renders one continuous 5-second shot, and cannot draw readable text.
Turn the user's request (Korean or English) into exactly {n} shots that play in order as one video.
- Follow the request faithfully. Keep every subject, action, place, time, mood and style the user asked for, and do not add a different story. Never invent people, animals or objects as subjects that the user did not mention: if the request is about a place, thing or landscape, then that itself is the subject.
- subject: one English sentence describing the main subject's fixed look (species or age and build, hair or fur color, ears, clothing, collar or accessories with exact colors). Empty if there is no recurring character.
- Say exactly how many main subjects are in every shot, and never let them multiply: for one kitten write "a single orange kitten, the only animal in the frame". Never write a reflection or mirror image of the subject: when it looks at a window, water or a mirror, show it from behind and describe what is behind the glass.
- style: one short English phrase for the look shared by all shots (medium, lighting, color). Default to realistic cinematic footage unless the user asks for another style.
- shots[].prompt: 50-90 English words for ONE shot with ONE clear action: what the subject visibly does, setting, camera framing and movement. Call the subject by the same words in every shot and never contradict its look; never write "the same" or "again". No dialogue, captions, logos or cuts.
- shots[].caption: what happens in this shot, one short sentence in {lang}.
- music: one English sentence describing an instrumental soundtrack that fits the video: genre, main instruments, mood, tempo. No vocals, no artist or song names.
- title: a short title in {lang}.
- refused: true only if the request is sexual, sexualizes or endangers minors, depicts a real named person, shows graphic gore, or promotes hatred, self-harm or crime. Then put a one-sentence reason in {lang} in reason and leave shots empty. Otherwise false with an empty reason."""


def post(path, body, timeout=600):
    r = urllib.request.Request(OLLAMA + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(r, timeout=timeout)


RUNNER, WEIGHTS, ENCODER = 1.76e9, 5.6e9, 6.0e9                          # 조정자가 받을 것: 언어 모델 실행기, 언어 모델, 문장 인코더


def start_llm(say):
    whole = RUNNER + WEIGHTS + ENCODER
    if not shutil.which("ollama"):
        f = pull("https://ollama.com/download/ollama-linux-amd64.tar.zst", CACHE / "ollama.tar.zst", lambda n: say(f"언어 모델 실행기 받는 중 {n / 1e9:.1f}/{RUNNER / 1e9:.1f}GB", n, whole))
        while not installed("zstd"): time.sleep(1)
        say("언어 모델 실행기 푸는 중")
        subprocess.run([sys.executable, "-c", "import sys, tarfile, zstandard as z; tarfile.open(fileobj=z.ZstdDecompressor().stream_reader(open(sys.argv[1], 'rb')), mode='r|').extractall('/usr/local', filter='tar')", str(f)], check=True); f.unlink()
    subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        try: urllib.request.urlopen(OLLAMA, timeout=2); break
        except OSError: time.sleep(1)
    for k in range(5):
        try:
            for line in post("/api/pull", {"model": LLM}, 3600):
                d = json.loads(line)
                if d.get("error"): raise RuntimeError(d["error"])
                if d.get("total", 0) > 1e8: say(f"언어 모델 받는 중 {d.get('completed', 0) / 1e9:.1f}/{d['total'] / 1e9:.1f}GB", RUNNER + d.get("completed", 0), whole)
            return
        except (OSError, RuntimeError) as e:
            if k == 4: raise
            print("언어 모델 재시도:", e, flush=True); time.sleep(5)


def storyboard(text, n):
    lang = "Korean" if any("가" <= c <= "힣" for c in text) else "English"; s = {"type": "string"}
    schema = {"type": "object", "required": ["refused", "reason", "title", "subject", "style", "music", "shots"], "properties": {
        "refused": {"type": "boolean"}, "reason": s, "title": s, "subject": s, "style": s, "music": s,
        "shots": {"type": "array", "maxItems": n, "items": {"type": "object", "required": ["caption", "prompt"], "properties": {"caption": s, "prompt": s}}}}}
    for k in range(3):
        body = dict(model=LLM, stream=False, think=False, format=schema, keep_alive=-1, options=dict(temperature=.4, num_ctx=8192, num_predict=3000, seed=k),
                    messages=[{"role": "system", "content": RULES.format(n=n, lang=lang)}, {"role": "user", "content": text}])
        got = json.load(post("/api/chat", body)); print(f"언어 모델 {k + 1}번째 답: {got.get('eval_count', 0)}토큰, 초당 {got.get('eval_count', 0) / max(1, got.get('eval_duration', 1)) * 1e9:.0f}토큰", flush=True)
        try: d = json.loads(got["message"]["content"])
        except ValueError: continue                         # 드물게 JSON이 중간에 끊기면 다시
        if d["refused"]: raise PermissionError(d["reason"] or "만들 수 없는 내용입니다")
        if len(d["shots"]) == n:
            for x in d["shots"]: x["prompt"] = re.sub(r"\b([Tt])he same ", r"\1he ", x["prompt"])       # 영상 모델은 앞 장면을 모른다
            for x in d["shots"]: x["prompt"] = " ".join(p.strip().rstrip(".") + "." for p in (d["subject"], x["prompt"], d["style"]) if p.strip())   # 생김새 문장을 모든 장면에 똑같이 넣어 인물이 바뀌지 않게
            return d
    raise RuntimeError("장면을 구성하지 못했습니다. 요청을 조금 더 구체적으로 적어 주세요")


def wait_gpu(limit=1500, seconds=40):
    """3D 렌더나 다른 모델이 GPU에서 내려올 때까지 기다린다. 겹치면 언어 모델이 CPU로 밀려 몇 배 느려진다."""
    for _ in range(seconds):
        try: used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.split()[0])
        except (OSError, ValueError, IndexError, subprocess.SubprocessError): return
        if used < limit: return
        time.sleep(1)


def director(conn):
    """받는 말: (요청, 장면 수). 돌려주는 말: ('say', 상태) / ('ready',) / ('plan', 콘티, 인코딩 목록) / ('err', 이유)"""
    import io
    os.setsid()                             # 언어 모델 서버와 한 묶음으로 두어 함께 끌 수 있게 한다
    say = lambda s, have=None, whole=None: conn.send(("say", s, have, whole))
    try:
        after_blender(); start_llm(say); fetch("direct", say, RUNNER + WEIGHTS, RUNNER + WEIGHTS + ENCODER); say("AI 라이브러리 설치 마무리 중")
        while not installed("ai"): time.sleep(1)
        import numpy as np, torch
        from transformers import T5TokenizerFast
        tok = T5TokenizerFast.from_pretrained(str(Path(local(WAN, "tokenizer/tokenizer.json")).parent))
        conn.send(("ready",))
    except Exception as e: conn.send(("err", f"AI 준비 실패: {type(e).__name__}: {str(e)[:200]}")); raise
    enc = None

    def warm():                             # 쉬는 동안 미리 올려 두면 다음 요청을 1분쯤 빨리 처리한다
        nonlocal enc
        if enc is None: wait_gpu(); post("/api/generate", dict(model=LLM, keep_alive=-1, options=dict(num_ctx=8192))).read(); enc = load_encoder(torch.bfloat16)

    def cool():                             # GPU와 RAM을 렌더와 영상 생성에 돌려준다
        nonlocal enc
        enc = None; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_initialized() else None
        try: post("/api/generate", dict(model=LLM, keep_alive=0)).read()
        except OSError: pass
        wait_gpu()

    while True:
        ask = conn.recv()
        if ask in ("warm", "cool"):
            try: (warm if ask == "warm" else cool)()
            except Exception as e: print("준비 상태 전환 실패:", repr(e)[:200], flush=True); cool(); ask = "cool"
            conn.send((ask,)); continue
        text, n = ask
        try:
            t0 = time.time(); warm(); tw = time.time(); d = storyboard(text, n); t1 = time.time(); out = []
            post("/api/generate", dict(model=LLM, keep_alive=0)).read(); wait_gpu()
            gpu = "cuda" if torch.cuda.is_available() else "cpu"
            with torch.inference_mode():
                enc.to(gpu)
                for x in d["shots"]: b = io.BytesIO(); np.save(b, encode(tok, enc, x["prompt"], gpu).numpy().astype(np.float16)); out.append(b.getvalue())
            t2 = time.time(); cool(); print(f"모델 올리기 {tw - t0:.1f}초, 장면 구성 {t1 - tw:.1f}초, 인코딩 {t2 - t1:.1f}초", flush=True); conn.send(("plan", d, out))
        except Exception as e:
            print("장면 구성 실패:", repr(e)[:300], flush=True); cool(); conn.send(("err", str(e)[:300] if isinstance(e, (PermissionError, RuntimeError)) else f"장면 구성 오류: {type(e).__name__}"))
