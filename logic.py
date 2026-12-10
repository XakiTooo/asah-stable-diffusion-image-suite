import gc
import os
import threading
import time
from pathlib import Path

os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "30"

for _candidate_cache in (
    Path.cwd() / "cache" / "huggingface",
    Path.cwd().parent / "cache" / "huggingface",
):
    if _candidate_cache.exists():
        os.environ.setdefault("HF_HOME", str(_candidate_cache))
        break

import numpy as np
import requests
import torch
from diffusers import (
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    PNDMScheduler,
    StableDiffusionImg2ImgPipeline,
    StableDiffusionInpaintPipeline,
    StableDiffusionPipeline,
)
from PIL import Image, ImageDraw, ImageFilter

# Konfigurasi model dan parameter disinkronkan langsung dengan notebook Pipeline terbaru.
BASE_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
INPAINT_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-inpainting"
SEGMENTATION_MODEL_ID = "CIDAS/clipseg-rd64-refined"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32

DEFAULT_PROMPT = (
    "an astronaut with full white spacesuit, standing on a flat moon plain, "
    "with earth in the background, minimal detail, 2D digital illustration"
)
DEFAULT_NEGATIVE_PROMPT = (
    "photorealistic, realistic, photograph, 3d render, messy, blurry, "
    "low quality, bad art, ugly, sketch, grainy, unfinished, "
    "chromatic aberration"
)

SIMPLE_SEED = 222
SIMPLE_STEPS = 50
SIMPLE_CFG = 7.5

ADVANCED_STEPS = 120
ADVANCED_CFG = 10.0

DEFAULT_INPAINT_PROMPT = (
    "a broken satellite lying on the lunar ground, "
    "rectangular silver metal body, "
    "two attached blue grid solar panels, "
    "one solar panel snapped and bent, "
    "damaged antenna and loose wires, "
    "wrecked spacecraft resting on its side, "
    "sunlit digital illustration"
)
SATELLITE_NEGATIVE = (
    "blurry, low quality, spherical body, capsule, helmet, "
    "rocket, flying spacecraft, intact satellite, "
    "person, astronaut, planet, globe, "
    "logo, emblem, text, watermark, frame, "
    "table, chair, tripod"
)

SEGMENTATION_TEXT = "satellite solar panels"
AUTO_INPAINT_PROMPT = (
    "2D comic wrecked broken orbital satellite, damaged white metallic box housing "
    "with orange sensor, loose wires, snapped asymmetrical blue grid solar panel wings"
)

OUTPAINT_DIRECTION = "right"
OUTPAINT_EXPAND = 256
OUTPAINT_OVERLAP = 24

FLAG_PROMPT = (
    "one American flag hanging from one single slender vertical "
    "silver flagpole planted in lunar soil, "
    "red and white striped fabric with a blue canton, "
    "fabric attached along its left edge to the pole, "
    "fabric waving gently to the right, "
    "black starry sky and brown lunar ground, digital illustration"
)
FLAG_NEGATIVE = (
    "two poles, multiple poles, second pole, "
    "horizontal metal bar, overhead beam, rectangular frame, "
    "gate, fence, scaffold, support structure, "
    "multiple flags, detached flag, "
    "satellite, solar panel, spacecraft, person, astronaut, "
    "planet, sunburst, lens flare, text, watermark, logo"
)

DEFAULT_OUTPAINT_PROMPT = (
    "continuous empty brown lunar plain beneath black starry sky, "
    "natural continuation of the existing landscape, "
    "matching horizon and lighting, digital illustration"
)
ZOOM_EXPAND = 64
ZOOM_OVERLAP = 12
ZOOM_NEGATIVE = (
    "blurry, low quality, text, watermark, frame, border, "
    "additional astronaut, person, satellite, solar panel, machinery, "
    "flag, flagpole, building, tree, grass, water, "
    "planet, Earth, moon in sky, sun, sunburst, starburst, lens flare"
)
ZOOM_STEPS = [
    {
        "direction": "left",
        "prompt": (
            "continuous empty brown lunar plain beneath black starry sky, "
            "natural continuation of the existing landscape, "
            "matching horizon and lighting, digital illustration"
        ),
        "seed": 21,
        "cfg": 5.0,
    },
    {
        "direction": "right",
        "prompt": (
            "continuous empty brown lunar plain beneath black starry sky, "
            "natural continuation of the existing landscape, "
            "matching horizon and lighting, digital illustration"
        ),
        "seed": 33,
        "cfg": 5.0,
    },
    {
        "direction": "up",
        "prompt": (
            "deep black outer space with small distant white stars, "
            "continuous dark starry sky, digital illustration"
        ),
        "seed": 9,
        "cfg": 5.0,
    },
    {
        "direction": "down",
        "prompt": (
            "empty brown lunar soil with subtle small rocks and texture, "
            "continuous lunar ground, matching lighting and perspective, "
            "digital illustration"
        ),
        "seed": 19,
        "cfg": 5.2,
    },
]

REFINER_PROMPT = (
    "2D comic illustration of a futuristic white lunar research dome "
    "base on a smooth warm brown moon plain, blue Earth in black "
    "starry sky, clean lines, digital art"
)
REFINER_SEED = 101
REFINER_STAGE1_STEPS = 25
REFINER_STEPS = 45
REFINER_CFG = 6.5
REFINER_STRENGTH = 0.22

_LOCK = threading.RLock()
_PIPES = {}
_ACTIVE = None
_BASE_SCHEDULER_CONFIG = None
_BASE_SCHEDULER_CLASS = None
_SEG_PROCESSOR = None
_SEG_MODEL = None


def load_pretrained_with_retry(
    model_class,
    model_id,
    attempts=4,
    **kwargs,
):
    """Ulangi unduhan yang terputus tanpa menghapus cache Hugging Face."""
    for attempt in range(1, attempts + 1):
        try:
            return model_class.from_pretrained(
                model_id,
                **kwargs,
            )
        except requests.exceptions.RequestException as error:
            response = getattr(error, "response", None)
            status = getattr(response, "status_code", None)
            if status is not None and 400 <= status < 500 and status != 429:
                raise
            if attempt == attempts:
                raise RuntimeError(
                    f"Unduhan {model_id} gagal setelah {attempts} percobaan."
                ) from error
            delay = min(5 * attempt, 20)
            time.sleep(delay)


def _release_pipeline(kind):
    global _ACTIVE

    model = _PIPES.pop(kind, None)
    if model is not None:
        del model
    if _ACTIVE == kind:
        _ACTIVE = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _ensure_base_loaded():
    global _BASE_SCHEDULER_CONFIG, _BASE_SCHEDULER_CLASS

    if "base" not in _PIPES:
        base = load_pretrained_with_retry(
            StableDiffusionPipeline,
            BASE_MODEL_ID,
            torch_dtype=DTYPE,
            low_cpu_mem_usage=True,
        )
        if hasattr(base, "enable_attention_slicing"):
            base.enable_attention_slicing("max")
        if hasattr(base, "enable_vae_slicing"):
            base.enable_vae_slicing()
        elif hasattr(getattr(base, "vae", None), "enable_slicing"):
            base.vae.enable_slicing()

        _BASE_SCHEDULER_CLASS = type(base.scheduler)
        _BASE_SCHEDULER_CONFIG = dict(base.scheduler.config)
        base._initial_scheduler_config = dict(base.scheduler.config)
        _PIPES["base"] = base


def activate(kind):
    """Aktifkan satu pipeline utama pada satu waktu mengikuti manajemen memori Pipeline."""
    global _ACTIVE

    with _LOCK:
        if kind == "inpaint":
            _release_pipeline("refiner")
            _release_pipeline("base")
        elif kind in ("base", "refiner"):
            _release_pipeline("inpaint")
            _ensure_base_loaded()
        else:
            raise ValueError(f"Unknown pipeline: {kind}")

        if kind not in _PIPES:
            if kind == "inpaint":
                _PIPES[kind] = load_pretrained_with_retry(
                    StableDiffusionInpaintPipeline,
                    INPAINT_MODEL_ID,
                    torch_dtype=DTYPE,
                    low_cpu_mem_usage=True,
                )
            elif kind == "refiner":
                _PIPES[kind] = StableDiffusionImg2ImgPipeline(
                    **_PIPES["base"].components
                )
                _PIPES[kind]._local_offload = True

            _PIPES[kind]._initial_scheduler_config = dict(
                _PIPES[kind].scheduler.config
            )
            if hasattr(_PIPES[kind], "enable_attention_slicing"):
                _PIPES[kind].enable_attention_slicing("max")
            if hasattr(_PIPES[kind], "enable_vae_slicing"):
                _PIPES[kind].enable_vae_slicing()
            elif hasattr(getattr(_PIPES[kind], "vae", None), "enable_slicing"):
                _PIPES[kind].vae.enable_slicing()

        if not getattr(_PIPES[kind], "_local_offload", False):
            vram_gb = (
                torch.cuda.get_device_properties(0).total_memory / 1024**3
                if DEVICE == "cuda"
                else 0.0
            )
            if DEVICE == "cuda" and vram_gb >= 8.0:
                _PIPES[kind] = _PIPES[kind].to(DEVICE)
            elif DEVICE == "cuda" and hasattr(_PIPES[kind], "enable_sequential_cpu_offload"):
                _PIPES[kind].enable_sequential_cpu_offload()
            else:
                _PIPES[kind] = _PIPES[kind].to(DEVICE)
            _PIPES[kind]._local_offload = True

        _ACTIVE = kind
        return _PIPES[kind]


def check_prompt(
    pipe,
    prompt,
):
    length = len(
        pipe.tokenizer(
            prompt,
            truncation=False,
        ).input_ids
    ) - 2
    if length > 75:
        raise ValueError(
            f"Prompt berisi {length} token, maksimum 75. Ringkas prompt."
        )
    return length


class _LazyDiffusersProxy:
    """Proxy kompatibel template agar load_models_cached() mengikuti manajemen memori Pipeline."""

    def __init__(self, kind):
        self._kind = kind
        self._pending_scheduler = None

    def _resolve(self):
        pipe = activate(self._kind)
        if self._pending_scheduler is not None:
            cls, kwargs = self._pending_scheduler
            pipe.scheduler = cls.from_config(
                pipe._initial_scheduler_config,
                **kwargs,
            )
        return pipe

    @property
    def scheduler(self):
        return self._resolve().scheduler

    @scheduler.setter
    def scheduler(self, new_scheduler):
        if self._kind in _PIPES:
            _PIPES[self._kind].scheduler = new_scheduler

    @property
    def _initial_scheduler_config(self):
        return self._resolve()._initial_scheduler_config

    def __getattr__(self, item):
        return getattr(self._resolve(), item)

    def __call__(self, *args, **kwargs):
        with _LOCK:
            pipe = self._resolve()
            return pipe(*args, **kwargs)


# MODEL LOADER
def load_models_cached():
    print(f"Loading models on {DEVICE} with dtype={DTYPE}")
    pipe_txt2img = _LazyDiffusersProxy("base")
    pipe_inpaint = _LazyDiffusersProxy("inpaint")
    if DEVICE == "cuda":
        pipe_txt2img._resolve()
    return pipe_txt2img, pipe_inpaint


# Ini mencegah error "Function not found" jika hanya mengerjakan Basic
def flush_memory():
    pass


def set_scheduler(pipe, name):
    return pipe


def run_inpainting(pipe, img, mask, prompt, strength):
    return None


def prepare_outpainting(img, expand=128):
    return img, None

def generate_image(
    pipe,
    prompt,
    neg_prompt,
    seed,
    steps,
    cfg,
    num_images=1,
    scheduler_name="Euler A",
):
    ### MULAI CODE ###

    # Setup Generator (Seed)
    active_pipe = activate("base") if pipe is None else pipe
    check_prompt(active_pipe, prompt)
    if neg_prompt:
        check_prompt(active_pipe, neg_prompt)
    generator = torch.Generator(DEVICE).manual_seed(int(seed))

    # Generate gambar standard
    image = active_pipe(
        prompt=prompt,
        negative_prompt=neg_prompt,
        num_inference_steps=int(steps),
        guidance_scale=float(cfg),
        generator=generator,
        width=512,
        height=512,
    ).images[0]

    ### SELESAI CODE ###

    # Kembalikan dalam bentuk List agar kompatibel dengan UI (List isi 1 gambar)
    return [image]

# Implementasi pembersihan RAM GPU
def flush_memory():
    ### MULAI CODE ###

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ### SELESAI CODE ###

    print("Memory Flushed!")


# Ganti scheduler sesuai input tanpa memuat ulang model
def set_scheduler(
    pipe,
    scheduler_name,
):
    ### MULAI CODE ###

    initial_config = getattr(
        pipe,
        "_initial_scheduler_config",
        None,
    )
    if initial_config is None:
        initial_config = dict(pipe.scheduler.config)

    if scheduler_name == "Euler A":
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
            initial_config
        )
        if hasattr(pipe, "_pending_scheduler"):
            pipe._pending_scheduler = (EulerAncestralDiscreteScheduler, {})
    elif scheduler_name == "DPM++":
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            initial_config,
            algorithm_type="dpmsolver++",
        )
        if hasattr(pipe, "_pending_scheduler"):
            pipe._pending_scheduler = (
                DPMSolverMultistepScheduler,
                {"algorithm_type": "dpmsolver++"},
            )
    elif scheduler_name == "DDIM":
        pipe.scheduler = DDIMScheduler.from_config(
            initial_config
        )
        if hasattr(pipe, "_pending_scheduler"):
            pipe._pending_scheduler = (DDIMScheduler, {})
    elif scheduler_name == "PNDM":
        pipe.scheduler = PNDMScheduler.from_config(
            initial_config
        )
        if hasattr(pipe, "_pending_scheduler"):
            pipe._pending_scheduler = (PNDMScheduler, {})
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_name}")

    ### SELESAI CODE ###

    return pipe


load_scheduler = set_scheduler


def generate_simple_image(
    prompt=DEFAULT_PROMPT,
    negative_prompt=DEFAULT_NEGATIVE_PROMPT,
    seed=SIMPLE_SEED,
):
    with _LOCK:
        pipe = activate("base")
        pipe.scheduler = PNDMScheduler.from_config(_BASE_SCHEDULER_CONFIG)
        check_prompt(pipe, prompt)
        check_prompt(pipe, negative_prompt)
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            generator=torch.Generator(DEVICE).manual_seed(int(seed)),
            num_inference_steps=SIMPLE_STEPS,
            guidance_scale=SIMPLE_CFG,
            width=512,
            height=512,
        )
        return result.images[0]


def generate_advanced_image(
    prompt=DEFAULT_PROMPT,
    negative_prompt=DEFAULT_NEGATIVE_PROMPT,
    seed=SIMPLE_SEED,
    guidance_scale=ADVANCED_CFG,
    num_inference_steps=ADVANCED_STEPS,
):
    with _LOCK:
        pipe = activate("base")
        pipe.scheduler = PNDMScheduler.from_config(_BASE_SCHEDULER_CONFIG)
        check_prompt(pipe, prompt)
        check_prompt(pipe, negative_prompt)
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            generator=torch.Generator(DEVICE).manual_seed(int(seed)),
            num_inference_steps=int(num_inference_steps),
            guidance_scale=float(guidance_scale),
            width=512,
            height=512,
        )
        return result.images[0]


# Definisikan ulang fungsi generate_image dan tambahkan parameter untuk batch inference
def generate_image(
    pipe,
    prompt,
    neg_prompt,
    seed,
    steps,
    cfg,
    num_images=1,
    scheduler_name="Euler A",
):
    ### MULAI CODE ###

    if not 1 <= int(num_images) <= 4:
        raise ValueError("Jumlah gambar harus 1-4")

    with _LOCK:
        active_pipe = activate("base")
        # Set Scheduler
        active_pipe = set_scheduler(
            active_pipe,
            scheduler_name,
        )
        check_prompt(active_pipe, prompt)
        if neg_prompt:
            check_prompt(active_pipe, neg_prompt)

        count = int(num_images)
        generator = [
            torch.Generator(DEVICE).manual_seed(int(seed) + i)
            for i in range(count)
        ]

        # Generate Batch
        output = active_pipe(
            prompt=[prompt] * count,
            negative_prompt=[neg_prompt] * count,
            generator=generator,
            num_inference_steps=int(steps),
            guidance_scale=float(cfg),
            width=512,
            height=512,
        )
        result = output.images
        for image in result:
            if np.asarray(image.convert("RGB")).max() == 0:
                raise RuntimeError(
                    "Model menghasilkan gambar hitam. Periksa log safety checker."
                )

    ### SELESAI CODE ###

    return result

def inpaint_engine(
    image,
    mask,
    prompt,
    seed=9,
    strength=1.0,
    guidance_scale=9.0,
    steps=35,
    negative_prompt=None,
    focus_mask=False,
    scheduler_name="DPM++",
    feather_radius=4,
):
    """Implementasi inpaint_engine() yang identik dengan notebook Pipeline terbaru."""
    strength = float(strength)
    guidance_scale = float(guidance_scale)
    steps = int(steps)
    feather_radius = float(feather_radius)

    if not 0 < strength <= 1:
        raise ValueError("Strength harus lebih dari 0 dan maksimal 1.")
    if steps < 1:
        raise ValueError("Steps minimal 1.")
    if int(steps * strength) < 1:
        raise ValueError("Kombinasi strength dan steps terlalu kecil.")
    if feather_radius < 0:
        raise ValueError("Feather radius tidak boleh negatif.")
    if image.size != mask.size:
        raise ValueError("Ukuran mask harus sama dengan gambar sumber.")

    original_image = image.convert("RGB")
    original_mask = mask.convert("L")
    width, height = original_image.size

    if width % 8 or height % 8:
        raise ValueError("Lebar dan tinggi gambar harus kelipatan delapan.")

    mask_bbox = original_mask.getbbox()
    if mask_bbox is None:
        raise ValueError(
            "Mask kosong. Tandai area yang ingin diedit dengan warna putih."
        )

    effective_negative = (
        DEFAULT_NEGATIVE_PROMPT
        if negative_prompt is None
        else negative_prompt
    )

    model_image = original_image
    model_mask = original_mask
    crop_box = None

    if focus_mask:
        x0, y0, x1, y1 = mask_bbox
        mask_width = x1 - x0
        mask_height = y1 - y0
        minimum_side = max(mask_width, mask_height)
        maximum_side = min(width, height)

        if minimum_side <= maximum_side:
            side = min(
                minimum_side + 128,
                maximum_side,
            )
            left = max(
                0,
                min((x0 + x1 - side) // 2, width - side),
            )
            top = max(
                0,
                min((y0 + y1 - side) // 2, height - side),
            )
            crop_box = (left, top, left + side, top + side)
            model_image = original_image.crop(crop_box).resize(
                (512, 512),
                Image.Resampling.LANCZOS,
            )
            model_mask = original_mask.crop(crop_box).resize(
                (512, 512),
                Image.Resampling.NEAREST,
            )

    with _LOCK:
        pipe = set_scheduler(
            activate("inpaint"),
            scheduler_name,
        )
        if pipe.unet.config.in_channels != 9:
            raise RuntimeError(
                "Model harus menggunakan UNet inpainting 9 channel."
            )

        check_prompt(pipe, prompt)
        check_prompt(pipe, effective_negative)

        result = pipe(
            prompt=prompt,
            negative_prompt=effective_negative,
            image=model_image,
            mask_image=model_mask,
            width=model_image.width,
            height=model_image.height,
            strength=strength,
            guidance_scale=guidance_scale,
            num_inference_steps=steps,
            generator=torch.Generator(DEVICE).manual_seed(int(seed)),
        )

        flags = getattr(result, "nsfw_content_detected", None)
        if flags is not None and any(bool(flag) for flag in flags):
            raise RuntimeError(
                "Hasil ditahan safety checker. Gambar tidak ditempel."
            )

        raw_generated = result.images[0].convert("RGB")
        if np.asarray(raw_generated).max() == 0:
            raise RuntimeError("Model menghasilkan gambar hitam.")

        if crop_box is not None:
            patch_size = (
                crop_box[2] - crop_box[0],
                crop_box[3] - crop_box[1],
            )
            patch = raw_generated.resize(
                patch_size,
                Image.Resampling.LANCZOS,
            )
            generated = original_image.copy()
            generated.paste(patch, crop_box[:2])
        else:
            generated = raw_generated

        blurred_mask = original_mask.filter(
            ImageFilter.GaussianBlur(radius=feather_radius)
        )
        soft_mask = Image.fromarray(
            np.minimum(
                np.asarray(original_mask),
                np.asarray(blurred_mask),
            ).astype(np.uint8)
        )
        return Image.composite(
            generated,
            original_image,
            soft_mask,
        )


def ensure_segmentation():
    global _SEG_PROCESSOR, _SEG_MODEL
    from transformers import (
        CLIPSegForImageSegmentation,
        CLIPSegProcessor,
    )

    if _SEG_MODEL is None or _SEG_PROCESSOR is None:
        _SEG_PROCESSOR = load_pretrained_with_retry(
            CLIPSegProcessor,
            SEGMENTATION_MODEL_ID,
        )
        _SEG_MODEL = load_pretrained_with_retry(
            CLIPSegForImageSegmentation,
            SEGMENTATION_MODEL_ID,
        ).eval()
    return _SEG_PROCESSOR, _SEG_MODEL


def release_segmentation():
    global _SEG_PROCESSOR, _SEG_MODEL
    _SEG_PROCESSOR = None
    _SEG_MODEL = None
    flush_memory()


def segment_scores(
    image,
    text=SEGMENTATION_TEXT,
):
    processor, model = ensure_segmentation()
    inputs = processor(
        text=[text],
        images=[image],
        return_tensors="pt",
    )
    with torch.inference_mode():
        values = (
            torch.sigmoid(model(**inputs).logits)
            .squeeze()
            .cpu()
            .numpy()
        )
    return np.asarray(
        Image.fromarray(values.astype(np.float32)).resize(
            image.size,
            Image.Resampling.BILINEAR,
        )
    )


def create_automatic_mask(
    image,
    region_mask=None,
    segmentation_text=SEGMENTATION_TEXT,
):
    scores = segment_scores(image, segmentation_text)
    if region_mask is not None:
        region = np.asarray(region_mask.convert("L")) > 0
    else:
        region = np.ones(scores.shape, dtype=bool)
    peak = float(scores[region].max()) if region.any() else 0.0
    threshold = max(0.10, 0.55 * peak)
    mask_pixels = (scores >= threshold) & region
    if not mask_pixels.any() and region.any():
        threshold = float(np.quantile(scores[region], 0.85))
        mask_pixels = (scores >= threshold) & region
    auto_mask = Image.fromarray(mask_pixels.astype(np.uint8) * 255)
    return auto_mask.filter(ImageFilter.MaxFilter(9))


def run_automatic_inpainting(
    image,
    region_mask=None,
    prompt=AUTO_INPAINT_PROMPT,
):
    _release_pipeline("inpaint")
    auto_mask = create_automatic_mask(
        image=image,
        region_mask=region_mask,
        segmentation_text=SEGMENTATION_TEXT,
    )
    release_segmentation()
    return inpaint_engine(
        image=image,
        mask=auto_mask,
        prompt=prompt,
        seed=9,
        strength=0.22,
        guidance_scale=6.5,
        steps=40,
        scheduler_name="DDIM",
        negative_prompt=SATELLITE_NEGATIVE,
        feather_radius=8,
    )


def tile_starts(
    length,
    tile=512,
    stride=384,
):
    if length < 1 or tile < 1:
        raise ValueError("Length dan tile harus positif.")
    if not 1 <= stride <= tile:
        raise ValueError("Stride harus antara 1 dan ukuran tile.")
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def prepare_outpainting(
    image,
    expand_pixels=ZOOM_EXPAND,
    direction="all",
    overlap=8,
    pad_mode="edge",
    blur_radius=16,
):
    ### MULAI CODE ###
    image = image.convert("RGB")
    w, h = image.size
    if w % 8 or h % 8:
        w -= w % 8
        h -= h % 8
        image = image.resize((w, h), resample=Image.Resampling.LANCZOS)

    expand = max(8, int(expand_pixels) // 8 * 8)
    overlap = int(overlap)
    if not 0 <= overlap < min(w, h) // 2:
        raise ValueError(
            "Overlap harus nonnegatif dan kurang dari setengah sisi terpendek gambar."
        )

    sides = {
        "left": (expand, 0, 0, 0),
        "right": (0, expand, 0, 0),
        "up": (0, 0, expand, 0),
        "down": (0, 0, 0, expand),
        "all": (expand, expand, expand, expand),
    }
    if direction not in sides:
        raise ValueError("Direction harus left, right, up, down, atau all.")

    left, right, top, bottom = sides[direction]
    new_w = w + left + right
    new_h = h + top + bottom

    # Safety: Resolusi kelipatan 8
    new_w -= new_w % 8
    new_h -= new_h % 8
    ### SELESAI CODE ###

    pixels = np.pad(
        np.asarray(image),
        (
            (top, bottom),
            (left, right),
            (0, 0),
        ),
        mode=pad_mode,
    )
    canvas = Image.fromarray(pixels).filter(
        ImageFilter.GaussianBlur(radius=float(blur_radius))
    )
    canvas.paste(image, (left, top))

    # Masker (Putih = Edit, Hitam = Keep)
    mask = Image.new("L", (new_w, new_h), 255)
    protected_w = w - (overlap if left else 0) - (overlap if right else 0)
    protected_h = h - (overlap if top else 0) - (overlap if bottom else 0)
    inner_box = Image.new("L", (protected_w, protected_h), 0)
    paste_x = left + (overlap if left else 0)
    paste_y = top + (overlap if top else 0)

    ### MULAI CODE ###
    mask.paste(inner_box, (paste_x, paste_y))
    ### SELESAI CODE ###

    return canvas, mask


def outpaint_tiled(
    canvas,
    mask,
    direction,
    prompt,
    negative_prompt,
    seed=9,
    feather_radius=8,
    guidance_scale=5.0,
):
    """Perluas satu sisi kanvas menggunakan tile 512x512 overlapping sesuai Pipeline."""
    if direction not in {"left", "right", "up", "down"}:
        raise ValueError("Outpainting bertahap memerlukan satu arah.")

    canvas = canvas.convert("RGB")
    mask = mask.convert("L")
    width, height = canvas.size
    tw, th = min(512, width), min(512, height)

    if direction in {"left", "right"}:
        xs = [0 if direction == "left" else width - tw]
        ys = tile_starts(height, th)
    else:
        xs = tile_starts(width, tw)
        ys = [0 if direction == "up" else height - th]

    accumulated = np.zeros((height, width, 3), dtype=np.float32)
    weights = np.zeros((height, width), dtype=np.float32)
    ramp = np.linspace(0.05, 1.0, 32, dtype=np.float32)

    for y in ys:
        for x in xs:
            box = (x, y, x + tw, y + th)
            patch_mask = mask.crop(box)
            if patch_mask.getbbox() is None:
                continue

            patch = inpaint_engine(
                image=canvas.crop(box),
                mask=patch_mask,
                prompt=prompt,
                negative_prompt=negative_prompt,
                seed=seed,
                strength=1.0,
                guidance_scale=guidance_scale,
                steps=40,
                scheduler_name="DDIM",
                focus_mask=False,
                feather_radius=feather_radius,
            )

            wx = np.ones(tw, dtype=np.float32)
            wy = np.ones(th, dtype=np.float32)
            if x > 0:
                wx[:32] = ramp
            if x + tw < width:
                wx[-32:] = ramp[::-1]
            if y > 0:
                wy[:32] = ramp
            if y + th < height:
                wy[-32:] = ramp[::-1]

            weight = wy[:, None] * wx[None, :]
            accumulated[y : y + th, x : x + tw] += (
                np.asarray(patch, dtype=np.float32) * weight[..., None]
            )
            weights[y : y + th, x : x + tw] += weight
            flush_memory()

    active = np.asarray(mask) > 0
    if not np.all(weights[active] > 0):
        raise RuntimeError("Ada area mask yang belum tercakup tile.")

    output = np.asarray(canvas).copy()
    output[active] = np.clip(
        accumulated[active] / weights[active, None],
        0,
        255,
    ).astype(np.uint8)

    soft_border = Image.fromarray(
        np.minimum(
            np.asarray(mask),
            np.asarray(
                mask.filter(ImageFilter.GaussianBlur(radius=feather_radius))
            ),
        ).astype(np.uint8)
    )
    return Image.composite(
        Image.fromarray(output),
        canvas,
        soft_border,
    )


def _is_border_outpaint_mask(mask):
    arr = np.asarray(mask)
    h, w = arr.shape
    corners_white = (
        arr[0, 0] > 127
        and arr[0, w - 1] > 127
        and arr[h - 1, 0] > 127
        and arr[h - 1, w - 1] > 127
    )
    center_black = arr[h // 2, w // 2] == 0
    return bool(corners_white and center_black)


def run_zoom_out(
    image,
    expand_pixels=ZOOM_EXPAND,
    prompt=None,
):
    """Perluas empat sisi secara bertahap (left -> right -> up -> down) sesuai Cell 48 Pipeline."""
    zoom_result = image.convert("RGB")
    expand = max(8, int(expand_pixels) // 8 * 8)
    use_pipeline_prompts = (
        prompt is None
        or not prompt.strip()
        or prompt.strip() == DEFAULT_OUTPAINT_PROMPT.strip()
    )

    for config in ZOOM_STEPS:
        direction = config["direction"]
        step_prompt = config["prompt"] if use_pipeline_prompts else prompt.strip()
        extra_negative = (
            ", ground, soil, terrain, ceiling, arch"
            if direction == "up"
            else ", sky, stars"
            if direction == "down"
            else ""
        )
        canvas, expansion_mask = prepare_outpainting(
            image=zoom_result,
            expand_pixels=expand,
            direction=direction,
            overlap=ZOOM_OVERLAP,
            pad_mode="edge",
            blur_radius=16,
        )
        zoom_result = outpaint_tiled(
            canvas=canvas,
            mask=expansion_mask,
            direction=direction,
            prompt=step_prompt,
            negative_prompt=ZOOM_NEGATIVE + extra_negative,
            seed=config["seed"],
            feather_radius=8,
            guidance_scale=config["cfg"],
        )

    return zoom_result


def refine_image(
    image,
    prompt=REFINER_PROMPT,
    seed=REFINER_SEED,
    strength=REFINER_STRENGTH,
):
    """Two-Stage Img2Img Refiner menggunakan checkpoint SD 1.5 yang sama sesuai Cell 50 Pipeline."""
    if not 0 < float(strength) <= 1:
        raise ValueError("Strength harus lebih dari 0 dan maksimal 1.")

    with _LOCK:
        pipe = set_scheduler(
            activate("refiner"),
            "DDIM",
        )
        check_prompt(pipe, prompt)
        check_prompt(pipe, DEFAULT_NEGATIVE_PROMPT)
        result = pipe(
            prompt=prompt,
            negative_prompt=DEFAULT_NEGATIVE_PROMPT,
            image=image.convert("RGB"),
            strength=float(strength),
            num_inference_steps=REFINER_STEPS,
            guidance_scale=REFINER_CFG,
            generator=torch.Generator(DEVICE).manual_seed(int(seed)),
        )
        flags = getattr(result, "nsfw_content_detected", None)
        if flags is not None and any(flags):
            raise RuntimeError("Refiner ditahan safety checker.")
        image_result = result.images[0]
        if np.asarray(image_result.convert("RGB")).max() == 0:
            raise RuntimeError("Refiner menghasilkan gambar hitam.")
        return image_result


def run_inpainting(
    pipe,
    image,
    mask,
    prompt,
    strength,
):
    # Pastikan konversi RGB/L dan Resize Mask (Nearest)
    if image.mode != "RGB":
        image = image.convert("RGB")
    if mask.mode != "L":
        mask = mask.convert("L")

    # Resize Mask agar tajam
    if image.size != mask.size:
        mask = mask.resize(
            image.size,
            resample=Image.Resampling.NEAREST,
        )

    width, height = image.size
    if width % 8 or height % 8:
        aligned_size = (
            max(8, width - (width % 8)),
            max(8, height - (height % 8)),
        )
        image = image.resize(aligned_size, resample=Image.Resampling.LANCZOS)
        mask = mask.resize(aligned_size, resample=Image.Resampling.NEAREST)
        width, height = aligned_size

    # Apabila dipanggil dari mode Outpainting (Zoom Out) pada app.py, jalankan perluasan bertahap Pipeline.
    if _is_border_outpaint_mask(mask) and (width > 512 or height > 512):
        keep_ys, keep_xs = np.where(np.asarray(mask) == 0)
        if len(keep_xs) and len(keep_ys):
            kx0, kx1 = int(keep_xs.min()), int(keep_xs.max()) + 1
            ky0, ky1 = int(keep_ys.min()), int(keep_ys.max()) + 1
            pad_x = min(kx0, width - kx1)
            overlap_offset = 8 if (pad_x >= 16 and (kx1 - kx0) % 8 != 0) else 0
            src_x0 = max(0, kx0 - overlap_offset)
            src_y0 = max(0, ky0 - overlap_offset)
            src_x1 = min(width, kx1 + overlap_offset)
            src_y1 = min(height, ky1 + overlap_offset)
            inner = image.crop((src_x0, src_y0, src_x1, src_y1))
            inner_w = max(8, inner.width - (inner.width % 8))
            inner_h = max(8, inner.height - (inner.height % 8))
            if inner.size != (inner_w, inner_h):
                inner = inner.resize((inner_w, inner_h), resample=Image.Resampling.LANCZOS)
            expand_px = max(8, ((width - inner.width) // 2) // 8 * 8)
            result = run_zoom_out(
                image=inner,
                expand_pixels=expand_px,
                prompt=prompt,
            )
            return (
                result
                if result.size == (width, height)
                else result.resize((width, height), resample=Image.Resampling.LANCZOS)
            )

    # Mode Inpainting objek menggunakan mask drawable canvas dan konfigurasi Cell 30 Pipeline.
    result = inpaint_engine(
        image=image,
        mask=mask,
        prompt=prompt,
        seed=9,
        strength=float(strength),
        guidance_scale=9.0,
        steps=50,
        negative_prompt=SATELLITE_NEGATIVE,
        focus_mask=True,
        scheduler_name="DDIM",
        feather_radius=4,
    )
    return result