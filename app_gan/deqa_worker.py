"""Worker DeQA-Doc: menilai kualitas dokumen dengan MLLM (mPLUG-Owl2-7B).

Dijalankan oleh aplikasi di conda environment terpisah "deqa":
    ~/miniconda3/envs/deqa/bin/python deqa_worker.py manifest.json

Bisa juga dipakai manual untuk satu gambar (uji instalasi):
    conda activate deqa
    cd ~/DeQA-Doc/DeQA-Score
    python ~/sr-genai/app_gan/deqa_worker.py --test gambar.png --model ~/deqa_models/<folder_model>

Cara kerja (mengikuti src/evaluate/iqa_eval.py dan cal_plcc_srcc.py di repo DeQA-Doc):
1. Prompt: "USER: How would you rate the quality of this image?\\n<|image|>
   ASSISTANT: The quality of the image is"
2. Ambil logit token berikutnya untuk lima level: excellent, good, fair, poor, bad.
3. Softmax atas lima logit itu -> probabilitas, lalu skor = sum(p_i * [5,4,3,2,1]).
   Rentang skor 1 (bad) sampai 5 (excellent), makin tinggi makin baik.

Keluaran: satu baris JSON per kejadian ke stdout (loaded / score / done / error).
"""
import argparse
import json
import os
import sys
import time

LEVELS = ["excellent", "good", "fair", "poor", "bad"]
WEIGHTS = [5.0, 4.0, 3.0, 2.0, 1.0]


def emit(**kw):
    print(json.dumps(kw), flush=True)


def expand2square(pil_img, background_color):
    from PIL import Image
    w, h = pil_img.size
    if w == h:
        return pil_img
    side = max(w, h)
    out = Image.new(pil_img.mode, (side, side), background_color)
    out.paste(pil_img, ((side - w) // 2, (side - h) // 2))
    return out


def load_lora_unmerged(model_path, model_base, preprocessor_path, quant):
    """Memuat model dasar mPLUG-Owl2 + bobot non-LoRA + adapter LoRA DeQA-Doc.
    Mengikuti cabang LoRA di src/model/builder.py, kecuali langkah merge_and_unload."""
    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoTokenizer, BitsAndBytesConfig
    from transformers.models.clip.image_processing_clip import CLIPImageProcessor
    from src.model.modeling_mplug_owl2 import MPLUGOwl2LlamaForCausalLM

    # Bagian visual (vision encoder + abstractor) dan lm_head tetap fp16 supaya bobot
    # non_lora_trainables.bin (fp16) bisa dimuat apa adanya. Hanya LLM yang dikuantisasi.
    skip = ["vision_model", "visual_abstractor", "lm_head"]
    kwargs = {"device_map": "auto", "torch_dtype": torch.float16}
    if quant == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4", llm_int8_skip_modules=skip)
    elif quant == "8bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip)

    cfg = AutoConfig.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(preprocessor_path, use_fast=False)
    model = MPLUGOwl2LlamaForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=cfg, **kwargs)

    non_lora = torch.load(os.path.join(model_path, "non_lora_trainables.bin"), map_location="cpu")
    non_lora = {(k[17:] if k.startswith("base_model.model.") else k): v for k, v in non_lora.items()}
    res = model.load_state_dict(non_lora, strict=False)
    loaded = len(non_lora) - len(res.unexpected_keys)
    print(f"[deqa] non_lora_trainables: {loaded}/{len(non_lora)} tensor dimuat", file=sys.stderr)
    if res.unexpected_keys:
        print(f"[deqa] contoh kunci tidak cocok: {res.unexpected_keys[:5]}", file=sys.stderr)

    model = PeftModel.from_pretrained(model, model_path)
    if quant == "fp16":
        model = model.merge_and_unload()
    model.eval()
    return tokenizer, model, CLIPImageProcessor.from_pretrained(preprocessor_path)


class DeqaScorer:
    def __init__(self, repo, model_path, model_base=None, quant="4bit", device="cuda"):
        import torch
        sys.path.insert(0, repo)
        from src.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from src.conversation import conv_templates
        from src.mm_utils import tokenizer_image_token
        from src.model.builder import load_pretrained_model

        # Mempercepat pembuatan model (sama seperti iqa_eval.py)
        setattr(torch.nn.Linear, "reset_parameters", lambda self: None)
        setattr(torch.nn.LayerNorm, "reset_parameters", lambda self: None)

        pre = os.path.join(repo, "preprocessor")
        if model_base:
            # Model LoRA (contoh: DeQA-Doc-Mix). Builder bawaan repo menggabungkan (merge) LoRA
            # ke model dasar, dan peft 0.4.0 menolak merge pada model 4-bit/8-bit. Karena itu
            # adapter dipasang tanpa merge (cara QLoRA), dan modul visual dibiarkan fp16.
            self.tokenizer, self.model, self.image_processor = load_lora_unmerged(
                model_path, model_base, pre, quant)
        else:
            # Model penuh: pakai builder resmi repo. Nama harus mengandung "deqa".
            self.tokenizer, self.model, self.image_processor, _ = load_pretrained_model(
                model_path, None, "deqa",
                load_8bit=(quant == "8bit"), load_4bit=(quant == "4bit"),
                device=device, preprocessor_path=pre,
            )
        conv = conv_templates["mplug_owl2"].copy()
        conv.append_message(conv.roles[0], "How would you rate the quality of this image?\n" + DEFAULT_IMAGE_TOKEN)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt() + " The quality of the image is"
        self.ids = [ids[1] for ids in self.tokenizer(LEVELS)["input_ids"]]
        self.input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX,
                                               return_tensors="pt").unsqueeze(0).to(self.model.device)
        self.torch = torch

    def score(self, path):
        from PIL import Image
        torch = self.torch
        img = Image.open(path).convert("RGB")
        img = expand2square(img, tuple(int(x * 255) for x in self.image_processor.image_mean))
        x = self.image_processor.preprocess(img, return_tensors="pt")["pixel_values"].half().to(self.model.device)
        with torch.inference_mode():
            logits = self.model(input_ids=self.input_ids, images=x)["logits"][0, -1, self.ids].float()
        probs = torch.softmax(logits, dim=-1).tolist()
        score = sum(p * w for p, w in zip(probs, WEIGHTS))
        return score, dict(zip(LEVELS, probs))


WSL_LIB = "/usr/lib/wsl/lib"


def ensure_wsl_cuda_path():
    """Di WSL, driver GPU (libcuda.so) ada di /usr/lib/wsl/lib. cuDNN 8.5 milik torch 2.0.1
    memanggil libcuda.so tanpa nomor versi dan gagal bila folder itu tidak ada di
    LD_LIBRARY_PATH. Variabel ini hanya dibaca saat program mulai, jadi worker
    menjalankan ulang dirinya sendiri sekali dengan LD_LIBRARY_PATH yang benar."""
    cur = os.environ.get("LD_LIBRARY_PATH", "")
    if os.path.isdir(WSL_LIB) and WSL_LIB not in cur.split(":"):
        env = dict(os.environ, LD_LIBRARY_PATH=WSL_LIB + (":" + cur if cur else ""))
        os.execve(sys.executable, [sys.executable] + sys.argv, env)


def main():
    ensure_wsl_cuda_path()
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", nargs="?")
    ap.add_argument("--test", help="uji satu gambar")
    ap.add_argument("--model", help="folder model (untuk --test)")
    ap.add_argument("--model-base", default=None, help="folder mPLUG-Owl2 dasar (jika model LoRA)")
    ap.add_argument("--repo", default=os.getcwd(), help="folder DeQA-Doc/DeQA-Score")
    ap.add_argument("--quant", default="4bit", choices=["4bit", "8bit", "fp16"])
    args = ap.parse_args()

    if args.test:
        jobs = {"repo": os.path.expanduser(args.repo), "model_path": os.path.expanduser(args.model),
                "model_base": os.path.expanduser(args.model_base) if args.model_base else None,
                "quant": args.quant, "items": [{"id": "test", "path": args.test}]}
    else:
        with open(args.manifest) as f:
            jobs = json.load(f)

    try:
        t0 = time.time()
        scorer = DeqaScorer(jobs["repo"], jobs["model_path"], jobs.get("model_base"), jobs.get("quant", "4bit"))
        emit(event="loaded", sec=time.time() - t0)
        for it in jobs["items"]:
            t1 = time.time()
            s, p = scorer.score(it["path"])
            scorer.torch.cuda.synchronize()
            emit(event="score", id=it["id"], score=s, probs=p, sec=time.time() - t1)
        emit(event="done")
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        emit(event="error", msg=f"{type(e).__name__}: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
