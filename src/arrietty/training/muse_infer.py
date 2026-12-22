from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


TOKEN_RE = re.compile(r"<AUDIO_(\d+)>")


def generation_history(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    history: list[dict[str, str]] = []
    for message in messages:
        # Match Muse's official batch generator: regenerate each assistant turn
        # from the preceding user history, regardless of a reference response.
        if message.get("role") == "assistant":
            break
        history.append(message)
    if not history or history[-1].get("role") != "user":
        raise ValueError("Muse sample needs a user turn followed by an assistant turn")
    return history


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Muse audio tokens with an optional PEFT adapter.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=3000)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sample = json.loads(args.input.read_text(encoding="utf-8").splitlines()[0])
    history = generation_history(sample["messages"])
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False, local_files_only=True)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, device_map="auto", trust_remote_code=False, local_files_only=True,
    )
    if args.adapter:
        from peft import PeftModel

        base = PeftModel.from_pretrained(base, args.adapter)
    model = base.eval()
    text = tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    torch.manual_seed(args.seed)
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=args.max_new_tokens, do_sample=True, temperature=args.temperature,
            top_p=0.9, repetition_penalty=args.repetition_penalty,
        )
    reply = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
    codes = [int(value) for value in TOKEN_RE.findall(reply)]
    if not codes:
        raise RuntimeError("Muse generated no <AUDIO_n> codec tokens")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(torch.tensor(codes, dtype=torch.long).view(1, 1, -1), args.output)
    args.output.with_suffix(".json").write_text(json.dumps({"reply": reply, "token_count": len(codes)}, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
