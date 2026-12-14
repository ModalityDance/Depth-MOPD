"""Generate one reply with a Hugging Face model ID or local checkpoint."""
import argparse

from scripts.config import SCALES, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scale", choices=SCALES)
    parser.add_argument("prompt")
    parser.add_argument("--model", help="Local Hugging Face directory or Hub ID")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = args.model or config(args.scale)["checkpoint"]
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype="auto", device_map="auto").eval()
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}], tokenize=True,
        add_generation_prompt=True, enable_thinking=True, return_tensors="pt", return_dict=True,
    ).to(model.device)
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    print(tokenizer.decode(ids[0, inputs.input_ids.shape[-1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
