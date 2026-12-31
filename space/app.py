import os
from threading import Thread

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

try:
    import spaces
    gpu = spaces.GPU(duration=60)
except ImportError:
    def gpu(fn):
        return fn

MODEL = os.environ.get("MODEL_ID", "rishabhguptajs/llm350m-sft")
device = "cuda" if torch.cuda.is_available() or os.environ.get("SPACES_ZERO_GPU") else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16 if device == "cuda" else torch.float32)
model.to(device).eval()


@gpu
def respond(message, history, temperature, max_new_tokens):
    messages = [{"role": m["role"], "content": m["content"]} for m in history if m["role"] in ("user", "assistant")]
    messages.append({"role": "user", "content": message})
    budget = model.config.max_position_embeddings - int(max_new_tokens)
    ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"]
    while ids.shape[1] > budget and len(messages) > 1:   # drop the oldest exchange until the prompt fits
        messages = messages[2:]
        ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"]
    ids = ids[:, -budget:].to(model.device)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    kwargs = dict(input_ids=ids, attention_mask=torch.ones_like(ids), streamer=streamer, max_new_tokens=int(max_new_tokens),
                  eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id)
    kwargs |= dict(do_sample=True, temperature=temperature, top_k=50) if temperature > 0 else dict(do_sample=False)
    Thread(target=model.generate, kwargs=kwargs).start()
    text = ""
    for piece in streamer:
        text += piece
        yield text


demo = gr.ChatInterface(
    respond,
    title="llm350m",
    description="A 349M model trained from scratch for about $21 on 2.3B tokens. It is small and often wrong, "
                "so treat it as a curiosity. [Model](https://huggingface.co/rishabhguptajs/llm350m-sft) · "
                "[Code](https://github.com/rishabhguptajs/llm350m)",
    additional_inputs=[gr.Slider(0, 1.5, value=0.7, step=0.05, label="Temperature"),
                       gr.Slider(16, 512, value=256, step=16, label="Max new tokens")],
    examples=[["What is photosynthesis?"], ["Write a Python function that checks if a number is prime."],
              ["Give me three tips for learning to cook."]],
    cache_examples=False,
)

if __name__ == "__main__":
    demo.launch()
