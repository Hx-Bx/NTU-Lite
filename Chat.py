import sys
import psutil
import torch

from Engine.Generate import generate
from Engine.StreamedModel import StreamedModel

args = sys.argv[1:]
profile = "--profile" in args
device = "cpu" if "--cpu" in args else "cuda"
dtype = torch.float32 if "--fp32" in args else torch.float16

ctx = 2048                                         
for a in args:                                      
    if a.startswith("--ctx="):
        ctx = int(a.split("=")[1])

model = StreamedModel("models/qwen2.5-0.5b", device=device, dtype=dtype, profile=profile)

def count_tokens(messages):
    text = text = model.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return len(model.tokenizer(text).input_ids)

print("start the conversation")

messages = []


while True:
    text = input("You: ")
    if text == "exit": break
    messages.append({"role": "user", "content": text})
    while len(messages) > 1 and count_tokens(messages) + 200 > ctx:  
        messages.pop(0)
    print("Ai: ", end="")
    reply, stats = generate(model, messages, on_token=lambda t: print(t, end="", flush=True), max_tokens=ctx)
    messages.append({"role": "assistant", "content": reply})
    print()


