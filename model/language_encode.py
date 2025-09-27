from transformers import AutoModel, AutoTokenizer
import os
import torch
from torch.nn import functional as F

os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7890'
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890'

model_path = "Qwen/Qwen2.5-0.5B"
tokenizer = AutoTokenizer.from_pretrained(model_path)
embeddin_weight = torch.load('./qwen2.5_0.5B.embeddin.weight')



text = "我喜欢小狗"  # 输入的示例文本
inputs = tokenizer(text, return_tensors="pt")  # 将文本转换为模型输入格式（张量），包括词汇的编码和注意力掩码
embed_input = F.embedding(inputs['input_ids'], embeddin_weight, None, None, 2.0, False, False, )
print(embed_input)

