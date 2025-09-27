import torch
# from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
from transformers import Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model, PromptTuningConfig, PeftType
from transformers import AutoModel, AutoTokenizer
import os
os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7890'
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890'


# 使用本地路径加载模型和分词器
model_path = "Qwen/Qwen2.5-0.5B"
# 使用AutoModel来加载Qwen模型
# AutoModel是用于加载Transformer模型的通用接口，这里加载的是Qwen-0.5B模型
model = AutoModel.from_pretrained(model_path)
# 使用AutoTokenizer来加载分词器
# AutoTokenizer是用于处理文本输入的工具，它负责将文本转换为模型可以处理的张量格式
tokenizer = AutoTokenizer.from_pretrained(model_path)
# 测试分词器
text = "我喜欢小狗"  # 输入的示例文本
# 将文本转换为模型输入格式（张量），包括词汇的编码和注意力掩码
inputs = tokenizer(text, return_tensors="pt")
# 使用模型进行推理，生成输出，将张量输入到模型，得到输出，包括1ast_hiddenstate和past_key_values
outputs = model(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'])
# 输出模型的返回结果，包括隐藏状态和缓存的上下文信息
print(outputs)
