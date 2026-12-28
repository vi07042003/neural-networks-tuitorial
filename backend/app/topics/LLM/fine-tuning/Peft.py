from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM

model_id = "gpt2"  # matches target_modules=["c_attn"]
model = AutoModelForCausalLM.from_pretrained(model_id)

config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.1,
    target_modules=["c_attn"],
)

model = get_peft_model(model, config)
model.print_trainable_parameters()
