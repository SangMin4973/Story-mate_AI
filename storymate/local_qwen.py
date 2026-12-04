from functools import lru_cache
from threading import Lock

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


@lru_cache(maxsize=1)
def load_qwen(model_path: str, device: str, quantization: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    options = {
        "local_files_only": True,
        "dtype": torch.float32 if device == "cpu" else torch.float16,
    }
    if quantization == "nf4":
        options["device_map"] = {"": device}
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=options["dtype"]
        )
    elif quantization != "none":
        raise ValueError(f"Unsupported Qwen quantization: {quantization}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_path, **options)
    if quantization == "none":
        model = model.to(device)
    model.eval()
    return tokenizer, model, Lock()


class LocalQwenChatModel(BaseChatModel):
    model_path: str
    device: str = "cpu"
    quantization: str = "none"
    max_new_tokens: int = 256
    temperature: float = 0.0

    @property
    def _llm_type(self) -> str:
        return "local-qwen3"

    def _generate(
        self, messages: list[BaseMessage], stop: list[str] | None = None, run_manager=None,
        *, json_mode: bool = False, **kwargs,
    ) -> ChatResult:
        answer = self.generate_answers([messages], json_mode=json_mode)[0]
        for marker in stop or []:
            answer = answer.split(marker, 1)[0]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=answer))])

    def generate_answers(self, conversations: list[list[BaseMessage]], *, json_mode: bool = False) -> list[str]:
        import torch

        tokenizer, model, lock = load_qwen(self.model_path, self.device, self.quantization)
        roles = {"system": "system", "human": "user", "ai": "assistant"}
        prompts = []
        for messages in conversations:
            turns = [{"role": roles[message.type], "content": message.content} for message in messages]
            if json_mode:
                turns[-1]["content"] += "\nJSON 객체 하나만 출력하세요."
            prompts.append(tokenizer.apply_chat_template(
                turns, tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ))
        inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(self.device)
        sample = self.temperature > 0
        generation_options = {"temperature": self.temperature} if sample else {
            "temperature": None, "top_p": None, "top_k": None,
        }
        with lock, torch.inference_mode():
            output = model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=sample,
                pad_token_id=tokenizer.pad_token_id, **generation_options,
            )
        prompt_length = inputs["input_ids"].shape[1]
        return [answer.strip() for answer in tokenizer.batch_decode(output[:, prompt_length:], skip_special_tokens=True)]
