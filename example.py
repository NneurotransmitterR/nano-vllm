import os
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer


def main():
    # path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    path = "/home/data/huggingface/models/Qwen/Qwen3-1.7B/"
    tokenizer = AutoTokenizer.from_pretrained(path)
    llm = LLM(path, enforce_eager=False, tensor_parallel_size=1)

    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
    # 通过设定max_tokens近似确定输出长度

    prompts = [
        "introduce yourself",
        "list all prime numbers within 100",
        "What is the capital of France?",
        "写一首关于春天的诗",
        "Explain the theory of relativity in simple terms.",
        "给我一个Python函数，用于计算斐波那契数列。",
        "What are the benefits of using renewable energy sources?",
        "帮我写一段代码，实现冒泡排序算法。",
        "Describe the process of photosynthesis.",
        "用中文介绍一下人工智能的发展历史。",
    ]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]
    outputs = llm.generate(prompts, sampling_params)

    for prompt, output in zip(prompts, outputs):
        print("\n")
        print(f"Prompt: {prompt!r}")
        print(f"Completion: {output['text']!r}")


if __name__ == "__main__":
    main()
