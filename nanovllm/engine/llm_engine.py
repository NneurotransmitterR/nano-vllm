import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


"""
llm_engine.py
作为用户接口层，启动 ModelRunner（可能使用多进程）、管理请求队列并驱动调度器执行。
主要职责：接收用户 prompt、将其封装为 `Sequence`、调用 `Scheduler` 组织 prefill/decode，并与 `ModelRunner` 交互获取 token 输出。
"""


class LLMEngine:

    """LLM 引擎封装：启动子进程、初始化 tokenizer、调度生成任务并收集输出。"""

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        atexit.register(self.exit)  # 程序正常退出时执行

    def exit(self):
        # 请求子进程退出并等待它们结束
        self.model_runner.call("exit")  # 同时也会通过共享内存通知子进程退出
        del self.model_runner
        for p in self.ps:
            p.join()  # 等待子进程结束

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        # 将字符串或 token_id 列表封装为 Sequence 并交给 Scheduler（加入等待队列）
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self):
        # 单步执行推理：从调度器获取待处理序列，调用 model_runner 运行并后处理结果
        seqs, is_prefill = self.scheduler.schedule()
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        self.scheduler.postprocess(seqs, token_ids)
        # 如果本次调度后有序列完成生成，收集它们的输出
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        num_tokens = sum(len(seq) for seq in seqs) if is_prefill else - 1 * len(seqs)  # 用正负数区分 prefill/decode
        return outputs, num_tokens

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        """
        批量生成给定一组提示词的模型输出结果。
        参数：
            prompts (list[str] | list[list[int]]):
                待生成的输入提示词，可以是字符串列表（由 tokenizer 负责编码）
                或已经编码好的 token id 列表（list[int]）的列表。
            sampling_params (SamplingParams | list[SamplingParams]):
                采样参数配置。如果传入单个 SamplingParams，则会为每个 prompt 复用该配置；
                若传入 SamplingParams 列表，则应与 prompts 一一对应。
            use_tqdm (bool, 可选):
                是否使用 tqdm 显示生成进度条及预填充/解码吞吐率信息。默认为 True。
        返回：
            list[dict]:
                按照输入顺序排序的生成结果列表。列表中的每个元素为一个字典，包含：
                    - "text": str，解码后的生成文本；
                    - "token_ids": list[int]，对应的生成 token id 序列。
        """
        if use_tqdm:
            pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():  # 当Scheduler的等待或运行队列不为空时进行一次调度和推理
            t = perf_counter()
            output, num_tokens = self.step()  # 单步执行推理，获取输出和处理的 token 数
            if use_tqdm:
                if num_tokens > 0:
                    prefill_throughput = num_tokens / (perf_counter() - t)
                else:
                    decode_throughput = -num_tokens / (perf_counter() - t)
                pbar.set_postfix({
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                })
            for seq_id, token_ids in output:  # 收集已完成序列的输出
                # 计算已完成序列的端到端延迟
                
                outputs[seq_id] = token_ids
                if use_tqdm:
                    pbar.update(1)
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        if use_tqdm:
            pbar.close()
        return outputs
