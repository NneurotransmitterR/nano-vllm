from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


"""
scheduler.py
实现任务调度器：将用户请求的序列分为 prefill（填充）与 decode（逐步解码）两类，
并在资源允许的情况下组织批次发送到 ModelRunner。
调度器负责：
- 追踪等待/运行中的序列队列
- 使用 BlockManager 管理 KV cache 分配
- 在需要时抢占（preempt）正在运行的序列以保证调度公平或释放资源
"""


class Scheduler:

    # 调度器维护等待队列与运行队列，并与 BlockManager 配合分配/回收块
    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        # 判断是否所有序列处理完毕
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        # 将新序列加入等待队列
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        # 返回一批待处理序列以及一个布尔值 indicating 是否为 prefill 阶段
        # 先尝试做 prefill（尽量把 prompt 填进 KV cache）
        scheduled_seqs = []
        num_seqs = 0
        num_batched_tokens = 0
        while self.waiting and num_seqs < self.max_num_seqs:
            seq = self.waiting[0]
            if num_batched_tokens + len(seq) > self.max_num_batched_tokens or not self.block_manager.can_allocate(seq):
                break
            num_seqs += 1
            self.block_manager.allocate(seq)
            num_batched_tokens += len(seq) - seq.num_cached_tokens
            seq.status = SequenceStatus.RUNNING
            self.waiting.popleft()
            self.running.append(seq)
            scheduled_seqs.append(seq)
        if scheduled_seqs:
            return scheduled_seqs, True

        # 如果没有 prefill，转为 decode 阶段：从 running 中挑出能继续 decode 的序列
        while self.running and num_seqs < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    # 抢占（preempt）某个正在运行的序列，回收其块
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                num_seqs += 1
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        # 将选出的序列放回 running 队列头部，以保留顺序语义
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        # 抢占：将序列状态设为 WAITING，回收其块并放回等待队列头部
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> None:
        # 后处理模型输出：把产生的 token 添加到对应序列，并在触发结束条件时回收资源
        for seq, token_id in zip(seqs, token_ids):
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
