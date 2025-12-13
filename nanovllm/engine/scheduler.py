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
        # 先尝试做等待序列的 prefill（或之前被抢占的序列的recompute）（尽量把 prompt 填进 KV cache）
        scheduled_seqs = []
        num_seqs = 0
        num_batched_tokens = 0
        while self.waiting and num_seqs < self.max_num_seqs:  # 当前有等待序列且未超出最大序列数
            seq = self.waiting[0]  # 查看等待队列头部的序列
            if num_batched_tokens + len(seq) > self.max_num_batched_tokens or not self.block_manager.can_allocate(seq):
                break  # 若超出设定的最大批处理token数量或空余内存已无法为序列分配块，则停止选择序列
            num_seqs += 1
            self.block_manager.allocate(seq)  # 为选中的序列分配块
            num_batched_tokens += len(seq) - seq.num_cached_tokens  # 更新本次调度要批处理的token总数
            seq.status = SequenceStatus.RUNNING  # 更新序列状态为 RUNNING
            self.waiting.popleft()  # 从等待队列中移除该序列
            self.running.append(seq)  # 将该序列加入运行队列
            scheduled_seqs.append(seq)  # 将该序列加入本次调度结果列表
        if scheduled_seqs:
            return scheduled_seqs, True

        # 如果没有 prefill，转为 decode 阶段：从 running 中挑出能继续 decode 的序列
        while self.running and num_seqs < self.max_num_seqs:
            seq = self.running.popleft()  # 查看运行队列头部的序列
            while not self.block_manager.can_append(seq):
                # 无法为该序列追加新token时，尝试抢占其他运行中的序列以释放块
                if self.running:
                    # 如果还有其他运行中的序列，抢占运行队列尾部的序列，回收其块并将其放到等待队列头部
                    self.preempt(self.running.pop())  # 之后再次尝试为当前序列追加token
                else:
                    # 已经没有运行中序列可抢占了，抢占自己，将该序列放回等待队列头部。# TODO: 这里存在未处理的边界情况，将触发断言（实际上会死锁），可再尝试一次prefill？
                    self.preempt(seq)
                    break  # 不会执行 else
            else:
                # 可追加时，为该序列追加token，可能会分配新块/计算哈希，并加入调度结果
                num_seqs += 1
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)

        assert scheduled_seqs
        # 将选出的序列放回 running 队列头部，保留decode先后顺序
        self.running.extendleft(reversed(scheduled_seqs))  # 抵消 extendleft 反转效果的影响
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
