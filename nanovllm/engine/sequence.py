from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


"""
sequence.py
表示用户请求的序列（Sequence），并提供与块（block）相关的工具与状态。
主要包含：
- SequenceStatus: 序列状态机（等待/运行/完成）
- Sequence: 序列对象，保存 token_ids、缓存块表、生成相关参数与辅助属性
"""


class SequenceStatus(Enum):
    # 枚举表示序列的三种状态
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    # 每个序列的块大小（与 BlockManager/kvcache_block_size 保持一致）
    block_size = 256  # 一个block包含的 token 数
    counter = count()

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        # 初始化序列：复制输入 token 列表，保存参数与状态
        self.seq_id = next(Sequence.counter)  # 生成递增的序列 ID
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)  # 初始化时，提示词长度等于总长度
        self.num_cached_tokens = 0
        # block_table 存储该序列对应的 KV cache 块 id 列表
        self.block_table = []
        # 采样和终止相关参数
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def num_cached_blocks(self):
        return self.num_cached_tokens // self.block_size

    @property
    def num_blocks(self):
        # 计算序列当前所占用的块数（向上取整）
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        # 最后一块中实际包含的 token 数（可能小于 block_size）
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        # 返回第 i 个块对应的 token 切片
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        # 向序列追加一个 token，更新相关计数与 last_token
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def __getstate__(self):
        # 用于进程间传递/序列化，尽量只传必要状态
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.block_table,
                self.token_ids if self.num_completion_tokens == 0 else self.last_token)

    def __setstate__(self, state):
        # 设置状态：若不存在生成部分则恢复完整 token 列表，否则只设置 last_token，此方法暂未用到
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.block_table = state[:-1]
        if self.num_completion_tokens == 0:
            self.token_ids = state[-1]
        else:
            self.last_token = state[-1]
