from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


"""
block_manager.py
负责管理 KV cache 的块（block），提供块的分配、释放、哈希缓存命中检查等功能。
主要概念：
- Block: 表示一个 KV 缓存块，包含 block_id、引用计数、哈希和值（token_ids）。
- BlockManager: 管理一组 Block，使用 LRU-like 的 free/used 集合与哈希表进行重复片段缓存。
该模块只添加注释，不改变原有逻辑。
"""


class Block:

    # 表示单个缓存块
    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        # 使用计算好的 hash 更新块内容与 token 列表
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        # 重置块为初始分配状态（ref_count=1，hash 未设置）
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    # 管理一组 Block，用于 KV cache 的块分配/释放与重复片段缓存
    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        # 从块 hash 到 block_id 的映射，用于快速检测相同 token 序列
        self.hash_to_block_id: dict[int, int] = dict()
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        # 计算给定 token 列表和可选前缀 hash 的组合哈希值，用于缓存命中判断
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self, block_id: int) -> Block:
        # 从 free 列表分配指定 block_id，并设置初始状态
        block = self.blocks[block_id]
        assert block.ref_count == 0  # 确保块先前未使用或已被释放
        block.reset()  # 设置块为初始分配状态
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)
        return self.blocks[block_id]

    def _deallocate_block(self, block_id: int) -> None:
        # 释放一个 block（引用计数为 0 时调用），将其加入 free 列表
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def can_allocate(self, seq: Sequence) -> bool:
        # 判断当前可用块是否能满足序列需要的块数
        return len(self.free_block_ids) >= seq.num_blocks

    def allocate(self, seq: Sequence):
        # 为一个序列分配块，尝试利用 hash 缓存命中以复用已有块
        assert not seq.block_table
        h = -1
        cache_miss = False
        for i in range(seq.num_blocks):
            token_ids = seq.block(i)  # 返回第 i 个块对应的 token 切片
            # 仅当块完全填满时才计算哈希（部分尾块不计算）
            h = self.compute_hash(token_ids, h) if len(token_ids) == self.block_size else -1
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                # hash 未命中或命中但内容不匹配（发生hash冲突），认为缓存未命中
                cache_miss = True
            if cache_miss:
                # 缓存未命中时，使用第一个可用的 free block 分配
                block_id = self.free_block_ids[0]
                block = self._allocate_block(block_id)
            else:
                # 缓存命中：增加缓存命中 token 计数并复用/分配对应块
                seq.num_cached_tokens += self.block_size
                if block_id in self.used_block_ids:
                    # 块正在被使用
                    block = self.blocks[block_id]
                    block.ref_count += 1
                else:
                    # 块先前已被释放，重新分配
                    block = self._allocate_block(block_id)
            if h != -1:  # 更新块哈希与内容（仅当块填满时）
                block.update(h, token_ids)
                self.hash_to_block_id[h] = block_id
            seq.block_table.append(block_id)  # 更新序列的块表

    def deallocate(self, seq: Sequence):
        # 释放序列占用的所有块，按逆序减少引用计数并回收空闲块
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        # 判断是否可以在 decode 阶段为序列追加 token（刚好需要分配一个新块时，检查是否有空闲块可供分配；否则总是返回 True）
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        # 在 decode 时尝试追加一个 token：
        # - 当新 token 触发新块分配条件时，从 free 中分配
        # - 当填满上一个块时，计算该块的哈希并将该块加入 hash cache
        block_table = seq.block_table
        last_block = self.blocks[block_table[-1]]
        if len(seq) % self.block_size == 1:
            # 刚好需要分配一个新的空块
            assert last_block.hash != -1
            block_id = self.free_block_ids[0]
            self._allocate_block(block_id)
            block_table.append(block_id)
        elif len(seq) % self.block_size == 0:
            # 填满了上一个块，计算该块的 hash 并写回缓存映射
            assert last_block.hash == -1
            token_ids = seq.block(seq.num_blocks-1)
            prefix = self.blocks[block_table[-2]].hash if len(block_table) > 1 else -1
            h = self.compute_hash(token_ids, prefix)
            last_block.update(h, token_ids)
            self.hash_to_block_id[h] = last_block.block_id
        else:
            # 处于块内中间位置，不做额外操作
            assert last_block.hash == -1
