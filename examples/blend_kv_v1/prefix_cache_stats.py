#!/usr/bin/env python3
"""
Prefix Cache Statistics Module

Implements a prefix cache simulator. Uses 16-token blocks following vLLM
convention by default.

This module can be attached to BlendServer to measure how many tokens in each request
would be prefix cache hits, either with an unlimited cache (the theoretical upper
bound) or with an LRU cache of a fixed token capacity that evicts the way
LMCache's local CPU backend does.
"""

from collections import OrderedDict
from typing import List, Dict, Tuple
from dataclasses import dataclass


@dataclass
class PrefixCacheRequestStats:
    """Statistics for a single request's prefix cache performance"""
    hit_tokens: int
    total_tokens: int
    hit_ratio: float

    def __repr__(self) -> str:
        return f"PrefixCacheRequestStats(hit_tokens={self.hit_tokens}, total_tokens={self.total_tokens}, hit_ratio={self.hit_ratio:.6f})"


class PrefixCacheStats:
    """
    Prefix Cache Statistics Tracker

    Each block is keyed by a hash chained over all preceding blocks, the way
    LMCache keys prefix chunks, so a block matches only if the whole prefix up
    to and including it matches.

    Following vLLM convention, we use 16-token blocks by default.

    With capacity_tokens=0 the cache is infinitely large (no eviction policy).
    Otherwise it follows LMCache's local CPU LRU once the cached tokens exceed
    capacity_tokens:
      - a lookup walks the blocks from the start and stops at the first miss;
        its hits are refreshed tail-to-head, so the first block ends up most
        recently used (LocalCPUBackend.touch_cache);
      - new blocks are appended in prompt order, so a prompt's first new block
        is the oldest of them, and blocks still cached are skipped without a
        refresh (store_layer's contains check);
      - the least recently used blocks are evicted until the cache fits.
    A prompt larger than the cache therefore evicts its own opening blocks, and
    the next lookup of that prompt misses at block 0.

    Usage:
        cache_stats = PrefixCacheStats(block_size=16, capacity_tokens=411436)

        # For each request:
        stats = cache_stats.get_request_cache_stats(prompt_tokens)
        print(f"Hit tokens: {stats.hit_tokens}, Hit ratio: {stats.hit_ratio}")
    """

    def __init__(self, block_size: int = 16, capacity_tokens: int = 0):
        """
        Initialize the prefix cache stats tracker.

        Args:
            block_size: Number of tokens per block (default: 16, following vLLM convention)
            capacity_tokens: LRU capacity in tokens; 0 means unlimited
        """
        self.block_size = block_size
        self.capacity_tokens = capacity_tokens
        # Chained block key -> block length, least recently used first
        self._cache: "OrderedDict[int, int]" = OrderedDict()
        self.cached_tokens = 0

        # Track cumulative statistics
        self.total_requests = 0
        self.total_hit_tokens = 0
        self.total_tokens = 0

    def _tokenize_to_blocks(self, prompt_tokens: List[int]) -> List[Tuple[int, ...]]:
        """
        Split prompt tokens into blocks of size block_size.

        The last block may be smaller than block_size if tokens don't divide evenly.

        Args:
            prompt_tokens: List of token IDs

        Returns:
            List of token blocks as tuples (for hashability)
        """
        blocks = []
        for i in range(0, len(prompt_tokens), self.block_size):
            block = tuple(prompt_tokens[i:i + self.block_size])
            blocks.append(block)
        return blocks

    def get_request_cache_stats(self, prompt_tokens: List[int]) -> PrefixCacheRequestStats:
        """
        Calculate prefix cache statistics for a request and update the cache.

        This method:
        1. Looks up the blocks from the start until the first miss
        2. Counts how many tokens are cache hits and refreshes those blocks
        3. Stores the blocks that are not cached, then evicts to capacity
        4. Returns statistics

        Args:
            prompt_tokens: List of token IDs for the request

        Returns:
            PrefixCacheRequestStats with hit_tokens, total_tokens, and hit_ratio
        """
        if not prompt_tokens:
            return PrefixCacheRequestStats(hit_tokens=0, total_tokens=0, hit_ratio=0.0)

        # Convert to blocks, each keyed by the hash of its whole prefix
        blocks = self._tokenize_to_blocks(prompt_tokens)
        keys = []
        key = None
        for block in blocks:
            key = hash((key, block))
            keys.append(key)

        # Lookup: contiguous hits from the first block
        match_depth = 0  # Number of blocks that matched
        for key in keys:
            if key not in self._cache:
                break
            match_depth += 1
        hit_tokens = sum(len(block) for block in blocks[:match_depth])

        # Refresh hits tail-to-head, then store missing blocks in prompt order
        for key in reversed(keys[:match_depth]):
            self._cache.move_to_end(key)
        for key, block in zip(keys, blocks):
            if key not in self._cache:
                self._cache[key] = len(block)
                self.cached_tokens += len(block)

        if self.capacity_tokens > 0:
            while self.cached_tokens > self.capacity_tokens:
                _, num_tokens = self._cache.popitem(last=False)
                self.cached_tokens -= num_tokens

        # Calculate statistics
        total_tokens = len(prompt_tokens)
        hit_ratio = hit_tokens / total_tokens if total_tokens > 0 else 0.0

        # Update cumulative statistics
        self.total_requests += 1
        self.total_hit_tokens += hit_tokens
        self.total_tokens += total_tokens

        return PrefixCacheRequestStats(
            hit_tokens=hit_tokens,
            total_tokens=total_tokens,
            hit_ratio=hit_ratio
        )

    def get_cumulative_stats(self) -> Dict:
        """
        Get cumulative statistics across all requests.

        Returns:
            Dictionary with total_requests, total_hit_tokens, total_tokens,
            and overall_hit_ratio
        """
        overall_hit_ratio = (
            self.total_hit_tokens / self.total_tokens
            if self.total_tokens > 0 else 0.0
        )
        return {
            'total_requests': self.total_requests,
            'total_hit_tokens': self.total_hit_tokens,
            'total_tokens': self.total_tokens,
            'overall_hit_ratio': overall_hit_ratio,
            'capacity_tokens': self.capacity_tokens,
            'cached_tokens': self.cached_tokens,
        }

    def reset(self):
        """Reset the cache and statistics to initial state"""
        self._cache.clear()
        self.cached_tokens = 0
        self.total_requests = 0
        self.total_hit_tokens = 0
        self.total_tokens = 0

    def get_cache_size_blocks(self) -> int:
        """
        Get the number of unique token blocks stored in the cache.

        This is a measure of cache memory usage (in terms of blocks).

        Returns:
            Number of blocks in the cache
        """
        return len(self._cache)


# Standalone testing
if __name__ == "__main__":
    # Simple test
    print("Testing PrefixCacheStats...")

    cache = PrefixCacheStats(block_size=4)  # Using smaller blocks for testing

    # First request - should be all misses
    tokens1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    stats1 = cache.get_request_cache_stats(tokens1)
    print(f"Request 1: {stats1}")
    assert stats1.hit_tokens == 0, "First request should have no hits"

    # Second request with same prefix - should have hits
    tokens2 = [1, 2, 3, 4, 5, 6, 7, 8, 20, 21, 22, 23]
    stats2 = cache.get_request_cache_stats(tokens2)
    print(f"Request 2: {stats2}")
    assert stats2.hit_tokens == 8, "Second request should hit first 8 tokens (2 blocks)"

    # Third request with different prefix - should have no hits
    tokens3 = [100, 200, 300, 400]
    stats3 = cache.get_request_cache_stats(tokens3)
    print(f"Request 3: {stats3}")
    assert stats3.hit_tokens == 0, "Third request should have no hits"

    # Fourth request same as first - should have all hits
    tokens4 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    stats4 = cache.get_request_cache_stats(tokens4)
    print(f"Request 4: {stats4}")
    assert stats4.hit_tokens == 10, "Fourth request should hit all 10 tokens"

    # Print cumulative stats
    print(f"\nCumulative stats: {cache.get_cumulative_stats()}")
    print(f"Cache size (blocks): {cache.get_cache_size_blocks()}")

    # LRU: 8-token capacity, 4-token blocks
    lru = PrefixCacheStats(block_size=4, capacity_tokens=8)
    assert lru.get_request_cache_stats([1, 2, 3, 4, 5, 6, 7, 8]).hit_tokens == 0
    # Inserting [9..12] evicts the oldest block, the first one [1..4]
    assert lru.get_request_cache_stats([9, 10, 11, 12]).hit_tokens == 0
    # So [1..8] misses at its first block though [5..8] is cached
    assert lru.get_request_cache_stats([1, 2, 3, 4, 5, 6, 7, 8]).hit_tokens == 0
    # Re-storing [1..4] evicted [5..8], the oldest; [9..12] survived
    assert lru.get_request_cache_stats([9, 10, 11, 12]).hit_tokens == 4
    assert lru.cached_tokens <= 8

    # A prompt larger than the cache evicts its own opening blocks
    big = PrefixCacheStats(block_size=4, capacity_tokens=8)
    assert big.get_request_cache_stats(list(range(12))).hit_tokens == 0
    assert big.get_request_cache_stats(list(range(12))).hit_tokens == 0
    print(f"LRU cumulative stats: {lru.get_cumulative_stats()}")

    print("\nAll tests passed!")
