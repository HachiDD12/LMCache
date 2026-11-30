# Standard
import argparse
import array
import asyncio
import contextlib
import gc
import hashlib
import json
import os
import sys
import threading
import time
import signal
import uuid
from typing import List, Optional
from datetime import datetime

# Third Party
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams, AsyncLLMEngine
from vllm.config import KVTransferConfig
from vllm.inputs import TokensPrompt
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.sampling_params import RequestOutputKind
from dataclasses import asdict
import uvicorn
import torch

# Devstral-specific imports
from mistral_common.protocol.instruct.messages import SystemMessage, UserMessage, AssistantMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest as MistralChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from huggingface_hub import hf_hub_download

# First Party
from lmcache.integration.vllm.utils import ENGINE_NAME
from lmcache.integration.vllm.vllm_v1_adapter import BLEND_RECOMPUTE_RATIO_KEY
from lmcache.v1.cache_engine import LMCacheEngineBuilder

# Local
from prefix_cache_stats import PrefixCacheStats, PrefixCacheRequestStats
from sibling_gate import SERVER_MODES as SIBLING_GATE_MODES
from sibling_gate import emit_child_lines
from sibling_gate import engine_kwargs as sibling_gate_engine_kwargs
from sibling_gate import make_extra_args as sibling_gate_extra_args


class ChatMessage(BaseModel):
    role: str = Field(..., description="The role of the message sender")
    content: str = Field(..., description="The content of the message")


class ChatCompletionRequest(BaseModel):
    model: str = Field(..., description="The model to use for completion")
    messages: List[ChatMessage] = Field(..., description="The messages to complete")
    temperature: Optional[float] = Field(0.7, description="Sampling temperature")
    top_p: Optional[float] = Field(0.95, description="Top-p sampling parameter")
    n: Optional[int] = Field(1, description="Number of completions to generate")
    max_tokens: Optional[int] = Field(1000, description="Maximum tokens to generate")
    tools: Optional[List[dict]] = Field(None, description="Tools for function calling")
    exact_repeat: Optional[bool] = Field(
        None,
        description="Set by the client when this prompt repeats one it sent "
        "earlier (e.g. the sampled repair after its greedy repair); read by --route hint",
    )


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[dict]
    usage: dict


# ---------------------------------------------------------------------------
# Stable per-request IDs
#
# Every request that reaches the server gets a content-derived ID that travels
# through vLLM (as ``request.request_id``), into LMCache's adapter logs as the
# ``Reqid:`` field, into the per-phase profiler records, and finally into the
# viz / drill-down scripts. The ID is computed once at submission and is
# byte-stable across reruns over the same mock file, so blend vs. noblend
# comparisons can be joined per-request without depending on log ordering.
# ---------------------------------------------------------------------------

_REQUEST_ID_DIGEST_BYTES = 8  # 16 hex chars; collision-safe at any thesis scale
_request_id_seen: dict[str, int] = {}
_request_id_seen_lock = threading.Lock()


def _canonical_request_preimage(request: "ChatCompletionRequest") -> str:
    """Build the deterministic byte preimage used to derive a request ID.

    Includes only fields that affect KV cache work (content + structural
    knobs). Sampling-only fields like temperature / top_p are excluded so
    that a sampling-knob sweep over the same prompts does not look like a
    fresh corpus to the profiler.
    """
    payload = {
        "model": request.model,
        "messages": [
            {"role": m.role, "content": m.content} for m in request.messages
        ],
        "max_tokens": request.max_tokens,
        "n": request.n,
        "tools": request.tools,
    }
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def compute_request_id(request: "ChatCompletionRequest") -> str:
    """Return a stable, content-derived request ID for ``request``.

    Two byte-identical preimages get distinguished by an occurrence counter
    so that duplicate-prompt entries in a captured trace remain individually
    addressable. The first sighting of a hash returns the bare hash; the
    second returns ``hash#1``, third ``hash#2``, etc. Two runs that walk the
    same mock file in the same order produce identical IDs by construction.
    """
    preimage = _canonical_request_preimage(request)
    base_hash = hashlib.blake2b(
        preimage.encode("utf-8"), digest_size=_REQUEST_ID_DIGEST_BYTES
    ).hexdigest()
    with _request_id_seen_lock:
        seen_count = _request_id_seen.get(base_hash, 0)
        _request_id_seen[base_hash] = seen_count + 1
    if seen_count == 0:
        return base_hash
    return f"{base_hash}#{seen_count}"


def reset_request_id_state() -> None:
    """Reset the twin-disambiguation counter.

    Called at the start of each mock replay so the occurrence counters do
    not leak across experiments hosted by the same long-lived server.
    """
    with _request_id_seen_lock:
        _request_id_seen.clear()


def emit_request_mapping(
    req_id: str,
    request: "ChatCompletionRequest",
    prompt_token_count: Optional[int] = None,
    mock_idx: Optional[int] = None,
) -> None:
    """Emit a single ``[MAPPING]`` log line for ``req_id``.

    The line bridges the content hash to human-friendly attributes (mock
    index, message count, max_tokens, prompt token length). Analysts can
    grep this in the .out file to translate between hash and mock position
    without any tooling.
    """
    fields = [
        f"req_id={req_id}",
    ]
    if mock_idx is not None:
        fields.append(f"mock_idx={mock_idx}")
    fields.append(f"messages={len(request.messages)}")
    fields.append(f"max_tokens={request.max_tokens}")
    fields.append(f"n={request.n}")
    if prompt_token_count is not None:
        fields.append(f"prompt_tokens={prompt_token_count}")
    print("[MAPPING] " + " ".join(fields))
    sys.stdout.flush()


# Run-script knobs for cache sizing and timing hygiene.
#   BLEND_GPU_MEMORY_UTILIZATION  vLLM gpu_memory_utilization (default 0.7)
#   LMCACHE_MAX_LOCAL_CPU_SIZE    LMCache CPU cache per worker, GiB (default 40)
#   LMCACHE_PROFILE               LMCache profiler, "1" on / "0" off (lmcache/v1/profiling.py)
#   BLEND_GC_OFF_DURING_TIMING    "1" (default) disables Python GC inside the mock
#                                 TTFT window. Only this API-server process: vLLM's
#                                 EngineCore and TP workers run in their own processes.
GPU_MEMORY_UTILIZATION = float(os.environ.get("BLEND_GPU_MEMORY_UTILIZATION", "0.7"))
GC_OFF_DURING_TIMING = os.environ.get("BLEND_GC_OFF_DURING_TIMING", "1") == "1"


def emit_run_manifest(mock_file: Optional[str], model: str, extra: dict) -> None:
    """Emit a single ``[MANIFEST]`` line at run start.

    Captures whatever experiment metadata is cheap to grab so that
    post-processing can join profile records back to a configuration
    without re-deriving it from filenames. Mock-file fingerprinting lets
    cross-run joins detect silent drift if the underlying trace was
    regenerated between runs.
    """
    fingerprint = None
    if mock_file and os.path.exists(mock_file):
        try:
            h = hashlib.sha256()
            with open(mock_file, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            fingerprint = h.hexdigest()[:16]
        except Exception as e:
            print(f"[WARNING] Failed to fingerprint mock file: {e}")

    manifest = {
        "model": model,
        "mock_file": mock_file,
        "mock_file_sha256_16": fingerprint,
        "wall_ts": int(time.time()),
        "lmcache_chunk_size": os.environ.get("LMCACHE_CHUNK_SIZE"),
        "lmcache_blend_recompute_ratios": os.environ.get(
            "LMCACHE_BLEND_RECOMPUTE_RATIOS"
        ),
        "lmcache_blend_check_layers": os.environ.get(
            "LMCACHE_BLEND_CHECK_LAYERS"
        ),
        "lmcache_profile": os.environ.get("LMCACHE_PROFILE", "0"),
        "lmcache_profile_output": os.environ.get("LMCACHE_PROFILE_OUTPUT"),
        "lmcache_max_local_cpu_size": os.environ.get("LMCACHE_MAX_LOCAL_CPU_SIZE"),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
        "gc_off_during_timing": GC_OFF_DURING_TIMING,
        "sibling_gate_knobs": {
            k: os.environ.get(k)
            for k in (
                "SIBLING_GATE_MAX_STALL_STEPS",
                "SIBLING_GATE_MAX_HOLD_STEPS",
                "SIBLING_GATE_BARRIER_TIMEOUT_S",
            )
            if os.environ.get(k) is not None
        },
    }
    manifest.update(extra)
    print("[MANIFEST] " + json.dumps(manifest, sort_keys=True))
    sys.stdout.flush()


def setup_environment_variables(
    use_disk: bool = False, blend_special_str: str = " # # "
):
    """Setup environment variables for LMCache configuration"""
    # # LMCache is set to use 256 tokens per chunk
    # os.environ["LMCACHE_CHUNK_SIZE"] = "256"
    
    # Let the run script set the chunk size

    # Blending related config. A run script may set LMCACHE_ENABLE_BLENDING=False
    # for a real LMCache prefix-cache baseline (ChunkedTokenDatabase).
    os.environ.setdefault("LMCACHE_ENABLE_BLENDING", "True")
    # Without blending, the scheduler hashes chunks itself and sends only the
    # hashes to the workers (lmcache_lookup_client.py). Python salts hash() per
    # process and vLLM seeds NONE_HASH from os.urandom unless PYTHONHASHSEED is
    # set, so every lookup would miss. It must be exported before Python starts.
    blending = os.environ["LMCACHE_ENABLE_BLENDING"].strip().lower() in ("true", "1")
    if not blending and os.environ.get("PYTHONHASHSEED") is None:
        raise RuntimeError(
            "LMCACHE_ENABLE_BLENDING=False needs PYTHONHASHSEED exported by the "
            "run script (e.g. export PYTHONHASHSEED=0), or no lookup will hit."
        )
    os.environ["LMCACHE_BLEND_SPECIAL_STR"] = blend_special_str
    os.environ["LMCACHE_USE_LAYERWISE"] = "True"

    if use_disk:
        # Disable local CPU backend in LMCache
        os.environ["LMCACHE_LOCAL_CPU"] = "False"

        # Set the maximum size of the local CPU buffer size to 40GB
        os.environ["LMCACHE_MAX_LOCAL_CPU_SIZE"] = "5"

        # Enable local disk backend in LMCache
        os.environ["LMCACHE_LOCAL_DISK"] = "/data/user_data/zhuofanc/lmcache_disk/"

        # Set the maximum size of the local disk size to 200GB
        os.environ["LMCACHE_MAX_LOCAL_DISK_SIZE"] = "200"
    else:
        # Enable local CPU backend in LMCache
        os.environ["LMCACHE_LOCAL_CPU"] = "True"

        # Local CPU cache size per worker in GiB; 40 unless the run script sets it
        os.environ.setdefault("LMCACHE_MAX_LOCAL_CPU_SIZE", "40")


@contextlib.contextmanager
def build_llm_with_lmcache(lmcache_connector: str, model: str,
                           sibling_gate: str = "leader"):
    """Build LLM with LMCache integration"""
    ktc = KVTransferConfig(
        kv_connector=lmcache_connector,
        kv_role="kv_both",
    )
    # n>1 admission policy (sibling_gate.py). "off" keeps the stock scheduler.
    gate_kwargs = sibling_gate_engine_kwargs(sibling_gate)

    # --tokenizer_mode mistral --config_format mistral --load_format mistral --tool-call-parser mistral --enable-auto-tool-choice --tensor-parallel-size 2
    llm_args = AsyncEngineArgs(
        model=model,
        tokenizer_mode="mistral",
        config_format="mistral",
        load_format="mistral",
        tensor_parallel_size=4,         # TODO: add this back in once have 2 GPUs
        kv_transfer_config=ktc,
        max_model_len=128000,           # TODO: change this to 128000 once hosting devstral
        max_num_batched_tokens=16384,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        enable_prefix_caching=False,
        seed=42,                        # For reproducibility
        **gate_kwargs,
    )

    # llm = LLM(**asdict(llm_args))
    llm = AsyncLLMEngine.from_engine_args(llm_args)
    try:
        yield llm
    finally:
        # Clean up lmcache backend
        LMCacheEngineBuilder.destroy(ENGINE_NAME)


class BlendServer:
    def __init__(self, 
                 model: str, 
                 use_disk: bool = False, 
                 blend_special_str: str = " # # ", 
                 log_file: str = "chat_requests.json", 
                 enable_ttft: bool = False,
                 blend_granularity: str = "chunk",
                 enable_prefix_cache_stats: bool = False,
                 prefix_cache_block_size: int = 16,
                 prefix_cache_capacity_tokens: int = 0,
                 min_chunk_size: int = 0,
                 chunk_dist_file: str = None,
                 sibling_gate: str = "leader",
                 route: str = "off",
                 repeat_recompute_ratio: float = 0.0):
        self.model = model
        self.sibling_gate = sibling_gate
        self.route = route
        self.repeat_recompute_ratio = repeat_recompute_ratio
        # Digests of every prompt this server has been sent, for --route digest
        self._seen_prompt_digests: set[bytes] = set()
        self.use_disk = use_disk
        self.blend_special_str = blend_special_str
        self.blend_granularity = blend_granularity
        self.lmcache_connector = "LMCacheConnectorV1"
        self.log_file = os.path.expanduser(log_file)
        self.enable_ttft = enable_ttft
        self.enable_prefix_cache_stats = enable_prefix_cache_stats
        self.min_chunk_size = min_chunk_size
        self.chunk_dist_file = chunk_dist_file
        self.chunk_sizes: List[int] = []  # Track chunk sizes for distribution
        self.showed_sample_completion = False
        
        # Initialize prefix cache stats module if enabled
        if enable_prefix_cache_stats:
            self.prefix_cache_stats = PrefixCacheStats(
                block_size=prefix_cache_block_size,
                capacity_tokens=prefix_cache_capacity_tokens,
            )
        else:
            self.prefix_cache_stats = None
        
        # Setup environment variables
        setup_environment_variables(use_disk, blend_special_str)
        if route != "off" and os.environ["LMCACHE_ENABLE_BLENDING"].strip().lower() not in ("true", "1"):
            raise RuntimeError("--route needs blending (LMCACHE_ENABLE_BLENDING unset or True)")

        # Load system prompt for Devstral
        self.system_prompt = self.load_system_prompt(model, "SYSTEM_PROMPT.txt")
        
        # Initialize Devstral tokenizer
        self.tokenizer = MistralTokenizer.from_hf_hub(model)
        self.tekkenizer = self.tokenizer.instruct_tokenizer.tokenizer
        
        # Initialize LLM with LMCache
        self.llm_context = build_llm_with_lmcache(
            self.lmcache_connector, model, sibling_gate=sibling_gate
        )
        self.llm = self.llm_context.__enter__()
        
        # Create FastAPI app
        self.app = FastAPI(title="LMCache Blend Server", version="1.0.0")
        self.setup_routes()
    
    def log_request(self, request: ChatCompletionRequest, response: ChatCompletionResponse, generation_time: float):
        """Log the request and response to the JSON file"""
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "request": {
                "model": request.model,
                "messages": [{"role": msg.role, "content": msg.content} for msg in request.messages],
                "temperature": request.temperature,
                "top_p": request.top_p,
                "n": request.n,
                "max_tokens": request.max_tokens,
                "tools": request.tools,
                "exact_repeat": request.exact_repeat,
            },
            "response": {
                "id": response.id,
                "choices": response.choices,
                "usage": response.usage
            },
            "generation_time": generation_time
        }
        
        try:
            # Load existing logs if file exists
            logs = []
            if os.path.exists(self.log_file):
                try:
                    with open(self.log_file, 'r') as f:
                        logs = json.load(f)
                except (json.JSONDecodeError, FileNotFoundError):
                    logs = []
            
            # Append new log entry
            logs.append(log_entry)
            
            # Write back to file
            with open(self.log_file, 'w') as f:
                json.dump(logs, f, indent=2)
                
        except Exception as e:
            print(f"[WARNING] Failed to log request: {e}")

    def gate_extra_args(self, req_id: str, n: Optional[int]) -> Optional[dict]:
        """``SamplingParams.extra_args`` that declare an n>1 request as a
        sibling group to the engine's SiblingGateScheduler (None for n=1 or
        when the gate is off, so those requests are unchanged)."""
        if self.sibling_gate == "off":
            return None
        return sibling_gate_extra_args(req_id, n)

    def route_extra_args(self, req_id: str, request: ChatCompletionRequest,
                         prompt_tokens: List[int]) -> Optional[dict]:
        """``SamplingParams.extra_args`` that pick the reuse path of one
        request (None to blend as configured).

        An exact repeat of an earlier prompt finds every chunk stored at the
        position it is sent at, so its chunks are used as stored, as prefix
        caching would; only the separators between chunks, which are never
        stored, are recomputed (recompute ratio --repeat-recompute-ratio).
        Every other request is blended. With 'hint' the client says which
        requests are exact repeats (the agent knows when it re-sends a
        prompt); with 'digest' the server detects them from a hash of the
        prompt tokens. Both signals are logged in either mode."""
        if self.route == "off":
            return None
        digest = hashlib.blake2b(
            array.array("q", prompt_tokens).tobytes(), digest_size=16
        ).digest()
        seen_before = digest in self._seen_prompt_digests
        self._seen_prompt_digests.add(digest)
        if self.route == "hint":
            exact_repeat = bool(request.exact_repeat)
        else:
            exact_repeat = seen_before
        print(f"[ROUTE] req_id={req_id} route={'repeat' if exact_repeat else 'blend'} "
              f"hint={request.exact_repeat} seen_before={seen_before}")
        if not exact_repeat:
            return None
        return {BLEND_RECOMPUTE_RATIO_KEY: self.repeat_recompute_ratio}

    def sampling_extra_args(self, req_id: str, request: ChatCompletionRequest,
                            prompt_tokens: List[int]) -> Optional[dict]:
        """Gate and route ``extra_args`` of one request, merged."""
        extra_args = dict(self.gate_extra_args(req_id, request.n) or {})
        extra_args.update(self.route_extra_args(req_id, request, prompt_tokens) or {})
        return extra_args or None

    def load_system_prompt(self, repo_id: str, filename: str) -> str:
        """Load system prompt from HuggingFace hub"""
        # try:
        #     file_path = hf_hub_download(repo_id=repo_id, filename=filename)
        #     with open(file_path, "r") as file:
        #         system_prompt = file.read()
        #     print(f"Loaded system prompt: {system_prompt}")
        #     return system_prompt
        # except Exception as e:
        #     print(f"Warning: Could not load system prompt from {repo_id}/{filename}: {e}")
        return "You are a very helpful assistant."
    
    def setup_routes(self):
        """Setup API routes"""
        @self.app.post("/v1/chat/completions")
        async def chat_completions(request: ChatCompletionRequest):
            if self.enable_ttft:
                return await self.handle_chat_completion_ttft(request)
            else:
                return await self.handle_chat_completion(request)
        
        @self.app.get("/health")
        async def health_check():
            return {"status": "healthy", "model": self.model}
    
    def messages_to_prompt(self, messages: List[ChatMessage]) -> List[int]:
        """Convert chat messages to tokenized prompt using Devstral tokenizer"""
        # Convert our ChatMessage format to Mistral format
        mistral_messages = []
        
        for message in messages:
            if message.role == "system":
                mistral_messages.append(SystemMessage(content=message.content))
            elif message.role == "user":
                mistral_messages.append(UserMessage(content=message.content))
            elif message.role == "assistant":
                mistral_messages.append(AssistantMessage(content=message.content))
        
        # Create Mistral chat completion request
        mistral_request = MistralChatCompletionRequest(messages=mistral_messages)
        
        # Tokenize using Devstral tokenizer
        tokenized = self.tokenizer.encode_chat_completion(mistral_request)
        
        # print(f"@@@@@ Prompt tokens naive: {tokenized.tokens}")
        return tokenized.tokens
    
    def messages_to_prompt_no_blend(self, messages: List[ChatMessage]) -> List[int]:
        """Convert chat messages to tokenized prompt with no blending.
        Splits messages on the special string, removes them, concatenates everything,
        and encodes using Devstral tokenizer.
        """
        # Convert our ChatMessage format to Mistral format, removing special strings
        mistral_messages = []
        
        for message in messages:
            # Split on special string and remove it, then concatenate
            cleaned_content = message.content.split(self.blend_special_str)
            cleaned_content = "".join(cleaned_content)  # Remove special strings and concatenate
            
            if message.role == "system":
                mistral_messages.append(SystemMessage(content=cleaned_content))
            elif message.role == "user":
                mistral_messages.append(UserMessage(content=cleaned_content))
            elif message.role == "assistant":
                mistral_messages.append(AssistantMessage(content=cleaned_content))
        
        # Create Mistral chat completion request
        mistral_request = MistralChatCompletionRequest(messages=mistral_messages)
        
        # Tokenize using Devstral tokenizer
        tokenized = self.tokenizer.encode_chat_completion(mistral_request)
        
        # print(f"@@@@@ Prompt tokens no blend: {tokenized.tokens}")
        return tokenized.tokens
    
    def messages_to_prompt_blend_by_msg(self, messages: List[ChatMessage]) -> List[int]:
        """Convert chat messages to tokenized prompt using Devstral tokenizer as well as default Tekkenizer
        for the blend special string, such that each message is a separate blend chunk.
        """
        # Pre-encode the blend special string
        blend_tokens = self.tokenizer.instruct_tokenizer.tokenizer.encode(self.blend_special_str, bos=False, eos=False)
        
        # Convert our ChatMessage format to Mistral format
        prompt_tokens = []
        for message in messages:
            mistral_messages = []
            if message.role == "system":
                mistral_messages.append(SystemMessage(content=message.content))
            elif message.role == "user":
                mistral_messages.append(UserMessage(content=message.content))
            elif message.role == "assistant":
                mistral_messages.append(AssistantMessage(content=message.content))
        
            # Create Mistral chat completion request
            mistral_request = MistralChatCompletionRequest(messages=mistral_messages)

            # Tokenize using Devstral tokenizer
            msg_tokens = self.tokenizer.encode_chat_completion(mistral_request).tokens
            prompt_tokens.extend(msg_tokens)
        
            # Add blend special string
            prompt_tokens.extend(blend_tokens)
        
        # print(f"@@@@@ Prompt tokens blend by msg: {prompt_tokens[:-len(blend_tokens)]}")
        return prompt_tokens[:-len(blend_tokens)]
    
    def get_stitched_tokens_for_msg_content(self, msg_content: str, blend_tokens: List[int]) -> List[int]:
        """Get stitched tokens for a single message content.
        
        If min_chunk_size > 0, blend_tokens are only added after accumulating
        at least min_chunk_size tokens. This allows merging small chunks together.
        
        Also tracks chunk sizes for distribution analysis if chunk_dist_file is set.
        """
        tokens = []
        # split on blend special string
        msg_chunks = [c for c in msg_content.split(self.blend_special_str) if c.strip()] # remove empty chunks
        print(f"[INFO] msg split into {len(msg_chunks)} chunks")
        actual_chunks = 0
        
        if self.min_chunk_size <= 0:
            for chunk in msg_chunks:
                chunk_tokens = self.tekkenizer.encode(chunk, bos=False, eos=False)
                tokens.extend(chunk_tokens)
                tokens.extend(blend_tokens)
                # Track chunk size
                if self.chunk_dist_file:
                    self.chunk_sizes.append(len(chunk_tokens))
                actual_chunks += 1
        else:
            # enforce min_chunk_size before adding blend tokens
            accumulated_tokens = []
            for chunk in msg_chunks:
                chunk_tokens = self.tekkenizer.encode(chunk, bos=False, eos=False)
                accumulated_tokens.extend(chunk_tokens)
                
                if len(accumulated_tokens) >= self.min_chunk_size:
                    # flush accumulated tokens and add blend tokens
                    tokens.extend(accumulated_tokens)
                    tokens.extend(blend_tokens)
                    # Track accumulated chunk size
                    if self.chunk_dist_file:
                        self.chunk_sizes.append(len(accumulated_tokens))
                    accumulated_tokens = []
                    actual_chunks += 1
            
            if accumulated_tokens:
                # if new acc not big enough merge with previous chunk
                if len(accumulated_tokens) < self.min_chunk_size:
                    tokens = tokens[:-len(blend_tokens)]
                    actual_chunks -= 1
                tokens.extend(accumulated_tokens)
                tokens.extend(blend_tokens)
                # Track final accumulated chunk size
                if self.chunk_dist_file:
                    self.chunk_sizes.append(len(accumulated_tokens))
                actual_chunks += 1
        
        print(f"[INFO] Actual chunks: {actual_chunks}")
        return tokens[:-len(blend_tokens)]
    
    def messages_to_prompt_blend_by_chunk(self, messages: List[ChatMessage]) -> List[int]:
        """Convert chat messages to tokenized prompt using Devstral tokenizer as well as default Tekkenizer.
        Extracts chunks by splitting on the blend special string, tokenizes each chunk, and then 
        stitches them back together with the blend special string.
        """
        # Pre-encode the blend special string
        blend_tokens = self.tekkenizer.encode(self.blend_special_str, bos=False, eos=False)
        dummy_tokens = self.tekkenizer.encode(" ", bos=True, eos=True)
        bos, eos = dummy_tokens[0], dummy_tokens[-1]
        # print(f"@@@@@ Blend tokens: {blend_tokens}")
        
        # encode each message chunk separately then stitch
        prompt_tokens = [bos]
        for message in messages:
            # TODO: add role to the tokens (see mistral control tokens)
            if message.role == "system":
                msg_tokens = self.get_stitched_tokens_for_msg_content(message.content, blend_tokens)
            elif message.role == "user":
                msg_tokens = self.get_stitched_tokens_for_msg_content(message.content, blend_tokens)
            elif message.role == "assistant":
                msg_tokens = self.get_stitched_tokens_for_msg_content(message.content, blend_tokens)
        
            # Create Mistral chat completion request
            # mistral_request = MistralChatCompletionRequest(messages=mistral_messages)

            # Tokenize using Devstral tokenizer
            # msg_tokens = self.tokenizer.encode_chat_completion(mistral_request).tokens
            prompt_tokens.extend(msg_tokens)
        
            # # Add blend special string
            # prompt_tokens.extend(blend_tokens)

        res = prompt_tokens[:-len(blend_tokens)] + [eos]
        # print(f"@@@@@ Prompt tokens blend by chunk: {res}")
        return res
    
    def handle_timeout(self, signum, frame):
        raise Exception("Generation timed out")
    
    async def handle_chat_completion(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """Handle chat completion request"""
        req_id = compute_request_id(request)
        print(f"@@@@@ Handling chat completion request {req_id} of n = {request.n}")
        try:
            # Convert messages to tokenized prompt based on blend granularity
            if self.blend_granularity == "none":
                prompt_tokens = self.messages_to_prompt_no_blend(request.messages)
            elif self.blend_granularity == "msg":
                prompt_tokens = self.messages_to_prompt_blend_by_msg(request.messages)
            elif self.blend_granularity == "chunk":
                prompt_tokens = self.messages_to_prompt_blend_by_chunk(request.messages)
            else:
                # Default to chunk if invalid granularity
                prompt_tokens = self.messages_to_prompt_blend_by_chunk(request.messages)

            emit_request_mapping(req_id, request, prompt_token_count=len(prompt_tokens))

            # Create sampling parameters
            sampling_params = SamplingParams(
                temperature=request.temperature,
                top_p=request.top_p,
                n=request.n,
                max_tokens=request.max_tokens
            )

            # Generate response
            signal.signal(signal.SIGALRM, self.handle_timeout)
            signal.alarm(300)
            start_time = time.time()
            outputs = self.llm.generate(
                prompt=TokensPrompt(prompt_token_ids=prompt_tokens),
                sampling_params=sampling_params,
                request_id=req_id,
            )
            end_time = time.time()
            generation_time = end_time - start_time
            signal.alarm(0)
            print(f"[INFO] Generation time: {generation_time} seconds for {len(prompt_tokens)} tokens (req_id={req_id})")
            # Extract generated text
            
            # show sample completion syntax for debugging
            # TODO: check if this has engine-specified request id, if so add to return
            if not self.showed_sample_completion:
                # print(f"@@@@@ Outputs: {outputs}")
                # print(f"@@@@@ Outputs[0]: {outputs[0]}")
                self.showed_sample_completion = True
                print(f"@@@@@ Sample completion (for debugging): {outputs[0].outputs[0]}")
            
            choices = []
            for i, completion in enumerate(outputs[0].outputs):
                choices.append({
                    "index": i,
                    "message": {
                        "role": "assistant",
                        "content": completion.text
                    },
                    "finish_reason": "stop"
                })
                
            # Calculate usage
            input_tokens = len(prompt_tokens)
            # For Devstral, we need to decode the generated text properly
            # The generated text is already decoded from vLLM, so we just count tokens
            # output_tokens = len(self.tokenizer.encode_chat_completion(generated_text))
            output_tokens = sum(len(completion.text) for completion in outputs[0].outputs)
            
            # Create response
            response = ChatCompletionResponse(
                id=req_id,
                created=int(time.time()),
                model=request.model,
                choices=choices,
                usage={
                    "prompt_tokens": input_tokens,
                    "completion_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens
                }
            )

            print(f"@@@@@ Response # of choices: {len(choices)}")

            # Log the request and response
            self.log_request(request, response, generation_time)

            return response

        except Exception as e:
            signal.alarm(0)
            print(f"[ERROR] Error handling chat completion (req_id={req_id}), type: {type(e)}, message: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Generation error: {str(e)}")

    async def handle_chat_completion_ttft(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """Handle chat completion request with TTFT measurement"""
        req_id = compute_request_id(request)
        print(f"@@@@@ Handling chat completion request {req_id} of n = {request.n}")
        try:
            # Convert messages to tokenized prompt based on blend granularity
            if self.blend_granularity == "none":
                prompt_tokens: List[int] = self.messages_to_prompt_no_blend(request.messages)
            elif self.blend_granularity == "msg":
                prompt_tokens: List[int] = self.messages_to_prompt_blend_by_msg(request.messages)
            elif self.blend_granularity == "chunk":
                prompt_tokens: List[int] = self.messages_to_prompt_blend_by_chunk(request.messages)
            else:
                # Default to chunk if invalid granularity
                prompt_tokens: List[int] = self.messages_to_prompt_blend_by_chunk(request.messages)

            emit_request_mapping(req_id, request, prompt_token_count=len(prompt_tokens))

            # Calculate prefix cache statistics before generation (if enabled)
            prefix_cache_request_stats: Optional[PrefixCacheRequestStats] = None
            if self.prefix_cache_stats is not None:
                prefix_cache_request_stats = self.prefix_cache_stats.get_request_cache_stats(prompt_tokens)
                # Print stats to stderr in similar format to TTFT
                print(f"[INFO] Prefix cache hit tokens: {prefix_cache_request_stats.hit_tokens}", file=sys.stderr)
                print(f"[INFO] Prefix cache hit ratio: {prefix_cache_request_stats.hit_ratio:.4f}", file=sys.stderr)
                sys.stderr.flush()
            
            # Create sampling parameters
            sampling_params = SamplingParams(
                temperature=request.temperature,
                top_p=request.top_p,
                n=request.n,
                max_tokens=request.max_tokens,
                output_kind=RequestOutputKind.DELTA,
                extra_args=self.sampling_extra_args(req_id, request, prompt_tokens),
            )

            # Variables for timing. The agent sends one request at a time,
            # so the process-wide GC switch only covers this request's window.
            if GC_OFF_DURING_TIMING:
                gc.disable()
            start_time = time.perf_counter()
            first_token_time = None
            ttft = None
            # Store text for each completion (n completions)
            completions_text = [""] * request.n
            # Per-child (completion_output.index) first-token time and finish.
            child_ttft: dict = {}
            child_finish: dict = {}

            async def _stream_once() -> None:
                nonlocal first_token_time, ttft
                async for output in self.llm.generate(
                    prompt=TokensPrompt(prompt_token_ids=prompt_tokens),
                    sampling_params=sampling_params,
                    request_id=req_id,
                ):
                    # DELTA mode: one child per output, identified by its index
                    for completion_output in output.outputs:
                        i = completion_output.index
                        if i < len(completions_text):
                            chunk_text = completion_output.text
                            if chunk_text:
                                now = time.perf_counter()
                                if first_token_time is None:
                                    first_token_time = now
                                    ttft = first_token_time - start_time
                                    print(f"[INFO] TTFT: {ttft:.4f} seconds (req_id={req_id})")
                                completions_text[i] += chunk_text
                                child_ttft.setdefault(i, now - start_time)
                            if completion_output.finish_reason is not None:
                                child_finish[i] = completion_output.finish_reason

                    if output.finished:
                        break

            # Enforce a hard timeout for the whole streaming operation (e.g., 600s)
            try:
                await asyncio.wait_for(_stream_once(), timeout=600.0)
            finally:
                if GC_OFF_DURING_TIMING:
                    gc.enable()
            end_time = time.perf_counter()
            generation_time = end_time - start_time
            print(f"[INFO] Generation time: {generation_time:.4f} seconds for {len(prompt_tokens)} tokens (req_id={req_id})")
            if request.n and request.n > 1:
                emit_child_lines(req_id, request.n, child_ttft,
                                 dict(enumerate(completions_text)), child_finish)

            # Build choices from all completions
            choices = []
            for i, text in enumerate(completions_text):
                choices.append({
                    "index": i,
                    "message": {
                        "role": "assistant",
                        "content": text
                    },
                    "finish_reason": "stop"
                })
            
            # Calculate usage
            input_tokens = len(prompt_tokens)
            output_tokens = sum(len(text) for text in completions_text)
            
            # Create response
            response = ChatCompletionResponse(
                id=req_id,
                created=int(time.time()),
                model=request.model,
                choices=choices,
                usage={
                    "prompt_tokens": input_tokens,
                    "completion_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens,
                    "ttft": ttft,
                }
            )

            print(f"@@@@@ Response # of choices: {len(choices)}")
            sys.stdout.flush()

            # Log the request and response
            self.log_request(request, response, generation_time)

            # Write chunk distribution after each request
            self.write_chunk_distribution()

            return response

        except asyncio.TimeoutError:
            msg = f"Request {req_id} timed out after 600 seconds."
            print(f"[ERROR] {msg}")
            # Otherwise it keeps decoding under the agent's next request
            await self.llm.abort(request_id=req_id)
            raise HTTPException(status_code=500, detail=msg)
        except Exception as e:
            print(f"[ERROR] Error handling chat completion (req_id={req_id}), type: {type(e)}, message: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Generation error: {str(e)}")

    def load_mock_requests(self, mock_file: str) -> List[dict]:
        """Load mock requests from a JSON log file"""
        try:
            with open(mock_file, 'r') as f:
                logs = json.load(f)
            
            # Extract requests from logs
            requests = []
            for log_entry in logs:
                if 'request' in log_entry:
                    # Convert back to ChatCompletionRequest format
                    request_data = log_entry['request']
                    messages = [ChatMessage(role=msg['role'], content=msg['content']) 
                              for msg in request_data.get('messages', [])]
                    
                    mock_request = {
                        'request': ChatCompletionRequest(
                            model=request_data.get('model', self.model),
                            messages=messages,
                            temperature=request_data.get('temperature', 0.7),
                            top_p=request_data.get('top_p', 0.95),
                            n=request_data.get('n', 1),
                            max_tokens=request_data.get('max_tokens', 1000),
                            tools=request_data.get('tools'),
                            exact_repeat=request_data.get('exact_repeat'),
                        ),
                        'original_timestamp': log_entry.get('timestamp'),
                        'original_generation_time': log_entry.get('generation_time')
                    }
                    requests.append(mock_request)
            
            print(f"[MOCK] Loaded {len(requests)} requests from {mock_file}")
            return requests
            
        except Exception as e:
            print(f"[ERROR] Failed to load mock requests from {mock_file}: {e}")
            return []
    
    async def run_mock_experiment(self, mock_file: str):
        """Run a mock experiment by replaying requests from the log file"""
        print(f"[MOCK] Starting mock experiment with file: {mock_file}")

        # Fresh twin-disambiguation counter so occurrence counts restart
        # from zero for each experiment replayed by this server instance.
        reset_request_id_state()

        # Emit a one-line manifest capturing the run configuration and the
        # mock file's content fingerprint. Lets post-processing detect silent
        # drift if the mock file was regenerated between comparable runs.
        emit_run_manifest(
            mock_file=mock_file,
            model=self.model,
            extra={
                "blend_granularity": self.blend_granularity,
                "min_chunk_size": self.min_chunk_size,
                "use_disk": self.use_disk,
                "sibling_gate": self.sibling_gate,
                "route": self.route,
                "repeat_recompute_ratio": self.repeat_recompute_ratio,
                "lmcache_enable_blending": os.environ.get("LMCACHE_ENABLE_BLENDING"),
                "prefix_cache_stats": (
                    None if self.prefix_cache_stats is None else {
                        "block_size": self.prefix_cache_stats.block_size,
                        "capacity_tokens": self.prefix_cache_stats.capacity_tokens,
                    }
                ),
            },
        )

        # Load mock requests
        mock_requests = self.load_mock_requests(mock_file)
        if not mock_requests:
            print("[MOCK] No valid requests found, exiting mock mode")
            return

        # Sort by original timestamp if available
        mock_requests.sort(key=lambda x: x.get('original_timestamp', ''))

        print(f"[MOCK] Replaying {len(mock_requests)} requests...")

        total_original_time = 0
        total_mock_time = 0
        total_ttft = 0
        successful_requests = 0

        for i, mock_data in enumerate(mock_requests):
            request = mock_data['request']
            original_time = mock_data.get('original_generation_time', 0)
            original_timestamp = mock_data.get('original_timestamp', 'unknown')

            # Assign the stable content-derived ID before submission. Passing
            # it explicitly into ``handle_chat_completion_mock`` guarantees
            # the same string threads through vLLM, LMCache, and the profiler.
            req_id = compute_request_id(request)

            print(f"[MOCK] Processing request {i+1}/{len(mock_requests)} req_id={req_id} (original: {original_timestamp})")
            print(f"[MOCK] Request: {len(request.messages)} messages, max_tokens: {request.max_tokens}")

            try:
                # Process the request (TTFT will be measured and printed during generation)
                start_time = time.time()
                response = await self.handle_chat_completion_mock(
                    request, i, req_id=req_id
                )
                end_time = time.time()

                mock_time = end_time - start_time
                ttft = response.usage.get('ttft', None)
                if ttft is not None:
                    total_ttft += ttft

                total_mock_time += mock_time
                total_original_time += original_time
                successful_requests += 1

                print(f"[MOCK] Request {i+1} completed (req_id={req_id}):")
                print(f"  Original time: {original_time:.2f}s")
                print(f"  Mock time: {mock_time:.2f}s")
                print(f"  TTFT: {ttft:.4f}s" if ttft is not None else "  TTFT: N/A")  # Time To First Token
                print(f"  Speedup: {original_time/mock_time:.2f}x" if mock_time > 0 else "  Speedup: N/A")
                print(f"  Response tokens: {response.usage['completion_tokens']}")

            except Exception as e:
                print(f"[MOCK] Request {i+1} failed (req_id={req_id}): {e}")
            sys.stdout.flush()
        
        # Print summary
        print(f"\n[MOCK] Experiment Summary:")
        print(f"  Total requests: {len(mock_requests)}")
        print(f"  Successful: {successful_requests}")
        print(f"  Failed: {len(mock_requests) - successful_requests}")
        if successful_requests > 0:
            print(f"  Average original time: {total_original_time/successful_requests:.2f}s")
            print(f"  Average mock time: {total_mock_time/successful_requests:.2f}s")
            if total_ttft > 0:
                print(f"  Average TTFT: {total_ttft/successful_requests:.4f}s")  # Time To First Token
            if total_mock_time > 0:
                print(f"  Overall speedup: {total_original_time/total_mock_time:.2f}x")

    async def handle_chat_completion_mock(
        self,
        request: ChatCompletionRequest,
        rid: int,
        req_id: Optional[str] = None,
    ) -> ChatCompletionResponse:
        """Mock version of handle_chat_completion for mock mode with TTFT measurement.

        ``rid`` is the in-file index used for human-readable log messages.
        ``req_id`` is the stable content-derived ID that vLLM, LMCache, and
        the profiler use as the cross-component join key. If callers do not
        pass one (e.g. legacy call sites) we derive it here so the function
        stays robust.
        """
        if req_id is None:
            req_id = compute_request_id(request)
        print(f"@@@@@ Handling chat completion request {rid} req_id={req_id} of n = {request.n} (mock)")
        # Convert messages to tokenized prompt based on blend granularity
        if self.blend_granularity == "none":
            prompt_tokens: List[int] = self.messages_to_prompt_no_blend(request.messages)
        elif self.blend_granularity == "msg":
            prompt_tokens: List[int] = self.messages_to_prompt_blend_by_msg(request.messages)
        elif self.blend_granularity == "chunk":
            prompt_tokens: List[int] = self.messages_to_prompt_blend_by_chunk(request.messages)
        else:
            # Default to chunk if invalid granularity
            prompt_tokens: List[int] = self.messages_to_prompt_blend_by_chunk(request.messages)

        emit_request_mapping(
            req_id, request, prompt_token_count=len(prompt_tokens), mock_idx=rid
        )

        # Calculate prefix cache statistics before generation (if enabled)
        prefix_cache_request_stats: Optional[PrefixCacheRequestStats] = None
        if self.prefix_cache_stats is not None:
            prefix_cache_request_stats = self.prefix_cache_stats.get_request_cache_stats(prompt_tokens)
            # Print stats to stderr in similar format to TTFT
            print(f"[INFO] Prefix cache hit tokens: {prefix_cache_request_stats.hit_tokens}", file=sys.stderr)
            print(f"[INFO] Prefix cache hit ratio: {prefix_cache_request_stats.hit_ratio:.4f}", file=sys.stderr)
            sys.stderr.flush()

        # Create sampling parameters
        sampling_params = SamplingParams(
            temperature=request.temperature,
            top_p=request.top_p,
            n=request.n,
            max_tokens=request.max_tokens,
            output_kind=RequestOutputKind.DELTA,
            extra_args=self.sampling_extra_args(req_id, request, prompt_tokens),
        )

        # Variables for timing. Mock requests run one at a time, so the
        # process-wide GC switch only covers this request's window.
        if GC_OFF_DURING_TIMING:
            gc.disable()
        start_time = time.perf_counter()
        first_token_time = None
        ttft = None
        words = ""
        # Per-child (completion_output.index) first-token time, text, finish.
        child_ttft: dict = {}
        child_text: dict = {}
        child_finish: dict = {}

        async def _stream_once() -> None:
            nonlocal words, first_token_time, ttft
            async for output in self.llm.generate(
                prompt=TokensPrompt(prompt_token_ids=prompt_tokens),
                sampling_params=sampling_params,
                request_id=req_id,
            ):
                completion = output.outputs[0]  # DELTA mode: one child per output
                chunk_tokens = completion.text
                if chunk_tokens:
                    now = time.perf_counter()
                    if first_token_time is None:
                        first_token_time = now
                        ttft = first_token_time - start_time
                        print(f"[INFO] TTFT: {ttft:.4f} seconds (req_id={req_id})")
                    words += chunk_tokens
                    child_ttft.setdefault(completion.index, now - start_time)
                    child_text[completion.index] = (
                        child_text.get(completion.index, "") + chunk_tokens
                    )
                if completion.finish_reason is not None:
                    child_finish[completion.index] = completion.finish_reason
                if output.finished:
                    break

        try:
            # Enforce a hard timeout for the whole streaming operation (e.g., 300s)
            await asyncio.wait_for(_stream_once(), timeout=300.0)
            end_time = time.perf_counter()
            if GC_OFF_DURING_TIMING:
                gc.enable()
            generation_time = end_time - start_time
            print(f"[INFO] Generation time: {generation_time:.4f} seconds for {len(prompt_tokens)} tokens (req_id={req_id})")
            print(f"[INFO] Final output: {words}")
            if request.n and request.n > 1:
                emit_child_lines(req_id, request.n, child_ttft, child_text,
                                 child_finish)

            # Build choices (mock: duplicate same text n times)
            choices = []
            for i in range(request.n):
                choices.append({
                    "index": i,
                    "message": {"role": "assistant", "content": words},
                    "finish_reason": "stop",
                })

            # Mock usage accounting
            input_tokens = len(prompt_tokens)
            output_tokens = len(words) * request.n  # NOTE: mock approximation

            response = ChatCompletionResponse(
                id=req_id,
                created=int(time.time()),
                model=request.model,
                choices=choices,
                usage={
                    "prompt_tokens": input_tokens,
                    "completion_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens,
                    "ttft": ttft,
                },
            )

            print(f"@@@@@ Response # of choices: {len(choices)}")
            sys.stdout.flush()
            return response

        except asyncio.TimeoutError:
            msg = f"Request rid={rid} req_id={req_id} timed out after 300 seconds."
            print(f"[ERROR] {msg}")
            await self.llm.abort(request_id=req_id)
        except Exception as e:
            print(f"[ERROR] Error handling chat completion (req_id={req_id}), type: {type(e)}, message: {str(e)}")
            raise
        finally:
            # Timeout/error paths skip the gc.enable() above
            if GC_OFF_DURING_TIMING:
                gc.enable()

    async def handle_chat_completion_mock_v0(
        self,
        request: ChatCompletionRequest,
        rid: int,
        req_id: Optional[str] = None,
    ) -> ChatCompletionResponse:
        """Mock version of handle_chat_completion for mock mode with TTFT measurement"""
        if req_id is None:
            req_id = compute_request_id(request)
        print(f"@@@@@ Handling chat completion request {rid} req_id={req_id} of n = {request.n} (mock)")
        try:
            # Convert messages to tokenized prompt based on blend granularity
            if self.blend_granularity == "none":
                prompt_tokens = self.messages_to_prompt_no_blend(request.messages)
            elif self.blend_granularity == "msg":
                prompt_tokens = self.messages_to_prompt_blend_by_msg(request.messages)
            elif self.blend_granularity == "chunk":
                prompt_tokens = self.messages_to_prompt_blend_by_chunk(request.messages)
            else:
                # Default to chunk if invalid granularity
                prompt_tokens = self.messages_to_prompt_blend_by_chunk(request.messages)

            emit_request_mapping(
                req_id, request, prompt_token_count=len(prompt_tokens), mock_idx=rid
            )

            # Create sampling parameters
            sampling_params = SamplingParams(
                temperature=request.temperature,
                top_p=request.top_p,
                n=request.n,
                max_tokens=request.max_tokens,
                output_kind=RequestOutputKind.DELTA
            )

            # Generate response
            signal.signal(signal.SIGALRM, self.handle_timeout)
            signal.alarm(300)
            start_time = time.time()
            first_token_time = None
            words = ""
            ttft = None

            # Stream through the outputs to measure TTFT
            async for output in self.llm.generate(
                prompt=TokensPrompt(prompt_token_ids=prompt_tokens),
                sampling_params=sampling_params,
                request_id=req_id,
            ):
                chunk_tokens = output.outputs[0].text     # assumes single completion
                if chunk_tokens is not None:
                    if first_token_time is None and chunk_tokens != "":
                        first_token_time = time.time()
                        ttft = first_token_time - start_time
                        print(f"[INFO] TTFT: {ttft:.4f} seconds (req_id={req_id})")
                    words += chunk_tokens
                if output.finished:
                    break

            end_time = time.time()
            generation_time = end_time - start_time
            signal.alarm(0)

            print(f"[INFO] Generation time: {generation_time} seconds for {len(prompt_tokens)} tokens (req_id={req_id})")
            print(f"[INFO] Final output: {words}")

            choices = []
            for i in range(request.n):
                choices.append({
                    "index": i,
                    "message": {
                        "role": "assistant",
                        "content": words
                    },
                    "finish_reason": "stop"
                })

            # Calculate usage
            input_tokens = len(prompt_tokens)
            output_tokens = len(words) * request.n

            # Create response
            response = ChatCompletionResponse(
                id=req_id,
                created=int(time.time()),
                model=request.model,
                choices=choices,
                usage={
                    "prompt_tokens": input_tokens,
                    "completion_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens,
                    "ttft": ttft
                }
            )

            print(f"@@@@@ Response # of choices: {len(choices)}")

            return response

        except Exception as e:
            signal.alarm(0)
            print(f"[ERROR] Error handling chat completion (req_id={req_id}), type: {type(e)}, message: {str(e)}")
            raise e
    
    def run(self, host: str = "0.0.0.0", port: int = 8000):
        """Run the server"""
        uvicorn.run(self.app, host=host, port=port)
    
    def write_chunk_distribution(self):
        """Write chunk size distribution to file if enabled"""
        if self.chunk_dist_file and self.chunk_sizes:
            try:
                dist_data = {
                    "chunk_sizes": self.chunk_sizes,
                    "total_chunks": len(self.chunk_sizes),
                    "min_size": min(self.chunk_sizes),
                    "max_size": max(self.chunk_sizes),
                    "mean_size": sum(self.chunk_sizes) / len(self.chunk_sizes),
                    "min_chunk_size_setting": self.min_chunk_size
                }
                with open(self.chunk_dist_file, 'w') as f:
                    json.dump(dist_data, f, indent=2)
            except Exception as e:
                print(f"[WARNING] Failed to write chunk distribution: {e}")
    
    def __del__(self):
        """Cleanup when server is destroyed"""
        if hasattr(self, 'llm_context'):
            self.llm_context.__exit__(None, None, None)


def parse_args():
    parser = argparse.ArgumentParser(description="LMCache Blend Server")
    parser.add_argument(
        "--model",
        # default="mistralai/Mistral-7B-Instruct-v0.2",
        default="mistralai/Devstral-Small-2507",
        help="Model to use for inference"
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host to bind the server to"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind the server to"
    )
    parser.add_argument(
        "-d",
        "--use-disk",
        action="store_true",
        help="Use disk as LMCache backend"
    )
    parser.add_argument(
        "-b",
        "--blend-special-str",
        default=" # # ",
        help="Special separator for blending chunks"
    )
    parser.add_argument(
        "--log-file",
        default="~/chat_requests.json",
        help="Path to the JSON log file for request logging"
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Enable mock mode to replay requests from log file"
    )
    parser.add_argument(
        "--mock-file",
        help="Path to the JSON log file to replay in mock mode (required if --mock is set)"
    )
    parser.add_argument(
        "--enable-ttft",
        action="store_true",
        help="Enable TTFT (Time To First Token) measurement in non-mock mode"
    )
    parser.add_argument(
        "--blend-granularity",
        default="chunk",
        choices=["none", "msg", "chunk"],
        help="Blend granularity: 'none' for no blending (remove special strings), 'msg' for message-level blending, 'chunk' for chunk-level blending (default: chunk)"
    )
    parser.add_argument(
        "--enable-prefix-cache-stats",
        action="store_true",
        help="Enable prefix cache statistics tracking (theoretical upper bound on cache hits)"
    )
    parser.add_argument(
        "--prefix-cache-block-size",
        type=int,
        default=16,
        help="Block size for prefix cache statistics (default: 16, following vLLM convention)"
    )
    parser.add_argument(
        "--prefix-cache-capacity-tokens",
        type=int,
        default=0,
        help="LRU capacity of the simulated prefix cache, in tokens (default: 0, unlimited)"
    )
    parser.add_argument(
        "--min-chunk-size",
        type=int,
        default=0,
        help="Minimum chunk size (in tokens) before adding blend tokens. Chunks smaller than this will be accumulated. (default: 0, meaning every chunk gets blend tokens)"
    )
    parser.add_argument(
        "--chunk-dist-file",
        type=str,
        default=None,
        help="Path to write chunk size distribution (JSON format). Only used with chunk blend granularity."
    )
    parser.add_argument(
        "--sibling-gate",
        default="leader",
        choices=SIBLING_GATE_MODES,
        help="Admission policy for the children of an n>1 request "
             "(sibling_gate.py). 'leader' (default): child 0 is admitted alone "
             "and its siblings wait until its prefill is done, so the first "
             "step always holds 1 child. 'all': wait until all n children "
             "arrived, then admit them together. 'observe': stock scheduling, "
             "[SIBLING_GATE] logging only. 'off': stock vLLM scheduler class."
    )
    parser.add_argument(
        "--route",
        default="off",
        choices=["off", "hint", "digest"],
        help="Reuse path per request (blend mode only). 'off' (default): "
             "blend every request. 'hint': exact repeats, as flagged by the "
             "client's exact_repeat field (also read from a replayed trace), "
             "use their stored chunks as they are; the rest blend. 'digest': "
             "the same, but the server flags a prompt as an exact repeat when "
             "it has been sent before. One [ROUTE] line per request."
    )
    parser.add_argument(
        "--repeat-recompute-ratio",
        type=float,
        default=0.0,
        help="Recompute ratio for requests routed as exact repeats (default "
             "0: recompute only the separators between stored chunks)."
    )

    return parser.parse_args()


def main():
    args = parse_args()
    
    # Validate mock mode arguments
    if args.mock and not args.mock_file:
        print("Error: --mock flag requires --mock-file to be specified")
        return
    if args.route != "off" and not (args.mock or args.enable_ttft):
        print("Error: --route needs --mock or --enable-ttft")
        return
    
    # Create and run server
    server = BlendServer(
        model=args.model,
        use_disk=args.use_disk,
        blend_special_str=args.blend_special_str,
        log_file=args.log_file,
        enable_ttft=args.enable_ttft,
        blend_granularity=args.blend_granularity,
        enable_prefix_cache_stats=args.enable_prefix_cache_stats,
        prefix_cache_block_size=args.prefix_cache_block_size,
        prefix_cache_capacity_tokens=args.prefix_cache_capacity_tokens,
        min_chunk_size=args.min_chunk_size,
        chunk_dist_file=args.chunk_dist_file,
        sibling_gate=args.sibling_gate,
        route=args.route,
        repeat_recompute_ratio=args.repeat_recompute_ratio,
    )

    print(f"Starting LMCache Blend Server on {args.host}:{args.port}")
    print(f"Model: {args.model}")
    print(f"Use disk: {args.use_disk}")
    print(f"Blend special string: {args.blend_special_str}")
    print(f"Blend granularity: {args.blend_granularity}")
    print(f"Request log file: {args.log_file}")
    print(f"TTFT measurement enabled: {args.enable_ttft}")
    print(f"Prefix cache stats enabled: {args.enable_prefix_cache_stats}")
    if args.enable_prefix_cache_stats:
        print(f"Prefix cache block size: {args.prefix_cache_block_size}")
        print(f"Prefix cache capacity (tokens, 0 = unlimited): {args.prefix_cache_capacity_tokens}")
    print(f"Min chunk size: {args.min_chunk_size}")
    print(f"Sibling gate: {args.sibling_gate}")
    print(f"Route: {args.route} (exact-repeat recompute ratio {args.repeat_recompute_ratio})")
    if args.chunk_dist_file:
        print(f"Chunk distribution file: {args.chunk_dist_file}")
    
    if args.mock:
        print(f"Mock mode enabled - replaying requests from: {args.mock_file}")
        import asyncio
        asyncio.run(server.run_mock_experiment(args.mock_file))
    else:
        emit_run_manifest(
            mock_file=None,
            model=args.model,
            extra={
                "blend_granularity": args.blend_granularity,
                "min_chunk_size": args.min_chunk_size,
                "use_disk": args.use_disk,
                "sibling_gate": args.sibling_gate,
                "route": args.route,
                "repeat_recompute_ratio": args.repeat_recompute_ratio,
                "lmcache_enable_blending": os.environ.get("LMCACHE_ENABLE_BLENDING"),
                "log_file": server.log_file,
                "enable_ttft": args.enable_ttft,
            },
        )
        server.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main() 