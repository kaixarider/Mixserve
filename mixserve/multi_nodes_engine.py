import time
import copy
from typing import List, Optional, Tuple, Dict, AsyncGenerator,Callable
import asyncio
import math
import argparse

import ray
from ray.util.placement_group import PlacementGroup

from mixserve.config import (
    ModelConfig, 
    ParallelConfig, 
    CacheConfig, 
    ContextStageSchedConfig,
    DecodingStageSchedConfig
)
from mixserve.logger import init_logger
from mixserve.request import (
    SamplingParams,
    Request,
    create_request,
)
from mixserve.tokenizer import get_tokenizer
from mixserve.utils import Counter
from mixserve.single_stage_engine import (
    StepOutput,
    ContextStageLLMEngine,
    DecodingStageLLMEngine
)
from mixserve.lifetime import LifetimeEvent, LifetimeEventType

logger = init_logger(__name__)

class multinodes_LLMEngine:
    def __init__(
        self,
        model_config: ModelConfig,
        context_parallel_configs: List[ParallelConfig],
        decoding_parallel_configs: List[ParallelConfig],
        context_sched_configs: List[ContextStageSchedConfig],
        decoding_sched_configs: List[DecodingStageSchedConfig],
        cache_config: CacheConfig,
        profiling: bool = False
    ):
        self.model_config:ModelConfig = model_config
        self.cache_config:CacheConfig = cache_config
        self.request_counter = Counter()
        self.tokenizer = get_tokenizer(
            model_config.tokenizer,
            tokenizer_mode=model_config.tokenizer_mode,
            trust_remote_code=model_config.trust_remote_code,
        )

        self.bridge_queue = asyncio.Queue()
        self.context_engines: List[ContextStageLLMEngine] = []
        self.decoding_engines: List[DecodingStageLLMEngine] = []
        self.request_to_context_engine: Dict[int, int] = {}
        self.request_to_decode_engine: Dict[int, int] = {}
        self.decode_input_queues: List[asyncio.Queue] = []

        logger.info("Initializing placement groups")
        placement_groups = self._init_placement_groups(context_parallel_configs, decoding_parallel_configs)

        for i, (ctx_cfg, sched_cfg) in enumerate(zip(context_parallel_configs, context_sched_configs)):
            ctx_engine = ContextStageLLMEngine(
                self.bridge_queue,
                model_config,
                ctx_cfg,
                cache_config,
                sched_cfg,
                placement_groups,
                self._on_new_step_output_callback,
                self._on_new_lifetime_event_callback,
                request_finish_callback=self._request_finish_callback,
                profiling=False
            )
            self.context_engines.append(ctx_engine)

        for i, (dec_cfg, sched_cfg) in enumerate(zip(decoding_parallel_configs, decoding_sched_configs)):
            input_queue = asyncio.Queue()
            self.decode_input_queues.append(input_queue)
            dec_engine = DecodingStageLLMEngine(
                input_queue,
                model_config,
                dec_cfg,
                cache_config,
                sched_cfg,
                placement_groups,
                self.context_engines[0].clear_migrated_blocks_callback,
                self._on_new_step_output_callback,
                self._on_new_lifetime_event_callback,
                request_finish_callback=self._request_finish_callback,
                profiling=False
            )
            self.decoding_engines.append(dec_engine)

        self.request_outputs: Dict[int, asyncio.Queue[StepOutput]] = {}
        self.request_lifetime_events: Dict[int, List[LifetimeEvent]] = {}
        self.engine_initialized = False
    
    def set_target(self, request_id: int, context_instance_id: int, decode_instance_id: int):
        self.request_to_context_engine[request_id] = context_instance_id
        self.request_to_decode_engine[request_id] = decode_instance_id
        
    def set_request_finish_callback(self, callback: Callable[[int], None]):
        self._request_finish_callback = callback
        
    def _on_new_step_output_callback(self, request_id: int, step_output: StepOutput):
        self.request_outputs[request_id].put_nowait(step_output)

    def _on_new_lifetime_event_callback(self, request_id: int, event: LifetimeEvent, dont_add_if_dup: bool = False):
        if dont_add_if_dup and \
            len(self.request_lifetime_events[request_id]) > 0 and \
            self.request_lifetime_events[request_id][-1].event_type == event.event_type:
            return
        self.request_lifetime_events[request_id].append(event)

    def _init_placement_groups(self, context_configs: List[ParallelConfig], decoding_configs: List[ParallelConfig]) -> List[PlacementGroup]:
        placement_groups = []
        for cfg in context_configs + decoding_configs:
            pp = cfg.pipeline_parallel_size
            tp = cfg.tensor_parallel_size
            workers = pp * tp
            pg = ray.util.placement_group([{"GPU": 1}] * workers, strategy="STRICT_PACK")
            ray.get(pg.ready(), timeout=1000)
            placement_groups.append(pg)
        return placement_groups

    async def initialize(self):
        await asyncio.gather(
            *[e.initialize() for e in self.context_engines],
            *[e.initialize() for e in self.decoding_engines]
        )
        await asyncio.gather(*[
            dec.register_kvcache_mem_handles(
                self.context_engines[0].parallel_config,
                self.context_engines[0].kv_cache_mem_handles
            ) for dec in self.decoding_engines
        ])
        self.engine_initialized = True

    async def start_all_event_loops(self):
        logger.info("Starting all LLMEngine event loops")
        assert self.engine_initialized
        await asyncio.gather(
            *[e.start_event_loop() for e in self.context_engines],
            *[e.start_event_loop() for e in self.decoding_engines],
            self._start_dispatcher_loop(),
            self._start_my_event_loop()
        )

    async def _start_dispatcher_loop(self):
        while True:
            req = await self.bridge_queue.get()
            decode_id = self.request_to_decode_engine.get(req.request_id, req.request_id % len(self.decoding_engines))
            await self.decode_input_queues[decode_id].put(req)

    async def _start_my_event_loop(self):
        pass

    async def generate(self, prompt, prompt_token_ids, sampling_params, arrival_time=None, request_id=None):
        assert self.engine_initialized
        req = create_request(prompt, prompt_token_ids, sampling_params, self.request_counter, self.tokenizer, arrival_time, request_id)
        self.request_outputs[req.request_id] = asyncio.Queue()
        self.request_lifetime_events[req.request_id] = []
        self._on_new_lifetime_event_callback(req.request_id, LifetimeEvent(LifetimeEventType.Issued))

        context_id = self.request_to_context_engine.get(req.request_id, req.request_id % len(self.context_engines))
        self.context_engines[context_id].add_request(req)

        while True:
            try:
                step_output = await self.request_outputs[req.request_id].get()
            except (asyncio.CancelledError, GeneratorExit):
                return
            yield step_output
            if step_output.is_finished:
                break
        del self.request_outputs[req.request_id]

    def abort_request(self, request_id: int):
        for engine in self.context_engines + self.decoding_engines:
            engine.abort_request(request_id)

    def _remote_call_all_workers(self, func_name: str, *args):
        return ray.get(self._remote_call_all_workers_async(func_name, *args))

    def _remote_call_all_workers_async(self, func_name: str, *args):
        handlers = []
        for engine in self.context_engines + self.decoding_engines:
            handlers += engine._remote_call_all_workers_async(func_name, *args)
        return handlers

    async def dispatch_request_to_decode_engine(self, request):
        raise NotImplementedError("You should implement dispatching strategy here")