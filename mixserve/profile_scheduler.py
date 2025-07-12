from abc import ABC, abstractmethod
import copy
from typing import List, Callable, Tuple

from mixserve.config import ContextStageSchedConfig, ParallelConfig
from mixserve.logger import init_logger
from mixserve.request import Request, BatchedRequests, MigratingRequest
from mixserve.block_manager import BlockManager

logger = init_logger(__name__)
class ProfileFCFSScheduler:
    '''
    It is called when profiling data is needed.
    It executes prefill first then decode locally to get the operator information in different parallal scale.
    '''
    def __init__(
        self,
        sched_config: ContextStageSchedConfig,#profile scheduler's logic is similar to contextstage scheduler
        parallel_config: ParallelConfig,
        block_manager: BlockManager
    ):
        self.sched_config = sched_config
        self.parallel_config = parallel_config
        self.block_manager = block_manager
        
        self.prefill_queue: List[Request] = []
        self.decoding_queue: List[Request] = [] 
        self.num_on_fly_blocks = 0

    def add_request(self, request: Request) -> None:
        if len(request.generated_token_ids) == 0:
            self.prefill_queue.append(request)
        else:
            self.decoding_queue.append(request)

    def abort_request(self, request_id: int) -> None:
        
        for i, req in enumerate(self.prefill_queue):
            if req.request_id == request_id:
                del self.prefill_queue[i]
                return

        for i, req in enumerate(self.decoding_queue):
            if req.request_id == request_id:
                del self.decoding_queue[i]
                return

    def _get_block_needed(self, request: Request) -> int:
        
        block_size = self.block_manager.cache_config.block_size
        total_tokens = len(request.prompt_token_ids) + len(request.generated_token_ids)
        return (total_tokens + block_size - 1) // block_size

    def get_next_batch_and_pop(self) -> BatchedRequests:
        next_batch = BatchedRequests()
        def _check_add_request(req: Request) -> bool:
           
            if len(next_batch) >= self.sched_config.max_batch_size:
                return False

            current_tokens = next_batch.get_num_input_tokens()
            new_tokens = req.get_num_input_tokens()
            if current_tokens + new_tokens > self.sched_config.max_tokens_per_batch:
                return False
            
            
            current_blocks = sum(self._get_block_needed(r) for r in next_batch.requests)
            new_blocks = self._get_block_needed(req)
            if (current_blocks + new_blocks + self.num_on_fly_blocks 
                > self.block_manager.max_num_gpu_blocks):
                return False
            
            return True


        if self.prefill_queue:
            prefill_indices = []
            for i, req in enumerate(self.prefill_queue):
                if _check_add_request(req):
                    req.prefill_token_this_iteration=len(req.get_input_tokens_ids())
                    next_batch.add_request(req)
                    prefill_indices.append(i)
                    if len(next_batch) >= self.sched_config.max_batch_size:
                        break
            for i in reversed(prefill_indices):
                del self.prefill_queue[i]

        
        else:
            decode_indices = []
            for i, req in enumerate(self.decoding_queue):
                if _check_add_request(req):
                    next_batch.add_request(req)
                    decode_indices.append(i)
                    
                    if len(next_batch) >= self.sched_config.max_batch_size:
                        break
            
            
            for i in reversed(decode_indices):
                del self.decoding_queue[i]

        
        self.num_on_fly_blocks += sum(self._get_block_needed(req) for req in next_batch.requests)
        return next_batch

    def on_finish_requests(self, batch: BatchedRequests) -> None:
        
        for req in batch.requests:
            if req.is_finished:
                self.num_on_fly_blocks -= sum(self._get_block_needed(req) for req in batch.requests)
            else:
                self.decoding_queue.append(req)
            
                
    def print_status(self) -> None:
        logger.info(
            f"(profile) Prefill queue: {len(self.prefill_queue)}, "
            f"Decode queue: {len(self.decoding_queue)}, "
            f"On-fly blocks: {self.num_on_fly_blocks}"
        )
    def __repr__(self) -> str:
        return (
            f"StrictOrderProfileScheduler(max_batch_size={self.sched_config.max_batch_size}, "
            f"max_tokens_per_batch={self.sched_config.max_tokens_per_batch})"
        )

def get_profile_stage_scheduler(
    sched_config: ContextStageSchedConfig,
    parallel_config: ParallelConfig,
    block_manager: BlockManager
) -> ProfileFCFSScheduler:
    if sched_config.policy == "fcfs":
        return ProfileFCFSScheduler(sched_config,parallel_config,block_manager)