from abc import ABC, abstractmethod
import copy
from typing import List, Tuple

from mixserve.config import ContextStageSchedConfig, ParallelConfig
from mixserve.logger import init_logger
from mixserve.request import Request, BatchedRequests, MigratingRequest
from mixserve.block_manager import BlockManager

logger = init_logger(__name__)
#all functions for chunked prefill contains "chunk" in the function name

class ContextStageScheduler(ABC):
    """
    ContextStageScheduler: The abstract class for a context scheduler.
    
    It should maintain all the requests in the current systems, and support two basic ops:
        - add_request: Add a newly arrived request into the waiting queue
        - get_next_batch_and_pop: Get the next batch for the context stage, and 
          pop the requests in the batch from the waiting queue.
    
    This scheduler is much simpler than DecodingStageScheduler since one request
    will only be processed by one context stage.      
    """

    @abstractmethod
    def add_request(self, request: Request) -> None:
        """
        Add a request to the scheduler.
        """
        raise NotImplementedError()

    @abstractmethod
    def abort_request(self, request_id: int) -> None:
        """
        Cancel a request from the scheduler.
        """
        raise NotImplementedError()

    @abstractmethod
    def get_next_batch_and_pop(self) -> BatchedRequests:
        """
        Get a batch of requests for the execution of next iteration and
        pop the requests in the batch from the waiting queue.
        """
        raise NotImplementedError()

    @abstractmethod
    def get_num_waiting_requests(self) -> int:
        """
        Get the number of requests that are waiting for processing.
        """
        raise NotImplementedError()

    @abstractmethod
    def print_status(self) -> None:
        """
        Print the status of the scheduler.
        """
        raise NotImplementedError()
    @abstractmethod
    def schedule_chunked_prefill(self)->BatchedRequests:
        raise NotImplementedError()
    
    def on_finish_requests(self, batch: BatchedRequests) -> None:
        """
        Callback function when a batch of requests finish the context stage.
        """
        pass
    
    def on_request_migrated(self, migrated_request: MigratingRequest) -> None:
        """
        Callback function when a request is migrated to the decoding stage
        """
        pass
    
    def post_process(self) -> None:
        """
        Post process after each iteration. ContextEventLoop will call this
        function after each iteration.
        """
        pass


class ContextStageFCFSScheduler(ContextStageScheduler):
    """
    A first-come-first-serve scheduler.
    """

    def __init__(
        self,
        sched_config: ContextStageSchedConfig, 
        parallel_config: ParallelConfig,
        block_manager: BlockManager):
        
        assert (
            sched_config.policy == "fcfs"
        ), f"can not initialize a FCFS scheduler with policy {sched_config.policy}"
        self.sched_config:ContextStageSchedConfig = sched_config
        # If the current batch is full, the requests will be put into the waiting queue.
        self.waiting_queue:List[Request] = []
        # If requests can still be decoded locally,the requests will be put into the running
        self.running_queue:List[Request]=[]
        self.parallel_config: List[Request] = copy.deepcopy(parallel_config)
        self.block_manager = block_manager
        # Requests that finished the context stage but are not accepted by the decoding stage.
        self.unaccepted_queue: List[Request] = []
        # The number of on-the-fly (i.e. processing) request blocks
        # Adds when calling get_next_batch_and_pop()
        # Subtracts when calling on_finish_requests()
        self.num_on_fly_request_block = 0
        
    def add_request(self, request: Request) -> None:
        """
        Add a request to the scheduler.
        """
        self.waiting_queue.append(request)

    def abort_request(self, request_id: int) -> None:
        """
        Cancel a request from the scheduler.
        """
        for i, request in enumerate(self.waiting_queue):
            if request.request_id == request_id:
                del self.waiting_queue[i]
                return

    def _get_block_needed(self, length: int):
        block_size = self.block_manager.cache_config.block_size
        return (length + block_size - 1) // block_size
    '''adapt from vllm,find out the logic and '''
    
    def schedule_chunked_prefill(self)->BatchedRequests:
        next_batch=BatchedRequests()
        def _check_add_decode(req:Request)->bool:
            #To ensure TPOT,decode should be scheduled first
            assert len(req.generated_token_ids)!=0,'only schedule decode requests!'
            return (#Limit 1.batch size
                len(next_batch)<self.sched_config.max_batch_size 
                    ) and (#Limit 2.tokens per batch
                next_batch.get_num_current_input_tokens()<self.sched_config.chunk_size
            )and(#Limit 3. blocks needed
                  sum([
                    self._get_block_needed(len(req.prompt_token_ids)+req.get_output_len())
                    for req in next_batch.requests + [req]
                ]) +
                sum([
                    self._get_block_needed(len(req.prompt_token_ids)+req.get_output_len())
                    for req in self.unaccepted_queue
                ]) +
                self.num_on_fly_request_block 
                <= self.block_manager.max_num_gpu_blocks
            )
            
        def _check_add_prefill(req:Request)->bool:
            assert len(req.generated_token_ids)==0,'only schedule prefill requests!'
            return (#Limit 1.batch size
                len(next_batch)<self.sched_config.max_batch_size 
                    ) and (#Limit 2.tokens per batch
                (
                    #Situation 1.all remained prompt tokens can be added to the batch
                    (next_batch.get_num_current_input_tokens()+req.get_uncomputed_len()<=self.sched_config.chunk_size) 
                    or 
                    #Situation 2.some prompt tokens can be added to the batch
                    (
                    next_batch.get_num_current_input_tokens()<self.sched_config.chunk_size and
                    next_batch.get_num_current_input_tokens()+req.get_uncomputed_len()>self.sched_config.chunk_size
                    )
                )
            )and(#Limit 3. blocks needed
                  sum([
                    self._get_block_needed(len(req.prompt_token_ids)) if req.is_context_stage() else self._get_block_needed(len(req.prompt_token_ids)+len(req.generated_token_ids))
                    for req in next_batch.requests + [req]
                ]) +
                sum([
                    self._get_block_needed(len(req.prompt_token_ids)+len(req.generated_token_ids))
                    for req in self.unaccepted_queue
                ]) +
                self.num_on_fly_request_block 
                <= self.block_manager.max_num_gpu_blocks
            )
        '''scheduler decoding requests first'''
        i = 0
        while i < len(self.running_queue):
            request = self.running_queue[i]
            if _check_add_decode(request) and request.get_output_len() < request.local_token:
                next_batch.add_request(request)
                self.running_queue.pop(i)  
            else:
                i += 1  
        while len(self.waiting_queue) > 0:
            request = (copy.deepcopy(self.waiting_queue[0]))
            if _check_add_prefill(request):
                if (next_batch.get_num_current_input_tokens()+request.get_uncomputed_len()<=self.sched_config.chunk_size):
                    #if the whole sentence can be added,then add it
                    request.set_to_be_prefilled_tokens(request.get_uncomputed_len())
                    next_batch.add_request(request)
                    self.waiting_queue.pop(0)
                else:
                    #if only part of it can be prefilled,truncate it,record computed tokens
                    num_to_be_computed_tokens=self.sched_config.chunk_size-next_batch.get_num_current_input_tokens()          
                    self.waiting_queue[0].add_computed_tokens(num_to_be_computed_tokens)
                    request.set_to_be_prefilled_tokens(num_to_be_computed_tokens)
                    next_batch.add_request(request)
                    break
            else:
                break
        
        
        next_batch.on_fly_blocks = sum([
                                self._get_block_needed(
                                    req.get_computed_tokens() + req.prefill_token_this_iteration
                                ) if req.is_context_stage() else self._get_block_needed(
                                    req.get_input_len() + len(req.generated_token_ids)
                                )
                                - self.block_manager.get_allocated_num_blocks(req.request_id)
                                for req in next_batch.requests
                            ])
        self.num_on_fly_request_block += next_batch.on_fly_blocks
        return next_batch
    
    def get_next_batch_and_pop(self) -> BatchedRequests:
        """
        Get the next batch for the context stage in a FCFS-like manner, and pop them
        """
        next_batch = BatchedRequests()

        def _check_add_to_cur_batch(request: Request) -> bool:
            """
            Check whether the request can be added to the current batch.
            """
            return (
                # Limit 1. batch size
                len(next_batch) < self.sched_config.max_batch_size
            ) and (
                # Limit 2. tokens per batch
                next_batch.get_num_input_tokens()
                + request.get_num_input_tokens()
                <= self.sched_config.max_tokens_per_batch
            ) and (
                # Limit 3. GPU blocks
                sum([
                    self._get_block_needed(len(req.prompt_token_ids))
                    for req in next_batch.requests + [request]
                ]) +
                sum([
                    self._get_block_needed(len(req.prompt_token_ids))
                    for req in self.unaccepted_queue
                ]) +
                self.num_on_fly_request_block 
                <= self.block_manager.max_num_gpu_blocks
            )
    
        while len(self.waiting_queue) > 0:
            request = self.waiting_queue[0]
            if _check_add_to_cur_batch(request):
                next_batch.add_request(request)
                self.waiting_queue.pop(0)
            else:
                break
        
        
        next_batch.on_fly_blocks=sum([
            self._get_block_needed(req.get_input_len())
            for req in next_batch.requests
        ])
        self.num_on_fly_request_block += next_batcg.on_fly_blocks
        return next_batch

    def on_finish_requests(self, batch: BatchedRequests):
        self.num_on_fly_request_block -= batch.on_fly_blocks 
        
    def add_unaccepted_reqeust(self,request:Request):
        self.unaccepted_queue.append(request)
    def on_request_migrated(self, migrated_request: MigratingRequest):
        for i, request in enumerate(self.unaccepted_queue):
            if request.request_id == migrated_request.req.request_id:
                del self.unaccepted_queue[i]
                return
            
    def get_num_waiting_requests(self) -> int:
        return len(self.waiting_queue)

    def __repr__(self) -> str:
        return (
            f"FCFS(max_batch_size={self.sched_config.max_batch_size}, "
            f"max_tokens_per_batch={self.sched_config.max_tokens_per_batch})"
        )
    
    def print_status(self):
        logger.info(f"(context) {len(self.waiting_queue)} waiting, {len(self.unaccepted_queue)} finished but unaccepted, {self.num_on_fly_request_block} blocks occupied by on-the-fly requests")

def get_context_stage_scheduler(
    sched_config: ContextStageSchedConfig,
    parallel_config: ParallelConfig,
    block_manager: BlockManager
) -> ContextStageScheduler:
    if sched_config.policy == "fcfs":
        return ContextStageFCFSScheduler(sched_config, parallel_config, block_manager)
    else:
        raise NotImplementedError(f"Unknown context scheduler policy {sched_config.policy}")
    