from typing import Dict,List,Optional
from sklearn.linear_model import LinearRegression
from dataclasses import dataclass
from abc import abstractmethod,ABC
import numpy as np
import argparse
from mixserve import OfflineLLM, SamplingParams
from mixserve.config import (
    ModelConfig,
    DisaggParallelConfig,
    ParallelConfig,
    CacheConfig,
    ContextStageSchedConfig,
    DecodingStageSchedConfig
)

def create_chunk_num(x, y)->np.array:
    if x == 0:
        raise ValueError("x can't be 0")
    if y % x == 0:
        a = y // x
        return np.full(a, x)
    else:
        a = y // x
        b = y % x
        return np.append(np.full(a, x), b)
@dataclass
class Prompt_struct:
    input_length:int
    output_length:int

class Predictor(ABC):
    attention_formulae:Dict[int,LinearRegression]
    GEMM_formulae:Dict[int,LinearRegression]
    MoE_formulae:Dict[int,LinearRegression]
    def __init__(self,attention_formulae:Dict[int,LinearRegression],GEMM_formulae:Dict[int,LinearRegression],MoE_formulae:Dict[int,LinearRegression])->None:
        self.attention_formulae=attention_formulae
        self.GEMM_formulae=GEMM_formulae
        self.MoE_formulae=MoE_formulae
    
    def update_formula(self,instance_id:int,attention_formula:LinearRegression,GEMM_formula:LinearRegression,MoE_formula:LinearRegression)->None:
        self.attention_formulae.update([instance_id,attention_formula])
        self.GEMM_formulae.update([instance_id,GEMM_formula])
        self.MoE_formulae.update([instance_id,MoE_formula])
    
class TTFT_predictor(Predictor):
    def __init__(self, attention_formulae, GEMM_formulae, MoE_formulae):
        super().__init__(attention_formulae, GEMM_formulae, MoE_formulae)
    def predict_TTFT(self,instance_id:int,token_nums:np.array)->float:
        '''predict TTFT
        TTFT contains calculation time and waiting time. token_nums is the number of groups obtained by dividing the current token number 
        to be processed by the chunksize.The size of token_nums is  (⌈token_num/chunksize⌉,min(chunksize,token_num in the batch)).
        '''
        attn_formula=self.attention_formulae.get(instance_id)
        GEMM_formula=self.GEMM_formulae.get(instance_id)
        MoE_formula=self.MoE_formulae.get(instance_id)
        assert attn_formula is not None and GEMM_formula is not None and MoE_formula is not None,f"Error!Instance {instance_id} hasn't been profiled!"
        
        attn_duration=attn_formula.predict(token_nums)
        GEMM_duration=GEMM_formula.predict(token_nums)
        MoE_duration=MoE_formula.predict(token_nums)
        return np.sum(attn_duration+GEMM_duration+MoE_duration)
    
    def predict_all_TTFT(self,instance_ids:List[int],budget:Dict[int,int],chunk_size:int)->Dict[int,float]:
        TTFT_pred:Dict[int,float]={}
        for instance_id in instance_ids:
            token_num=budget.get(instance_id)
            assert budget is not None,f"Error!Instance {instance_id} is not registered!"
            token_nums=create_chunk_num(chunk_size,token_num)
            TTFT_pred[instance_id,self.predict_TTFT(instance_id,token_nums)]
        return TTFT_pred
class TPOT_predictor(Predictor):
    def __init__(self, attention_formulae, GEMM_formulae, MoE_formulae):
        super().__init__(attention_formulae, GEMM_formulae, MoE_formulae)
    
    def predict_TPOT(self,instance_id:int,requests:List[Prompt_struct])->float:
        batchsize=len(requests)
        input_avg=sum([request.input_length for request in requests])/len(requests)
        output_avg=sum([request.output_length for request in requests])/len(requests)
        
        attn_formula=self.attention_formulae.get(instance_id)
        GEMM_formula=self.GEMM_formulae.get(instance_id)
        MoE_formula=self.MoE_formulae.get(instance_id)
        assert attn_formula is not None and GEMM_formula is not None and MoE_formula is not None,f"Error!Instance {instance_id} hasn't been profiled!"
        X = np.column_stack((input_avg, output_avg, batchsize))
        attn_duration=attn_formula.predict(X)
        GEMM_duration=GEMM_formula.predict(np.array([[batchsize]]))
        MoE_duration=MoE_formula.predict(np.array([[batchsize]]))
        return np.sum(attn_duration+GEMM_duration+MoE_duration)
    
    def predict_all_TPOT(self,instance_ids:List[int],budget:Dict[int,List[Prompt_struct]])->Dict[int,float]:
        TPOT:Dict[int,float]={}
        for instance_id in instance_ids:
            requests=budget.get(instance_id)
            assert requests is not None,f"Error instance {instance_id} is not registered!"
            tpot=self.predict_TPOT(instance_id,requests)
            TPOT[instance_id]=tpot
        return TPOT
                
class router:
    prefill_instance:List[int]
    decode_instance:List[int]
    ttft_predictor:Optional[TTFT_predictor]=None
    tpot_predictor:Optional[TPOT_predictor]=None
    def __init__(self,prefill_instance:List[int],decode_instance:List[int]):
        self.prefill_instance=prefill_instance
        self.decode_instance=decode_instance
    
    def profile(self):
        parser = argparse.ArgumentParser()
        parser.add_argument('--model', type=str, help='The model to use', default='/home/wsy/workspace/llm/model/Llama-2-7b-hf')
        args = parser.parse_args()

        # Sample prompts.
        prompts = [
            "Life blooms like a flower. Far away or by the road. Waiting",
            "A quick brown fox",
            "Artificial intelligence is",
            "To be or not to be,",
            "one two three four"
        ]

        # Create a sampling params object.
        sampling_params = SamplingParams(
            temperature=0.8, top_p=0.95, max_tokens=64, stop=["\n"]
        )

        # Create an LLM for offline inference.
        llm = OfflineLLM(
            model_config=ModelConfig(
                model=args.model,
                tokenizer=None
            ),
            disagg_parallel_config=DisaggParallelConfig(
                context=ParallelConfig(
                    tensor_parallel_size=1,
                    pipeline_parallel_size=1
                ),
                decoding=ParallelConfig(
                    tensor_parallel_size=1,
                    pipeline_parallel_size=1
                )
            ),
            cache_config=CacheConfig(
                block_size=16,
                max_num_blocks_per_req=1024,
                gpu_memory_utilization=0.9,
                cpu_swap_space=1.0
            ),
            context_sched_config=ContextStageSchedConfig(
                policy="fcfs",
                max_batch_size=4,
                max_tokens_per_batch=16384
            ),
            decoding_sched_config=DecodingStageSchedConfig(
                policy="fcfs",
                max_batch_size=4,
                max_tokens_per_batch=16384
            ),
            
        )

        # Generate texts from the prompts. The output is a list of Request objects
        # that contain the prompt, generated text, and other information.
        outputs = llm.generate(prompts=prompts, sampling_params=sampling_params)