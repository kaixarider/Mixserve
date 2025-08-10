"""
Benchmark DistServe on a batch of requests, which have identical input&output length,
execute different frames in different environment
"""
import sys, os, math
import random
import torch
import asyncio
import numpy as np

from structs import *
from run_test_params import run_test_params
from run_test_params_async import run_test_params_async
model_dir="/data0/model/Llama-3-8B-Instruct"
example_testing_params = [
    TestParamGroup(
        worker_param = WorkerParam(
            model_dir=model_dir,
            model_name=model_dir.rsplit('/', 1)[-1].replace('-', '_') ,
            tp_world_size = 2,
            max_req_num = 1024,
            max_seq_len = 2048,
            use_dummy_weights = True
        ),
        input_params = [
            InputParam(
                batch_size = 10,
                input_len = 6,
                output_len = 16,
            )
        ]
    )
]

def get_profiling_params() -> list[TestParamGroup]:
    return [
        TestParamGroup(
            worker_param = WorkerParam(
                model_dir = model,
                model_name=model.rsplit('/', 1)[-1].replace('-', '_'),
                tp_world_size = tp_world_size,
                max_req_num = 256,
                max_seq_len = 2048,
                use_dummy_weights = True
            ),
            input_params = [
                InputParam(
                    batch_size = batch_size,
                    input_len = input_len,
                    output_len = 50
                )
                for (batch_size, input_len) in [
                    (batch_size, input_len)
                    for batch_size in [4,16,32,64,128,160]
                    for input_len in [4, 16,64,256, 512, 768, 1024, 1536]
                    if batch_size * ((input_len+15)//16*16) <= num_tokens_limit
                ]
            ]
        )
        for (model, tp_world_size, num_tokens_limit) in [
            #(model_dir, 1, 49152),
            #(model_dir, 2, 98304),
            #(model_dir, 4, 250000),
            #(model_dir, 2, 8192),
            #(model_dir, 4, 65000),
            (model_dir, 8, 40000)
        ]
    ]
def get_testing_models(testparams:TestParamGroup|list[TestParamGroup])->list[str]:
    if isinstance(testparams,TestParamGroup):
        return [testparams.worker_param.model_name]
    else:
        return [testparam.worker_param.model_name for testparam in testparams]
    
def run_distserve(test_params: list[TestParamGroup],testing_models:list[str], **kwargs):
    import ray
    from sut.sut_distserve import distserveSUT
    for testparam in test_params:
        testparam.worker_param.model_dir+="/Llama3-8B-bin/"
    ray.init(ignore_reinit_error=True)
    asyncio.run(run_test_params_async(distserveSUT,'db-identical-req-distserve.sqlite',testing_models,test_params,**kwargs))

def run_vllm(test_params: list[TestParamGroup],testing_models, **kwargs):
    import ray
    from sut.sut_vllm import VLLMSUT
    ray.init(ignore_reinit_error=True)
    run_test_params(VLLMSUT, "db-identical-req-vllm.sqlite",  testing_models,test_params,**kwargs)

def run_mixserve(test_params: list[TestParamGroup],testing_models:list[str], **kwargs):
    import ray
    from sut.sut_mixserve import mixserveSUT
    for testparam in test_params:
        testparam.worker_param.model_dir+="/Llama3-8B-bin/"
    ray.init(ignore_reinit_error=True)
    asyncio.run(run_test_params_async(mixserveSUT,'db-identical-req-mixserve.sqlite',testing_models,test_params,**kwargs))

def run_sglang(test_params: list[TestParamGroup],testing_models, **kwargs):
    from sut.sut_sglang import sglangSUT
    run_test_params(sglangSUT, "db-identical-req-sglang.sqlite",  testing_models,test_params,**kwargs)

if __name__ == "__main__":
    torch.multiprocessing.set_start_method('spawn', force=True)
    random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    
    if len(sys.argv) == 1:
        print(f"Usage: {sys.argv[0]} <test_group_name>")
        sys.exit(1)
    test_group_candidates = {
        "mixserve-example": lambda : run_mixserve(example_testing_params, get_testing_models(example_testing_params),warmup_rounds=2, measure_rounds=1, skip_duplicated=False, store_into_db=False),
        "mixserve-profiling": lambda : run_mixserve(get_profiling_params(), get_testing_models(get_profiling_params()),warmup_rounds=2, measure_rounds=3),
        "vllm-example": lambda : run_vllm(example_testing_params, get_testing_models(example_testing_params),warmup_rounds=2, measure_rounds=1, skip_duplicated=False, store_into_db=False),
        "vllm-profiling": lambda : run_vllm(get_profiling_params(), get_testing_models(get_profiling_params()),warmup_rounds=2, measure_rounds=3),
        "sglang-example": lambda : run_sglang(example_testing_params, get_testing_models(get_profiling_params()),warmup_rounds=2, measure_rounds=3),
        "sglang-profiling": lambda : run_sglang(get_profiling_params(), get_testing_models(get_profiling_params()),warmup_rounds=2, measure_rounds=3),
        "distserve-example": lambda : run_distserve(example_testing_params, get_testing_models(get_profiling_params()),warmup_rounds=2, measure_rounds=3),
        "distserve-profiling": lambda : run_distserve(get_profiling_params(), get_testing_models(get_profiling_params()),warmup_rounds=2, measure_rounds=3),
    }
    select_test_group = sys.argv[1]
    if select_test_group not in test_group_candidates:
        print(f"Wrong test group name! Available test group names: {list(test_group_candidates.keys())}")
        sys.exit(1)

    print(f"Selected test group: {select_test_group}")
    test_group_candidates[select_test_group]()
    