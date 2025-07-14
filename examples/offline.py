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

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, help='The model to use', default='/home/wsy/workspace/llm/model/Llama-2-7b-hf')
args = parser.parse_args()

# Sample prompts.
prompts = [
   "Eleanor’s training told her to log the artifact, request provenance verification, and file it for conservation. Yet her pulse drummed the rhythm of childhood curiosity, and she chose instead to overlay the mystery map atop an ordinary Mercator. Some islands coincided with familiar archipelagos; others hovered in the blankness of open sea. But when she aligned a translucent grid, she saw that the ink-dashed curves did not mark latitude at all: they charted the migration paths of long-forgotten telegraph cables that had once stitched continents together with copper whispers. Each bend, each loop, matched a documented repair site—places where messages broke, words were lost, and engineers spliced the metal umbilicus anew.She spent nights cross-referencing maritime logs, decoding the polyglot sentence fragments, and slowly formed a hypothesis so strange it made her laugh at its audacity: What if the chart recorded every phrase that had ever vanished inside the hiss of transoceanic static? Capt. Alaric, perhaps more romantic poet than naval officer, had sailed to salvage them—collecting linguistic driftwood. Eleanor pictured him standing on a midnight deck, lowering instruments into black water, fishing for litanies that never arrived in London or Bombay, Manila or Havana."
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
    profiling=False
)

# Generate texts from the prompts. The output is a list of Request objects
# that contain the prompt, generated text, and other information.
outputs = llm.generate(prompts=prompts, sampling_params=sampling_params)

# Print the outputs.
for prompt, step_outputs in zip(prompts, outputs):
    # new_token_ids = [step_output.new_token_id for step_output in step_outputs]
    # output_text = llm.tokenizer.decode(new_token_ids)
    print(
        f"Prompt: {prompt!r}, Generated text: {' '.join([step_output.new_token for step_output in step_outputs])} ({len(step_outputs)} tokens generated)."
    )
