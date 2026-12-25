import os
import math
import torch
import datetime
import argparse
import importlib
from tqdm import tqdm
from functools import partial
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

from utils.base import (
    str2bool,
    setup_seed,
    write_jsonlines,
    write_json,
    calculate_bpt,
    calculate_bit_match_ratio,
)
from utils.alpha import Alpha_Reorganize
from utils.v2.generation import (  # dataset helpers, the same in both versions
    MAX_GENERATIONS,
    filter_valid_samples_imdb,
    extract_prompt_imdb,
    extract_prompt_lfqa,
    add_idx,
    tokenize_prompt,
)

VERSION_DEFAULTS = {
    "v1": {"alpha": 3.0, "sampling_temp": 1.0},
    "v2": {"alpha": 2.5, "sampling_temp": 1.1},
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run stego hugging-face LM generation pipeline"
    )
    parser.add_argument("--version",
                        type=str,
                        choices=["v1", "v2"],
                        default="v1")
    parser.add_argument("--target_model",
                        type=str,
                        default="Qwen/Qwen3-14B")
    parser.add_argument("--draft_model",
                        type=str,
                        default="Qwen/Qwen3-0.6B")
    parser.add_argument("--load_fp16",
                        type=str2bool,
                        default=True)
    parser.add_argument("--use_gpu",
                        type=str2bool,
                        default=True)
    parser.add_argument("--dataset_name",
                        type=str,
                        default="lfqa")
    parser.add_argument("--dataset_split",
                        type=str,
                        default="test")
    parser.add_argument("--stream_dataset",
                        type=str2bool,
                        default=True)
    parser.add_argument("--shuffle_dataset",
                        type=str2bool,
                        default=True)
    parser.add_argument("--shuffle_seed",
                        type=int,
                        default=10086)
    parser.add_argument("--max_length",
                        type=int,
                        default=1000)
    parser.add_argument("--min_length",
                        type=int,
                        default=200)
    parser.add_argument("--min_sample_tokens",
                        type=int,
                        default=0)
    parser.add_argument("--limit_indices",
                        type=int,
                        default=1000)
    parser.add_argument("--min_generations",
                        type=int,
                        default=100)
    parser.add_argument("--context_width",
                        type=int,
                        default=30)
    parser.add_argument("--do_sample",
                        type=str2bool,
                        default=True)
    parser.add_argument("--temperature",
                        type=float,
                        default=1.0)
    parser.add_argument("--sampling_temp",
                        type=float,
                        default=None,
                        help="draft-model temperature (default: 1.0 for v1, 1.1 for v2)")
    parser.add_argument("--top_k",
                        type=int,
                        default=0)
    parser.add_argument("--top_p",
                        type=float,
                        default=1.0)
    parser.add_argument("--typical_p",
                        type=float,
                        default=1.0)
    parser.add_argument("--output_dir",
                        type=str,
                        default="./output")
    parser.add_argument("--overwrite",
                        type=str2bool,
                        default=True)
    parser.add_argument("--seed",
                        type=int,
                        default=42)
    parser.add_argument("--stego_type",
                        type=str,
                        choices=[None, "psi", "alpha"],
                        default="alpha")
    parser.add_argument("--alpha",
                        type=float,
                        default=None,
                        help="decision threshold (default: 3.0 for v1, 2.5 for v2)")
    parser.add_argument("--theta",
                        type=float,
                        default=0.8)
    parser.add_argument("--delta",
                        type=float,
                        default=1e-5)
    parser.add_argument("--gamma",
                        type=int,
                        default=5)
    parser.add_argument("--scale",
                        type=float,
                        default=0.5)
    parser.add_argument("--message",
                        type=str,
                        default="key_data/message.txt")
    parser.add_argument("--pseudo_key",
                        type=str,
                        default="key_data/pseudo_stream.txt")
    parser.add_argument("--key",
                        type=str,
                        default="key_data/key_stream.txt")

    args = parser.parse_args()
    for name, value in VERSION_DEFAULTS[args.version].items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    processors = importlib.import_module(f"utils.{args.version}.logits_processor")
    generate = importlib.import_module(f"utils.{args.version}.generation").generate
    print("================================== args start ==================================")
    print("args: ", args)
    print("=================================== args end ===================================")
    
    with open(args.pseudo_key, 'r') as file:
        pseudo_stream = file.read().strip()
        args.pseudo_stream = [int(char) for char in pseudo_stream]
            
    with open(args.key, 'r') as file: 
        key_stream = file.read().strip()
        args.key_stream = [int(char) for char in key_stream]
        
    with open(args.message, 'r') as file: 
        message_stream = file.read().strip()
        args.message_stream = [int(char) for char in message_stream]
        print(f"Loaded message of length {len(args.message_stream)} bits.")

    if args.min_generations <= 0:
        args.min_generations = MAX_GENERATIONS
        print(
            f"Warning: min_generations is -1. A hardcoded value of {MAX_GENERATIONS} will be used to limit the generation loop."
        )

    if args.limit_indices is None:
        print("No limit_indices specified, pulling all examples from the dataset.")
    else:
        print(f"Limiting iteration to {args.limit_indices} examples from the dataset.")

    setup_seed(args.seed)
    
    print(f"Output dir for this generation pipeline run: {args.output_dir}")
    if os.path.exists(args.output_dir):
        print(f"Output dir for this run already exists!")
        print(f"Contents: {sorted(os.listdir(args.output_dir))}")
    else:
        os.makedirs(args.output_dir)
        
    if args.use_gpu and torch.cuda.is_available():
        args.device = "cuda"
    else:
        args.device = "cpu"
    print(f"Using device: {args.device}")
    
    target_model = AutoModelForCausalLM.from_pretrained(
        args.target_model, 
        device_map="auto", 
        torch_dtype=torch.float16 if args.load_fp16 else torch.float32,
        local_files_only=True
    )
    target_tokenizer = AutoTokenizer.from_pretrained(args.target_model, local_files_only=True)
    if target_tokenizer.pad_token is None:
        target_tokenizer.pad_token = target_tokenizer.eos_token

    draft_model = AutoModelForCausalLM.from_pretrained(
        args.draft_model, 
        device_map="auto", 
        torch_dtype=torch.float16 if args.load_fp16 else torch.float32,
        local_files_only=True
    )
    draft_tokenizer = AutoTokenizer.from_pretrained(args.draft_model, local_files_only=True)
    if draft_tokenizer.pad_token is None:
        draft_tokenizer.pad_token = draft_tokenizer.eos_token

    print(f"target model's vocab size: {AutoConfig.from_pretrained(args.target_model, local_files_only=True).vocab_size}")
    print(f"draft model's vocab size: {AutoConfig.from_pretrained(args.draft_model, local_files_only=True).vocab_size}")

    if args.dataset_name.lower() == "imdb":
        if os.environ.get("IMDB_PARQUET"):
            raw_dataset = load_dataset('parquet', data_files=os.environ["IMDB_PARQUET"],
                                       split='train', streaming=args.stream_dataset)
        else:
            raw_dataset = load_dataset('IMDb',
                                split=args.dataset_split,
                                streaming=args.stream_dataset)
        filtered_dataset = raw_dataset.filter(filter_valid_samples_imdb)
        dataset = filtered_dataset.map(
            extract_prompt_imdb,
            remove_columns=raw_dataset.column_names
            )
    elif args.dataset_name.lower() == "lfqa":
        if os.environ.get("LFQA_PARQUET"):
            raw_dataset = load_dataset('parquet', data_files=os.environ["LFQA_PARQUET"],
                                       split='train', streaming=args.stream_dataset)
        else:
            raw_dataset = load_dataset('vblagoje/lfqa',
                                split=args.dataset_split,
                                streaming=args.stream_dataset)
        dataset = raw_dataset.map(
            extract_prompt_lfqa,
            remove_columns=raw_dataset.column_names
            )

    indexed_dataset = dataset.map(add_idx, batched=False, with_indices=True)
    shuffled_dataset = (
            indexed_dataset.shuffle(seed=args.shuffle_seed)
            if args.shuffle_dataset
            else indexed_dataset
        )
    
    
    if args.stego_type == "alpha":
        reo = Alpha_Reorganize()

    if args.version == "v1":
        version_kwargs = {"eos_token_id": draft_tokenizer.eos_token_id}
    else:
        version_kwargs = {"reorganize": reo, "context_width": args.context_width}
    
    stego_kwargs = {"target_model": target_model,
                    "message": args.message_stream,
                    "pseudo_stream": args.pseudo_stream,
                    "key_stream": args.key_stream,
                    "vocab_size": AutoConfig.from_pretrained(args.target_model, local_files_only=True).vocab_size,
                    "top_k": args.top_k,
                    "top_p": args.top_p,
                    "temperature": args.temperature,
                    "alpha": args.alpha,
                    "theta": args.theta,
                    "gamma": args.gamma,
                    "delta": args.delta,
                    "scale": args.scale,
                    "device": args.device}
    
    extractor_kwargs = {"pseudo_stream": args.pseudo_stream,
                        "key_stream": args.key_stream,
                        "vocab_size": AutoConfig.from_pretrained(args.draft_model, local_files_only=True).vocab_size,
                        "alpha": args.alpha,
                        "theta": args.theta,
                        "delta": args.delta,
                        "scale": args.scale,
                        "device": args.device}
    
    stego_processor = processors.StegoLogitsProcessor(**stego_kwargs, **version_kwargs)
    message_extractor = processors.MessageExtractor(**extractor_kwargs, **version_kwargs)
    
    gen_kwargs = dict(max_length=args.max_length,
                      min_length=args.min_length,
                      do_sample=args.do_sample,
                      top_k=args.top_k,
                      top_p=args.top_p,
                      typical_p=args.typical_p,
                      temperature=args.temperature,
                      sampling_temp=args.sampling_temp,
                      pad_token_id=draft_tokenizer.pad_token_id)

    generation_partial = partial(generate,
                                 target_model=target_model,
                                 draft_model=draft_model,
                                 gen_kwargs=gen_kwargs,
                                 tokenizer=draft_tokenizer,
                                 message_extractor=message_extractor,
                                 stego_processor=stego_processor,
                                 device=args.device,
                                 gamma=args.gamma)
    
    tokenize_prompts = partial(tokenize_prompt, tokenizer=draft_tokenizer, dataset_name=args.dataset_name)
    
    dataset_prompts = shuffled_dataset.map(tokenize_prompts, batched=False)
    dataset_generations = dataset_prompts.map(generation_partial)
    
    processed_examples = []
    ds_iterator = iter(dataset_generations)
    i = 0
    total_steps = 0

    pbar = tqdm(total=args.min_generations)

    while i < args.min_generations:
        try:
            ex = next(ds_iterator)
            total_steps += 1
            processed_examples.append(ex)

            status = ex.get('status', True)
            i += 1
            pbar.update(1)
            if status:
                break
        except StopIteration:
            print("Iterator is empty (no more examples).")
            break

    pbar.close()

    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    gen_table_meta_path = f"{args.output_dir}/gen_table_meta_{args.target_model.split('/')[0]}_{args.dataset_name}_{args.theta}_{current_time}.json"
    gen_table_path = f"{args.output_dir}/gen_table_{args.target_model.split('/')[0]}_{args.dataset_name}_{args.theta}_{current_time}.jsonl"
    safe_gen_table_path = f"{args.output_dir}/gen_table_safe_{args.target_model.split('/')[0]}_{args.dataset_name}_{args.theta}_{current_time}.jsonl"

    if os.path.exists(gen_table_path):
        print(f"Found existing generation files at this output dir: {args.output_dir}")
        if args.overwrite:
            print("Overwriting old generation files.")
            gen_table_path = gen_table_path
        else:
            print(
                f"Writing generations at alternate, safe path and exiting. Note! this only works once. "
                f"Safe version will get overwritten next time ... "
            )
            gen_table_path = safe_gen_table_path

    gen_table_meta = args.__dict__
    gen_table = processed_examples

    bpt = calculate_bpt(gen_table)
    print(f"Average Bit per Token: {bpt:.4f}")

    match_ratio, total_matches, total_bits = calculate_bit_match_ratio(gen_table)
    print(f"Bit Matching Ratio: {match_ratio:.4f} (match {total_matches}/{total_bits})")

    write_jsonlines(gen_table, gen_table_path)
    write_json(gen_table_meta, gen_table_meta_path, indent=4)