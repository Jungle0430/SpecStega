import time

import torch
from transformers import DynamicCache

from utils.base import top_k_top_p_filtering


def next_token_logits(model, input_ids, cache):
    """Logits after `input_ids`, feeding only the tokens that `cache` does not hold yet."""
    new_ids = input_ids[:, cache.get_seq_length():].to(model.device)
    outputs = model(new_ids, past_key_values=cache, use_cache=True)
    return outputs.logits[:, -1, :]


def append_token(input_ids, token_id):
    return torch.cat([input_ids, input_ids.new_tensor([[token_id]])], dim=-1)


def generate(
    example,
    target_model=None,
    draft_model=None,
    gen_kwargs=None,
    tokenizer=None,
    stego_processor=None,
    message_extractor=None,
    device=None,
    gamma=5,
):
    """Embed, extract and sample a cover text for one prompt. Works with the models on any devices."""
    prompt_ids = example["prompt_inputs"].to(device)
    prompt_length = prompt_ids.shape[1]
    max_total = prompt_length + gen_kwargs.get("max_length", 500)
    top_k = gen_kwargs.get("top_k", 0)
    top_p = gen_kwargs.get("top_p", 1.0)
    temperature = gen_kwargs.get("temperature", 1.0)
    sampling_temp = gen_kwargs.get("sampling_temp", 1.0)

    def draft_scores(input_ids, cache):
        logits = next_token_logits(draft_model, input_ids, cache) / sampling_temp
        return top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)

    def is_last(input_ids):
        return input_ids[0, -1].item() == tokenizer.eos_token_id or input_ids.shape[1] >= max_total

    with torch.no_grad():
        # =================================================================
        # 1. Embedding
        # =================================================================
        stego_processor.initialize(prompt_ids)
        input_ids = prompt_ids.clone()
        draft_cache = DynamicCache()
        stego_time_start = time.time()
        while True:
            verified_length = input_ids.shape[1]
            for _ in range(gamma):
                input_ids = append_token(input_ids, stego_processor.propose(draft_scores(input_ids, draft_cache)))
                if is_last(input_ids) or stego_processor.finished:
                    break

            accepted, replacement = stego_processor.verify(input_ids)
            if replacement is not None:
                input_ids = append_token(input_ids[:, :verified_length + accepted], replacement)
                draft_cache.crop(min(draft_cache.get_seq_length(), input_ids.shape[1] - 1))
            if is_last(input_ids) or stego_processor.finished:
                break
        stego_time = time.time() - stego_time_start

        # =================================================================
        # 2. Extraction, with the draft model only
        # =================================================================
        message_extractor.initialize(prompt_ids)
        draft_cache = DynamicCache()
        decoding_time_start = time.time()
        for index in range(prompt_length, input_ids.shape[1]):
            message_extractor.observe(draft_scores(input_ids[:, :index], draft_cache), input_ids[0, index].item())
        decoding_time = time.time() - decoding_time_start

        # =================================================================
        # 3. Cover text, sampled directly from the target model
        # =================================================================
        cover_ids = prompt_ids.clone()
        cover_cache = DynamicCache()
        cover_time_start = time.time()
        while True:
            logits = next_token_logits(target_model, cover_ids, cover_cache) / temperature
            logits = top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)
            next_token = torch.multinomial(torch.softmax(logits.float(), dim=-1), num_samples=1)
            cover_ids = append_token(cover_ids, next_token.item())
            if is_last(cover_ids):
                break
        cover_time = time.time() - cover_time_start

    stego_length = input_ids.shape[1] - prompt_length
    cover_length = cover_ids.shape[1] - prompt_length
    example.update(
        {
            "cover_output": tokenizer.decode(cover_ids[0][prompt_length:], skip_special_tokens=True),
            "stego_output": tokenizer.decode(input_ids[0][prompt_length:], skip_special_tokens=True),
            "cover_output_length": [cover_length],
            "stego_output_length": [stego_length],
            "cover_encoding_time": [round(cover_time / cover_length, 5)],
            "stego_encoding_time": [round(stego_time / stego_length, 5)],
            "stego_decoding_time": [round(decoding_time / stego_length, 5)],
            "decoded_stego_message": [message_extractor.get_extracted_message()],
            "embedded_stego_message": [stego_processor.get_embed_message()],
            "status": stego_processor.finished,
        }
    )
    return example
