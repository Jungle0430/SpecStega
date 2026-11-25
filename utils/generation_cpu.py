## generation_cpu.py
import re
import time
import copy
import torch
from transformers import DynamicCache
from utils.base import top_k_top_p_filtering

MAX_GENERATIONS = int(10000)

def filter_valid_samples_imdb(x):
    text = x['text'].replace('<br /><br />', ' ').replace('<br />', ' ')
    text = re.sub(r'\.+', '.', text)
    sentences = []
    parts = text.split('.')
    for part in parts:
        stripped_part = part.strip()
        if stripped_part:
            sentences.append(stripped_part + '.')
    return len(sentences) > 3

def extract_prompt_imdb(x):
    text = x['text'].replace('<br /><br />', ' ').replace('<br />', ' ')
    text = re.sub(r'\.+', '.', text)
    sentences = []
    parts = text.split('.')
    for part in parts:
        stripped_part = part.strip()
        if stripped_part:
            sentences.append(stripped_part + '.')
    selected_sentences = sentences[:3]
    prompt_content = ' '.join([sent.strip() for sent in selected_sentences])
    return {'prompt_content': prompt_content}

def extract_prompt_lfqa(x):
    return {'prompt_content': x['title']}

def add_idx(example, idx):
    example.update({"idx": idx})
    return example

def tokenize_prompt(example, tokenizer, dataset_name):
    if dataset_name.lower() == "imdb":
        system_prompt = "Paraphrase and expand the content in detail based on the following three sentences, making the output as lengthy and elaborate as possible."
    elif dataset_name.lower() == "lfqa":
        system_prompt = f"Provide detailed answers to the following questions and clearly explain the reasons."

    messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": example['prompt_content']}
            ]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        enable_thinking=False # Disable thinking process as requested
    )
    
    example.update({"prompt_inputs": inputs})
    
    return example
        
def sample_in_interval(processed_probs, prob_boundary_left, prob_boundary_right, shuffle_code, stego_processor):
    """Sample a token inside the message interval [left, right) of the (shuffled) distribution."""
    cdf = torch.cumsum(processed_probs.float(), dim=-1)
    random_val = prob_boundary_left + (prob_boundary_right - prob_boundary_left) * torch.rand(1, dtype=torch.float32)
    stego_processor.state.past_random_values[-1] = random_val.item()

    mask = cdf > random_val.to(cdf.device)
    if shuffle_code is not None:
        return shuffle_code[torch.argmax(mask.int()).item()].reshape(-1, 1)
    return torch.argmax(mask.int()).reshape(-1, 1)

def generate(
    example,
    target_model=None,
    draft_model=None,
    gen_kwargs=None,
    tokenizer=None,
    stego_processor=None,
    message_extractor=None,
    device=None,
    gamma=5
):  
    target_device = target_model.device 
    
    embedding_finished = False
    last_token_counted = False
    input_length = example["prompt_inputs"].shape[1]

    max_length = gen_kwargs.get('max_length', 500)
    min_length = gen_kwargs.get('min_length', 250)
    temperature = gen_kwargs.get('temperature', 1.0)
    sampling_temp = gen_kwargs.get('sampling_temp', 1.0)
    top_k = gen_kwargs.get('top_k', 0)
    top_p = gen_kwargs.get('top_p', 1.0)
    
    with torch.no_grad():
        # =================================================================
        # 1. Stego Generation Loop
        # =================================================================
        example["prompt_inputs"] = example["prompt_inputs"].to(device)
        stego_processor.initialize(example["prompt_inputs"])
        
        input_ids = example["prompt_inputs"].clone()
        next_token = input_ids.clone()
        past_key_values = [DynamicCache()]
        next_token_logits = None
        stego_time_start = time.time()
        
        while True:
            attention_mask = torch.ones(input_ids.shape, dtype=torch.long, device=device)
            # print(f"next_token: {next_token}")
            outputs = draft_model(next_token, attention_mask=attention_mask, past_key_values=copy.deepcopy(past_key_values[-1]), use_cache=True)
            next_token_logits = outputs.logits[:, -1, :]
            past_key_values.append(outputs.past_key_values)

            # if input_ids.shape[-1] < min_length:
            #     next_token_logits[:, tokenizer.eos_token_id] = -1e4

            if sampling_temp != 1.0:
                next_token_logits = next_token_logits / sampling_temp

            input_ids, processed_probs, accept_index, prob_boundary_left, prob_boundary_right, shuffle_code = stego_processor(input_ids, next_token_logits)

            if processed_probs == None:
                embedding_finished = True
                break

            if accept_index < gamma:
                past_key_values = past_key_values[accept_index+1: accept_index+2]
            elif len(past_key_values) == gamma + 2:
                past_key_values = past_key_values[-2:]

            next_token = sample_in_interval(processed_probs, prob_boundary_left, prob_boundary_right, shuffle_code, stego_processor)
            input_ids = torch.cat([input_ids, next_token], dim=-1)

            stop = next_token.item() == tokenizer.eos_token_id or input_ids.shape[1] - example["prompt_inputs"].shape[1] >= max_length
            # never stop on unverified draft tokens: the target verifies the pending round first; on rejection the
            # residual token replaces the rejected one and generation goes on
            if stop and stego_processor.state.gamma_index > 0:
                input_ids, processed_probs, accept_index, prob_boundary_left, prob_boundary_right, shuffle_code = stego_processor.verify_pending(input_ids)
                if processed_probs is None:
                    last_token_counted = True
                    break
                past_key_values = past_key_values[accept_index+1: accept_index+2]
                next_token = sample_in_interval(processed_probs, prob_boundary_left, prob_boundary_right, shuffle_code, stego_processor)
                input_ids = torch.cat([input_ids, next_token], dim=-1)
                stop = next_token.item() == tokenizer.eos_token_id or input_ids.shape[1] - example["prompt_inputs"].shape[1] >= max_length

            if stop:
                break

        if not last_token_counted:
            stego_processor.finalize_status(input_ids)
        # a message completed by the final token ends the run here (otherwise an empty stego sample would follow)
        embedding_finished = embedding_finished or stego_processor.state.message_index[-1] >= len(stego_processor.message)
        stego_time = time.time() - stego_time_start
        decoded_output_stego = tokenizer.decode(input_ids[0][input_length:], skip_special_tokens=True)
        # =================================================================
        # 2. Message Extraction Loop
        # =================================================================
        message_extractor.initialize(example["prompt_inputs"])
        output_token = input_ids[:, :].clone()
        past_key_values = DynamicCache()
        output_logits = None
        decoding_time_start = time.time()
        
        for idx in range(input_length, output_token.shape[1] + 1):
            chunk = output_token[:, :idx] if output_logits is None else output_token[:, idx-1:idx]
            attention_mask = torch.ones(output_token[:, :idx].shape, dtype=torch.long, device=device)
            # print(f"chunk: {chunk}")
            outputs = draft_model(
                chunk,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True
            )
            past_key_values = outputs.past_key_values
            output_logits = outputs.logits[:, -1, :]
            # if idx < min_length:
            #     output_logits[:, tokenizer.eos_token_id] = -1e4

            if sampling_temp != 1.0:
                output_logits = output_logits / sampling_temp

            message_extractor(chunk, output_logits)

        decoding_time = time.time() - decoding_time_start
        # =================================================================
        # 3. Cover Generation Loop
        # =================================================================
        cover_input_ids = example["prompt_inputs"].clone().to(target_device)
        next_token = cover_input_ids.clone()
        past_key_values = DynamicCache() # This will be created on GPU by the model
        output_cover_start = time.time()
        
        while True:
            # We must move inputs to GPU for target model
            next_token_gpu = next_token.to(target_device)
            attention_mask_gpu = torch.ones(cover_input_ids.shape, dtype=torch.long, device=target_device)
            
            outputs = target_model(
                next_token_gpu, 
                attention_mask=attention_mask_gpu, 
                past_key_values=past_key_values, 
                use_cache=True
            )
            next_token_logits = outputs.logits[:, -1, :]
            past_key_values = outputs.past_key_values

            # if cover_input_ids.shape[-1] < min_length:
            #     next_token_logits[:, tokenizer.eos_token_id] = -1e4

            if temperature != 1.0:
                next_token_logits = next_token_logits / temperature

            next_token_logits = top_k_top_p_filtering(
                next_token_logits,
                top_k=top_k,
                top_p=top_p,
            )
            processed_probs = torch.softmax(next_token_logits.float(), dim=-1)
            cdf = torch.cumsum(processed_probs, dim=-1)
            random_val = torch.rand(1, dtype=torch.float32)
            mask = cdf > random_val.to(cdf.device)
            next_token = torch.argmax(mask.int()).reshape(-1, 1)
            
            cover_input_ids = torch.cat([cover_input_ids, next_token], dim=-1)

            if next_token.squeeze(-1).cpu().item() == tokenizer.eos_token_id or cover_input_ids.shape[1] - example["prompt_inputs"].shape[1] >= max_length:
                break
                
        cover_time = time.time() - output_cover_start
        decoded_output_cover = tokenizer.decode(cover_input_ids[0][input_length:], skip_special_tokens=True)

    stego_output_length = len(input_ids[0][input_length:])
    cover_output_length = len(cover_input_ids[0][input_length:])
    
    example.update(
        {
            "cover_output": decoded_output_cover,
            "stego_output": decoded_output_stego,
            "cover_output_length": [cover_output_length],
            "stego_output_length": [stego_output_length],
            'cover_encoding_time': [round(cover_time / cover_output_length, 5)],
            'stego_encoding_time': [round(stego_time / stego_output_length, 5)],
            'stego_decoding_time': [round(decoding_time / stego_output_length, 5)],
            'decoded_stego_message': [message_extractor.get_extracted_message()],
            'embedded_stego_message': [stego_processor.get_embed_message()],
            'status': embedding_finished
        }
    )
    # print(f"Stego_output: {decoded_output_stego}\nCover_output: {decoded_output_cover}")
    print(f"Embedded_stego_message: {stego_processor.get_embed_message()}\nDetected Stego Message: {example['decoded_stego_message']}")

    return example