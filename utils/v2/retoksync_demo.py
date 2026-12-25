import copy

import torch
from transformers import DynamicCache

from utils.alpha import Alpha_Reorganize
from utils.v2.logits_processor_cpu import MessageExtractor, StegoLogitsProcessor


def _decode(tokenizer, token_ids):
    return tokenizer.decode(
        token_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )


def _retokenize(tokenizer, token_ids):
    text = _decode(tokenizer, token_ids)
    ids = tokenizer.encode(
        text,
        add_special_tokens=False,
    )
    return text, ids


def _is_incomplete_buffer(tokenizer, token_ids):
    if len(token_ids) > 4:
        return False
    text = _decode(tokenizer, token_ids)
    if "\ufffd" not in text:
        return False
    return tokenizer.encode(text, add_special_tokens=False) != list(token_ids)


def _sample_in_interval(probs, left, right, shuffle_code, processor):
    cdf = torch.cumsum(probs.float(), dim=-1)
    random_val = left + (right - left) * torch.rand(1, dtype=torch.float32)
    processor.state.past_random_values[-1] = random_val.item()
    mask = cdf > random_val.to(cdf.device)
    index = torch.argmax(mask.int()).item()
    if shuffle_code is not None:
        return shuffle_code[index].reshape(-1, 1)
    return torch.tensor([[index]], dtype=torch.long, device=probs.device)


def _run_extractor(
    prompt_inputs,
    receiver_ids,
    evidence_tokens,
    draft_model,
    tokenizer,
    pseudo_stream,
    key_stream,
    alpha,
    theta,
    device,
):
    reorganizer = Alpha_Reorganize()
    extractor = MessageExtractor(
        reorganize=reorganizer,
        pseudo_stream=pseudo_stream,
        key_stream=key_stream,
        vocab_size=draft_model.config.vocab_size,
        context_width=30,
        alpha=float(alpha),
        theta=float(theta),
        device=device,
    )
    extractor.initialize(prompt_inputs)

    prompt_len = prompt_inputs.shape[1]
    full_ids = torch.cat(
        [prompt_inputs, torch.tensor([receiver_ids], dtype=torch.long, device=device)],
        dim=-1,
    )
    cache = DynamicCache()
    output_logits = None
    final_index = prompt_len + evidence_tokens

    with torch.no_grad():
        for index in range(prompt_len, final_index + 1):
            chunk = full_ids[:, :index] if output_logits is None else full_ids[:, index - 1:index]
            attention_mask = torch.ones(full_ids[:, :index].shape, dtype=torch.long, device=device)
            outputs = draft_model(
                chunk,
                attention_mask=attention_mask,
                past_key_values=cache,
                use_cache=True,
            )
            cache = outputs.past_key_values
            output_logits = outputs.logits[:, -1, :]
            extractor(chunk, output_logits)

    return extractor


def _reset_sender(
    processor,
    prompt_inputs,
    receiver_ids,
    evidence_counted,
    draft_model,
    tokenizer,
    message,
    pseudo_stream,
    key_stream,
    alpha,
    theta,
    device,
):
    extractor = _run_extractor(
        prompt_inputs=prompt_inputs,
        receiver_ids=receiver_ids,
        evidence_tokens=max(0, len(receiver_ids) - 1),
        draft_model=draft_model,
        tokenizer=tokenizer,
        pseudo_stream=pseudo_stream,
        key_stream=key_stream,
        alpha=alpha,
        theta=theta,
        device=device,
    )
    state = extractor.state
    processor.message = message.copy()
    processor.state.message_index = [len(state.extracted_message)]
    processor.state.key_index = [state.key_index]
    processor.state.pseudo_index = [state.pseudo_index]
    processor.state.threshold = [state.threshold]
    processor.state.message_length = [state.message_length]
    processor.state.past_probs = [state.p_probs]
    processor.state.past_random_values = [None]
    processor.state.past_shuffle_code = [copy.deepcopy(state.shuffle_code)]
    processor.state.pseudo_slice = state.pseudo_slice
    processor.state.shuffle_code = copy.deepcopy(state.shuffle_code)
    processor.state.current_embed_message = None
    processor.state.gamma_index = 0
    processor.state.flag = True

    full_ids = torch.cat(
        [prompt_inputs, torch.tensor([receiver_ids], dtype=torch.long, device=device)],
        dim=-1,
    )
    if evidence_counted and receiver_ids:
        is_finished = processor._embed_finished(full_ids)
        processor.state.update_indices_after_embed(is_finished)
        processor.state.flag = False

    processor.cache = DynamicCache()


def extract_visible_message(
    prompt_inputs,
    stego_text,
    draft_model,
    tokenizer,
    pseudo_stream,
    key_stream,
    alpha,
    theta,
    device,
):
    receiver_ids = tokenizer.encode(
        stego_text,
        add_special_tokens=False,
    )
    extractor = _run_extractor(
        prompt_inputs=prompt_inputs,
        receiver_ids=receiver_ids,
        evidence_tokens=len(receiver_ids),
        draft_model=draft_model,
        tokenizer=tokenizer,
        pseudo_stream=pseudo_stream,
        key_stream=key_stream,
        alpha=alpha,
        theta=theta,
        device=device,
    )
    return extractor.get_extracted_message()


def generate_with_retoksync(
    prompt_inputs,
    message,
    pseudo_stream,
    key_stream,
    target_model,
    draft_model,
    tokenizer,
    alpha,
    theta,
    max_new_tokens,
    device,
):
    reorganizer = Alpha_Reorganize()
    processor = StegoLogitsProcessor(
        reorganize=reorganizer,
        target_model=target_model,
        message=message.copy(),
        pseudo_stream=pseudo_stream,
        key_stream=key_stream,
        vocab_size=target_model.config.vocab_size,
        context_width=30,
        alpha=float(alpha),
        theta=float(theta),
        gamma=1,
        device=device,
    )
    processor.initialize(prompt_inputs)

    input_ids = prompt_inputs.clone()
    next_token = input_ids.clone()
    draft_cache = DynamicCache()
    true_ids = []
    receiver_ids = []
    incomplete_buffer = []
    pending_mismatch = False
    resets = 0
    deferred = 0
    resolved = 0

    with torch.no_grad():
        for step in range(int(max_new_tokens)):
            attention_mask = torch.ones(input_ids.shape, dtype=torch.long, device=device)
            outputs = draft_model(
                next_token,
                attention_mask=attention_mask,
                past_key_values=draft_cache,
                use_cache=True,
            )
            draft_cache = outputs.past_key_values
            scores = outputs.logits[:, -1, :]

            (
                input_ids,
                probs,
                _,
                left,
                right,
                shuffle_code,
            ) = processor(input_ids, scores)
            if probs is None:
                if pending_mismatch or incomplete_buffer:
                    _, actual_ids = _retokenize(tokenizer, true_ids)
                    if actual_ids != receiver_ids:
                        _reset_sender(
                            processor=processor,
                            prompt_inputs=prompt_inputs,
                            receiver_ids=actual_ids,
                            evidence_counted=True,
                            draft_model=draft_model,
                            tokenizer=tokenizer,
                            message=message,
                            pseudo_stream=pseudo_stream,
                            key_stream=key_stream,
                            alpha=alpha,
                            theta=theta,
                            device=device,
                        )
                        resets += 1
                    receiver_ids = actual_ids
                    input_ids = torch.cat(
                        [prompt_inputs, torch.tensor([receiver_ids], dtype=torch.long, device=device)],
                        dim=-1,
                    )
                    pending_mismatch = False
                    incomplete_buffer = []
                break

            draft_token = _sample_in_interval(probs, left, right, shuffle_code, processor)
            input_ids = torch.cat([input_ids, draft_token], dim=-1)
            (
                input_ids,
                probs,
                _,
                left,
                right,
                shuffle_code,
            ) = processor.verify_pending(input_ids)
            evidence_counted = probs is None

            if evidence_counted:
                final_token = draft_token
            else:
                final_token = _sample_in_interval(probs, left, right, shuffle_code, processor)
                input_ids = torch.cat([input_ids, final_token], dim=-1)

            token_id = final_token.item()
            true_ids.append(token_id)
            predicted_ids = receiver_ids + [token_id]
            visible_text, actual_ids = _retokenize(tokenizer, true_ids)
            stop = token_id == tokenizer.eos_token_id or step == int(max_new_tokens) - 1
            message_finished = processor.state.message_index[-1] >= len(processor.message)
            finish_now = stop or message_finished

            incomplete_buffer.append(token_id)
            if _is_incomplete_buffer(tokenizer, incomplete_buffer) and not finish_now:
                receiver_ids = predicted_ids
                input_ids = torch.cat(
                    [prompt_inputs, torch.tensor([receiver_ids], dtype=torch.long, device=device)],
                    dim=-1,
                )
                next_token = final_token
                deferred += 1
                continue
            incomplete_buffer = []

            mismatch = predicted_ids != actual_ids
            if mismatch and not finish_now and not pending_mismatch:
                pending_mismatch = True
                receiver_ids = predicted_ids
                input_ids = torch.cat(
                    [prompt_inputs, torch.tensor([receiver_ids], dtype=torch.long, device=device)],
                    dim=-1,
                )
                next_token = final_token
                deferred += 1
                continue

            if mismatch:
                _reset_sender(
                    processor=processor,
                    prompt_inputs=prompt_inputs,
                    receiver_ids=actual_ids,
                    evidence_counted=evidence_counted,
                    draft_model=draft_model,
                    tokenizer=tokenizer,
                    message=message,
                    pseudo_stream=pseudo_stream,
                    key_stream=key_stream,
                    alpha=alpha,
                    theta=theta,
                    device=device,
                )
                receiver_ids = actual_ids
                input_ids = torch.cat(
                    [prompt_inputs, torch.tensor([receiver_ids], dtype=torch.long, device=device)],
                    dim=-1,
                )
                draft_cache = DynamicCache()
                next_token = input_ids.clone()
                resets += 1
            else:
                if pending_mismatch:
                    resolved += 1
                receiver_ids = actual_ids
                next_token = final_token

            pending_mismatch = False
            if finish_now:
                break

    visible_text = _decode(tokenizer, true_ids)
    processor.finalize_status(input_ids)
    return {
        "text": visible_text,
        "token_ids": true_ids,
        "receiver_token_ids": receiver_ids,
        "embedded_message": processor.get_embed_message(),
        "stats": {
            "generated_tokens": len(true_ids),
            "receiver_tokens": len(receiver_ids),
            "ambiguity_resets": resets,
            "deferred_checks": deferred,
            "temporary_mismatches_resolved": resolved,
        },
    }
