"""Embedding and extraction through visible text, for the Gradio demos.

The receiver re-tokenizes the text it is given, and may obtain other tokens than the sender generated.
The sender therefore re-tokenizes its own text after every token and continues from the receiver's view.
"""
import torch
from transformers import DynamicCache

from utils.v1.generation import append_token, next_token_logits
from utils.v1.logits_processor import MessageExtractor, StegoLogitsProcessor
from utils.v2.retoksync_demo import _is_incomplete_buffer, _retokenize


def _with_reply(prompt_inputs, reply_ids):
    return torch.cat([prompt_inputs, prompt_inputs.new_tensor([reply_ids], dtype=torch.long)], dim=-1)


def _read_text(prompt_inputs, reply_ids, draft_model, tokenizer, pseudo_stream, key_stream, alpha, theta, device):
    """The receiver's state after reading `reply_ids`."""
    extractor = MessageExtractor(
        vocab_size=draft_model.config.vocab_size,
        pseudo_stream=pseudo_stream,
        key_stream=key_stream,
        alpha=float(alpha),
        theta=float(theta),
        eos_token_id=tokenizer.eos_token_id,
        device=device,
    )
    extractor.initialize(prompt_inputs)
    input_ids = _with_reply(prompt_inputs, reply_ids)
    cache = DynamicCache()
    with torch.no_grad():
        for index in range(prompt_inputs.shape[1], input_ids.shape[1]):
            extractor.observe(next_token_logits(draft_model, input_ids[:, :index], cache), input_ids[0, index].item())
    return extractor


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
    reply_ids = tokenizer.encode(stego_text, add_special_tokens=False)
    extractor = _read_text(
        prompt_inputs, reply_ids, draft_model, tokenizer, pseudo_stream, key_stream, alpha, theta, device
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
    can_recover,
):
    """Generate a text from which the receiver recovers `message`, one error-correction codeword.

    The sender knows every bit the receiver will decode. If `can_recover(decoded_bits)` is false once a
    codeword is complete, too many of its bits were flipped, and the codeword is sent again in the same text.
    """
    processor = StegoLogitsProcessor(
        target_model=target_model,
        message=message.copy(),
        gamma=1,
        vocab_size=target_model.config.vocab_size,
        pseudo_stream=pseudo_stream,
        key_stream=key_stream,
        alpha=float(alpha),
        theta=float(theta),
        eos_token_id=tokenizer.eos_token_id,
        device=device,
    )
    processor.initialize(prompt_inputs)

    max_new_tokens = int(max_new_tokens)
    true_ids = []               # tokens as generated
    receiver_ids = []           # tokens as the receiver will read them
    incomplete_buffer = []
    pending_mismatch = False
    draft_cache = DynamicCache()
    resets = deferred = resolved = 0

    with torch.no_grad():
        while len(true_ids) < max_new_tokens and not processor.finished:
            input_ids = _with_reply(prompt_inputs, receiver_ids)
            token_id = processor.propose(next_token_logits(draft_model, input_ids, draft_cache))
            _, replacement = processor.verify(append_token(input_ids, token_id))
            if replacement is not None:
                token_id = replacement

            is_eos = token_id == tokenizer.eos_token_id
            if not is_eos:
                true_ids.append(token_id)
                receiver_ids = receiver_ids + [token_id]
                incomplete_buffer.append(token_id)
            finish_now = is_eos or processor.finished or len(true_ids) >= max_new_tokens
            _, actual_ids = _retokenize(tokenizer, true_ids)

            if actual_ids == receiver_ids:
                resolved += pending_mismatch
                pending_mismatch = False
                incomplete_buffer = []
            elif not finish_now and _is_incomplete_buffer(tokenizer, incomplete_buffer):
                deferred += 1   # a character is split over several tokens
            elif not finish_now and not pending_mismatch:
                pending_mismatch = True
                incomplete_buffer = []
                deferred += 1   # the next token may restore the tokenization
            else:
                # Continue from what the receiver reads. If this takes back a finished bit, embedding goes on.
                receiver_ids = actual_ids
                processor.synchronize(
                    _read_text(
                        prompt_inputs, receiver_ids, draft_model, tokenizer,
                        pseudo_stream, key_stream, alpha, theta, device,
                    )
                )
                draft_cache = DynamicCache()
                pending_mismatch = False
                incomplete_buffer = []
                resets += 1
            if is_eos:
                break
            if processor.finished and not can_recover(processor.decoded_bits):
                processor.message = processor.message + message

    visible_text, receiver_ids = _retokenize(tokenizer, true_ids)
    return {
        "text": visible_text,
        "token_ids": true_ids,
        "receiver_token_ids": receiver_ids,
        "embedded_message": processor.get_embed_message(),
        "recoverable": can_recover(processor.decoded_bits),
        "stats": {
            "generated_tokens": len(true_ids),
            "receiver_tokens": len(receiver_ids),
            "ambiguity_resets": resets,
            "deferred_checks": deferred,
            "temporary_mismatches_resolved": resolved,
        },
    }
