import importlib
import os

import gradio as gr
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils.base import setup_seed
from utils.theme import LightBlueTheme

TARGET_MODEL_NAME = os.environ.get("SPECSTEGA_TARGET_MODEL", "Qwen/Qwen3-14B")
DRAFT_MODEL_NAME = os.environ.get("SPECSTEGA_DRAFT_MODEL", "Qwen/Qwen3-0.6B")
DEVICE = os.environ.get("SPECSTEGA_DEVICE", "cpu")
# The sender and the receiver must use the same version: v1 (the paper) or v2.
VERSION = os.environ.get("SPECSTEGA_VERSION", "v1")
retoksync = importlib.import_module(f"utils.{VERSION}.retoksync_demo")

DATA_BIT_COUNT = 11
CODEWORD_BIT_COUNT = 16
HAMMING_DATA_POSITIONS = (3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15)
HAMMING_PARITY_POSITIONS = (1, 2, 4, 8)
OVERALL_PARITY_POSITION = 16

print(f"Loading target model on {DEVICE}...")
target_tokenizer = AutoTokenizer.from_pretrained(
    TARGET_MODEL_NAME,
    trust_remote_code=True,
)
target_model = AutoModelForCausalLM.from_pretrained(
    TARGET_MODEL_NAME,
    device_map="auto" if DEVICE == "cuda" else "cpu",
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    trust_remote_code=True,
).eval()

print(f"Loading draft model on {DEVICE}...")
draft_tokenizer = AutoTokenizer.from_pretrained(
    DRAFT_MODEL_NAME,
    trust_remote_code=True,
)
draft_model = AutoModelForCausalLM.from_pretrained(
    DRAFT_MODEL_NAME,
    device_map=DEVICE,
    torch_dtype=torch.float32,
    trust_remote_code=True,
).eval()

if target_tokenizer.pad_token is None:
    target_tokenizer.pad_token = target_tokenizer.eos_token
if draft_tokenizer.pad_token is None:
    draft_tokenizer.pad_token = draft_tokenizer.eos_token


def normalize_binary_message(message: str, target_length: int = DATA_BIT_COUNT) -> str:
    cleaned = "".join(message.split())

    if not cleaned:
        raise gr.Error("The secret message cannot be empty.")
    if any(bit not in "01" for bit in cleaned):
        raise gr.Error("The secret message must contain only 0 and 1.")

    if len(cleaned) < target_length:
        cleaned = cleaned.ljust(target_length, "0")
    else:
        cleaned = cleaned[:target_length]

    return cleaned


def bits_to_str(bits) -> str:
    return "".join(str(int(bit)) for bit in bits)


def extended_hamming_encode(data_bits):
    if len(data_bits) != DATA_BIT_COUNT:
        raise ValueError(f"Expected {DATA_BIT_COUNT} data bits.")
    if any(int(bit) not in (0, 1) for bit in data_bits):
        raise ValueError("Data bits must be binary.")

    codeword = [0] * (CODEWORD_BIT_COUNT + 1)

    for position, bit in zip(HAMMING_DATA_POSITIONS, data_bits):
        codeword[position] = int(bit)

    for parity_position in HAMMING_PARITY_POSITIONS:
        parity = 0
        for position in range(1, OVERALL_PARITY_POSITION):
            if position & parity_position:
                parity ^= codeword[position]
        codeword[parity_position] = parity

    overall_parity = 0
    for position in range(1, OVERALL_PARITY_POSITION):
        overall_parity ^= codeword[position]
    codeword[OVERALL_PARITY_POSITION] = overall_parity

    return codeword[1:]


def extended_hamming_decode(received_bits):
    if len(received_bits) != CODEWORD_BIT_COUNT:
        raise ValueError(f"Expected {CODEWORD_BIT_COUNT} codeword bits.")
    if any(int(bit) not in (0, 1) for bit in received_bits):
        raise ValueError("Codeword bits must be binary.")

    codeword = [0] + [int(bit) for bit in received_bits]

    syndrome = 0
    for parity_position in HAMMING_PARITY_POSITIONS:
        parity = 0
        for position in range(1, OVERALL_PARITY_POSITION):
            if position & parity_position:
                parity ^= codeword[position]
        if parity:
            syndrome |= parity_position

    overall_parity = 0
    for position in range(1, CODEWORD_BIT_COUNT + 1):
        overall_parity ^= codeword[position]

    if syndrome == 0 and overall_parity == 0:
        status = "No error detected."
    elif syndrome != 0 and overall_parity == 1:
        codeword[syndrome] ^= 1
        status = f"Corrected one bit at codeword position {syndrome}."
    elif syndrome == 0 and overall_parity == 1:
        codeword[OVERALL_PARITY_POSITION] ^= 1
        status = "Corrected one bit at the overall parity position."
    else:
        status = "Detected an uncorrectable double-bit error."

    data_bits = [codeword[position] for position in HAMMING_DATA_POSITIONS]
    corrected_codeword = codeword[1:]
    return data_bits, corrected_codeword, status


def normalize_extracted_codeword(extracted_bits):
    """The last complete codeword: v1 repeats the codeword until the receiver can decode it."""
    binary_bits = [int(bit) for bit in extracted_bits if int(bit) in (0, 1)]
    if len(binary_bits) < CODEWORD_BIT_COUNT:
        raise gr.Error(
            f"Only {len(binary_bits)} bits were extracted; at least "
            f"{CODEWORD_BIT_COUNT} bits are required for Hamming decoding."
        )
    end = len(binary_bits) // CODEWORD_BIT_COUNT * CODEWORD_BIT_COUNT
    return binary_bits[end - CODEWORD_BIT_COUNT:end]


def can_recover(received_bits, data_bits) -> bool:
    if len(received_bits) < CODEWORD_BIT_COUNT:
        return False
    return extended_hamming_decode(normalize_extracted_codeword(received_bits))[0] == data_bits


def get_random_stream(length, seed=2026):
    rng = np.random.RandomState(seed)
    return rng.randint(0, 2, length).tolist()


def generate_stego_text(
    prompt_text,
    secret_message,
    seed,
    alpha,
    theta,
    max_new_tokens,
):
    setup_seed(int(seed))

    normalized_message = normalize_binary_message(secret_message)
    data_bits = [int(bit) for bit in normalized_message]
    message_bits = extended_hamming_encode(data_bits)

    expected_length = 4096
    pseudo_stream = get_random_stream(expected_length, int(seed))
    key_stream = get_random_stream(expected_length, int(seed) + 1)

    messages = [
        {
            "role": "system",
            "content": "Provide detailed answers to the following questions.",
        },
        {"role": "user", "content": prompt_text},
    ]
    prompt_inputs = draft_tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        enable_thinking=False,
    ).to(DEVICE)

    version_kwargs = {}
    if VERSION == "v1":
        version_kwargs["can_recover"] = lambda bits: can_recover(bits, data_bits)

    result = retoksync.generate_with_retoksync(
        prompt_inputs=prompt_inputs,
        message=message_bits,
        pseudo_stream=pseudo_stream,
        key_stream=key_stream,
        target_model=target_model,
        draft_model=draft_model,
        tokenizer=draft_tokenizer,
        alpha=alpha,
        theta=theta,
        max_new_tokens=max_new_tokens,
        device=DEVICE,
        **version_kwargs,
    )
    stego_text_only = result["text"]
    with open("stego_text.txt", "w", encoding="utf-8") as file:
        file.write(stego_text_only)

    embedded_bits = len(result["embedded_message"])
    if not result.get("recoverable", embedded_bits >= len(message_bits)):
        gr.Warning(
            "The text ended before the message could be recovered from it. "
            "Generate again with another seed or prompt."
        )

    stats = result["stats"]
    sync_status = (
        f"Embedded bits: {embedded_bits} (codeword length {len(message_bits)})\n"
        f"Ambiguity resets: {stats['ambiguity_resets']}\n"
        f"Deferred checks: {stats['deferred_checks']}\n"
        f"Temporary mismatches resolved: {stats['temporary_mismatches_resolved']}\n"
        f"Generated/receiver tokens: {stats['generated_tokens']}/{stats['receiver_tokens']}"
    )
    return stego_text_only, normalized_message, bits_to_str(message_bits), sync_status


def extract_secret_message(
    prompt_text,
    stego_text,
    seed,
    alpha,
    theta,
):
    setup_seed(int(seed))

    if stego_text is None or str(stego_text).strip() in {"", "None"}:
        try:
            with open("stego_text.txt", "r", encoding="utf-8") as file:
                stego_text = file.read()
        except FileNotFoundError as exc:
            raise gr.Error(
                "No stego text was provided and stego_text.txt was not found."
            ) from exc

    messages = [
        {
            "role": "system",
            "content": "Provide detailed answers to the following questions.",
        },
        {"role": "user", "content": prompt_text},
    ]
    prompt_inputs = draft_tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        enable_thinking=False,
    ).to(DEVICE)

    expected_length = 4096
    pseudo_stream = get_random_stream(expected_length, int(seed))
    key_stream = get_random_stream(expected_length, int(seed) + 1)
    extracted_bits = retoksync.extract_visible_message(
        prompt_inputs=prompt_inputs,
        stego_text=stego_text,
        draft_model=draft_model,
        tokenizer=draft_tokenizer,
        pseudo_stream=pseudo_stream,
        key_stream=key_stream,
        alpha=alpha,
        theta=theta,
        device=DEVICE,
    )

    received_codeword = normalize_extracted_codeword(extracted_bits)
    decoded_bits, corrected_codeword, status = extended_hamming_decode(
        received_codeword
    )
    return (
        bits_to_str(decoded_bits),
        bits_to_str(received_codeword),
        bits_to_str(corrected_codeword),
        status,
    )


with gr.Blocks(theme=LightBlueTheme(), title=f"SpecStega Demo ({VERSION})") as demo:
    gr.Markdown(
        """
        <div style='text-align: center; font-size: 16pt; font-weight: bold;'>
            SpecStega Testing Interface
        </div>
        """
    )

    with gr.Tabs():
        with gr.TabItem("Message Embedding"):
            gr.Markdown(
                "Enter 11 binary bits. Inputs shorter than 11 bits are padded "
                "with zeros on the right, and inputs longer than 11 bits are "
                "truncated to the first 11 bits."
            )

            with gr.Row():
                with gr.Column():
                    gen_prompt = gr.Textbox(
                        label="Prompt",
                        value="What is linguistic steganography?",
                        lines=1,
                    )
                    gen_msg = gr.Textbox(
                        label="Secret Message (11 Binary Bits)",
                        value="01010101010",
                        placeholder="Example: 01010101010",
                        max_lines=1,
                    )
                    gen_seed = gr.Number(label="Seed", value=2026, precision=0)

                    with gr.Accordion("Advanced Parameters", open=True):
                        gen_alpha = gr.Slider(
                            minimum=0.1,
                            maximum=10.0,
                            value=5.0,
                            label="Alpha",
                        )
                        gen_theta = gr.Slider(
                            minimum=0.5,
                            maximum=1.5,
                            value=0.8,
                            label="Theta",
                        )
                        gen_max_tokens = gr.Slider(
                            minimum=100,
                            maximum=10000,
                            value=5000,
                            step=1,
                            label="Max Generation Tokens",
                        )

                with gr.Column():
                    gen_output = gr.Textbox(
                        label="Generated Stego Text",
                        lines=15,
                        show_copy_button=True,
                    )
                    normalized_output = gr.Textbox(
                        label="Normalized 11-Bit Message",
                        interactive=False,
                    )
                    encoded_output = gr.Textbox(
                        label="Encoded 16-Bit Extended Hamming Codeword",
                        interactive=False,
                    )
                    sync_output = gr.Textbox(
                        label="ReTokSync Status (verified per token, gamma=1)",
                        lines=5,
                        interactive=False,
                    )
                    gen_btn = gr.Button("Generate Stego Text", variant="primary")

            gen_btn.click(
                fn=generate_stego_text,
                inputs=[
                    gen_prompt,
                    gen_msg,
                    gen_seed,
                    gen_alpha,
                    gen_theta,
                    gen_max_tokens,
                ],
                outputs=[gen_output, normalized_output, encoded_output, sync_output],
            )

        with gr.TabItem("Message Extraction"):
            gr.Markdown(
                "Paste the original prompt and generated text below. The last complete "
                "16-bit block is decoded with a (16,11) extended Hamming code."
            )

            with gr.Row():
                with gr.Column():
                    ext_prompt = gr.Textbox(
                        label="Prompt",
                        value="What is linguistic steganography?",
                        lines=1,
                    )
                    ext_stego_text = gr.Textbox(
                        label="Stego Text",
                        lines=10,
                    )

                with gr.Column():
                    ext_seed = gr.Number(label="Seed", value=2026, precision=0)

                    with gr.Accordion("Decoder Parameters", open=True):
                        ext_alpha = gr.Slider(
                            minimum=0.1,
                            maximum=10.0,
                            value=5.0,
                            label="Alpha",
                        )
                        ext_theta = gr.Slider(
                            minimum=0.5,
                            maximum=1.5,
                            value=0.8,
                            label="Theta",
                        )

                    ext_output_msg = gr.Textbox(
                        label="Recovered 11-Bit Message",
                        interactive=False,
                    )
                    ext_received_codeword = gr.Textbox(
                        label="Received 16-Bit Codeword",
                        interactive=False,
                    )
                    ext_corrected_codeword = gr.Textbox(
                        label="Corrected 16-Bit Codeword",
                        interactive=False,
                    )
                    ext_status = gr.Textbox(
                        label="Error Correction Status",
                        interactive=False,
                    )
                    ext_btn = gr.Button("Extract Message", variant="primary")

            ext_btn.click(
                fn=extract_secret_message,
                inputs=[
                    ext_prompt,
                    ext_stego_text,
                    ext_seed,
                    ext_alpha,
                    ext_theta,
                ],
                outputs=[
                    ext_output_msg,
                    ext_received_codeword,
                    ext_corrected_codeword,
                    ext_status,
                ],
            )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
