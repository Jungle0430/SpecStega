import importlib
import os

import gradio as gr
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils.base import setup_seed
from utils.theme import LightBlueTheme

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

if draft_tokenizer.pad_token is None:
    draft_tokenizer.pad_token = draft_tokenizer.eos_token


def bits_to_str(bits) -> str:
    return "".join(str(int(bit)) for bit in bits)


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


def get_random_stream(length, seed=2026):
    rng = np.random.RandomState(seed)
    return rng.randint(0, 2, length).tolist()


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


with gr.Blocks(theme=LightBlueTheme(), title=f"SpecStega Extraction Demo ({VERSION})") as demo:
    gr.Markdown(
        """
        <div style='text-align: center; font-size: 16pt; font-weight: bold;'>
            SpecStega Extraction Interface
        </div>
        """
    )

    gr.Markdown(
        "The embedded message is a 16-bit extended Hamming codeword that "
        "recovers an 11-bit binary message. The decoder corrects one-bit "
        "errors and detects two-bit errors."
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
                placeholder="Paste the generated stego text here.",
                lines=15,
            )
            ext_seed = gr.Number(
                label="Seed",
                value=2026,
                precision=0,
            )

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

            ext_btn = gr.Button("Extract Message", variant="primary")

        with gr.Column():
            ext_output_msg = gr.Textbox(
                label="Recovered 11-Bit Message",
                interactive=False,
            )
            ext_received_codeword = gr.Textbox(
                label="Extracted 16-Bit Codeword",
                interactive=False,
            )
            ext_corrected_codeword = gr.Textbox(
                label="Corrected 16-Bit Codeword",
                interactive=False,
            )
            ext_error_status = gr.Textbox(
                label="Error Correction Status",
                interactive=False,
            )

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
            ext_error_status,
        ],
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7861)
