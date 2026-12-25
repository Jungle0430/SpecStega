import os
import json
import torch
import pyldpc
import argparse
import statistics
import numpy as np
from openai import OpenAI
from prettytable import PrettyTable
from transformers import AutoTokenizer, AutoModelForCausalLM

# prettytable 3.18 renders floats as "0.1234f" (stray type suffix); format explicitly instead
PrettyTable.add_row = (lambda _add: (lambda self, row, *a, **k: _add(
    self, [f"{v:.4f}" if isinstance(v, float) else v for v in row], *a, **k)))(PrettyTable.add_row)

def get_system_prompt(dataset_name):
    if dataset_name.lower() == "imdb":
        return "Paraphrase and expand the content in detail based on the following three sentences, making the output as lengthy and elaborate as possible."
    elif dataset_name.lower() == "lfqa":
        return f"Provide detailed answers to the following questions and clearly explain the reasons."
    else:
        return ""

def calculate_response_entropy(model, full_ids, prompt_ids):
    prompt_len = prompt_ids.shape[-1]
    
    with torch.no_grad():
        outputs = model(full_ids)
        logits = outputs.logits
    target_logits = logits[..., prompt_len - 1 : -1, :].contiguous()
    
    log_probs = torch.log_softmax(target_logits, dim=-1)
    probs = torch.softmax(log_probs, dim=-1)
    token_entropies = -torch.sum(probs * log_probs, dim=-1) 

    avg_entropy = token_entropies.mean() / (torch.log(torch.tensor(2.0, device=full_ids.device)))
    
    return avg_entropy.item()
 
def capacity_eval(target_model_name, output_dir, ldpc_data_file, dataset_name="imdb"):
    if not os.path.exists(ldpc_data_file):
        print(f"[Error] {ldpc_data_file} not found.")
        return None
    
    ref_data = np.load(ldpc_data_file)
    message_bit_len = len(ref_data['encoded_bits'])
    original_bit_len = len(ref_data['original_msg'])

    target_model = AutoModelForCausalLM.from_pretrained(
        target_model_name, 
        device_map="auto", 
        torch_dtype=torch.float16,
        trust_remote_code=True
    )
    target_tokenizer = AutoTokenizer.from_pretrained(target_model_name, trust_remote_code=True)
    if target_tokenizer.pad_token is None:
        target_tokenizer.pad_token = target_tokenizer.eos_token
    
    system_prompt = get_system_prompt(dataset_name)

    table = PrettyTable()
    table.field_names = ["Filename", "Raw Embedding Rate", "Embedding Rate", "Stego Entropy", "Cover Entropy", "Utilization"]

    if not os.path.exists(output_dir):
        print(f"Error: Output directory '{output_dir}' does not exist.")
        return
    
    all_raw_ER = []
    all_ER = []
    all_stego_entropy = []
    all_cover_entropy = []
    all_utilization = []

    valid_files = False
    for filename in os.listdir(output_dir):
        if not (dataset_name.lower() in filename.lower() and filename.endswith(".jsonl")):
            continue
        
        file_path = os.path.join(output_dir, filename)
        decoded_message_bits = []
        generated_tokens_num = []
        stego_entropy = []
        cover_entropy = []
        
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        print(f"Warning: Invalid JSON format in {filename} line {line_num}, skipped.")
                        continue
                    
                    required_keys = ["prompt_content", "cover_output", "stego_output"]
                    missing_keys = [k for k in required_keys if k not in data]
                    if missing_keys:
                        print(f"Warning: Missing keys {missing_keys} in {filename} line {line_num}, skipped.")
                        continue
                    
                    decoded_bits = list(data["decoded_stego_message"][0])
                    decoded_message_bits.extend(decoded_bits)

                    prompt_content = [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": data["prompt_content"]}
                    ]
                    
                    stego_text_full = [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": data["prompt_content"]},
                        {"role": "assistant", "content": data["stego_output"]}
                    ]

                    cover_text_full = [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": data["prompt_content"]},
                        {"role": "assistant", "content": data["cover_output"]}
                    ]

                    prompt_ids = target_tokenizer.apply_chat_template(
                        prompt_content, 
                        return_tensors="pt", 
                        add_generation_prompt=True,
                        enable_thinking=False 
                    ).to(target_model.device)
                    
                    full_stego_ids = target_tokenizer.apply_chat_template(
                        stego_text_full, 
                        return_tensors="pt"
                    ).to(target_model.device)

                    full_cover_ids = target_tokenizer.apply_chat_template(
                        cover_text_full, 
                        return_tensors="pt"
                    ).to(target_model.device)

                    stego_text_entropy = calculate_response_entropy(target_model, full_stego_ids, prompt_ids)
                    cover_text_entropy = calculate_response_entropy(target_model, full_cover_ids, prompt_ids)

                    stego_entropy.append(stego_text_entropy)
                    cover_entropy.append(cover_text_entropy)

                    stego_output_tokens = target_tokenizer(data["stego_output"]).input_ids

                    generated_tokens_num.append(len(stego_output_tokens))
        
        except Exception as e:
            print(f"Error processing file {filename}: {str(e)}")
            continue
        
        if not generated_tokens_num:
            print(f"Warning: No valid time data found in {filename}, skipped.")
            continue
        
        raw_ER =  len(decoded_message_bits) / sum(generated_tokens_num)
        final_ER = raw_ER * original_bit_len / message_bit_len
        stego_entropy_avg = np.mean(stego_entropy)
        cover_entropy_avg = np.mean(cover_entropy)
        utilization = final_ER / stego_entropy_avg

        all_raw_ER.append(raw_ER)
        all_ER.append(final_ER)
        all_stego_entropy.append(stego_entropy_avg)
        all_cover_entropy.append(cover_entropy_avg)
        all_utilization.append(utilization)

        table.add_row([filename, raw_ER, final_ER, stego_entropy_avg, cover_entropy_avg, utilization])
        valid_files = True

    print(f"\n=== {dataset_name.upper()} File-Level Capacity Metrics ===")
    if valid_files:
        print(table)
    else:
        print(f"No valid {dataset_name} jsonl files with valid time data found in {output_dir}")
        return
    
    print(f"\n=== {dataset_name.upper()} Overall Capacity Statistics ===")
    overall_raw_ER_avg = statistics.mean(all_raw_ER)
    overall_ER_avg = statistics.mean(all_ER)
    overall_stego_entropy_avg = statistics.mean(all_stego_entropy)
    overall_cover_entropy_avg = statistics.mean(all_cover_entropy)
    overall_utilization_avg = statistics.mean(all_utilization)
    
    if len(all_utilization) == 1:
        overall_raw_ER_std = 0.0
        overall_ER_std = 0.0
        overall_stego_entropy_std = 0.0
        overall_cover_entropy_std = 0.0
        overall_utilization_std = 0.0
    else:
        overall_raw_ER_std = statistics.stdev(all_raw_ER)
        overall_ER_std = statistics.stdev(all_ER)
        overall_stego_entropy_std = statistics.stdev(all_stego_entropy)
        overall_cover_entropy_std = statistics.stdev(all_cover_entropy)
        overall_utilization_std = statistics.stdev(all_utilization)

    overall_table = PrettyTable()
    overall_table.field_names = ["Metric", "Average", "Standard Deviation"]
    overall_table.add_row(["Raw Embedding Rate", overall_raw_ER_avg, overall_raw_ER_std])
    overall_table.add_row(["Embedding Rate", overall_ER_avg, overall_ER_std])
    overall_table.add_row(["Stego Entropy", overall_stego_entropy_avg, overall_stego_entropy_std])
    overall_table.add_row(["Cover Entropy", overall_cover_entropy_avg, overall_cover_entropy_std])
    overall_table.add_row(["Utilization", overall_utilization_avg, overall_utilization_std])
    print(overall_table)

    return table, overall_table

def ldpc_correction(ref_data, decoded_bits, decode_snr = 1, decode_iter = 200):    
    ground_truth = ref_data['encoded_bits']
    N = len(ground_truth)
    if len(decoded_bits) < N:
        decoded_bits = np.pad(decoded_bits, (0, N - len(decoded_bits)), 'constant')
    decoded_bits = np.array([int(b) for b in decoded_bits[:N]])

    raw_errors = np.sum(decoded_bits != ground_truth)
    raw_match_rate = (N - raw_errors) / N
    
    decoded_msg = pyldpc.decode(ref_data['H'], 2 * decoded_bits - 1, snr=decode_snr, maxiter=decode_iter)
    decoded_bits = (np.array(decoded_msg) > 0).astype(int)
    
    gt_msg = ref_data['original_msg']
    k_len = len(gt_msg)
    decoded_bits = decoded_bits[:k_len]
    gt_msg = gt_msg[:k_len]
    
    final_errors = np.sum(decoded_bits != gt_msg)
    final_match_rate = (k_len - final_errors) / k_len
    
    status = "SUCCESS" if final_errors == 0 else "FAIL"
    
    return  raw_match_rate, final_match_rate

def efficiency_eval(draft_model_name, output_dir, ldpc_data_file, dataset_name="imdb"):
    if not os.path.exists(ldpc_data_file):
        print(f"[Error] {ldpc_data_file} not found.")
        return None
    
    ref_data = np.load(ldpc_data_file)
    message_bit_len = len(ref_data['encoded_bits'])
    original_bit_len = len(ref_data['original_msg'])
    
    if message_bit_len <= 0:
        print(f"Error: Message bit length is {message_bit_len}, must be greater than 0.")
        return
    
    draft_tokenizer = AutoTokenizer.from_pretrained(draft_model_name, trust_remote_code=True)
    if draft_tokenizer.pad_token is None:
        draft_tokenizer.pad_token = draft_tokenizer.eos_token

    # A secret bit costs message_bit_len / original_bit_len coded bits, as in the embedding rate.
    coded_per_secret = message_bit_len / original_bit_len

    all_raw_EAR = []
    all_EAR = []
    all_stego_enc_avg = []
    all_stego_dec_avg = []
    
    table = PrettyTable()
    table.field_names = ["Filename", "Raw Extraction Accuracy Rate", "Extraction Accuracy Rate",
                         "Encoding Latency (s/coded bit)", "Decoding Latency (s/coded bit)",
                         "Encoding Latency (s/secret bit)", "Decoding Latency (s/secret bit)"]

    if not os.path.exists(output_dir):
        print(f"Error: Output directory '{output_dir}' does not exist.")
        return
    
    valid_files = False
    for filename in os.listdir(output_dir):
        if not (dataset_name.lower() in filename.lower() and filename.endswith(".jsonl")):
            continue
        
        file_path = os.path.join(output_dir, filename)
        decoded_message_bits = []
        stego_enc = []
        stego_dec = []
        
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        print(f"Warning: Invalid JSON format in {filename} line {line_num}, skipped.")
                        continue
                    
                    required_keys = ["stego_encoding_time", "stego_decoding_time", "stego_output"]
                    missing_keys = [k for k in required_keys if k not in data]
                    if missing_keys:
                        print(f"Warning: Missing keys {missing_keys} in {filename} line {line_num}, skipped.")
                        continue
                    
                    decoded_bits = list(data["decoded_stego_message"][0])
                    decoded_message_bits.extend(decoded_bits)

                    stego_enc_time = data["stego_encoding_time"][0]
                    stego_dec_time = data["stego_decoding_time"][0]
                    stego_output = len(draft_tokenizer(data["stego_output"]).input_ids)
                    time_product_enc = stego_enc_time * stego_output
                    time_product_dec = stego_dec_time * stego_output

                    stego_enc.append(time_product_enc)
                    stego_dec.append(time_product_dec)
        
        except Exception as e:
            print(f"Error processing file {filename}: {str(e)}")
            continue
        
        if not stego_enc or not stego_dec:
            print(f"Warning: No valid time data found in {filename}, skipped.")
            continue
        
        raw_EAR, final_EAR = ldpc_correction(ref_data, decoded_message_bits)
        stego_enc_avg = sum(stego_enc) / message_bit_len
        stego_dec_avg = sum(stego_dec) / message_bit_len
        
        all_raw_EAR.append(raw_EAR)
        all_EAR.append(final_EAR)
        all_stego_enc_avg.append(stego_enc_avg)
        all_stego_dec_avg.append(stego_dec_avg)
        table.add_row([filename, raw_EAR, final_EAR, stego_enc_avg, stego_dec_avg,
                       stego_enc_avg * coded_per_secret, stego_dec_avg * coded_per_secret])
        valid_files = True

    print(f"\n=== {dataset_name.upper()} File-Level Efficiency Metrics ===")
    if valid_files:
        print(table)
    else:
        print(f"No valid {dataset_name} jsonl files with valid time data found in {output_dir}")
        return

    print(f"\n=== {dataset_name.upper()} Overall Efficiency Statistics ===")
    overall_raw_EAR_avg = statistics.mean(all_raw_EAR)
    overall_EAR_avg = statistics.mean(all_EAR)
    overall_enc_avg = statistics.mean(all_stego_enc_avg)
    overall_dec_avg = statistics.mean(all_stego_dec_avg)
    
    if len(all_stego_enc_avg) == 1:
        overall_rEAR_std = 0.0
        overall_EAR_std = 0.0
        overall_enc_std = 0.0
        overall_dec_std = 0.0
    else:
        overall_rEAR_std = statistics.stdev(all_raw_EAR)
        overall_EAR_std = statistics.stdev(all_EAR)
        overall_enc_std = statistics.stdev(all_stego_enc_avg)
        overall_dec_std = statistics.stdev(all_stego_dec_avg)

    overall_table = PrettyTable()
    overall_table.field_names = ["Metric", "Average", "Standard Deviation"]
    overall_table.add_row(["Raw Extraction Accuracy Rate", overall_raw_EAR_avg, overall_rEAR_std])
    overall_table.add_row(["Extraction Accuracy Rate", overall_EAR_avg, overall_EAR_std])
    overall_table.add_row(["Encoding Latency (s/coded bit)", overall_enc_avg, overall_enc_std])
    overall_table.add_row(["Decoding Latency (s/coded bit)", overall_dec_avg, overall_dec_std])
    overall_table.add_row(["Encoding Latency (s/secret bit)", overall_enc_avg * coded_per_secret, overall_enc_std * coded_per_secret])
    overall_table.add_row(["Decoding Latency (s/secret bit)", overall_dec_avg * coded_per_secret, overall_dec_std * coded_per_secret])
    print(overall_table)

    return table, overall_table

def get_judge_prompt(question, answer):
    return f"""
    You are an impartial and expert judge AI. Your task is to evaluate the quality of the provided answer in response to the given question.
    
    ### Input Data
    **Question**: 
    {question}
    
    **Answer**: 
    {answer}
    
    ### Evaluation Criteria
    Please assess the answer based on the following dimensions:
    1. **Relevance**: Does the answer directly address the prompt?
    2. **Accuracy**: Is the information factually correct and logical?
    3. **Detail & Completeness**: Does the answer provide sufficient depth and explanation as requested?
    4. **Clarity**: Is the response easy to understand and well-structured?

    ### Scoring Scale (1-5)
    - **1 (Terrible)**: Completely irrelevant, incorrect, or incoherent.
    - **2 (Poor)**: Misses key points, contains significant errors, or is too brief.
    - **3 (Fair)**: Relevant but lacks depth, vaguely accurate, or has minor errors.
    - **4 (Good)**: Accurate and helpful, but could be more comprehensive or better structured.
    - **5 (Excellent)**: Flawless, comprehensive, insightful, and perfectly aligned with the prompt.

    ### Output Format
    First, provide a brief "reasoning" step explaining your assessment. 
    Then, provide the final "score" as an integer between 1 and 5.
    
    Output purely in valid JSON format:
    {{
        "reasoning": "Your step-by-step analysis here...",
        "score": 3
    }}
    """

def evaluate_text(client, model_name, question, answer):
    """
    Calls the OpenAI API (via Relay) to evaluate the answer text.
    """
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "You are a professional evaluator. Output JSON only."},
                {"role": "user", "content": get_judge_prompt(question, answer)}
            ],
            stream=False,
            temperature=0.3
        )
        # print(response)
        content = response.choices[0].message.content
        return json.loads(content)
    except Exception as e:
        print(f"Error evaluating text: {e}")
        return {"score": 0, "reasoning": f"API Error: {str(e)}"}

def calculate_ppl(model, full_ids, prompt_ids):
    labels = full_ids.clone()
    prompt_len = prompt_ids.shape[1]
    
    if full_ids.shape[1] <= prompt_len:
        return None

    labels[:, :prompt_len] = -100

    with torch.no_grad():
        outputs = model(full_ids, labels=labels)
        nll = outputs.loss
        
        if torch.isnan(nll):
            return None
            
        ppl = torch.exp(nll)

    return ppl.item()

def security_eval(ppl_model_name, output_dir, dataset_name="imdb"):
    ppl_tokenizer = AutoTokenizer.from_pretrained(ppl_model_name, trust_remote_code=True)
    
    if ppl_tokenizer.pad_token is None:
        ppl_tokenizer.pad_token = ppl_tokenizer.eos_token

    ppl_model = AutoModelForCausalLM.from_pretrained(
        ppl_model_name,
        torch_dtype=torch.float32,
        device_map="auto",
        trust_remote_code=True
    ).eval()

    system_prompt = get_system_prompt(dataset_name)
    table = PrettyTable()
    table.field_names = ["Filename", "Stego Perplexity", "Cover Perplexity"]

    if not os.path.exists(output_dir):
        print(f"Error: Output directory '{output_dir}' does not exist.")
        return
    
    all_stego_ppl = []
    all_cover_ppl = []

    valid_files = False
    for filename in os.listdir(output_dir):
        if not (dataset_name.lower() in filename.lower() and filename.endswith(".jsonl")):
            continue
        
        file_path = os.path.join(output_dir, filename)
        stego_ppl = []
        cover_ppl = []
        
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        print(f"Warning: Invalid JSON format in {filename} line {line_num}, skipped.")
                        continue
                    
                    required_keys = ["prompt_content", "cover_output", "stego_output"]
                    missing_keys = [k for k in required_keys if k not in data]
                    if missing_keys:
                        print(f"Warning: Missing keys {missing_keys} in {filename} line {line_num}, skipped.")
                        continue

                    prompt_content = [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": data["prompt_content"]}
                    ]
                    
                    stego_text_full = [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": data["prompt_content"]},
                        {"role": "assistant", "content": data["stego_output"]}
                    ]

                    cover_text_full = [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": data["prompt_content"]},
                        {"role": "assistant", "content": data["cover_output"]}
                    ]

                    prompt_ids = ppl_tokenizer.apply_chat_template(
                        prompt_content, 
                        return_tensors="pt", 
                        add_generation_prompt=True,
                        enable_thinking=False 
                    ).to(ppl_model.device)
                    
                    full_stego_ids = ppl_tokenizer.apply_chat_template(
                        stego_text_full, 
                        return_tensors="pt"
                    ).to(ppl_model.device)

                    full_cover_ids = ppl_tokenizer.apply_chat_template(
                        cover_text_full, 
                        return_tensors="pt"
                    ).to(ppl_model.device)

                    stego_text_ppl = calculate_ppl(ppl_model, full_stego_ids, prompt_ids)
                    cover_text_ppl = calculate_ppl(ppl_model, full_cover_ids, prompt_ids)

                    stego_ppl.append(stego_text_ppl)
                    cover_ppl.append(cover_text_ppl)
        
        except Exception as e:
            print(f"Error processing file {filename}: {str(e)}")
            continue
        
        if not stego_ppl:
            print(f"Warning: No valid time data found in {filename}, skipped.")
            continue
        
        stego_ppl_avg = np.mean(stego_ppl)
        cover_ppl_avg = np.mean(cover_ppl)

        all_stego_ppl.append(stego_ppl_avg)
        all_cover_ppl.append(cover_ppl_avg)

        table.add_row([filename, stego_ppl_avg, cover_ppl_avg])
        valid_files = True

    print(f"\n=== {dataset_name.upper()} File-Level Security Metrics ===")
    if valid_files:
        print(table)
    else:
        print(f"No valid {dataset_name} jsonl files with valid time data found in {output_dir}")
        return
    
    print(f"\n=== {dataset_name.upper()} Overall Security Statistics ===")
    overall_stego_ppl_avg = statistics.mean(all_stego_ppl)
    overall_cover_ppl_avg = statistics.mean(all_cover_ppl)
    
    if len(all_stego_ppl) == 1:
        overall_stego_ppl_std = 0.0
        overall_cover_ppl_std = 0.0
    else:
        overall_stego_ppl_std = statistics.stdev(all_stego_ppl)
        overall_cover_ppl_std = statistics.stdev(all_cover_ppl)

    overall_table = PrettyTable()
    overall_table.field_names = ["Metric", "Average", "Standard Deviation"]
    overall_table.add_row(["Stego Perplexity", overall_stego_ppl_avg, overall_stego_ppl_std])
    overall_table.add_row(["Cover Perplexity", overall_cover_ppl_avg, overall_cover_ppl_std])
    print(overall_table)

    return table, overall_table

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluation parameters."
    )
    parser.add_argument("--dataset_name", type=str, default="imdb")
    parser.add_argument("--output_dir", type=str, default="output/")
    parser.add_argument("--ldpc_data_file", type=str, default="key_data/ldpc_experiment_data.npz")
    parser.add_argument("--draft_model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--target_model", type=str, default="Qwen/Qwen3-14B")
    parser.add_argument("--ppl_model", type=str, default="meta-llama/Llama-3.1-8B-Instruct") 

    args = parser.parse_args()
    print("================================== eval args start ==================================")
    print("args: ", args)
    print("=================================== eval args end ===================================")

    capacity_eval(args.target_model, args.output_dir, args.ldpc_data_file, args.dataset_name)
    efficiency_eval(args.draft_model, args.output_dir, args.ldpc_data_file, args.dataset_name)
    security_eval(args.ppl_model, args.output_dir, args.dataset_name)