import json
import torch
import random
import numpy as np
from typing import Any, Mapping
from abc import ABC, abstractmethod
from torch import FloatTensor, LongTensor
from torch.nn import functional as F
    
def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise "Boolean value expected."
    
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def top_k_top_p_filtering(
    logits,
    top_k=0,
    top_p=1.0,
    filter_value=-float("inf"),
    min_tokens_to_keep=1,
):
    """
    logits: [batch_size, vocab_size]
    """
    # Top-k filtering
    if top_k is not None and top_k > 0:
        top_k = min(max(top_k, min_tokens_to_keep), logits.size(-1))
        threshold = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < threshold, filter_value)

    # Top-p / nucleus filtering
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits.float(), dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., :min_tokens_to_keep] = False
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False

        indices_to_remove = sorted_indices_to_remove.scatter(
            dim=-1,
            index=sorted_indices,
            src=sorted_indices_to_remove
        )
        logits = logits.masked_fill(indices_to_remove, filter_value)

    return logits

def calculate_bpt(data):
    sum_bits_embedded = 0
    sum_tokens = 0

    total_samples = 0
    for obj in data:
        sum_bits_embedded += len(obj.get('decoded_stego_message', [])[0])
        sum_tokens += obj.get('stego_output_length', [])[0]
        total_samples += 1
    
    return sum_bits_embedded / sum_tokens

def calculate_bit_match_ratio(data):
    total_matches = 0
    total_bits = 0

    for obj in data:
        decoded_list = obj.get('decoded_stego_message', [])
        decoded = decoded_list[0] if decoded_list else ''
        decoded_bits = list(decoded)

        embedded_list = obj.get('embedded_stego_message', [])
        embedded = embedded_list[0] if embedded_list else []
        embedded_bits = [str(bit) for bit in embedded]

        n = len(decoded_bits)
        if n == 0:
            continue

        current_matches = sum(
            d == e for d, e in zip(decoded_bits, embedded_bits[:n])
        )

        total_matches += current_matches
        total_bits += n

    if total_bits == 0:
        return 0.0, 0, 0
    match_ratio = total_matches / total_bits
    return match_ratio, total_matches, total_bits

def convert_tensor_to_list(obj):
    if isinstance(obj, torch.Tensor):
        return obj.cpu().numpy().tolist()
    elif isinstance(obj, list):
        return [convert_tensor_to_list(item) for item in obj]
    elif isinstance(obj, dict):
        return {key: convert_tensor_to_list(value) for key, value in obj.items()}
    else:
        return obj
    
def write_jsonlines(data, file_path):
    with open(file_path, 'w') as fp:
        for obj in data:
            obj.pop('prompt_inputs', None)
            converted_obj = convert_tensor_to_list(obj)
            fp.write(json.dumps(converted_obj) + '\n')

def write_json(obj: Mapping[str, Any], filename: str, indent: int = None):
    if 'private_key' in obj and isinstance(obj['private_key'], bytes):
        obj['private_key'] = obj['private_key'].decode("utf-8")
        
    if 'pseudo_stream' in obj:
        del obj['pseudo_stream']
        
    if 'message_stream' in obj:
        del obj['message_stream']
        
    if 'key_stream' in obj:
        del obj['key_stream']
        
    with open(filename, "w") as fp:
        json.dump(obj, fp, indent=indent)

class AbstractShuffleCode(ABC):
    @classmethod
    @abstractmethod
    def from_random(
        cls,
        #  rng: Union[torch.Generator, list[torch.Generator]],
        rng: torch.Generator | list[torch.Generator],
        vocab_size: int,
    ):
        """When rng is a list, it should have the same length as the batch size."""
        pass


class AbstractReorganize(ABC):
    watermark_code_type: type[AbstractShuffleCode]

    @abstractmethod
    def reorganize_logits(
        self, code: AbstractShuffleCode, p_logits: FloatTensor
    ) -> FloatTensor:
        pass


class AbstractScore(ABC):
    @abstractmethod
    def score(self, p_logits: FloatTensor, q_logits: FloatTensor) -> FloatTensor:
        """p is the original distribution, q is the distribution after reorganizing."""
        pass


class LLR_Score(AbstractScore):
    def score(self, p_logits: FloatTensor, q_logits: FloatTensor) -> FloatTensor:
        return F.log_softmax(q_logits, dim=-1) - F.log_softmax(p_logits, dim=-1)


class AbstractContextCodeExtractor(ABC):
    @abstractmethod
    def extract(self, context: LongTensor) -> any:
        """Should return a context code `c` which will be used to initialize a torch.Generator."""
        pass