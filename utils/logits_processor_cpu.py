## logits_processor_cpu.py
import copy
import torch
import random
import numpy as np
from utils.base import setup_seed
from dataclasses import dataclass, field
from transformers import DynamicCache
from typing import List, Optional, Any
from torch import FloatTensor, LongTensor

from utils.base import AbstractContextCodeExtractor, top_k_top_p_filtering

@dataclass
class All_ContextCodeExtractor(AbstractContextCodeExtractor):
    def extract(self, context: LongTensor) -> any:
        context = context.detach().cpu() if torch.is_tensor(context) else context
        return np.asarray(context).tobytes()


@dataclass
class PrevN_ContextCodeExtractor(AbstractContextCodeExtractor):
    """Extracts the last n tokens in the context"""

    n: int

    def extract(self, context: LongTensor) -> any:
        context = context[-self.n :]
        context = context.detach().cpu() if torch.is_tensor(context) else context
        return np.asarray(context).tobytes()


@dataclass
class StegoState:
    """Unified state management for StegoLogitsProcessor"""
    message_index: List[int] = field(default_factory=lambda: [0])
    key_index: List[int] = field(default_factory=list)
    pseudo_index: List[int] = field(default_factory=list)
    threshold: List[float] = field(default_factory=lambda: [0.0])
    message_length: List[int] = field(default_factory=lambda: [0])
    past_probs: List[Optional[torch.Tensor]] = field(default_factory=lambda: [None])
    past_random_values: List[Optional[float]] = field(default_factory=lambda: [None])
    past_shuffle_code: List[Optional[Any]] = field(default_factory=lambda: [None])
    
    flag: bool = False
    gamma_index: int = 0
    pseudo_slice: Optional[List[int]] = None
    shuffle_code: Optional[Any] = None
    current_embed_message: Optional[str] = None
    
    def initialize(self, key_stream_len: int, pseudo_stream_len: int):
        """Initialize state with random indices"""
        self.message_index = [0]
        self.key_index = [random.randint(0, key_stream_len // 2 - 1)]
        self.pseudo_index = [random.randint(0, pseudo_stream_len // 2 - 1)]
        self.threshold = [0.0]
        self.message_length = [0]
        self.past_probs = [None]
        self.past_random_values = [None]
        self.past_shuffle_code = [None]
        
        self.flag = False
        self.gamma_index = 0
        self.pseudo_slice = None
        self.shuffle_code = None
        self.current_embed_message = None
    
    def update_indices_after_embed(self, is_finished: bool):
        """Update message index based on embedding status"""
        if is_finished:
            self.message_index.append(self.message_index[-1] + 1)
        else:
            self.message_index.append(self.message_index[-1])
    
    def update_threshold(self, alpha_s: float, alpha: float):
        """Update threshold with alpha_s"""
        if abs(self.threshold[-1]) >= alpha:
            self.threshold.append(alpha_s)
        else:
            self.threshold.append(self.threshold[-1] + alpha_s)
    
    def rollback_to_index(self, n: int):
        """Rollback state to index n"""
        self.message_index = self.message_index[n:n+1]
        self.threshold = self.threshold[n:n+1]
        self.key_index = self.key_index[n:n+1]
        self.past_probs = self.past_probs[n+1:n+2]
        self.past_random_values = self.past_random_values[n+1:n+2]
        self.pseudo_index = self.pseudo_index[n:n+1]
        self.message_length = self.message_length[n+1:n+2]
        self.past_shuffle_code = self.past_shuffle_code[n:n+1]
    
    def prepare_for_gamma(self):
        """Prepare state for gamma iterations"""
        self.message_index = self.message_index[-1:]
        self.threshold = self.threshold[-1:]
        self.key_index = self.key_index[-1:]
        self.past_probs = self.past_probs[-1:]
        self.past_random_values = self.past_random_values[-1:]
        self.pseudo_index = self.pseudo_index[-1:]
        self.message_length = self.message_length[-1:]
        self.past_shuffle_code = self.past_shuffle_code[-1:]
    
    def prepare_for_new_round(self):
        """Prepare state for new round (gamma_index == 0)"""
        self.message_index = self.message_index[-1:]
        self.threshold = self.threshold[-1:]


class StegoLogitsProcessor:
    def __init__(
        self,
        reorganize,
        target_model,
        message: list[int],
        pseudo_stream: list[int],
        key_stream: list[int],
        vocab_size: int,
        context_width: int = 5,
        alpha: float = 1.0,
        theta: float = 0.3,
        delta: float=1e-5,
        scale: float=0.3,
        eos_token_id: int = 0,
        device: torch.device = torch.device("cpu" if not torch.cuda.is_available() else "cuda"),
        gamma: int = 5,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        private_key: str = "default_private_key"
    ):
        self.reorganize = reorganize
        self.target_model = target_model
        self.message = message
        self.index = 0
        self.pseudo_stream = pseudo_stream
        self.key_stream = key_stream
        self.vocab_size = vocab_size
        self.context_width = context_width
        self.alpha = alpha
        self.theta = theta
        self.delta = delta
        self.scale = scale
        self.context_code_extractor = PrevN_ContextCodeExtractor(self.context_width)
        self.device = device
        self.private_key = private_key.encode("utf-8")
        self.eos_token_id = eos_token_id
        self.gamma = gamma
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        
        self.state = StegoState()
        self.rng = torch.Generator(device=self.device)
        
        self.cache = None

    def initialize(self, input_ids):
        """
        Initialize logic for a new generation sequence.
        Automatically slices self.message based on previously finished bits.
        """
        context_code = self.context_code_extractor.extract(input_ids)
        seed = self._get_rng_seed(context_code)
        setup_seed(seed)
        
        finished_count = self.state.message_index[-1]
        self.index += finished_count
        self.message = self.message[finished_count:]
            
        self.state.initialize(len(self.key_stream), len(self.pseudo_stream))

        self.rng = torch.Generator(device=self.device)
        
        self.cache = DynamicCache()

    def _get_current_embed_message(self):
        if self.state.message_length[-1] > 0:
            message_repeat = [self.message[self.state.message_index[-1]]] * self.state.message_length[-1]
            self.state.pseudo_slice = self.pseudo_stream[
                self.state.pseudo_index[-1] : self.state.pseudo_index[-1] + self.state.message_length[-1]
            ]
            self.state.pseudo_index.append(self.state.pseudo_index[-1] + self.state.message_length[-1])
            self.state.current_embed_message = ''.join(
                map(str, [a ^ b for a, b in zip(message_repeat, self.state.pseudo_slice)])
            )
        else:
            self.state.current_embed_message = None
            self.state.pseudo_index.append(self.state.pseudo_index[-1])

    def finalize_status(self, final_input_ids: LongTensor):
        if self.state.flag:
            is_finished = self._embed_finished(final_input_ids)
            self.state.update_indices_after_embed(is_finished)
            
            # print(f"Finalized Status: Processed {self.state.message_index[-1]} bits.")

    def _embed_finished(self, input_ids: LongTensor) -> bool:
        if self.state.message_length[-1] == 0:
            self.state.threshold.append(self.state.threshold[-1])
            return False
        
        s_p_probs = torch.gather(
            self.state.past_probs[-1], -1, self.state.shuffle_code.shuffle.unsqueeze(0)
        )
        s_cumsum = torch.cumsum(s_p_probs, dim=-1)

        position = torch.nonzero(
            torch.eq(self.state.shuffle_code.shuffle.squeeze(0), input_ids[:, -1]), as_tuple=True
        )[0]

        if position > 0:
            j_start = s_cumsum[:, position - 1].item()
        else:
            j_start = 0.0
        j_end = s_cumsum[:, position].item()
        
        N_t = 2 ** self.state.message_length[-1]
        interval_length = 1.0 / N_t
        
        likelihood_m1 = 0.0
        likelihood_m0 = 0.0
        
        k_start = int(j_start / interval_length)
        k_end = min(int(j_end / interval_length) + 1, N_t)
        
        for k in range(k_start, k_end):
            i_start = k * interval_length
            i_end = (k + 1) * interval_length
            
            overlap_start = max(j_start, i_start)
            overlap_end = min(j_end, i_end)
            overlap_length = max(0, overlap_end - overlap_start)
            
            b_k = [int(bit) for bit in format(k, f'0{self.state.message_length[-1]}b')]
            xor_result = [a ^ b for a, b in zip(b_k, self.state.pseudo_slice)]
            hamming_weight = sum(xor_result)
            
            likelihood_m1 += overlap_length * hamming_weight
            likelihood_m0 += overlap_length * (self.state.message_length[-1] - hamming_weight)
        
        alpha_s = np.log((likelihood_m1 + self.delta) / (likelihood_m0 + self.delta)).item()
        if self.scale > 0:
            alpha_s = min(self.alpha * self.scale, alpha_s) if alpha_s > 0 else max(-self.alpha * self.scale, alpha_s)
        
        self.state.update_threshold(alpha_s, self.alpha)
        # print(f"Embedding alpha_s: {alpha_s}, threshold: {self.state.threshold[-1]}")
        
        if abs(self.state.threshold[-1]) >= self.alpha:
            return True
        return False

    def get_embed_message(self):
        return self.message[:self.state.message_index[-1]]

    def _get_rng_seed(self, context_code: any) -> any:
        import hashlib

        m = hashlib.sha256()
        m.update(context_code)
        m.update(self.private_key)
        full_hash = m.digest()
        seed = int.from_bytes(full_hash, "big") % (2 ** 32 - 1)
        return seed

    def _update_seed(self):
        context_code = self.context_code_extractor.extract(
            self.key_stream[self.state.key_index[-1]: self.state.key_index[-1] + self.context_width]
        )
        seed = self._get_rng_seed(context_code)
        self.state.key_index.append(self.state.key_index[-1] + self.context_width)
        self.rng.manual_seed(seed)

    def _update_shuffled_code(self):
        shuffle_code = self.reorganize.shuffle_code_type.from_random(self.rng, self.vocab_size)
        if self.state.past_shuffle_code[-1] is not None:
            self.state.shuffle_code.shuffle = self.state.past_shuffle_code[-1].shuffle[shuffle_code.shuffle]
        else:
            self.state.shuffle_code = shuffle_code
        self.state.past_shuffle_code.append(copy.deepcopy(self.state.shuffle_code))
    
    def _speculative_sampling(self, input_ids, num_drafts=None):
        # input_ids come from Draft model (CPU), so they are on CPU (self.device)
        k = self.gamma if num_drafts is None else num_drafts
        draft_ids = input_ids[:, -k:]
        
        seq_len = input_ids.shape[1]
        
        # Identify Target Device (GPU)
        target_device = self.target_model.device
        
        if self.cache is None or self.cache.get_seq_length() == 0:
            # Move CPU input to GPU for Target Model
            model_inputs = input_ids.to(target_device)
            past_length = 0
        else:
            target_past_length = seq_len - k - 1
            
            target_past_length = max(0, target_past_length)
            
            if self.cache.get_seq_length() > target_past_length:
                self.cache.crop(target_past_length)
            
            past_length = self.cache.get_seq_length()
            # Slice and move CPU input to GPU
            model_inputs = input_ids[:, past_length:].to(target_device)

        # Target Model Runs on GPU (with its GPU Cache)
        outputs = self.target_model(
            model_inputs, 
            use_cache=True, 
            past_key_values=self.cache
        )
        
        # Process logits on GPU first
        if past_length == 0:
            target_logits_gpu = outputs.logits[:, -k-1:-1, :]
        else:
            target_logits_gpu = outputs.logits[:, :k, :]

        # Move logits back to CPU (self.device) for comparison with Draft probs
        target_logits = target_logits_gpu.to(self.device)

        n = 0
        for i in range(k):
            token_id = draft_ids[0, i]
            
            next_token_logits = top_k_top_p_filtering(
                target_logits[0, i] / self.temperature,
                top_k=self.top_k,
                top_p=self.top_p,
            )
            p = torch.softmax(next_token_logits.float(), dim=-1)
            shuffle = self.state.past_shuffle_code[i+1].shuffle
            s_p = torch.gather(p.unsqueeze(0), -1, shuffle.unsqueeze(0))
            cdf = torch.cumsum(s_p.float(), dim=-1)
            # Shared interval randomness makes accepted and corrected tokens follow the same target inverse CDF.
            random_value = self.state.past_random_values[i+1]
            target_index = torch.argmax((cdf > random_value).int())
            target_token = shuffle[target_index]

            if target_token.item() == token_id.item():
                n += 1
            else:
                self.state.rollback_to_index(n)
                
                if self.state.message_length[-1] > 0:
                    message_repeat = [self.message[self.state.message_index[-1]]] * self.state.message_length[-1]
                    self.state.pseudo_slice = self.pseudo_stream[
                        self.state.pseudo_index[-1] : self.state.pseudo_index[-1] + self.state.message_length[-1]
                    ]
                    self.state.pseudo_index = [self.state.pseudo_index[-1] + self.state.message_length[-1]]
                    self.state.current_embed_message = ''.join(
                        map(str, [a ^ b for a, b in zip(message_repeat, self.state.pseudo_slice)])
                    )
                else:
                    self.state.current_embed_message = None

                context_code = self.context_code_extractor.extract(
                    self.key_stream[self.state.key_index[-1]: self.state.key_index[-1] + self.context_width]
                )
                seed = self._get_rng_seed(context_code)
                self.state.key_index = [self.state.key_index[-1] + self.context_width]
                self.rng.manual_seed(seed)

                shuffle_code = self.reorganize.shuffle_code_type.from_random(self.rng, self.vocab_size)
                self.state.shuffle_code.shuffle = (
                    self.state.past_shuffle_code[-1].shuffle[shuffle_code.shuffle] 
                    if self.state.past_shuffle_code[-1] is not None 
                    else shuffle_code.shuffle
                )
                self.state.past_shuffle_code = [copy.deepcopy(self.state.shuffle_code)]

                s_target_token = torch.zeros_like(s_p)
                s_target_token.scatter_(-1, target_index.reshape(1, 1), 1)
                
                valid_len = seq_len - k + n
                
                if self.cache.get_seq_length() > valid_len:
                    self.cache.crop(valid_len)
                
                return input_ids[:, :n - k], s_target_token, n, 0, 1, self.state.shuffle_code.shuffle
        
        return input_ids, None, n, 0, 1, None

    def verify_pending(self, input_ids: LongTensor):
        """Verify the drafted tokens of the current round before generation stops (EOS / max_length)."""
        is_finished = self._embed_finished(input_ids)
        self.state.update_indices_after_embed(is_finished)
        out = self._speculative_sampling(input_ids, self.state.gamma_index)
        self.state.gamma_index = 0
        if out[1] is None:
            self.state.prepare_for_gamma()
            # the last token's evidence is already counted, so finalize_status must not count it again
            self.state.flag = False
        return out

    def __call__(self, input_ids: LongTensor, scores: FloatTensor) -> FloatTensor:
        if not self.message or self.state.message_index[-1] >= len(self.message):
            return input_ids, None, None, 0, 1, None

        if self.state.flag:
            is_finished = self._embed_finished(input_ids)
            self.state.update_indices_after_embed(is_finished)
            if self.state.message_index[-1] >= len(self.message):
                # the message only counts as embedded once the drafted tokens carrying it pass verification
                if self.state.gamma_index > 0:
                    out = self._speculative_sampling(input_ids, self.state.gamma_index)
                    self.state.gamma_index = 0
                    if out[1] is not None:
                        return out
                self.state.flag = False
                return input_ids, None, None, 0, 1, None
        else:
            self.state.flag = True
        
        if self.state.gamma_index >= self.gamma:
            verfied_input_ids, probs, accept_index, prob_boundary_left, prob_boundary_right, shuffle_code = self._speculative_sampling(input_ids)
            self.state.gamma_index = 0
            
            if accept_index < self.gamma:
                return verfied_input_ids, probs, accept_index, prob_boundary_left, prob_boundary_right, shuffle_code
            else:
                self.state.prepare_for_gamma()
        elif self.state.gamma_index == 0:
            self.state.prepare_for_new_round()

        draft_entropy = -torch.sum(
            torch.softmax(scores.float(), dim=-1) * torch.log_softmax(scores.float(), dim=-1), dim=-1
        ) / (torch.log(torch.tensor(2.0, device=scores.device)))
        
        self.state.message_length.append(int(draft_entropy * self.theta))

        self._get_current_embed_message()
        self._update_seed()
        self._update_shuffled_code()
        probs = torch.softmax(scores.float(), dim=-1)

        # Apply top-k
        if self.top_k > 0:
            values, indices = torch.topk(probs, self.top_k)
            probs.fill_(0)
            probs.scatter_(-1, indices, values)

        # Apply top-p
        if 0.0 < self.top_p < 1.0:
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            sorted_indices_to_remove = cumulative_probs > self.top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            probs[indices_to_remove] = 0

        probs /= probs.sum(dim=-1, keepdim=True)
        self.state.past_probs.append(probs.clone())
        self.state.past_random_values.append(None)
        s_probs = torch.gather(probs, -1, self.state.shuffle_code.shuffle.unsqueeze(0))

        prob_boundary_left = 0
        prob_boundary_right = 1
        if self.state.message_length[-1] > 0:
            decimal_num = int(self.state.current_embed_message, 2)
            prob_boundary_left = 1.0 * decimal_num / (2**self.state.message_length[-1])
            prob_boundary_right = 1.0 * (decimal_num + 1) / (2**self.state.message_length[-1])

        self.state.gamma_index += 1

        return input_ids, s_probs, self.gamma, prob_boundary_left, prob_boundary_right, self.state.shuffle_code.shuffle


@dataclass
class ExtractorState:
    """Unified state management for MessageExtractor"""
    key_index: int = 0
    pseudo_index: int = 0
    tokens_pos: int = 0
    threshold: float = 0.0
    message_length: int = 0
    
    flag: bool = False
    p_probs: Optional[torch.Tensor] = None
    shuffle_code: Optional[Any] = None
    pseudo_slice: Optional[List[int]] = None
    extracted_message: List[str] = field(default_factory=list)
    
    def initialize(self, key_stream_len: int, pseudo_stream_len: int, input_ids_len: int):
        """Initialize extractor state"""
        self.key_index = random.randint(0, key_stream_len // 2 - 1)
        self.pseudo_index = random.randint(0, pseudo_stream_len // 2 - 1)
        self.tokens_pos = input_ids_len
        
        self.flag = False
        self.p_probs = None
        self.threshold = 0.0
        self.message_length = 0
        self.shuffle_code = None
        self.extracted_message = []
    
    def update_threshold(self, alpha_s: float, alpha: float):
        """Update threshold and extract message if needed"""
        self.threshold += alpha_s
        
        if abs(self.threshold) >= alpha:
            self.extracted_message.append("1" if self.threshold > 0 else "0")
            self.threshold = 0.0


class MessageExtractor:
    def __init__(
        self,
        reorganize,
        vocab_size: int,
        pseudo_stream: list[int],
        key_stream: list[int],
        context_width: int,
        alpha: float=1.0,
        theta: float=0.3,
        delta: float=1e-5,
        scale: float=0.3,
        top_p: float = 1.0,
        top_k: int = 0,
        private_key: str = "default_private_key",
        device: torch.device = torch.device("cpu" if not torch.cuda.is_available() else "cuda"),
        eos_token_id: int = 0,
    ):
        self.reorganize = reorganize
        self.key_stream = key_stream
        self.vocab_size = vocab_size
        self.pseudo_stream = pseudo_stream
        self.context_width = context_width
        self.context_code_extractor = PrevN_ContextCodeExtractor(self.context_width)
        self.alpha = alpha
        self.theta = theta
        self.delta = delta
        self.scale = scale
        self.private_key = private_key.encode("utf-8")
        self.device = device
        self.eos_token_id = eos_token_id
        self.top_p = top_p
        self.top_k = top_k
        
        self.state = ExtractorState()
        self.rng = torch.Generator(device=self.device)
    
    def initialize(self, input_ids):
        context_code = self.context_code_extractor.extract(input_ids)
        seed = self._get_rng_seed(context_code)
        setup_seed(seed)
        
        self.state.initialize(len(self.key_stream), len(self.pseudo_stream), len(input_ids[-1]))
        self.rng = torch.Generator(device=self.device)
        
    def _get_rng_seed(self, context_code: any) -> any:
        import hashlib

        m = hashlib.sha256()
        m.update(context_code)
        m.update(self.private_key)
        full_hash = m.digest()
        seed = int.from_bytes(full_hash, "big") % (2 ** 32 - 1)
        return seed

    def _update_seed(self):
        context_code = self.context_code_extractor.extract(
            self.key_stream[self.state.key_index: self.state.key_index + self.context_width]
        )
        seed = self._get_rng_seed(context_code)
        self.state.key_index += self.context_width
        self.rng.manual_seed(seed)

    def _update_shuffled_code(self):
        shuffle_code = self.reorganize.shuffle_code_type.from_random(self.rng, self.vocab_size)
        if self.state.shuffle_code is not None:
            self.state.shuffle_code.shuffle = self.state.shuffle_code.shuffle[shuffle_code.shuffle]
        else:
            self.state.shuffle_code = shuffle_code
            
    def get_extracted_message(self):
        return "".join(self.state.extracted_message)
    
    def __call__(self, input_ids: LongTensor, scores: FloatTensor) -> FloatTensor:
        if self.state.flag and self.state.message_length > 0:

            s_p_probs = torch.gather(
                self.state.p_probs, -1, self.state.shuffle_code.shuffle.unsqueeze(0)
            )
            s_cumsum = torch.cumsum(s_p_probs, dim=-1)
        
            position = torch.nonzero(
                torch.eq(self.state.shuffle_code.shuffle.squeeze(0), input_ids[:, -1]), as_tuple=True
            )[0]

            if position > 0:
                j_start = s_cumsum[:, position - 1].item()
            else:
                j_start = 0.0
            j_end = s_cumsum[:, position].item()
            
            N_t = 2 ** self.state.message_length
            interval_length = 1.0 / N_t
            
            likelihood_m1 = 0.0
            likelihood_m0 = 0.0
            
            k_start = int(j_start / interval_length)
            k_end = min(int(j_end / interval_length) + 1, N_t)
            
            for k in range(k_start, k_end):
                i_start = k * interval_length
                i_end = (k + 1) * interval_length
                
                overlap_start = max(j_start, i_start)
                overlap_end = min(j_end, i_end)
                overlap_length = max(0, overlap_end - overlap_start)
                
                b_k = [int(bit) for bit in format(k, f'0{self.state.message_length}b')]
                xor_result = [a ^ b for a, b in zip(b_k, self.state.pseudo_slice)]
                hamming_weight = sum(xor_result)
                
                likelihood_m1 += overlap_length * hamming_weight
                likelihood_m0 += overlap_length * (self.state.message_length - hamming_weight)
            
            alpha_s = np.log((likelihood_m1 + self.delta) / (likelihood_m0 + self.delta))
            if self.scale > 0: 
                alpha_s = min(self.alpha * self.scale, alpha_s) if alpha_s > 0 else max(-self.alpha * self.scale, alpha_s)
            
            # print(f"Extracting alpha_s: {alpha_s}, threshold: {self.state.threshold}")
            self.state.update_threshold(alpha_s, self.alpha)
        else:
            self.state.flag = True
            
        draft_entropy = -torch.sum(
            torch.softmax(scores.float(), dim=-1) * torch.log_softmax(scores.float(), dim=-1), dim=-1
        ) / (torch.log(torch.tensor(2.0, device=scores.device)))
        
        self.state.message_length = int(draft_entropy * self.theta)
        probs = torch.softmax(scores.float(), dim=-1)

        # Apply top-k
        if self.top_k > 0:
            values, indices = torch.topk(probs, self.top_k)
            probs.fill_(0)
            probs.scatter_(-1, indices, values)

        # Apply top-p
        if 0.0 < self.top_p < 1.0:
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            sorted_indices_to_remove = cumulative_probs > self.top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            probs[indices_to_remove] = 0

        probs /= probs.sum(dim=-1, keepdim=True)
        self.state.p_probs = probs
        
        if self.state.message_length > 0:
            self.state.pseudo_slice = self.pseudo_stream[
                self.state.pseudo_index : self.state.pseudo_index + self.state.message_length
            ]
            self.state.pseudo_index += self.state.message_length
        
        self._update_seed()
        self._update_shuffled_code()