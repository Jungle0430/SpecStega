"""SpecStega v1: the scheme described in the paper (Algorithms 1-4), with its errata applied.

The same code serves the GPU and the CPU pipelines: the draft model's tensors stay on `device`, and
the target model may live on another one. README.md lists every difference from the printed paper.
"""
import math
from dataclasses import dataclass
from typing import List, Optional

import torch
from transformers import DynamicCache

from utils.base import top_k_top_p_filtering
from utils.v1.keyed_random import KeyedRandomness


def to_cdf(probs):
    cdf = torch.cumsum(probs, dim=-1)
    return cdf / cdf[-1]


def restrict_to_interval(cdf, left, right):
    """P|_I: the probability of each slot when the sampling point is uniform in I = [left, right)."""
    edges = torch.cat([cdf.new_zeros(1), cdf]).clamp(left, right)
    return (edges[1:] - edges[:-1]) / (right - left)


def sample_slot(cdf, point):
    slot = torch.searchsorted(cdf, torch.tensor(point, dtype=cdf.dtype, device=cdf.device), right=True)
    return min(slot.item(), cdf.shape[-1] - 1)


@dataclass
class Step:
    """What both parties derive for position t from the key and the draft model."""

    t: int
    length: int                     # l_t
    pad: int                        # K_t
    shuffle: torch.LongTensor       # pi_t: slot -> token id
    cdf: torch.Tensor               # CDF of the permuted draft distribution P'_D


@dataclass
class Draft:
    """A drafted token that the target model has not verified yet."""

    step: Step
    slot: int
    left: float                     # I_target = [left, right)
    right: float
    score_before: float             # receiver's state before this token, restored on rejection
    bits_before: int


class DraftModelView:
    """The receiver's computation. The sender runs it too, to stay synchronized with the receiver."""

    def __init__(
        self,
        vocab_size: int,
        pseudo_stream: List[int],
        key_stream: List[int],
        alpha: float = 3.0,
        theta: float = 0.8,
        delta: float = 1e-5,
        scale: float = 0.5,
        eos_token_id: Optional[int] = None,
        private_key: str = "default_private_key",
        device="cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.vocab_size = vocab_size
        self.alpha = alpha
        self.theta = theta
        self.delta = delta
        self.scale = scale
        self.eos_token_id = eos_token_id
        self.device = device
        self.random = KeyedRandomness(pseudo_stream, key_stream, private_key)
        self.next_nonce = 0
        self._reset_text_state()

    def _reset_text_state(self):
        self.position = 0
        self.score = 0.0            # the accumulator Q
        self.decoded_bits = []      # bits as the receiver decodes them

    def initialize(self, input_ids, nonce: Optional[int] = None):
        """Start a new text. Both parties count texts, or pass the same explicit `nonce`."""
        nonce = self.next_nonce if nonce is None else nonce
        self.next_nonce = nonce + 1
        self.random.start_text(input_ids, nonce)
        self._reset_text_state()

    def open_step(self, scores) -> Step:
        """Algorithm 1, lines 1-3, 7 and 10. l_t = floor(theta * H), with H in bits."""
        probs = torch.softmax(scores.reshape(-1).to(self.device).double(), dim=-1)
        entropy = torch.special.entr(probs).sum().item() / math.log(2)
        length = int(self.theta * entropy)
        if length > 0:
            pad = self.random.pad(self.position, length)
            shuffle = self.random.permutation(self.position, self.vocab_size, self.device)
        else:
            pad = 0
            shuffle = torch.arange(self.vocab_size, device=self.device)
        return Step(self.position, length, pad, shuffle, to_cdf(probs[shuffle]))

    def evidence(self, step: Step, slot: int) -> float:
        """Algorithm 3: the clipped log-likelihood ratio contributed by one token."""
        start = step.cdf[slot - 1].item() if slot > 0 else 0.0
        end = step.cdf[slot].item()
        intervals = 1 << step.length
        support_1 = support_0 = 0.0
        for k in range(int(start * intervals), min(int(end * intervals) + 1, intervals)):
            overlap = min(end, (k + 1) / intervals) - max(start, k / intervals)
            if overlap > 0:
                ones = (k ^ step.pad).bit_count()
                support_1 += overlap * ones
                support_0 += overlap * (step.length - ones)
        ratio = math.log((support_1 + self.delta) / (support_0 + self.delta))
        limit = self.scale * self.alpha
        return max(-limit, min(limit, ratio))

    def absorb(self, step: Step, slot: int):
        """Algorithm 4, lines 8-16. Both parties decide a bit when |Q| >= alpha."""
        self.position = step.t + 1
        # The end-of-text token is not visible in the transmitted text, so it carries no evidence.
        if step.length == 0 or step.shuffle[slot].item() == self.eos_token_id:
            return
        self.score += self.evidence(step, slot)
        if abs(self.score) >= self.alpha:
            self.decoded_bits.append(1 if self.score > 0 else 0)
            self.score = 0.0


class StegoLogitsProcessor(DraftModelView):
    """The sender: Algorithm 1 (`propose`) and Algorithm 2 (`verify`)."""

    def __init__(
        self,
        target_model,
        message: List[int],
        gamma: int = 5,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        **shared,
    ):
        super().__init__(**shared)
        self.target_model = target_model
        self.message = message
        self.gamma = gamma
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.pending = []
        self.target_cache = None

    def initialize(self, input_ids, nonce: Optional[int] = None):
        """Start a new text that carries on with the bits the previous texts did not finish."""
        self.message = self.message[len(self.decoded_bits):]
        super().initialize(input_ids, nonce)
        self.pending = []
        self.target_cache = DynamicCache()

    @property
    def finished(self) -> bool:
        return len(self.decoded_bits) >= len(self.message)

    def get_embed_message(self):
        return self.message[:len(self.decoded_bits)]

    def synchronize(self, receiver: DraftModelView):
        """Adopt the state of a receiver that has read the text sent so far."""
        self.position = receiver.position
        self.score = receiver.score
        self.decoded_bits = receiver.decoded_bits.copy()
        self.pending = []
        self.target_cache = DynamicCache()

    def propose(self, scores) -> int:
        """Algorithm 1: draft one token from P'_D restricted to the interval that encodes the current bit."""
        step = self.open_step(scores)
        left, right = 0.0, 1.0
        if step.length > 0:
            bit = self.message[len(self.decoded_bits)]
            intervals = 1 << step.length
            k = step.pad ^ (intervals - 1 if bit else 0)
            left, right = k / intervals, (k + 1) / intervals
        slot = sample_slot(step.cdf, left + (right - left) * self.random.uniform("draft", step.t))
        self.pending.append(Draft(step, slot, left, right, self.score, len(self.decoded_bits)))
        self.absorb(step, slot)
        return step.shuffle[slot].item()

    def verify(self, input_ids):
        """Algorithm 2: accept or reject the pending drafts, the last tokens of `input_ids`.

        Returns the number of accepted drafts and the token that replaces the first rejected one, or
        None if all were accepted.

        The printed algorithm accepts with P_T/P_D and then resamples from P_new inside I_target. Both
        steps depend on the same k_t, so their product does not average to P_T. Here P_T and P_D are
        restricted to I_target before the accept/reject test. For every k_t this is ordinary speculative
        sampling with output P_T|_I, and averaging over the uniform k_t gives exactly P_T. Without a
        message bit (l_t = 0) I_target is [0, 1) and the step equals the printed one.
        """
        pending, self.pending = self.pending, []
        target_logits = self._target_logits(input_ids, len(pending))
        for accepted, draft in enumerate(pending):
            step = draft.step
            logits = top_k_top_p_filtering(
                target_logits[accepted] / self.temperature, top_k=self.top_k, top_p=self.top_p
            )
            p_target = torch.softmax(logits.double(), dim=-1)
            p_target = restrict_to_interval(to_cdf(p_target[step.shuffle]), draft.left, draft.right)
            p_draft = restrict_to_interval(step.cdf, draft.left, draft.right)

            # Accept with probability min(1, P_T|_I / P_D|_I).
            if self.random.uniform("accept", step.t) * p_draft[draft.slot] < p_target[draft.slot]:
                continue

            p_new = torch.clamp(p_target - p_draft, min=0)
            slot = sample_slot(to_cdf(p_new), self.random.uniform("resample", step.t))
            # Return to the state before the rejected token, then count the token the receiver will see.
            self.score = draft.score_before
            self.decoded_bits = self.decoded_bits[:draft.bits_before]
            self.absorb(step, slot)
            return accepted, step.shuffle[slot].item()
        return len(pending), None

    def _target_logits(self, input_ids, num_drafts):
        known = input_ids.shape[1] - num_drafts - 1
        if self.target_cache.get_seq_length() > known:
            self.target_cache.crop(known)
        new_ids = input_ids[:, self.target_cache.get_seq_length():].to(self.target_model.device)
        outputs = self.target_model(new_ids, past_key_values=self.target_cache, use_cache=True)
        return outputs.logits[0, -num_drafts - 1:-1].to(self.device)


class MessageExtractor(DraftModelView):
    """The receiver: Algorithm 4, using the draft model only."""

    def observe(self, scores, token_id: int):
        """Read one received token, given the draft model's logits for its position."""
        step = self.open_step(scores)
        slot = (step.shuffle == token_id).nonzero()[0].item()
        self.absorb(step, slot)

    def get_extracted_message(self) -> str:
        return "".join(map(str, self.decoded_bits))
