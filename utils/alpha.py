import torch
from torch import FloatTensor, LongTensor
from dataclasses import dataclass
from torch.nn import functional as F

# utils.
from utils.base import AbstractShuffleCode, AbstractReorganize, AbstractContextCodeExtractor

@dataclass
class All_ContextCodeExtractor(AbstractContextCodeExtractor):
    def extract(self, context: LongTensor) -> any:
        return context.detach().cpu().numpy().tobytes()


@dataclass
class PrevN_ContextCodeExtractor(AbstractContextCodeExtractor):
    """Extracts the last n tokens in the context"""

    n: int

    def extract(self, context: LongTensor) -> any:
        return context[-self.n :].detach().cpu().numpy().tobytes()


class Alpha_ShuffleCode(AbstractShuffleCode):
    def __init__(self, shuffle: LongTensor):
        self.shuffle = shuffle
        self.unshuffle = torch.argsort(shuffle, dim=-1)

    @classmethod
    def from_random(
        cls,
        rng: torch.Generator | list[torch.Generator],
        vocab_size: int,
    ):
        if isinstance(rng, list):
            batch_size = len(rng)
            shuffle = torch.stack(
                [
                    torch.randperm(vocab_size, generator=rng[i], device=rng[i].device)
                    for i in range(batch_size)
                ]
            )
        else:
            shuffle = torch.randperm(vocab_size, generator=rng, device=rng.device)
        return cls(shuffle)


class Alpha_Reorganize(AbstractReorganize):
    shuffle_code_type = Alpha_ShuffleCode

    def __init__(self):
        print(f"Alpha_Reorganize initialized")

    def reorganize_logits(
        self, shuffle_code: LongTensor, p_logits: FloatTensor, message: str = "0"
    ) -> FloatTensor:
        if message == None:
            return p_logits

        message_len = len(message)
        decimal_num = int(message, 2)
        prob_boundary_left = 1.0 * decimal_num / (2**message_len)
        prob_boundary_right = 1.0 * (decimal_num + 1) / (2**message_len)
        
        s_p_logits = torch.gather(p_logits, -1, shuffle_code)
        s_log_cumsum = torch.logcumsumexp(s_p_logits, dim=-1)
        s_log_cumsum = s_log_cumsum - s_log_cumsum[..., -1:]
        s_cumsum = torch.exp(s_log_cumsum)
        s_p = F.softmax(s_p_logits, dim=-1)

        boundary_left = torch.argmax((s_cumsum > prob_boundary_left).to(torch.int), dim=-1, keepdim=True)
        boundary_right = ( torch.argmax((s_cumsum > prob_boundary_right).to(torch.int), dim=-1, keepdim=True) 
                          if prob_boundary_right < 1.0 
                          else torch.tensor(s_cumsum.shape[-1]-1, device=s_cumsum.device).expand_as(boundary_left))
        
        p_boundary_left = torch.gather(s_p, -1, boundary_left)
        p_boundary_right = torch.gather(s_p, -1, boundary_right)
        
        portion_left_in_middle = (torch.gather(s_cumsum, -1, boundary_left) - prob_boundary_left) / p_boundary_left
        portion_left_in_middle = torch.clamp(portion_left_in_middle, 0, 1)

        portion_right_in_middle = ((torch.gather(s_cumsum, -1, boundary_right) - prob_boundary_right) / p_boundary_right 
                                   if prob_boundary_right < 1.0 
                                   else torch.tensor(1.0, device=s_cumsum.device).expand_as(portion_left_in_middle))
        portion_right_in_middle = torch.clamp(portion_right_in_middle, 0, 1)
        portion_right_in_middle = 1 - portion_right_in_middle

        s_middle_portion = ((s_cumsum > prob_boundary_left) & (s_cumsum <= prob_boundary_right)).type_as(p_logits)
        if boundary_left == boundary_right:
            s_middle_portion.scatter_(-1, boundary_left, max(portion_left_in_middle, portion_right_in_middle))
        else:
            s_middle_portion.scatter_(-1, boundary_left, portion_left_in_middle)
            s_middle_portion.scatter_(-1, boundary_right, portion_right_in_middle)
        s_shift_logits = torch.log(s_middle_portion)

        shift_logits = torch.gather(s_shift_logits, -1, torch.argsort(shuffle_code, dim=-1))

        return shift_logits + p_logits
    
if __name__ == "__main__":
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 1
    vocab_size = 8
    messages = ["", "0", "10", "111"]

    reorganizer = Alpha_Reorganize()
    # rng = torch.Generator(device=device).manual_seed(42)
    # shuffle_code_obj = Alpha_ShuffleCode.from_random(rng, vocab_size)
    # shuffle_code = shuffle_code_obj.shuffle.unsqueeze(0)
    # p_logits = torch.randn(batch_size, vocab_size, device=device)
    sequential_code = torch.arange(vocab_size, device=device, dtype=torch.long)
    shuffle_code_obj = Alpha_ShuffleCode(sequential_code)
    shuffle_code = shuffle_code_obj.shuffle.unsqueeze(0)
    p_logits = torch.ones(batch_size, vocab_size, device=device)
    input_prob = F.softmax(p_logits, dim=-1)

    for msg in messages:
        print(f"\nTesting message: {msg}")
        print(f"p_logits:\n{p_logits.cpu().detach().numpy().round(4)}")
        print(f"Input probabilities:\n{input_prob.cpu().detach().numpy().round(4)}")
        
        output_logits = reorganizer.reorganize_logits(shuffle_code, p_logits, msg)
        output_prob = F.softmax(output_logits, dim=-1)
        
        print(f"Output logits:\n{output_logits.cpu().detach().numpy().round(4)}")
        print(f"Output probabilities:\n{output_prob.cpu().detach().numpy().round(4)}")
        print("=========================================================")