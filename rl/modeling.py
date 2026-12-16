"""HF adapter for the original TransformerLM, with left-padded verl inputs."""
import torch
from transformers import PretrainedConfig, PreTrainedModel, GenerationMixin
from transformers.modeling_outputs import CausalLMOutput
from transformers.generation.utils import GenerateDecoderOnlyOutput

from pretrain.model import ModelConfig, TransformerLM


class HFTransformerConfig(PretrainedConfig):
    model_type = "aml_transformer"

    def __init__(self, architecture=None, **kwargs):
        super().__init__(**kwargs)
        self.architecture = architecture or vars(ModelConfig())
        self.vocab_size = self.architecture["vocab_size"]


class HFTransformerLM(PreTrainedModel, GenerationMixin):
    config_class = HFTransformerConfig
    base_model_prefix = "net"

    def __init__(self, config):
        super().__init__(config)
        self.net = TransformerLM(ModelConfig(**config.architecture))
        # Tokenizer is attached at load time for the shared SFT decoder.
        self.post_init()

    def get_input_embeddings(self):
        return self.net.token_embedding

    def get_output_embeddings(self):
        return self.net.lm_head

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False):
        # Shift left padding to the end before applying the original causal RoPE.
        # Late EOS padding cannot affect earlier logits. Restore alignment for verl.
        if attention_mask is not None:
            offset = attention_mask.long().argmax(1, keepdim=True)
            t = torch.arange(input_ids.size(1), device=input_ids.device)
            input_ids = input_ids.gather(1, (t + offset) % t.numel())
        logits = self.net(input_ids)
        if attention_mask is not None:
            logits = logits.gather(1, ((t - offset) % t.numel()).unsqueeze(-1).expand_as(logits))
        # Keep entropy and masked KL finite while excluding PAD from the policy.
        logits[..., self.config.pad_token_id] = -1e4
        return CausalLMOutput(logits=logits)

    @torch.no_grad()
    def generate(self, input_ids, attention_mask, generation_config, max_new_tokens,
                 do_sample, pad_token_id, eos_token_id, **kwargs):
        from .rollout import Sampler
        if generation_config.num_return_sequences != 1 or generation_config.top_p != 1:
            raise ValueError("Prompts are already grouped. Expected one full-distribution draw per row")
        prompts = [row[-n:] for row, n in zip(input_ids.tolist(), attention_mask.sum(1).tolist())]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            sampler = Sampler(self.net, pad_token_id, eos_token_id, len(prompts),
                              generation_config.temperature if do_sample else 0)
            ids = sampler.generate(prompts, max_new_tokens)
            out = torch.full_like(input_ids[:, :1].expand(-1, max_new_tokens), pad_token_id)
            for i, row in enumerate(ids):
                out[i, :len(row)] = torch.tensor(row, device=out.device)
            seq = torch.cat([input_ids, out], dim=1)
        stream.synchronize()
        return GenerateDecoderOnlyOutput(sequences=seq)
