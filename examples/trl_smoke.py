"""Exercise the log adapter on real TRL training with a local toy model.

This tests file layout and callback wiring only. It is not a reported study.
Run as python -m examples.trl_smoke PATH in the optional TRL environment.
"""

import argparse
import json
import os
from pathlib import Path


def run(output):
    # Nothing should be sent to a remote training or logging service.
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
    )
    import torch
    from datasets import Dataset
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from trl import GRPOConfig, GRPOTrainer

    from hedge.trl_log import inspect, log_batch

    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(581)
    words = ["<pad>", "<eos>", "<unk>", "pick", "red", "green", "blue", "gold"]
    core = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    core.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=core, pad_token=words[0], eos_token=words[1], unk_token=words[2]
    )
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(words),
            n_positions=32,
            n_embd=32,
            n_head=2,
            n_layer=1,
            bos_token_id=None,
            eos_token_id=1,
            pad_token_id=0,
            name_or_path="hedge-local",
        )
    )
    data = Dataset.from_dict(
        {"prompt": ["pick " + w for w in words[4:]], "prompt_id": list(range(4))}
    )

    def binary(completion_ids, prompt_id, trainer_state, log_extra, **kwargs):
        # The requested color occurs at least once before stopping.
        y = [int(i + 4 in ids) for i, ids in zip(prompt_id, completion_ids, strict=True)]
        log_batch(log_extra, trainer_state.global_step, prompt_id, completion_ids, y)
        return y

    cfg = GRPOConfig(
        output_dir=str(output),
        use_cpu=True,
        use_vllm=False,
        gradient_checkpointing=False,
        bf16=False,
        fp16=False,
        beta=0.0,
        max_steps=2,
        per_device_train_batch_size=16,
        num_generations=8,
        max_completion_length=6,
        log_completions=True,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
        dataloader_pin_memory=False,
        seed=581,
    )
    learner = GRPOTrainer(
        model=model, args=cfg, reward_funcs=binary, train_dataset=data, processing_class=tok
    )
    initial = model.transformer.wte.weight.detach().clone()
    learner.train()
    if torch.equal(initial, model.transformer.wte.weight):
        raise RuntimeError("Expected an optimizer update")
    files = sorted((output / "completions").glob("*.parquet"))
    result, rows = inspect(files, expected=8, keep=4)
    if len(files) != 2 or len(rows) != 4 or {r["generation"] for r in rows} != {0, 1}:
        raise RuntimeError("Expected four groups from two TRL steps")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
