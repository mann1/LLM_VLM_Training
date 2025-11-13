# Copyright 2025 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's TRL library.
# https://github.com/huggingface/trl/blob/v0.8.0/examples/scripts/ppo.py
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import random
from typing import TYPE_CHECKING, Optional

from ...data import MultiModalDataCollatorForSeq2Seq, get_dataset, get_template_and_fix_tokenizer
from ...model import load_model, load_tokenizer
from trl import GRPOConfig, GRPOTrainer
from .grpo_utils import  get_rewards_from_rouge, get_rewards_from_perplexity
from ...data.loader import _get_merged_dataset


if TYPE_CHECKING:
    from transformers import Seq2SeqTrainingArguments, TrainerCallback

    from ...hparams import DataArguments, FinetuningArguments, GeneratingArguments, ModelArguments


def run_grpo(
    model_args: "ModelArguments",
    data_args: "DataArguments",
    training_args: "Seq2SeqTrainingArguments",
    finetuning_args: "FinetuningArguments",
    generating_args: "GeneratingArguments",
    callbacks: Optional[list["TrainerCallback"]] = None,
):
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    with training_args.main_process_first(desc="load dataset"):
        dataset_raw = _get_merged_dataset(data_args.dataset, model_args, data_args, training_args, "sft")
        dataset = []
        for item in dataset_raw:
            item['prompt'] = item['_prompt']
            item['response'] = item["_response"]
            dataset.append(item)
        index = random.randrange(0, len(dataset))# Select a random integer between 1 and 10 (inclusive)
        print(f"""### dataset check {len(dataset)}""")
        print(f"""Prompt:\n{dataset[index]['prompt']}""")
        print(f"""Label:\n{dataset[index]['response']}""")
    #dataset_module = get_dataset(template, model_args, data_args, training_args, stage="sft", **tokenizer_module)
    model = load_model(tokenizer, model_args, finetuning_args, training_args.do_train, add_valuehead=False)

    tokenizer.padding_side = "left"  # use left-padding in generation while using right-padding in training
    data_collator = MultiModalDataCollatorForSeq2Seq(template=template, model=model, **tokenizer_module)

    # Consolidate parameters

    grpoconfig = GRPOConfig(
        output_dir=training_args.output_dir,
        do_train=training_args.do_train,
        learning_rate=training_args.learning_rate,
        adam_beta1=training_args.adam_beta1,
        adam_beta2=training_args.adam_beta2,
        weight_decay=training_args.weight_decay,
        warmup_ratio=training_args.warmup_ratio,
        lr_scheduler_type=training_args.lr_scheduler_type,
        logging_steps=training_args.logging_steps,
        bf16=True,
        dataloader_num_workers=data_args.preprocessing_num_workers,
        per_device_train_batch_size=training_args.per_device_train_batch_size,
        gradient_accumulation_steps=training_args.gradient_accumulation_steps,
        num_generations=finetuning_args.grpo_num_generations,
        beta=finetuning_args.pref_beta,
        num_train_epochs=training_args.num_train_epochs,
        save_steps=training_args.save_steps,
        max_grad_norm=training_args.max_grad_norm,
        report_to=training_args.report_to,
        log_on_each_node=False,
        deepspeed=training_args.deepspeed,
        save_strategy=training_args.save_strategy,
        gradient_checkpointing=training_args.gradient_checkpointing,
        ddp_timeout=training_args.ddp_timeout,
        logging_dir=training_args.output_dir,
        epsilon=finetuning_args.epsilon,
        epsilon_high=finetuning_args.epsilon_high,
        temperature=generating_args.temperature,
        top_p=generating_args.top_p,
        top_k=generating_args.top_k,
        max_prompt_length=finetuning_args.grpo_max_prompt_length,
        max_completion_length=finetuning_args.grpo_max_completion_length,
        ds3_gather_for_generation=True,
        mask_truncated_completions=finetuning_args.mask_truncated_completions,
        # use_vllm=finetuning_args.grpo_use_vllm,
        # vllm_device="cuda:7",
        # vllm_gpu_memory_utilization=0.7,
        # vllm_server_host="127.0.0.1",
        # vllm_server_port="8333"
    )
    
    # Initialize the Trainer
    grpotrainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[get_rewards_from_rouge],
        args=grpoconfig,
        train_dataset=dataset,
        #peft_config=peft_config
    )
    
    # Training
    grpotrainer.train()
    grpotrainer.save_model(training_args.output_dir)


