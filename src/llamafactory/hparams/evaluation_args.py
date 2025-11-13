# Copyright 2025 the LlamaFactory team.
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

import os
from dataclasses import dataclass, field
from typing import Literal, Optional

from datasets import DownloadMode


@dataclass
class EvaluationArguments:
    r"""Arguments pertaining to specify the evaluation parameters."""

    task: str = field(
        metadata={"help": "Name of the evaluation task."},
    )
    task_dir: str = field(
        default="evaluation",
        metadata={"help": "Path to the folder containing the evaluation datasets."},
    )
    batch_size: int = field(
        default=4,
        metadata={"help": "The batch size per GPU for evaluation."},
    )
    seed: int = field(
        default=42,
        metadata={"help": "Random seed to be used with data loaders."},
    )
    lang: Literal["en", "zh"] = field(
        default="en",
        metadata={"help": "Language used at evaluation."},
    )
    n_shot: int = field(
        default=5,
        metadata={"help": "Number of examplars for few-shot learning."},
    )
    output_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Path to save the evaluation results."},
    )
    download_mode: DownloadMode = field(
        default=DownloadMode.REUSE_DATASET_IF_EXISTS,
        metadata={"help": "Download mode used for the evaluation datasets."},
    )
    # 'answers_file', 'compute_metrics', 'enable_chunked_prefill', 'gpt_api_version', 'gpt_deployment_name', 'gpt_resource_name', 'gpt_token_storage', 'input_format', 'max_new_tokens', 'multi_category', 'output_dir', 'sample_size', 'temperature'
    answers_file: str = field(
        default="raw_model_answer.jsonl",
        metadata={"help": "Path to the file containing the model answers."},
    )
    compute_metrics: bool = field(
        default=False,
        metadata={"help": "Whether to compute AOAI evaluation metrics."},
    )
    enable_chunked_prefill: bool = field(
        default=False,
        metadata={"help": "Whether to enable chunked prefill for evaluation."},
    )
    gpt_api_version: str = field(
        default="2024-02-15-preview",
        metadata={"help": "API version for Azure OpenAI GPT models."},
    )
    gpt_deployment_name: Optional[str] = field(
        default=None,
        metadata={"help": "Deployment name for Azure OpenAI GPT models."},
    )
    gpt_resource_name: Optional[str] = field(
        default=None,
        metadata={"help": "Resource name for Azure OpenAI GPT models."},
    )
    gpt_token_storage: Optional[str] = field(
        default=None,
        metadata={"help": "Token storage path for Azure OpenAI GPT models."},
    )
    input_format: Literal["sharegpt", "openai"] = field(
        default="sharegpt",
        metadata={"help": "Input format for evaluation data."},
    )
    max_new_tokens: int = field(
        default=2048,
        metadata={"help": "Maximum number of new tokens to generate during evaluation."},
    )
    multi_category: bool = field(
        default=False,
        metadata={"help": "Whether the evaluation task is multi-category."},
    )
    sample_size: int = field(
        default=-1,
        metadata={"help": "Number of samples to evaluate. Use -1 to evaluate all samples."},
    )
    temperature: float = field(
        default=0.3,
        metadata={"help": "Temperature for sampling during evaluation."},
    )
