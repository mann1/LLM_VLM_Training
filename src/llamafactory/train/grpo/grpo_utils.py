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

import json
from typing import TYPE_CHECKING, Dict, List, Literal, Optional

import torch
from transformers.integrations import is_deepspeed_zero3_enabled
from rouge_score import rouge_scorer
import evaluate
import logging
import numpy as np
import ast
from typing import Any

global perplexity
global scorer
perplexity = evaluate.load("perplexity", module_type="metric")
scorer = rouge_scorer.RougeScorer(['rouge2', 'rougeL'], use_stemmer=True)


def get_rewards_from_rouge(prompts, completions, response, **kwargs) -> List[float]:
    r"""
    Gets reward scores from the API server.
    """
    assert len(completions) == len(response)
    model_responses = [completion[0]['content'] for completion in completions]
    labels = [item[0]['content'] for item in response]
 
    rewards = []
    for (m, l) in zip(model_responses, labels):
        # computing the ROUGE
        score = scorer.score(m, l)
        # separating the measurements
        if float(score['rouge2'].fmeasure) == 0.35:
            reward = 0
        elif float(score['rouge2'].fmeasure) < 0.35:
            reward = -1
        elif float(score['rouge2'].fmeasure) > 0.35 and float(score['rouge2'].fmeasure) <= 0.4:
            reward = 1
        elif float(score['rouge2'].fmeasure) > 0.40:
            reward = 2
        rewards.append(reward)
    return rewards

def get_rewards_from_perplexity(prompts, completions, response, **kwargs) -> List[float]:
    model_responses = [completion[0]['content'] for completion in completions]
    results = perplexity.compute(model_id='gpt2',
                            add_start_token=False,
                            predictions=model_responses)
    round_reward =  [max(1, round(num, 2)) for num in results["perplexities"]]
    reward = [round(1/num, 4) for num in round_reward]
    return reward

def anomaly_rewards(prompts, completions, response, **kwargs) -> List[float]:
    r"""
    Gets reward scores from the API server.
    """
    assert len(completions) == len(response)
    model_responses = [completion[0]['content'] for completion in completions]
    labels = [item[0]['content'] for item in response]
 
    rewards = []
    for (m, l) in zip(model_responses, labels):
        response = extract_json_field(m, "</think>", 'anomaly')
        groundtruth = extract_json_field(l, "</think>\n", 'anomaly')

        rewards.append(reward)
    return rewards

@staticmethod
def extract_json_field(text: str, start_tag: str, field_name: str):
    """Extract JSON field value after a specific tag."""
    start_idx = text.find(start_tag)
    if start_idx == -1:
        return None
    start_idx += len(start_tag)
    
    # Find end boundary
    end_idx = text.find("<|im_end|>", start_idx)
    if end_idx == -1:
        end_idx = len(text)
    
    # Extract and parse JSON
    json_str = text[start_idx:end_idx].strip().replace("'", '"')
    try:
        return json.loads(json_str)[field_name]
    except (json.JSONDecodeError, KeyError) as e:
        logging.error(f"Failed to extract field '{field_name}': {e}")
        return None
    
@staticmethod
def calculate_diff(response: Any, groundtruth: Any, task: str):
    """Calculate difference between response and groundtruth."""
    if task == "air_compressor":
        try:
            response_array = np.array(ast.literal_eval(str(response)))
            groundtruth_array = np.array(ast.literal_eval(str(groundtruth)))
            return np.mean(np.abs(response_array - groundtruth_array))
        except (ValueError, SyntaxError):
            return None
    else:
        if response is not None and groundtruth is not None:
            try:
                return float(response) - float(groundtruth)
            except (ValueError, TypeError):
                return None
        return None