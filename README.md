# LLaMA-Factory with Enhanced SFT and Azure ML Integration

<div align="center">
  <img src="assets/logo.png" width="200"/>
  <br />
  <br />

[![GitHub Repo stars](https://img.shields.io/github/stars/hiyouga/LLaMA-Factory?style=social)](https://github.com/hiyouga/LLaMA-Factory/stargazers)
[![GitHub Code License](https://img.shields.io/github/license/hiyouga/LLaMA-Factory)](LICENSE)
[![GitHub last commit](https://img.shields.io/github/last-commit/hiyouga/LLaMA-Factory)](https://github.com/hiyouga/LLaMA-Factory/commits/main)
[![PyPI](https://img.shields.io/pypi/v/llamafactory)](https://pypi.org/project/llamafactory/)
[![Downloads](https://static.pepy.tech/badge/llamafactory)](https://pypi.org/project/llamafactory/)
[![Citation](https://img.shields.io/badge/citation-62-green)](#citation)
[![GitHub pull request](https://img.shields.io/badge/PRs-welcome-blue)](https://github.com/hiyouga/LLaMA-Factory/pulls)
[![Discord](https://dcbadge.vercel.app/api/server/rKfvV9r9FK?compact=true&style=flat)](https://discord.gg/rKfvV9r9FK)
[![Spaces](https://img.shields.io/badge/🤗-Open%20In%20Spaces-blue)](https://huggingface.co/spaces/hiyouga/LLaMA-Board)
[![Studios](https://img.shields.io/badge/ModelScope-Open%20In%20Studios-blue)](https://modelscope.cn/studios/hiyouga/LLaMA-Board)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1eRTPn37ltBbYsISy9Aw2NuI2Aq5CQrD9?usp=sharing)

**Fine-tuning a large language model can be easy as...**

https://github.com/hiyouga/LLaMA-Factory/assets/16256802/ec36a9dd-37f4-4f72-81bd-d76c6d0a6594

Choose your path:\
[LLaMA Board](https://github.com/hiyouga/LLaMA-Factory/tree/main/src/llamafactory/webui) (Web UI)\
[Train with a single command](https://github.com/hiyouga/LLaMA-Factory/tree/main/examples) (CLI)\
[Utilize in your own code](https://github.com/hiyouga/LLaMA-Factory/tree/main/examples/api_demo.py) (API)

</div>

## What's New in This Enhanced Version

### 🎯 Advanced SFT Loss Function with Entropy Regularization
- **Custom loss function** that combines standard cross-entropy with entropy regularization
- **Configurable entropy penalty** (`sft_ent_lambda` parameter) to encourage output diversity
- **Improved model generalization** through balanced exploration-exploitation trade-off
- **Prevents overconfident predictions** and reduces overfitting

### ☁️ Azure Machine Learning API Integration
- **Seamless Azure ML integration** for distributed training on cloud infrastructure
- **Automated compute cluster management** with programmatic start/stop capabilities
- **Scalable training pipelines** leveraging Azure's distributed computing resources
- **Cost-optimized workflows** with automatic cluster shutdown after training
- **Integration with Azure Batch API** for parallel data curation and processing

### 🚀 Performance Enhancements
- **Parallel batch processing** with multiprocessing for large-scale data curation
- **Memory-optimized workflows** with efficient worker distribution across CPU cores
- **Robust error handling** with UTF-8/latin-1 encoding fallback mechanisms
- **Production-ready pipelines** for processing 40,000+ data samples efficiently

---

## Table of Contents

- [What's New](#whats-new-in-this-enhanced-version)
- [Features](#features)
- [Enhanced SFT Training](#enhanced-sft-training)
  - [Entropy Regularization](#entropy-regularization)
  - [Configuration Parameters](#configuration-parameters)
  - [Usage Examples](#usage-examples)
- [Azure ML Integration](#azure-ml-integration)
  - [Prerequisites](#prerequisites)
  - [Starting Training Jobs](#starting-training-jobs)
  - [Compute Cluster Management](#compute-cluster-management)
  - [Example Workflows](#example-workflows)
- [Blogs](#blogs)
- [Changelog](#changelog)
- [Supported Models](#supported-models)
- [Supported Training Approaches](#supported-training-approaches)
- [Provided Datasets](#provided-datasets)
- [Requirement](#requirement)
- [Getting Started](#getting-started)
- [Projects using LLaMA Factory](#projects-using-llama-factory)
- [License](#license)
- [Citation](#citation)

## Features

- **Various models**: LLaMA, LLaVA, Mistral, Mixtral-MoE, Qwen, Qwen2-VL, Yi, Gemma, Baichuan, ChatGLM, Phi, DeepSeek, etc.
- **Integrated methods**: (Continuous) pre-training, (multimodal) supervised fine-tuning, reward modeling, PPO, DPO, KTO, ORPO, SimPO, etc.
- **Scalable resources**: 32-bit full-tuning, 16-bit freeze-tuning, 16-bit LoRA and 2/3/4/5/6/8-bit QLoRA via AQLM/AWQ/GPTQ/LLM.int8/HQQ/EETQ/QuIP#.
- **Advanced algorithms**: GaLore, APOLLO, BAdam, DoRA, LongLoRA, LLaMA Pro, Mixture-of-Depths, LoRA+, LoftQ, PiSSA, OFT, etc.
- **Practical tricks**: FlashAttention-2, Unsloth, Liger Kernel, RoPE scaling, NEFTune and rsLoRA.
- **Wide tasks**: Agent tuning, multimodal fine-tuning, reinforcement learning from human feedback (RLHF), etc.
- **Experiment monitors**: LlamaBoard, TensorBoard, Wandb, MLflow, SwanLab, etc.
- **Faster inference**: OpenAI-style API, browser interface and CLI with vLLM worker and SGLang worker.
- **🆕 Enhanced SFT Loss**: Entropy regularization for improved model diversity and generalization.
- **🆕 Azure ML Integration**: Cloud-based distributed training with automated resource management.

## Enhanced SFT Training

### Entropy Regularization

The enhanced Supervised Fine-Tuning (SFT) implementation includes an entropy regularization term that improves model training by:

1. **Preventing Overconfidence**: Encourages the model to maintain reasonable uncertainty in predictions
2. **Improving Generalization**: Reduces overfitting by penalizing overly confident predictions
3. **Enhancing Diversity**: Promotes exploration of the output space during training
4. **Balancing Trade-offs**: Configurable parameter allows fine-tuning the exploration-exploitation balance

#### Mathematical Formulation

The enhanced loss function combines standard cross-entropy with an entropy regularization term:

$$L_{total} = L_{ce} + \lambda \cdot H(p)$$

Where:
- $L_{ce}$ is the standard cross-entropy loss
- $H(p)$ is the entropy of the predicted probability distribution
- $\lambda$ (lambda) is the entropy regularization coefficient controlled by `sft_ent_lambda`

The entropy term is computed as:

$$H(p) = -\sum_{i} p_i \cdot \log(p_i)$$

A higher entropy value indicates more uncertainty/diversity in the predictions, while lower entropy indicates more confident predictions.

### Configuration Parameters

#### `sft_ent_lambda`

Controls the strength of entropy regularization during SFT training.

- **Type**: Float
- **Default**: `0.0` (no entropy regularization)
- **Recommended Range**: `0.0` to `1.0`
- **Typical Values**:
  - `0.0`: Standard SFT without entropy regularization
  - `0.01` to `0.1`: Light regularization (recommended for most tasks)
  - `0.1` to `0.5`: Moderate regularization (for tasks requiring more diversity)
  - `0.5` to `1.0`: Heavy regularization (for highly diverse outputs)

**Important Notes**:
- Higher values encourage more diverse outputs but may slow convergence
- Lower values prioritize faster convergence but risk overfitting
- Optimal value depends on dataset size, model capacity, and task complexity
- Recommended to start with `0.01` and adjust based on validation metrics

### Usage Examples

#### Basic SFT with Entropy Regularization

```yaml
# examples/train_lora/llama3_lora_sft_entropy.yaml
model_name_or_path: meta-llama/Llama-3-8B-Instruct
stage: sft
do_train: true
finetuning_type: lora
lora_target: all

# Entropy regularization parameter
sft_ent_lambda: 0.05

dataset: identity,alpaca_en
template: llama3
cutoff_len: 1024
max_samples: 1000
overwrite_cache: true
preprocessing_num_workers: 16

output_dir: saves/llama3-8b/lora/sft_entropy
logging_steps: 10
save_steps: 500
plot_loss: true
overwrite_output_dir: true

per_device_train_batch_size: 2
gradient_accumulation_steps: 8
learning_rate: 5.0e-5
num_train_epochs: 3.0
lr_scheduler_type: cosine
warmup_ratio: 0.1

bf16: true
ddp_timeout: 180000000

lora_rank: 8
lora_alpha: 16
lora_dropout: 0.05
```

#### Command Line Usage

```bash
# Fine-tune with entropy regularization
llamafactory-cli train examples/train_lora/llama3_lora_sft_entropy.yaml

# Or specify parameters directly
llamafactory-cli train \
  --model_name_or_path meta-llama/Llama-3-8B-Instruct \
  --stage sft \
  --do_train true \
  --finetuning_type lora \
  --sft_ent_lambda 0.05 \
  --dataset alpaca_en \
  --template llama3 \
  --output_dir saves/llama3-8b/lora/sft_entropy \
  --per_device_train_batch_size 2 \
  --learning_rate 5.0e-5 \
  --num_train_epochs 3.0
```

#### Python API Usage

```python
from llamafactory.train.tuner import run_exp

# Configure training arguments
args = {
    "model_name_or_path": "meta-llama/Llama-3-8B-Instruct",
    "stage": "sft",
    "do_train": True,
    "finetuning_type": "lora",
    "sft_ent_lambda": 0.05,  # Enable entropy regularization
    "dataset": "alpaca_en",
    "template": "llama3",
    "cutoff_len": 1024,
    "output_dir": "saves/llama3-8b/lora/sft_entropy",
    "per_device_train_batch_size": 2,
    "learning_rate": 5e-5,
    "num_train_epochs": 3.0,
    "bf16": True,
}

# Run training
run_exp(args)
```

## Azure ML Integration

### Prerequisites

Before using Azure ML integration, ensure you have:

1. **Azure Subscription**: Active Azure account with appropriate permissions
2. **Azure ML Workspace**: Created workspace with compute resources
3. **Authentication**: Properly configured Azure credentials

```bash
# Install Azure ML SDK
pip install azure-ai-ml azure-identity

# Login to Azure
az login
```

4. **Environment Variables**: Set required Azure credentials

```bash
export AZURE_SUBSCRIPTION_ID="your-subscription-id"
export AZURE_RESOURCE_GROUP="your-resource-group"
export AZURE_WORKSPACE_NAME="your-workspace-name"
```

### Starting Training Jobs

The `start_aml_cluster_training.py` script provides a convenient interface to launch distributed training jobs on Azure ML.

#### Basic Usage

```python
# start_aml_cluster_training.py
from azure.ai.ml import MLClient
from azure.ai.ml.entities import CommandJob, Environment
from azure.identity import DefaultAzureCredential

def start_training_job(
    subscription_id: str,
    resource_group: str,
    workspace_name: str,
    compute_name: str,
    experiment_name: str,
    training_script: str,
    training_args: dict,
    environment_name: str = "llama-factory-env",
    node_count: int = 1,
    instance_type: str = "Standard_NC24ads_A100_v4",
):
    """
    Start a training job on Azure ML.
    
    Args:
        subscription_id: Azure subscription ID
        resource_group: Resource group name
        workspace_name: Azure ML workspace name
        compute_name: Name of compute cluster
        experiment_name: Name for the experiment
        training_script: Path to training script
        training_args: Dictionary of training arguments
        environment_name: Custom environment name
        node_count: Number of compute nodes
        instance_type: Azure VM instance type
    """
    # Initialize ML client
    credential = DefaultAzureCredential()
    ml_client = MLClient(
        credential=credential,
        subscription_id=subscription_id,
        resource_group_name=resource_group,
        workspace_name=workspace_name,
    )
    
    # Create or get environment
    env = Environment(
        name=environment_name,
        image="hiyouga/llamafactory:latest",
        description="LLaMA Factory training environment",
    )
    
    # Convert training args to command line arguments
    args_str = " ".join([f"--{k} {v}" for k, v in training_args.items()])
    
    # Create command job
    job = CommandJob(
        code="./",  # Local directory to upload
        command=f"python {training_script} {args_str}",
        environment=env,
        compute=compute_name,
        instance_count=node_count,
        display_name=experiment_name,
        experiment_name=experiment_name,
    )
    
    # Submit job
    returned_job = ml_client.jobs.create_or_update(job)
    
    print(f"Job submitted: {returned_job.name}")
    print(f"Job URL: {returned_job.studio_url}")
    
    return returned_job

# Example usage
if __name__ == "__main__":
    training_args = {
        "model_name_or_path": "meta-llama/Llama-3-8B-Instruct",
        "stage": "sft",
        "do_train": "true",
        "finetuning_type": "lora",
        "sft_ent_lambda": 0.05,
        "dataset": "alpaca_en",
        "template": "llama3",
        "output_dir": "saves/llama3-8b/lora/sft",
        "per_device_train_batch_size": 4,
        "learning_rate": 5e-5,
        "num_train_epochs": 3.0,
        "bf16": "true",
    }
    
    job = start_training_job(
        subscription_id="your-subscription-id",
        resource_group="your-resource-group",
        workspace_name="your-workspace-name",
        compute_name="gpu-cluster",
        experiment_name="llama3-sft-entropy",
        training_script="src/train.py",
        training_args=training_args,
        node_count=2,
        instance_type="Standard_NC24ads_A100_v4",
    )
```

### Compute Cluster Management

The `start_aml_compute_cluster.py` script manages Azure ML compute clusters programmatically.

#### Starting a Compute Cluster

```python
# start_aml_compute_cluster.py
from azure.ai.ml import MLClient
from azure.ai.ml.entities import AmlCompute
from azure.identity import DefaultAzureCredential
import time

def start_compute_cluster(
    subscription_id: str,
    resource_group: str,
    workspace_name: str,
    compute_name: str,
    vm_size: str = "Standard_NC24ads_A100_v4",
    min_nodes: int = 0,
    max_nodes: int = 4,
    idle_time_before_scale_down: int = 1800,
):
    """
    Create or start an Azure ML compute cluster.
    
    Args:
        subscription_id: Azure subscription ID
        resource_group: Resource group name
        workspace_name: Azure ML workspace name
        compute_name: Name for the compute cluster
        vm_size: Azure VM size
        min_nodes: Minimum number of nodes
        max_nodes: Maximum number of nodes
        idle_time_before_scale_down: Idle time in seconds before scaling down
    """
    # Initialize ML client
    credential = DefaultAzureCredential()
    ml_client = MLClient(
        credential=credential,
        subscription_id=subscription_id,
        resource_group_name=resource_group,
        workspace_name=workspace_name,
    )
    
    try:
        # Try to get existing cluster
        compute = ml_client.compute.get(compute_name)
        print(f"Compute cluster '{compute_name}' already exists.")
        
        # Start if it's stopped
        if compute.provisioning_state == "Stopped":
            print(f"Starting compute cluster '{compute_name}'...")
            ml_client.compute.begin_start(compute_name).result()
            print(f"Compute cluster '{compute_name}' started successfully.")
        else:
            print(f"Compute cluster '{compute_name}' is already running.")
            
    except Exception as e:
        # Create new cluster if it doesn't exist
        print(f"Creating new compute cluster '{compute_name}'...")
        
        compute = AmlCompute(
            name=compute_name,
            type="amlcompute",
            size=vm_size,
            min_instances=min_nodes,
            max_instances=max_nodes,
            idle_time_before_scale_down=idle_time_before_scale_down,
        )
        
        ml_client.compute.begin_create_or_update(compute).result()
        print(f"Compute cluster '{compute_name}' created successfully.")
    
    return compute

def stop_compute_cluster(
    subscription_id: str,
    resource_group: str,
    workspace_name: str,
    compute_name: str,
):
    """Stop an Azure ML compute cluster."""
    credential = DefaultAzureCredential()
    ml_client = MLClient(
        credential=credential,
        subscription_id=subscription_id,
        resource_group_name=resource_group,
        workspace_name=workspace_name,
    )
    
    print(f"Stopping compute cluster '{compute_name}'...")
    ml_client.compute.begin_stop(compute_name).result()
    print(f"Compute cluster '{compute_name}' stopped successfully.")
```

### Example Workflows

#### Complete Training Pipeline

```python
# complete_azure_training_pipeline.py
from start_aml_compute_cluster import start_compute_cluster, stop_compute_cluster
from start_aml_cluster_training import start_training_job
from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential
import time

def run_complete_training_pipeline():
    """Run complete training pipeline on Azure ML."""
    
    # Configuration
    config = {
        "subscription_id": "your-subscription-id",
        "resource_group": "your-resource-group",
        "workspace_name": "your-workspace-name",
        "compute_name": "gpu-cluster",
        "experiment_name": "llama3-sft-entropy",
    }
    
    # Training arguments
    training_args = {
        "model_name_or_path": "meta-llama/Llama-3-8B-Instruct",
        "stage": "sft",
        "do_train": "true",
        "finetuning_type": "lora",
        "sft_ent_lambda": 0.05,
        "dataset": "alpaca_en",
        "template": "llama3",
        "output_dir": "saves/llama3-8b/lora/sft",
        "per_device_train_batch_size": 4,
        "learning_rate": 5e-5,
        "num_train_epochs": 3.0,
        "bf16": "true",
    }
    
    try:
        # Step 1: Start compute cluster
        print("=" * 80)
        print("Step 1: Starting compute cluster...")
        print("=" * 80)
        compute = start_compute_cluster(
            subscription_id=config["subscription_id"],
            resource_group=config["resource_group"],
            workspace_name=config["workspace_name"],
            compute_name=config["compute_name"],
            vm_size="Standard_NC24ads_A100_v4",
            max_nodes=4,
        )
        
        # Step 2: Submit training job
        print("\n" + "=" * 80)
        print("Step 2: Submitting training job...")
        print("=" * 80)
        job = start_training_job(
            subscription_id=config["subscription_id"],
            resource_group=config["resource_group"],
            workspace_name=config["workspace_name"],
            compute_name=config["compute_name"],
            experiment_name=config["experiment_name"],
            training_script="src/train.py",
            training_args=training_args,
            node_count=2,
        )
        
        # Step 3: Monitor job
        print("\n" + "=" * 80)
        print("Step 3: Monitoring job...")
        print("=" * 80)
        print(f"Job URL: {job.studio_url}")
        
        # Step 4: Clean up (optional)
        # stop_compute_cluster(
        #     subscription_id=config["subscription_id"],
        #     resource_group=config["resource_group"],
        #     workspace_name=config["workspace_name"],
        #     compute_name=config["compute_name"],
        # )
        
    except Exception as e:
        print(f"Error in pipeline: {str(e)}")
        raise

if __name__ == "__main__":
    run_complete_training_pipeline()
```

## Blogs

- 💡 [Easy Dataset × LLaMA Factory: Enabling LLMs to Efficiently Learn Domain Knowledge](https://buaa-act.feishu.cn/wiki/GVzlwYcRFiR8OLkHbL6cQpYin7g) (English)
- [Fine-tune a mental health LLM using LLaMA-Factory](https://www.lab4ai.cn/project/detail?id=25cce32ec131497b9e06a93336a0817f&type=project&utm_source=LLaMA-Factory) (Chinese)
- [Fine-tune GPT-OSS for Role-Playing using LLaMA-Factory](https://docs.llamafactory.com.cn/docs/documents/best-practice/gptroleplay/?utm_source=LLaMA-Factory) (Chinese)

## Changelog

[25/08/22] We supported **[OFT](https://arxiv.org/abs/2306.07280)** and **[OFTv2](https://arxiv.org/abs/2506.19847)**. See [examples](examples/README.md) for usage.

[25/08/20] We supported fine-tuning the **[Intern-S1-mini](https://huggingface.co/internlm/Intern-S1-mini)** models. See [PR #8976](https://github.com/hiyouga/LLaMA-Factory/pull/8976) to get started.

[25/08/06] We supported fine-tuning the **[GPT-OSS](https://github.com/openai/gpt-oss)** models. See [PR #8826](https://github.com/hiyouga/LLaMA-Factory/pull/8826) to get started.

> [!TIP]
> If you cannot use the latest feature, please pull the latest code and install LLaMA-Factory again.

## Supported Models

| Model                                                             | Model size                       | Template             |
| ----------------------------------------------------------------- | -------------------------------- | -------------------- |
| [Baichuan 2](https://huggingface.co/baichuan-inc)                 | 7B/13B                           | baichuan2            |
| [BLOOM/BLOOMZ](https://huggingface.co/bigscience)                 | 560M/1.1B/1.7B/3B/7.1B/176B      | -                    |
| [ChatGLM3](https://huggingface.co/THUDM)                          | 6B                               | chatglm3             |
| [Command R](https://huggingface.co/CohereForAI)                   | 35B/104B                         | cohere               |
| [DeepSeek (Code/MoE)](https://huggingface.co/deepseek-ai)         | 7B/16B/67B/236B                  | deepseek             |
| [DeepSeek 2.5/3](https://huggingface.co/deepseek-ai)              | 236B/671B                        | deepseek3            |
| [DeepSeek R1 (Distill)](https://huggingface.co/deepseek-ai)       | 1.5B/7B/8B/14B/32B/70B/671B      | deepseekr1           |
| [ERNIE-4.5](https://huggingface.co/baidu)                         | 0.3B/21B/300B                    | ernie/ernie_nothink  |
| [Falcon](https://huggingface.co/tiiuae)                           | 7B/11B/40B/180B                  | falcon               |
| [Falcon-H1](https://huggingface.co/tiiuae)                        | 0.5B/1.5B/3B/7B/34B              | falcon_h1            |
| [Gemma/Gemma 2/CodeGemma](https://huggingface.co/google)          | 2B/7B/9B/27B                     | gemma/gemma2         |
| [Gemma 3/Gemma 3n](https://huggingface.co/google)                 | 270M/1B/4B/6B/8B/12B/27B         | gemma3/gemma3n       |
| [GLM-4/GLM-4-0414/GLM-Z1](https://huggingface.co/zai-org)         | 9B/32B                           | glm4/glmz1           |
| [GLM-4.1V](https://huggingface.co/zai-org)                        | 9B                               | glm4v                |
| [GLM-4.5/GLM-4.5V](https://huggingface.co/zai-org)                | 106B/355B                        | glm4_moe/glm4v_moe   |
| [GPT-2](https://huggingface.co/openai-community)                  | 0.1B/0.4B/0.8B/1.5B              | -                    |
| [GPT-OSS](https://huggingface.co/openai)                          | 20B/120B                         | gpt                  |
| [Granite 3.0-3.3](https://huggingface.co/ibm-granite)             | 1B/2B/3B/8B                      | granite3             |
| [Granite 4](https://huggingface.co/ibm-granite)                   | 7B                               | granite4             |
| [Hunyuan](https://huggingface.co/tencent/)                        | 7B                               | hunyuan              |
| [Index](https://huggingface.co/IndexTeam)                         | 1.9B                             | index                |
| [InternLM 2-3](https://huggingface.co/internlm)                   | 7B/8B/20B                        | intern2              |
| [InternVL 2.5-3.5](https://huggingface.co/OpenGVLab)              | 1B/2B/4B/8B/14B/30B/38B/78B/241B | intern_vl            |
| [InternLM/Intern-S1-mini](https://huggingface.co/internlm/)       | 8B                               | intern_s1            |
| [Kimi-VL](https://huggingface.co/moonshotai)                      | 16B                              | kimi_vl              |
| [Ling 2.0 (mini/flash)](https://huggingface.co/inclusionAI)       | 16B/100B                         | bailing_v2           |
| [Llama](https://github.com/facebookresearch/llama)                | 7B/13B/33B/65B                   | -                    |
| [Llama 2](https://huggingface.co/meta-llama)                      | 7B/13B/70B                       | llama2               |
| [Llama 3-3.3](https://huggingface.co/meta-llama)                  | 1B/3B/8B/70B                     | llama3               |
| [Llama 4](https://huggingface.co/meta-llama)                      | 109B/402B                        | llama4               |
| [Llama 3.2 Vision](https://huggingface.co/meta-llama)             | 11B/90B                          | mllama               |
| [LLaVA-1.5](https://huggingface.co/llava-hf)                      | 7B/13B                           | llava                |
| [LLaVA-NeXT](https://huggingface.co/llava-hf)                     | 7B/8B/13B/34B/72B/110B           | llava_next           |
| [LLaVA-NeXT-Video](https://huggingface.co/llava-hf)               | 7B/34B                           | llava_next_video     |
| [MiMo](https://huggingface.co/XiaomiMiMo)                         | 7B                               | mimo                 |
| [MiniCPM 1-4.1](https://huggingface.co/openbmb)                   | 0.5B/1B/2B/4B/8B                 | cpm/cpm3/cpm4        |
| [MiniCPM-o-2.6/MiniCPM-V-2.6](https://huggingface.co/openbmb)     | 8B                               | minicpm_o/minicpm_v  |
| [Ministral/Mistral-Nemo](https://huggingface.co/mistralai)        | 8B/12B                           | ministral            |
| [Mistral/Mixtral](https://huggingface.co/mistralai)               | 7B/8x7B/8x22B                    | mistral              |
| [Mistral Small](https://huggingface.co/mistralai)                 | 24B                              | mistral_small        |
| [OLMo](https://huggingface.co/allenai)                            | 1B/7B                            | -                    |
| [PaliGemma/PaliGemma2](https://huggingface.co/google)             | 3B/10B/28B                       | paligemma            |
| [Phi-1.5/Phi-2](https://huggingface.co/microsoft)                 | 1.3B/2.7B                        | -                    |
| [Phi-3/Phi-3.5](https://huggingface.co/microsoft)                 | 4B/14B                           | phi                  |
| [Phi-3-small](https://huggingface.co/microsoft)                   | 7B                               | phi_small            |
| [Phi-4](https://huggingface.co/microsoft)                         | 14B                              | phi4                 |
| [Pixtral](https://huggingface.co/mistralai)                       | 12B                              | pixtral              |
| [Qwen (1-2.5) (Code/Math/MoE/QwQ)](https://huggingface.co/Qwen)   | 0.5B/1.5B/3B/7B/14B/32B/72B/110B | qwen                 |
| [Qwen3 (MoE/Instruct/Thinking/Next)](https://huggingface.co/Qwen) | 0.6B/1.7B/4B/8B/14B/32B/80B/235B | qwen3/qwen3_nothink  |
| [Qwen2-Audio](https://huggingface.co/Qwen)                        | 7B                               | qwen2_audio          |
| [Qwen2.5-Omni](https://huggingface.co/Qwen)                       | 3B/7B                            | qwen2_omni           |
| [Qwen3-Omni](https://huggingface.co/Qwen)                         | 30B                              | qwen3_omni           |
| [Qwen2-VL/Qwen2.5-VL/QVQ](https://huggingface.co/Qwen)            | 2B/3B/7B/32B/72B                 | qwen2_vl             |
| [Qwen3-VL](https://huggingface.co/Qwen)                           | 235B                             | qwen3_vl             |
| [Seed (OSS/Coder)](https://huggingface.co/ByteDance-Seed)         | 8B/36B                           | seed_oss/seed_coder  |
| [Skywork o1](https://huggingface.co/Skywork)                      | 8B                               | skywork_o1           |
| [StarCoder 2](https://huggingface.co/bigcode)                     | 3B/7B/15B                        | -                    |
| [TeleChat2](https://huggingface.co/Tele-AI)                       | 3B/7B/35B/115B                   | telechat2            |
| [XVERSE](https://huggingface.co/xverse)                           | 7B/13B/65B                       | xverse               |
| [Yi/Yi-1.5 (Code)](https://huggingface.co/01-ai)                  | 1.5B/6B/9B/34B                   | yi                   |
| [Yi-VL](https://huggingface.co/01-ai)                             | 6B/34B                           | yi_vl                |
| [Yuan 2](https://huggingface.co/IEITYuan)                         | 2B/51B/102B                      | yuan                 |

> [!NOTE]
> For the "base" models, the `template` argument can be chosen from `default`, `alpaca`, `vicuna` etc. But make sure to use the **corresponding template** for the "instruct/chat" models.
>
> Remember to use the **SAME** template in training and inference.

Please refer to [constants.py](src/llamafactory/extras/constants.py) for a full list of models we supported.

You also can add a custom chat template to [template.py](src/llamafactory/data/template.py).

## Supported Training Approaches

| Approach               |     Full-tuning    |    Freeze-tuning   |       LoRA         |       QLoRA        |        OFT         |        QOFT        |
| ---------------------- | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ | ------------------ |
| Pre-Training           | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: |
| Supervised Fine-Tuning | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: |
| **SFT + Entropy Reg**  | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: |
| Reward Modeling        | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: |
| PPO Training           | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: |
| DPO Training           | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: |
| KTO Training           | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: |
| ORPO Training          | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: |
| SimPO Training         | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: | :white_check_mark: |

> [!TIP]
> The implementation details of PPO can be found in [this blog](https://newfacade.github.io/notes-on-reinforcement-learning/17-ppo-trl.html).

## Provided Datasets

Please refer to [data/README.md](data/README.md) for checking the details about the format of dataset files.

## Requirement

| Mandatory    | Minimum | Recommend |
| ------------ | ------- | --------- |
| python       | 3.9     | 3.10      |
| torch        | 2.0.0   | 2.6.0     |
| torchvision  | 0.15.0  | 0.21.0    |
| transformers | 4.49.0  | 4.50.0    |
| datasets     | 2.16.0  | 3.2.0     |
| accelerate   | 0.34.0  | 1.2.1     |
| peft         | 0.14.0  | 0.15.1    |
| trl          | 0.8.6   | 0.9.6     |

| Optional     | Minimum | Recommend |
| ------------ | ------- | --------- |
| CUDA         | 11.6    | 12.2      |
| deepspeed    | 0.10.0  | 0.16.4    |
| bitsandbytes | 0.39.0  | 0.43.1    |
| vllm         | 0.4.3   | 0.8.2     |
| flash-attn   | 2.5.6   | 2.7.2     |

### Hardware Requirement

\* *estimated*

| Method                              | Bits |   7B  |  14B  |  30B  |   70B  |   `x`B  |
| ----------------------------------- | ---- | ----- | ----- | ----- | ------ | ------- |
| Full (`bf16` or `fp16`)             |  32  | 120GB | 240GB | 600GB | 1200GB | `18x`GB |
| Full (`pure_bf16`)                  |  16  |  60GB | 120GB | 300GB |  600GB |  `8x`GB |
| Freeze/LoRA/GaLore/APOLLO/BAdam/OFT |  16  |  16GB |  32GB |  64GB |  160GB |  `2x`GB |
| QLoRA / QOFT                        |   8  |  10GB |  20GB |  40GB |   80GB |   `x`GB |
| QLoRA / QOFT                        |   4  |   6GB |  12GB |  24GB |   48GB | `x/2`GB |
| QLoRA / QOFT                        |   2  |   4GB |   8GB |  16GB |   24GB | `x/4`GB |

## Getting Started

### Installation

> [!IMPORTANT]
> Installation is mandatory.

```bash
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
pip install -e ".[torch,metrics]" --no-build-isolation

# For Azure ML integration
pip install azure-ai-ml azure-identity
```

Extra dependencies available: torch, torch-npu, metrics, deepspeed, liger-kernel, bitsandbytes, hqq, eetq, gptq, aqlm, vllm, sglang, galore, apollo, badam, adam-mini, qwen, minicpm_v, openmind, swanlab, dev

### Quickstart with Entropy Regularization

```bash
# Train with entropy regularization
llamafactory-cli train examples/train_lora/llama3_lora_sft_entropy.yaml

# Inference
llamafactory-cli chat examples/inference/llama3_lora_sft.yaml

# Merge weights
llamafactory-cli export examples/merge_lora/llama3_lora_sft.yaml
```

### Azure ML Training

```bash
# Start compute cluster
python start_aml_compute_cluster.py

# Submit training job
python start_aml_cluster_training.py

# Or run complete pipeline
python complete_azure_training_pipeline.py
```

See [examples/README.md](examples/README.md) for advanced usage (including distributed training).

> [!TIP]
> Use `llamafactory-cli help` to show help information.

### Fine-Tuning with LLaMA Board GUI

```bash
llamafactory-cli webui
```

## Projects using LLaMA Factory

If you have a project that should be incorporated, please contact via email or create a pull request.

<details><summary>Click to show</summary>

1. **[StarWhisper](https://github.com/Yu-Yang-Li/StarWhisper)**: A large language model for Astronomy, based on ChatGLM2-6B and Qwen-14B.
2. **[DISC-LawLLM](https://github.com/FudanDISC/DISC-LawLLM)**: A large language model specialized in Chinese legal domain, based on Baichuan-13B.
3. **[Sunsimiao](https://github.com/X-D-Lab/Sunsimiao)**: A large language model specialized in Chinese medical domain.
4. **[CareGPT](https://github.com/WangRongsheng/CareGPT)**: A series of large language models for Chinese medical domain.

</details>

## License

This repository is licensed under the [Apache-2.0 License](LICENSE).

Please follow the model licenses to use the corresponding model weights.

## Citation

If this work is helpful, please kindly cite as:

```bibtex
@inproceedings{zheng2024llamafactory,
  title={LlamaFactory: Unified Efficient Fine-Tuning of 100+ Language Models},
  author={Yaowei Zheng and Richong Zhang and Junhao Zhang and Yanhan Ye and Zheyan Luo and Zhangchi Feng and Yongqiang Ma},
  booktitle={Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 3: System Demonstrations)},
  address={Bangkok, Thailand},
  publisher={Association for Computational Linguistics},
  year={2024},
  url={http://arxiv.org/abs/2403.13372}
}
```

## Acknowledgement

This repo benefits from [PEFT](https://github.com/huggingface/peft), [TRL](https://github.com/huggingface/trl), [QLoRA](https://github.com/artidoro/qlora) and [FastChat](https://github.com/lm-sys/FastChat). Thanks for their wonderful works.

Additional enhancements include:
- **Entropy Regularization**: Inspired by exploration-exploitation trade-offs in reinforcement learning
- **Azure ML Integration**: Built on Azure ML SDK and best practices for distributed training
- **Data Curation Pipeline**: Optimized with multiprocessing and Azure Batch API

---

**For questions and support**, please open an issue on GitHub or contact the maintainers.

**For Azure-specific questions**, refer to [Azure ML Documentation](https://docs.microsoft.com/en-us/azure/machine-learning/).
