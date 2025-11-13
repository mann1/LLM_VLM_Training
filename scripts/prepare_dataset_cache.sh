#!/bin/bash
# Pre-cache dataset preparation script
# This script should be run ONCE before starting multi-node training
# to avoid race conditions and barrier timeouts

set -e

echo "========================================="
echo "Dataset Pre-Caching Script"
echo "========================================="

# Check if we're on the main process
if [ "${RANK:-0}" = "0" ]; then
    echo "Running on RANK 0 - Preparing dataset cache..."
    
    # Set environment to avoid distributed issues
    export WORLD_SIZE=1
    export RANK=0
    export LOCAL_RANK=0
    export MASTER_ADDR=localhost
    export MASTER_PORT=29500
    
    # Run dataset preparation (load and preprocess but don't train)
    python -c "
import sys
sys.path.insert(0, '.')

from llamafactory.hparams import get_train_args
from llamafactory.data import get_dataset
from llamafactory.model import load_tokenizer

# Get arguments
args_dict = {
    'stage': 'sft',
    'model_name_or_path': 'Qwen/Qwen3-VL-30B-A3B-Thinking',
    'dataset': 'train_air_compressor,train_hpump',
    'template': 'qwen3_vl',
    'cutoff_len': 160000,
    'overwrite_cache': True,
    'preprocessing_num_workers': 16,
    'data_shared_file_system': True,
    'streaming': False,
    'output_dir': '/tmp/dataset_cache_prep',
    'do_train': False,  # Don't actually train
    'cache_dir': '/tmp',
    'trust_remote_code': True
}

print('Loading training arguments...')
model_args, data_args, training_args, finetuning_args, generating_args = get_train_args(args_dict)

print('Loading tokenizer...')
tokenizer_module = load_tokenizer(model_args)

print('Loading template...')
from llamafactory.data import get_template_and_fix_tokenizer
template = get_template_and_fix_tokenizer(tokenizer_module['tokenizer'], data_args)

print('Preparing dataset (this may take a while)...')
dataset_module = get_dataset(
    template,
    model_args,
    data_args,
    training_args,
    stage='sft',
    **tokenizer_module
)

print('Dataset prepared successfully!')
print(f'Train dataset: {len(dataset_module[\"train_dataset\"])} samples')
if dataset_module.get('eval_dataset'):
    print(f'Eval dataset: {len(dataset_module[\"eval_dataset\"])} samples')

print('Dataset cache is ready for distributed training.')
"
    
    echo "Dataset cache prepared successfully!"
    echo "========================================="
    
else
    echo "Skipping dataset preparation on RANK ${RANK} (not main process)"
fi

# Sync point - wait for all nodes
if command -v python3 &> /dev/null; then
    python3 -c "
import torch
import torch.distributed as dist
import os

if 'RANK' in os.environ:
    # Wait for dataset preparation to complete on all nodes
    print(f'RANK {os.environ[\"RANK\"]}: Waiting for dataset cache...')
    # Small sleep to ensure main process has time to cache
    import time
    time.sleep(10)
    print(f'RANK {os.environ[\"RANK\"]}: Ready to proceed')
"
fi

echo "Ready for distributed training!"
