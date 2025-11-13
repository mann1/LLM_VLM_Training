#!/usr/bin/env python3
"""
Test NCCL connectivity for multi-node distributed training (16+ nodes)
Run this before starting training to verify network setup.

Usage:
    FORCE_TORCHRUN=1 NNODES=16 llamafactory-cli train scripts/test_multi_node_nccl.py
"""

import os
import socket
import time
from datetime import timedelta

import torch
import torch.distributed as dist


def test_nccl_connectivity():
    """Test NCCL connectivity between all nodes."""
    
    # Get distributed parameters
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    master_addr = os.environ.get("MASTER_ADDR", "localhost")
    master_port = os.environ.get("MASTER_PORT", "29500")
    
    print(f"=" * 80)
    print(f"[Rank {rank}/{world_size}] Starting NCCL connectivity test")
    print(f"[Rank {rank}] Hostname: {socket.gethostname()}")
    print(f"[Rank {rank}] Local Rank: {local_rank}")
    print(f"[Rank {rank}] Master: {master_addr}:{master_port}")
    print(f"=" * 80)
    
    # Set CUDA device
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        print(f"[Rank {rank}] Using CUDA device: {local_rank} ({torch.cuda.get_device_name(local_rank)})")
    else:
        print(f"[Rank {rank}] ERROR: CUDA not available!")
        return False
    
    # Initialize process group
    try:
        if not dist.is_initialized():
            print(f"[Rank {rank}] Initializing process group with 2-hour timeout...")
            start_time = time.time()
            
            dist.init_process_group(
                backend="nccl",
                init_method=f"tcp://{master_addr}:{master_port}",
                world_size=world_size,
                rank=rank,
                timeout=timedelta(hours=2)
            )
            
            init_time = time.time() - start_time
            print(f"[Rank {rank}] ✓ Process group initialized in {init_time:.2f}s")
        else:
            print(f"[Rank {rank}] Process group already initialized")
    except Exception as e:
        print(f"[Rank {rank}] ✗ FAILED to initialize process group: {e}")
        return False
    
    # Test barrier synchronization
    try:
        print(f"[Rank {rank}] Testing barrier synchronization...")
        start_time = time.time()
        
        dist.barrier(device_ids=[torch.device(f"cuda:{local_rank}")])
        
        barrier_time = time.time() - start_time
        print(f"[Rank {rank}] ✓ Barrier passed in {barrier_time:.2f}s")
    except Exception as e:
        print(f"[Rank {rank}] ✗ FAILED barrier test: {e}")
        return False
    
    # Test all-reduce operation
    try:
        print(f"[Rank {rank}] Testing all-reduce operation...")
        tensor = torch.ones(1, device=f"cuda:{local_rank}") * rank
        start_time = time.time()
        
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        
        allreduce_time = time.time() - start_time
        expected_sum = sum(range(world_size))
        
        if abs(tensor.item() - expected_sum) < 1e-5:
            print(f"[Rank {rank}] ✓ All-reduce successful in {allreduce_time:.2f}s "
                  f"(result: {tensor.item():.0f}, expected: {expected_sum})")
        else:
            print(f"[Rank {rank}] ✗ All-reduce FAILED: got {tensor.item()}, expected {expected_sum}")
            return False
    except Exception as e:
        print(f"[Rank {rank}] ✗ FAILED all-reduce test: {e}")
        return False
    
    # Test broadcast operation
    try:
        print(f"[Rank {rank}] Testing broadcast operation...")
        if rank == 0:
            tensor = torch.ones(10, device=f"cuda:{local_rank}") * 42
        else:
            tensor = torch.zeros(10, device=f"cuda:{local_rank}")
        
        start_time = time.time()
        dist.broadcast(tensor, src=0)
        broadcast_time = time.time() - start_time
        
        if torch.allclose(tensor, torch.ones(10, device=f"cuda:{local_rank}") * 42):
            print(f"[Rank {rank}] ✓ Broadcast successful in {broadcast_time:.2f}s")
        else:
            print(f"[Rank {rank}] ✗ Broadcast FAILED")
            return False
    except Exception as e:
        print(f"[Rank {rank}] ✗ FAILED broadcast test: {e}")
        return False
    
    # Final barrier
    print(f"[Rank {rank}] Final synchronization...")
    dist.barrier(device_ids=[torch.device(f"cuda:{local_rank}")])
    
    print(f"=" * 80)
    print(f"[Rank {rank}] ✓✓✓ ALL TESTS PASSED ✓✓✓")
    print(f"=" * 80)
    
    return True


if __name__ == "__main__":
    success = test_nccl_connectivity()
    
    # Cleanup
    if dist.is_initialized():
        dist.destroy_process_group()
    
    exit(0 if success else 1)
