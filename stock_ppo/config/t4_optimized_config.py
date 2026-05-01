"""
t4_optimized_config.py - T4x2 Optimized Configuration

This module provides optimized hyperparameters for T4x2 setup:
- Increased batch sizes for maximum GPU utilization
- Reduced learning rates to maintain stability
- Optimized memory management
- Enhanced performance settings
"""

import torch
import numpy as np
from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class T4OptimizedConfig:
    """Optimized configuration for T4x2 GPUs."""
    
    # GPU Optimization
    gpu_memory_fraction: float = 0.95  # Use 95% of each T4's 16GB
    pin_memory: bool = True
    num_workers: int = 4  # Data loading workers
    
    # Batch Sizes (Increased for GPU utilization)
    stock_batch_size: int = 128  # Increased from 32
    crypto_batch_size: int = 256  # Increased from 64
    multisource_batch_size: int = 64  # Increased from 16
    hybrid_batch_size: int = 32  # Increased from 8
    
    # Learning Rates (Reduced for stability with larger batches)
    stock_lr: float = 1e-4  # Reduced from 3e-4
    crypto_lr: float = 5e-5  # Reduced from 1e-4
    multisource_lr: float = 5e-5  # Reduced from 1e-3
    hybrid_lr: float = 3e-5  # Reduced from 1e-3
    
    # Training Parameters
    n_epochs: int = 20  # Increased from 10 (more epochs per batch)
    n_steps: int = 4096  # Increased from 2048
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 1.0
    
    # Memory Optimization
    gradient_accumulation_steps: int = 1  # Can increase if OOM
    mixed_precision: bool = True  # Use FP16 for memory efficiency
    
    # Performance Optimization
    compile_model: bool = True  # PyTorch 2.0 compilation
    use_flash_attention: bool = True  # If available
    
    # Multi-GPU Settings
    distributed_backend: str = "nccl"
    find_unused_parameters: bool = False


class T4Optimizer:
    """Optimizer for T4x2 GPU configuration."""
    
    def __init__(self):
        self.device_count = torch.cuda.device_count()
        self.devices = [f"cuda:{i}" for i in range(self.device_count)]
        
    def get_optimized_config(self, mode: str) -> Dict[str, Any]:
        """Get optimized configuration for specific training mode."""
        
        base_config = T4OptimizedConfig()
        
        configs = {
            "stock_training": {
                "batch_size": base_config.stock_batch_size,
                "learning_rate": base_config.stock_lr,
                "n_epochs": base_config.n_epochs,
                "n_steps": base_config.n_steps,
                "device": "cuda:0",
                "num_workers": base_config.num_workers,
                "pin_memory": base_config.pin_memory,
                "mixed_precision": base_config.mixed_precision
            },
            
            "crypto_training": {
                "batch_size": base_config.crypto_batch_size,
                "learning_rate": base_config.crypto_lr,
                "n_epochs": base_config.n_epochs,
                "n_steps": base_config.n_steps,
                "device": "cuda:1",
                "num_workers": base_config.num_workers,
                "pin_memory": base_config.pin_memory,
                "mixed_precision": base_config.mixed_precision
            },
            
            "multisource_rl": {
                "batch_size": base_config.multisource_batch_size,
                "learning_rate": base_config.multisource_lr,
                "n_epochs": base_config.n_epochs,
                "device": "cuda:1",
                "num_workers": base_config.num_workers,
                "pin_memory": base_config.pin_memory,
                "mixed_precision": base_config.mixed_precision
            },
            
            "hybrid_system": {
                "batch_size": base_config.hybrid_batch_size,
                "learning_rate": base_config.hybrid_lr,
                "device": "cuda:1",
                "mixed_precision": base_config.mixed_precision
            },
            
            "factor_analysis": {
                "batch_size": 256,
                "device": "cuda:0",
                "num_workers": base_config.num_workers,
                "pin_memory": base_config.pin_memory
            },
            
            "time_series": {
                "batch_size": 128,
                "device": "cuda:0",
                "num_workers": base_config.num_workers,
                "pin_memory": base_config.pin_memory
            }
        }
        
        return configs.get(mode, configs["stock_training"])
    
    def setup_gpu_optimization(self):
        """Setup GPU optimization settings."""
        
        print("🚀 Setting up T4x2 GPU Optimization...")
        
        for i, device in enumerate(self.devices):
            torch.cuda.set_device(i)
            
            # Set memory fraction
            torch.cuda.set_per_process_memory_fraction(0.95, device)
            
            # Enable optimizations
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
            
            # Clear cache
            torch.cuda.empty_cache()
            
            # Get GPU info
            gpu_name = torch.cuda.get_device_name(i)
            memory_total = torch.cuda.get_device_properties(i).total_memory / 1e9
            
            print(f"  GPU {i} ({gpu_name}): {memory_total:.1f}GB total")
            print(f"    Memory fraction: 95%")
            print(f"    Optimizations: Enabled")
        
        print("✅ T4x2 optimization complete!")
    
    def calculate_optimal_batch_size(self, model_size_mb: float, available_memory_gb: float = 15.0) -> int:
        """Calculate optimal batch size based on model size and available memory."""
        
        # Estimate memory per sample
        memory_per_sample_mb = model_size_mb * 4  # Account for gradients, activations
        
        # Calculate maximum batch size
        max_batch_size = int((available_memory_gb * 1024) / memory_per_sample_mb)
        
        # Round to power of 2 for efficiency
        optimal_batch_size = 2 ** int(np.log2(max_batch_size))
        
        # Apply safety factor
        optimal_batch_size = int(optimal_batch_size * 0.8)
        
        return max(optimal_batch_size, 16)  # Minimum batch size
    
    def get_memory_usage_report(self) -> Dict[str, Any]:
        """Get current GPU memory usage report."""
        
        report = {}
        
        for i, device in enumerate(self.devices):
            torch.cuda.set_device(i)
            
            memory_allocated = torch.cuda.memory_allocated(i) / 1e9
            memory_reserved = torch.cuda.memory_reserved(i) / 1e9
            memory_total = torch.cuda.get_device_properties(i).total_memory / 1e9
            
            utilization = (memory_allocated / memory_total) * 100
            
            report[f"gpu_{i}"] = {
                "name": torch.cuda.get_device_name(i),
                "memory_allocated_gb": memory_allocated,
                "memory_reserved_gb": memory_reserved,
                "memory_total_gb": memory_total,
                "utilization_percent": utilization,
                "available_gb": memory_total - memory_allocated
            }
        
        return report
    
    def optimize_learning_rate(self, base_lr: float, batch_size_multiplier: float) -> float:
        """Scale learning rate based on batch size increase."""
        
        # Linear scaling rule: lr_new = lr_base * (batch_size_new / batch_size_base)
        scaled_lr = base_lr * batch_size_multiplier
        
        # Apply safety factor to prevent instability
        safe_lr = scaled_lr * 0.8
        
        return safe_lr
    
    def print_optimization_summary(self):
        """Print optimization summary."""
        
        print("\n📊 T4x2 OPTIMIZATION SUMMARY")
        print("=" * 60)
        
        config = T4OptimizedConfig()
        
        print(f"🔧 BATCH SIZES (Increased for GPU Utilization):")
        print(f"  • Stock Training: {config.stock_batch_size} (was 32)")
        print(f"  • Crypto Training: {config.crypto_batch_size} (was 64)")
        print(f"  • Multi-Source RL: {config.multisource_batch_size} (was 16)")
        print(f"  • Hybrid System: {config.hybrid_batch_size} (was 8)")
        
        print(f"\n📉 LEARNING RATES (Reduced for Stability):")
        print(f"  • Stock LR: {config.stock_lr} (was 3e-4)")
        print(f"  • Crypto LR: {config.crypto_lr} (was 1e-4)")
        print(f"  • Multi-Source LR: {config.multisource_lr} (was 1e-3)")
        print(f"  • Hybrid LR: {config.hybrid_lr} (was 1e-3)")
        
        print(f"\n⚡ PERFORMANCE OPTIMIZATIONS:")
        print(f"  • Mixed Precision: {config.mixed_precision}")
        print(f"  • Model Compilation: {config.compile_model}")
        print(f"  • Memory Fraction: {config.gpu_memory_fraction * 100}%")
        print(f"  • Pin Memory: {config.pin_memory}")
        print(f"  • Data Workers: {config.num_workers}")
        
        print(f"\n📈 EXPECTED IMPROVEMENTS:")
        print(f"  • GPU Utilization: 50% → 85-95%")
        print(f"  • Training Speed: 2-3x faster")
        print(f"  • Memory Efficiency: Optimized for 16GB T4")
        print(f"  • Batch Processing: 4-8x larger batches")


# Global optimizer instance
t4_optimizer = T4Optimizer()


def get_t4_config(mode: str) -> Dict[str, Any]:
    """Get T4 optimized configuration for specific mode."""
    return t4_optimizer.get_optimized_config(mode)


def setup_t4_optimization():
    """Setup T4 optimization globally."""
    t4_optimizer.setup_gpu_optimization()


def print_gpu_usage():
    """Print current GPU usage."""
    report = t4_optimizer.get_memory_usage_report()
    
    print("\n💾 GPU MEMORY USAGE:")
    print("-" * 40)
    
    for gpu_id, info in report.items():
        print(f"{gpu_id.upper()} ({info['name']}):")
        print(f"  • Used: {info['memory_allocated_gb']:.2f}GB")
        print(f"  • Reserved: {info['memory_reserved_gb']:.2f}GB")
        print(f"  • Total: {info['memory_total_gb']:.1f}GB")
        print(f"  • Utilization: {info['utilization_percent']:.1f}%")
        print(f"  • Available: {info['available_gb']:.2f}GB")


if __name__ == "__main__":
    # Test optimization setup
    setup_t4_optimization()
    t4_optimizer.print_optimization_summary()
    print_gpu_usage()
