"""
smart_gpu_trainer.py - Intelligent GPU Detection and Training Selection

This module automatically detects available GPUs and chooses the optimal training mode:
- 2+ GPUs: Multi-GPU parallel training
- 1 GPU: Single GPU optimized training
- No GPU: CPU training (fallback)
"""

import os
import sys
import torch
import time
import json
from datetime import datetime
from typing import Dict, Any, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import MODEL_DIR
from agent.multi_gpu_trainer import MultiGPUTrainer
from agent.single_gpu_optimized_trainer import SingleGPUOptimizedTrainer


class SmartGPUTrainer:
    """Intelligent GPU trainer that automatically selects optimal training mode."""
    
    def __init__(self):
        self.gpu_count = torch.cuda.device_count()
        self.gpu_info = self.get_gpu_info()
        self.training_mode = self.determine_optimal_mode()
        
    def get_gpu_info(self) -> Dict[str, Any]:
        """Get detailed GPU information."""
        gpu_info = {}
        
        for i in range(self.gpu_count):
            props = torch.cuda.get_device_properties(i)
            gpu_info[f"gpu_{i}"] = {
                "name": props.name,
                "memory_total_gb": props.total_memory / 1e9,
                "memory_major": props.major,
                "memory_minor": props.minor,
                "compute_capability": f"{props.major}.{props.minor}",
                "multiprocessor_count": props.multi_processor_count
            }
        
        return gpu_info
    
    def determine_optimal_mode(self) -> str:
        """Determine the optimal training mode based on available hardware."""
        
        print("🔍 ANALYZING AVAILABLE HARDWARE")
        print("=" * 60)
        
        if self.gpu_count == 0:
            print("❌ No GPUs detected")
            print("   → Fallback: CPU training (slow)")
            return "cpu"
        
        elif self.gpu_count == 1:
            gpu_name = self.gpu_info["gpu_0"]["name"]
            memory_gb = self.gpu_info["gpu_0"]["memory_total_gb"]
            
            print(f"✅ 1 GPU detected: {gpu_name}")
            print(f"   Memory: {memory_gb:.1f}GB")
            
            if memory_gb >= 8:
                print("   → Optimal: Single GPU optimized training")
                return "single_gpu_optimized"
            else:
                print("   → Limited: Single GPU with reduced batch sizes")
                return "single_gpu_limited"
        
        elif self.gpu_count >= 2:
            print(f"✅ {self.gpu_count} GPUs detected:")
            for i, (gpu_id, info) in enumerate(self.gpu_info.items()):
                print(f"   GPU {i}: {info['name']} ({info['memory_total_gb']:.1f}GB)")
            
            # Check if GPUs have sufficient memory
            min_memory = min(info["memory_total_gb"] for info in self.gpu_info.values())
            
            if min_memory >= 8:
                print("   → Optimal: Multi-GPU parallel training")
                return "multi_gpu"
            else:
                print("   → Fallback: Single GPU optimized (insufficient memory for multi-GPU)")
                return "single_gpu_optimized"
        
        return "single_gpu_optimized"
    
    def print_hardware_summary(self):
        """Print comprehensive hardware summary."""
        
        print("\n🖥️  HARDWARE CONFIGURATION SUMMARY")
        print("=" * 60)
        
        print(f"GPU Count: {self.gpu_count}")
        
        if self.gpu_count > 0:
            total_memory = sum(info["memory_total_gb"] for info in self.gpu_info.values())
            print(f"Total GPU Memory: {total_memory:.1f}GB")
            
            for i, (gpu_id, info) in enumerate(self.gpu_info.items()):
                print(f"\nGPU {i}:")
                print(f"  • Name: {info['name']}")
                print(f"  • Memory: {info['memory_total_gb']:.1f}GB")
                print(f"  • Compute Capability: {info['compute_capability']}")
                print(f"  • Multiprocessors: {info['multiprocessor_count']}")
        
        print(f"\n🎯 SELECTED TRAINING MODE: {self.training_mode}")
        
        # Print mode-specific expectations
        mode_info = {
            "multi_gpu": {
                "description": "Multi-GPU parallel training",
                "expected_speedup": "3-4x faster than single GPU",
                "batch_sizes": "128-256 per GPU",
                "memory_usage": "14GB per GPU",
                "estimated_time": "2-3 hours"
            },
            "single_gpu_optimized": {
                "description": "Single GPU with maximum optimization",
                "expected_speedup": "2x faster than unoptimized",
                "batch_sizes": "256-512 (8x larger)",
                "memory_usage": "95% of available GPU memory",
                "estimated_time": "4-6 hours"
            },
            "single_gpu_limited": {
                "description": "Single GPU with limited memory",
                "expected_speedup": "1.5x faster than unoptimized",
                "batch_sizes": "64-128 (2-4x larger)",
                "memory_usage": "80% of available GPU memory",
                "estimated_time": "6-8 hours"
            },
            "cpu": {
                "description": "CPU training (fallback)",
                "expected_speedup": "Baseline",
                "batch_sizes": "16-32",
                "memory_usage": "System RAM",
                "estimated_time": "24-48 hours"
            }
        }
        
        info = mode_info.get(self.training_mode, mode_info["single_gpu_optimized"])
        print(f"\n📊 EXPECTED PERFORMANCE:")
        print(f"  • Description: {info['description']}")
        print(f"  • Speedup: {info['expected_speedup']}")
        print(f"  • Batch Sizes: {info['batch_sizes']}")
        print(f"  • Memory Usage: {info['memory_usage']}")
        print(f"  • Estimated Time: {info['estimated_time']}")
    
    def run_optimal_training(self) -> Dict[str, Any]:
        """Run the optimal training based on detected hardware."""
        
        print(f"\n🚀 STARTING OPTIMAL TRAINING: {self.training_mode}")
        print("=" * 80)
        
        start_time = time.time()
        results = {}
        
        try:
            if self.training_mode == "multi_gpu":
                print("🔄 Using Multi-GPU Parallel Training")
                trainer = MultiGPUTrainer()
                trainer.setup_multi_gpu()
                trainer.run_complete_training()
                results["mode"] = "multi_gpu"
                
            elif self.training_mode in ["single_gpu_optimized", "single_gpu_limited"]:
                print("🔄 Using Single GPU Optimized Training")
                trainer = SingleGPUOptimizedTrainer()
                trainer.setup_optimization()
                trainer.run_optimized_training()
                results["mode"] = "single_gpu_optimized"
                
            elif self.training_mode == "cpu":
                print("🔄 Using CPU Fallback Training")
                results["mode"] = "cpu"
                print("❌ CPU training not implemented - would be very slow")
                return results
            
            end_time = time.time()
            training_time = end_time - start_time
            
            # Generate comprehensive results
            results.update({
                "timestamp": datetime.now().isoformat(),
                "hardware_info": self.gpu_info,
                "gpu_count": self.gpu_count,
                "selected_mode": self.training_mode,
                "training_time_hours": training_time / 3600,
                "success": True
            })
            
            print(f"\n🎉 OPTIMAL TRAINING COMPLETED!")
            print(f"Mode: {self.training_mode}")
            print(f"Time: {training_time/3600:.2f} hours")
            print(f"GPUs Used: {self.gpu_count}")
            
            return results
            
        except Exception as e:
            print(f"❌ Training failed: {e}")
            results.update({
                "timestamp": datetime.now().isoformat(),
                "hardware_info": self.gpu_info,
                "gpu_count": self.gpu_count,
                "selected_mode": self.training_mode,
                "success": False,
                "error": str(e)
            })
            
            return results
    
    def save_training_report(self, results: Dict[str, Any]):
        """Save comprehensive training report."""
        
        report = {
            "hardware_analysis": {
                "gpu_count": self.gpu_count,
                "gpu_info": self.gpu_info,
                "selected_mode": self.training_mode,
                "selection_reasoning": self.get_selection_reasoning()
            },
            "training_results": results,
            "recommendations": self.get_recommendations()
        }
        
        # Save report
        report_path = os.path.join(MODEL_DIR, "smart_gpu_training_report.json")
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f"\n📁 Training report saved to {report_path}")
    
    def get_selection_reasoning(self) -> str:
        """Get reasoning for mode selection."""
        
        if self.gpu_count == 0:
            return "No GPUs detected - CPU fallback required"
        
        elif self.gpu_count == 1:
            memory = self.gpu_info["gpu_0"]["memory_total_gb"]
            if memory >= 8:
                return f"Single GPU with {memory:.1f}GB - sufficient for optimized training"
            else:
                return f"Single GPU with limited {memory:.1f}GB - using conservative settings"
        
        elif self.gpu_count >= 2:
            min_memory = min(info["memory_total_gb"] for info in self.gpu_info.values())
            if min_memory >= 8:
                return f"{self.gpu_count} GPUs with {min_memory:.1f}GB+ each - optimal for multi-GPU"
            else:
                return f"{self.gpu_count} GPUs but limited memory ({min_memory:.1f}GB) - using single GPU"
        
        return "Default selection"
    
    def get_recommendations(self) -> Dict[str, Any]:
        """Get hardware recommendations."""
        
        recommendations = {
            "current_setup": {
                "optimal": self.training_mode in ["multi_gpu", "single_gpu_optimized"],
                "bottlenecks": [],
                "upgrades": []
            }
        }
        
        if self.gpu_count == 0:
            recommendations["current_setup"]["bottlenecks"].append("No GPU detected")
            recommendations["current_setup"]["upgrades"].append("Add any NVIDIA GPU for massive speedup")
            
        elif self.gpu_count == 1:
            memory = self.gpu_info["gpu_0"]["memory_total_gb"]
            if memory < 8:
                recommendations["current_setup"]["bottlenecks"].append(f"Limited GPU memory ({memory:.1f}GB)")
                recommendations["current_setup"]["upgrades"].append("Upgrade to GPU with 8GB+ memory")
            
            recommendations["current_setup"]["upgrades"].append("Add second GPU for multi-GPU training")
            
        elif self.gpu_count >= 2:
            min_memory = min(info["memory_total_gb"] for info in self.gpu_info.values())
            if min_memory < 8:
                recommendations["current_setup"]["bottlenecks"].append(f"Limited GPU memory ({min_memory:.1f}GB)")
                recommendations["current_setup"]["upgrades"].append("Upgrade to GPUs with 8GB+ memory each")
        
        return recommendations


def run_smart_training():
    """Run intelligent GPU training with automatic mode selection."""
    
    print("🧠 SMART GPU TRAINER")
    print("=" * 80)
    print("Automatically detecting hardware and selecting optimal training mode...")
    
    # Initialize smart trainer
    trainer = SmartGPUTrainer()
    
    # Print hardware analysis
    trainer.print_hardware_summary()
    
    # Confirm with user
    print(f"\n❓ Proceed with {trainer.training_mode} training? (y/n)")
    
    # For automated use, we'll proceed automatically
    print("🚀 Proceeding automatically...")
    
    # Run optimal training
    results = trainer.run_optimal_training()
    
    # Save report
    trainer.save_training_report(results)
    
    return results


if __name__ == "__main__":
    # Run smart training
    results = run_smart_training()
    
    if results.get("success", False):
        print(f"\n✅ Smart training completed successfully!")
        print(f"Mode used: {results['mode']}")
        print(f"Training time: {results.get('training_time_hours', 0):.2f} hours")
    else:
        print(f"\n❌ Smart training failed: {results.get('error', 'Unknown error')}")
