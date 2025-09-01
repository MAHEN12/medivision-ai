"""
Medical Image Enhancement Model Comparison - COMPLETE VERSION
File: ai-models/architectures/common/model_comparison.py

Comprehensive comparison of UNet, GAN, Diffusion, and Vision Transformer models
for medical image enhancement with performance benchmarks.
"""

import torch
import torch.nn as nn
import time
import psutil
import os
import json
from typing import Dict, List, Tuple, Any
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Import our models
try:
    from ..xray.enhancement.unet_enhancement import create_unet_variants
    from ..xray.enhancement.gan_enhancement import MedicalGAN
    from ..xray.enhancement.diffusion_enhancement import create_medical_diffusion_models
    from ..xray.enhancement.vit_enhancement import create_vit_variants
except ImportError:
    # For standalone testing
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from xray.enhancement.unet_enhancement import create_unet_variants
    from xray.enhancement.gan_enhancement import MedicalGAN
    from xray.enhancement.diffusion_enhancement import create_medical_diffusion_models
    from xray.enhancement.vit_enhancement import create_vit_variants

class ModelBenchmark:
    """
    Comprehensive benchmark suite for medical image enhancement models
    
    Evaluates:
    - Model complexity (parameters, memory)
    - Inference speed across different input sizes
    - GPU/CPU performance metrics
    - Model architecture analysis
    """
    
    def __init__(self, device: str = None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.results = {}
        
    def get_model_info(self, model: nn.Module, model_name: str) -> Dict[str, Any]:
        """Get detailed model information"""
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # Calculate model size in MB (float32 = 4 bytes)
        model_size_mb = total_params * 4 / (1024 ** 2)
        
        # Get memory usage
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            initial_memory = torch.cuda.memory_allocated()
        
        # Test forward pass to measure memory
        test_input = torch.randn(1, 1, 512, 512).to(self.device)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            start_memory = torch.cuda.memory_allocated()
        
        try:
            model.eval()
            with torch.no_grad():
                if 'sr3' in model_name.lower():
                    # SR3 needs conditioning input
                    low_res = torch.randn(1, 1, 128, 128).to(self.device)
                    timesteps = torch.randint(0, 1000, (1,)).to(self.device)
                    _ = model(test_input, timesteps, low_res_condition=low_res)
                elif 'ddpm' in model_name.lower() or 'diffusion' in model_name.lower():
                    # DDPM needs timesteps
                    timesteps = torch.randint(0, 1000, (1,)).to(self.device)
                    _ = model(test_input, timesteps)
                elif 'cyclegan' in model_name.lower():
                    # CycleGAN generator
                    _ = model(test_input)
                elif 'discriminator' in model_name.lower():
                    # Discriminator
                    _ = model(test_input)
                else:
                    # Standard models (UNet, ESRGAN Generator, ViT variants)
                    _ = model(test_input)
                    
        except Exception as e:
            print(f"Warning: Could not run forward pass for {model_name}: {e}")
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_memory = torch.cuda.max_memory_allocated()
            memory_usage_mb = (peak_memory - start_memory) / (1024 ** 2)
        else:
            memory_usage_mb = 0
        
        return {
            'model_name': model_name,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'model_size_mb': model_size_mb,
            'memory_usage_mb': memory_usage_mb,
            'device': self.device
        }
    
    def benchmark_inference_speed(
        self, 
        model: nn.Module, 
        model_name: str,
        input_sizes: List[Tuple[int, int]] = [(256, 256), (512, 512)],
        num_runs: int = 10
    ) -> Dict[str, Any]:
        """Benchmark inference speed for different input sizes"""
        
        model.eval()
        speed_results = {}
        
        for height, width in input_sizes:
            times = []
            
            # Warmup runs
            test_input = torch.randn(1, 1, height, width).to(self.device)
            
            for _ in range(3):  # Warmup
                try:
                    with torch.no_grad():
                        if 'sr3' in model_name.lower():
                            low_res = torch.randn(1, 1, height//4, width//4).to(self.device)
                            timesteps = torch.randint(0, 1000, (1,)).to(self.device)
                            _ = model(test_input, timesteps, low_res_condition=low_res)
                        elif 'ddpm' in model_name.lower() or 'diffusion' in model_name.lower():
                            timesteps = torch.randint(0, 1000, (1,)).to(self.device)
                            _ = model(test_input, timesteps)
                        else:
                            _ = model(test_input)
                except:
                    continue
            
            # Actual timing runs
            for _ in range(num_runs):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                
                start_time = time.time()
                
                try:
                    with torch.no_grad():
                        if 'sr3' in model_name.lower():
                            low_res = torch.randn(1, 1, height//4, width//4).to(self.device)
                            timesteps = torch.randint(0, 1000, (1,)).to(self.device)
                            _ = model(test_input, timesteps, low_res_condition=low_res)
                        elif 'ddpm' in model_name.lower() or 'diffusion' in model_name.lower():
                            timesteps = torch.randint(0, 1000, (1,)).to(self.device)
                            _ = model(test_input, timesteps)
                        else:
                            _ = model(test_input)
                            
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    
                    end_time = time.time()
                    times.append((end_time - start_time) * 1000)  # Convert to ms
                    
                except Exception as e:
                    print(f"Error in inference for {model_name} at {height}x{width}: {e}")
                    continue
            
            if times:
                speed_results[f'{height}x{width}'] = {
                    'mean_ms': np.mean(times),
                    'std_ms': np.std(times),
                    'min_ms': np.min(times),
                    'max_ms': np.max(times)
                }
        
        return speed_results
    
    def run_comprehensive_benchmark(self) -> Dict[str, Any]:
        """Run comprehensive benchmark on all model types"""
        
        print(f"🚀 Running Medical Image Enhancement Model Benchmark")
        print(f"Device: {self.device}")
        print("=" * 80)
        
        all_models = {}
        
        # 1. UNet Models
        print("\n📊 Loading UNet Models...")
        try:
            unet_variants = create_unet_variants()
            for name, model in unet_variants.items():
                all_models[f"UNet_{name}"] = model.to(self.device)
            print(f"✓ Loaded {len(unet_variants)} UNet variants")
        except Exception as e:
            print(f"❌ Error loading UNet models: {e}")
        
        # 2. GAN Models
        print("\n📊 Loading GAN Models...")
        try:
            # ESRGAN
            esrgan_gen, esrgan_disc = MedicalGAN.create_esrgan()
            all_models["GAN_ESRGAN_Generator"] = esrgan_gen.to(self.device)
            all_models["GAN_ESRGAN_Discriminator"] = esrgan_disc.to(self.device)
            
            # CycleGAN
            cycle_gen_a2b, cycle_gen_b2a, cycle_disc_a, cycle_disc_b = MedicalGAN.create_cyclegan()
            all_models["GAN_CycleGAN_Generator_A2B"] = cycle_gen_a2b.to(self.device)
            all_models["GAN_CycleGAN_Discriminator_A"] = cycle_disc_a.to(self.device)
            
            print(f"✓ Loaded 4 GAN models")
        except Exception as e:
            print(f"❌ Error loading GAN models: {e}")
        
        # 3. Diffusion Models
        print("\n📊 Loading Diffusion Models...")
        try:
            diffusion_variants = create_medical_diffusion_models()
            for name, model in diffusion_variants.items():
                all_models[f"Diffusion_{name}"] = model.to(self.device)
            print(f"✓ Loaded {len(diffusion_variants)} Diffusion variants")
        except Exception as e:
            print(f"❌ Error loading Diffusion models: {e}")
        
        # 4. Vision Transformer Models
        print("\n📊 Loading Vision Transformer Models...")
        try:
            vit_variants = create_vit_variants()
            for name, model in vit_variants.items():
                all_models[f"ViT_{name}"] = model.to(self.device)
            print(f"✓ Loaded {len(vit_variants)} Vision Transformer variants")
        except Exception as e:
            print(f"❌ Error loading Vision Transformer models: {e}")
        
        # Benchmark all models
        print(f"\n🔬 Benchmarking {len(all_models)} models...")
        
        for i, (name, model) in enumerate(all_models.items(), 1):
            print(f"\n[{i}/{len(all_models)}] Benchmarking {name}...")
            
            try:
                # Get model info
                model_info = self.get_model_info(model, name)
                
                # Benchmark speed
                speed_info = self.benchmark_inference_speed(model, name)
                
                # Combine results
                self.results[name] = {
                    **model_info,
                    'inference_speed': speed_info
                }
                
                print(f"  ✓ Parameters: {model_info['total_parameters']:,}")
                print(f"  ✓ Model Size: {model_info['model_size_mb']:.1f} MB")
                print(f"  ✓ GPU Memory: {model_info['memory_usage_mb']:.1f} MB")
                
                if '512x512' in speed_info:
                    print(f"  ✓ Speed (512x512): {speed_info['512x512']['mean_ms']:.1f} ms")
                
            except Exception as e:
                print(f"  ❌ Error benchmarking {name}: {e}")
                continue
            
            # Clean up GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        return self.results
    
    def generate_comparison_report(self) -> str:
        """Generate a comprehensive comparison report"""
        
        if not self.results:
            return "No benchmark results available. Run benchmark first."
        
        report = []
        report.append("# Medical Image Enhancement Models - Benchmark Report")
        report.append("=" * 60)
        
        # Model Categories
        categories = {
            'UNet': [k for k in self.results.keys() if k.startswith('UNet_')],
            'GAN': [k for k in self.results.keys() if k.startswith('GAN_')],
            'Diffusion': [k for k in self.results.keys() if k.startswith('Diffusion_')],
            'Vision Transformer': [k for k in self.results.keys() if k.startswith('ViT_')]
        }
        
        for category, models in categories.items():
            if not models:
                continue
                
            report.append(f"\n## {category} Models")
            report.append("-" * 40)
            
            # Sort by parameters
            models_sorted = sorted(
                models, 
                key=lambda x: self.results[x]['total_parameters']
            )
            
            for model_name in models_sorted:
                result = self.results[model_name]
                report.append(f"\n### {model_name}")
                report.append(f"- Parameters: {result['total_parameters']:,}")
                report.append(f"- Model Size: {result['model_size_mb']:.1f} MB")
                report.append(f"- GPU Memory: {result['memory_usage_mb']:.1f} MB")
                
                # Speed info
                speed = result.get('inference_speed', {})
                if '512x512' in speed:
                    speed_512 = speed['512x512']['mean_ms']
                    report.append(f"- Inference Speed (512x512): {speed_512:.1f} ms")
                if '256x256' in speed:
                    speed_256 = speed['256x256']['mean_ms']
                    report.append(f"- Inference Speed (256x256): {speed_256:.1f} ms")
        
        # Performance Rankings
        report.append(f"\n## Performance Rankings")
        report.append("-" * 40)
        
        # Fastest models
        models_with_speed = [
            (name, result['inference_speed'].get('512x512', {}).get('mean_ms', float('inf')))
            for name, result in self.results.items()
            if result['inference_speed'].get('512x512')
        ]
        
        if models_with_speed:
            fastest_models = sorted(models_with_speed, key=lambda x: x[1])[:10]
            report.append(f"\n### ⚡ Speed Rankings (512x512)")
            for i, (name, speed) in enumerate(fastest_models, 1):
                report.append(f"{i:2d}. {name:<35}: {speed:6.1f} ms")
        
        # Smallest models
        smallest_models = sorted(
            self.results.items(), 
            key=lambda x: x[1]['total_parameters']
        )[:10]
        
        report.append(f"\n### 🐭 Size Rankings (by parameters)")
        for i, (name, result) in enumerate(smallest_models, 1):
            params = result['total_parameters']
            size_mb = result['model_size_mb']
            report.append(f"{i:2d}. {name:<35}: {params:>8,} params ({size_mb:5.1f} MB)")
        
        # Largest models
        largest_models = sorted(
            self.results.items(), 
            key=lambda x: x[1]['total_parameters'],
            reverse=True
        )[:10]
        
        report.append(f"\n### 🦣 Capacity Rankings (by parameters)")
        for i, (name, result) in enumerate(largest_models, 1):
            params = result['total_parameters']
            size_mb = result['model_size_mb']
            report.append(f"{i:2d}. {name:<35}: {params:>8,} params ({size_mb:5.1f} MB)")
        
        # Architecture comparison
        report.append(f"\n## Architecture Analysis")
        report.append("-" * 40)
        
        arch_stats = {}
        for category, models in categories.items():
            if models:
                params_list = [self.results[m]['total_parameters'] for m in models]
                speed_list = [
                    self.results[m]['inference_speed'].get('512x512', {}).get('mean_ms', None)
                    for m in models
                ]
                speed_list = [s for s in speed_list if s is not None]
                
                arch_stats[category] = {
                    'model_count': len(models),
                    'avg_params': np.mean(params_list) if params_list else 0,
                    'avg_speed': np.mean(speed_list) if speed_list else None,
                    'param_range': (min(params_list), max(params_list)) if params_list else (0, 0)
                }
        
        for arch, stats in arch_stats.items():
            report.append(f"\n### {arch}")
            report.append(f"- Models: {stats['model_count']}")
            report.append(f"- Avg Parameters: {stats['avg_params']:,.0f}")
            if stats['avg_speed']:
                report.append(f"- Avg Speed: {stats['avg_speed']:.1f} ms")
            min_p, max_p = stats['param_range']
            report.append(f"- Parameter Range: {min_p:,} - {max_p:,}")
        
        # Recommendations
        report.append(f"\n## 🎯 Model Recommendations")
        report.append("-" * 40)
        
        report.append(f"\n### For Real-time Applications (<100ms):")
        fast_models = [(n, s) for n, s in models_with_speed if s < 100]
        for name, speed in sorted(fast_models, key=lambda x: x[1])[:3]:
            report.append(f"- **{name}**: {speed:.1f} ms")
        
        report.append(f"\n### For Mobile/Edge Deployment (<50MB):")
        small_models = [(n, r) for n, r in self.results.items() if r['model_size_mb'] < 50]
        for name, result in sorted(small_models, key=lambda x: x[1]['model_size_mb'])[:3]:
            size_mb = result['model_size_mb']
            report.append(f"- **{name}**: {size_mb:.1f} MB")
        
        report.append(f"\n### For Best Quality (research-grade):")
        report.append(f"- **Diffusion models**: Highest quality, slower inference")
        report.append(f"- **Large Vision Transformers**: Excellent detail preservation")
        report.append(f"- **Restormer Large**: Best for artifact removal")
        
        report.append(f"\n### For Balanced Performance:")
        report.append(f"- **UNet Attention**: Good speed/quality balance")
        report.append(f"- **SwinIR Base**: Efficient attention mechanism")
        report.append(f"- **ViT Base**: Standard Vision Transformer performance")
        
        # Use case mapping
        report.append(f"\n## 🏥 Clinical Use Case Mapping")
        report.append("-" * 40)
        
        use_cases = {
            "Emergency Room (Real-time)": "UNet_unet_basic, UNet_unet_lightweight",
            "Standard Radiology": "UNet_unet_attention, ViT_swinir_base", 
            "Research Hospital": "Diffusion_sr3_4x, ViT_restormer_large",
            "Mobile Telehealth": "ViT_vit_lightweight, UNet_unet_lightweight",
            "Legacy Enhancement": "GAN_ESRGAN_Generator, GAN_CycleGAN_Generator_A2B",
            "Super-Resolution": "ViT_swinir_sr2x, Diffusion_sr3_2x"
        }
        
        for use_case, recommended in use_cases.items():
            report.append(f"\n**{use_case}**:")
            for model in recommended.split(", "):
                if model in self.results:
                    result = self.results[model]
                    speed = result.get('inference_speed', {}).get('512x512', {}).get('mean_ms', 'N/A')
                    params = result['total_parameters']
                    if isinstance(speed, (int, float)):
                        report.append(f"  - {model}: {params:,} params, {speed:.1f} ms")
                    else:
                        report.append(f"  - {model}: {params:,} params")
        
        return "\n".join(report)
    
    def save_results(self, filepath: str = "model_benchmark_results.json"):
        """Save benchmark results to JSON file"""
        
        # Convert tensors to serializable format
        serializable_results = {}
        for name, result in self.results.items():
            serializable_results[name] = {
                k: (v.item() if torch.is_tensor(v) else v)
                for k, v in result.items()
                if k != 'inference_speed'
            }
            
            # Handle inference speed separately
            if 'inference_speed' in result:
                serializable_results[name]['inference_speed'] = result['inference_speed']
        
        # Create directory if it doesn't exist
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"✓ Results saved to {filepath}")
    
    def create_visualizations(self, save_path: str = "benchmark_plots"):
        """Create visualization plots for benchmark results"""
        
        if not self.results:
            print("No results to visualize. Run benchmark first.")
            return
        
        save_path = Path(save_path)
        save_path.mkdir(exist_ok=True)
        
        # 1. Speed vs Size scatter plot
        fig, ax = plt.subplots(figsize=(12, 8))
        
        speeds = []
        sizes = []
        names = []
        colors = []
        
        color_map = {
            'UNet': 'blue',
            'GAN': 'red', 
            'Diffusion': 'green',
            'ViT': 'orange'
        }
        
        for name, result in self.results.items():
            speed_512 = result.get('inference_speed', {}).get('512x512', {}).get('mean_ms')
            if speed_512 is not None:
                speeds.append(speed_512)
                sizes.append(result['model_size_mb'])
                names.append(name)
                
                # Determine color
                for prefix, color in color_map.items():
                    if name.startswith(prefix):
                        colors.append(color)
                        break
                else:
                    colors.append('gray')
        
        scatter = ax.scatter(speeds, sizes, c=colors, alpha=0.7, s=60)
        ax.set_xlabel('Inference Time (ms, 512x512)', fontsize=12)
        ax.set_ylabel('Model Size (MB)', fontsize=12)
        ax.set_title('Medical AI Models: Speed vs Size Trade-off', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Create legend
        legend_elements = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=color, 
                          markersize=8, label=arch) for arch, color in color_map.items()]
        ax.legend(handles=legend_elements, loc='upper right')
        
        # Annotate interesting points
        for i, name in enumerate(names):
            if any(keyword in name.lower() for keyword in ['lightweight', 'small', 'basic']):
                ax.annotate(name.split('_')[-1], (speeds[i], sizes[i]), 
                          xytext=(5, 5), textcoords='offset points', fontsize=8, alpha=0.8)
        
        plt.tight_layout()
        plt.savefig(save_path / 'speed_vs_size.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Parameter count comparison by architecture
        fig, ax = plt.subplots(figsize=(14, 8))
        
        categories = {
            'UNet': [k for k in self.results.keys() if k.startswith('UNet_')],
            'GAN': [k for k in self.results.keys() if k.startswith('GAN_')],
            'Diffusion': [k for k in self.results.keys() if k.startswith('Diffusion_')],
            'ViT': [k for k in self.results.keys() if k.startswith('ViT_')]
        }
        
        x_pos = 0
        tick_positions = []
        tick_labels = []
        
        for category, models in categories.items():
            if not models:
                continue
                
            params = [self.results[m]['total_parameters'] / 1e6 for m in models]  # Convert to millions
            model_names = [m.split('_', 1)[1] if '_' in m else m for m in models]
            
            bars = ax.bar(range(x_pos, x_pos + len(params)), params, 
                         color=color_map[category], alpha=0.7, label=category)
            
            # Add value labels on bars
            for i, (bar, param) in enumerate(zip(bars, params)):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                       f'{param:.1f}M', ha='center', va='bottom', fontsize=8, rotation=45)
            
            tick_positions.extend(range(x_pos, x_pos + len(params)))
            tick_labels.extend(model_names)
            x_pos += len(params) + 1
        
        ax.set_xlabel('Models', fontsize=12)
        ax.set_ylabel('Parameters (Millions)', fontsize=12)
        ax.set_title('Model Complexity Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(save_path / 'parameter_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Visualizations saved to {save_path}/")

def main():
    """Run the complete benchmark suite"""
    
    # Check system info
    print("🖥️  System Information:")
    print(f"- PyTorch version: {torch.__version__}")
    print(f"- CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"- CUDA device: {torch.cuda.get_device_name()}")
        print(f"- CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(f"- CPU cores: {psutil.cpu_count()}")
    print(f"- RAM: {psutil.virtual_memory().total / 1024**3:.1f} GB")
    
    # Run benchmark
    benchmark = ModelBenchmark()
    results = benchmark.run_comprehensive_benchmark()
    
    if not results:
        print("❌ No models could be loaded and benchmarked.")
        return
    
    # Generate report
    print("\n" + "="*80)
    report = benchmark.generate_comparison_report()
    print(report)
    
    # Create output directory
    output_dir = Path("ai-models/evaluation/reports")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save results
    benchmark.save_results(output_dir / "model_benchmark.json")
    
    # Save report
    with open(output_dir / "model_comparison_report.md", 'w') as f:
        f.write(report)
    
    # Create visualizations
    benchmark.create_visualizations(output_dir / "plots")
    
    print(f"\n✅ Comprehensive benchmark complete!")
    print(f"📊 Results: {len(results)} models benchmarked")
    print(f"📝 Report saved: {output_dir}/model_comparison_report.md")
    print(f"💾 Data saved: {output_dir}/model_benchmark.json")
    print(f"📈 Plots saved: {output_dir}/plots/")
    
    # Summary statistics
    print(f"\n📋 SUMMARY STATISTICS:")
    total_models = len(results)
    total_params = sum(r['total_parameters'] for r in results.values())
    avg_params = total_params / total_models
    
    speeds = [
        r['inference_speed'].get('512x512', {}).get('mean_ms')
        for r in results.values()
    ]
    valid_speeds = [s for s in speeds if s is not None]
    
    print(f"- Total models: {total_models}")
    print(f"- Total parameters: {total_params:,} ({total_params/1e6:.1f}M)")
    print(f"- Average parameters: {avg_params:,.0f}")
    if valid_speeds:
        print(f"- Speed range: {min(valid_speeds):.1f} - {max(valid_speeds):.1f} ms")
        print(f"- Average speed: {np.mean(valid_speeds):.1f} ms")
    
    fastest_model = min(results.items(), key=lambda x: x[1]['inference_speed'].get('512x512', {}).get('mean_ms', float('inf')))
    smallest_model = min(results.items(), key=lambda x: x[1]['total_parameters'])
    
    print(f"- Fastest model: {fastest_model[0]} ({fastest_model[1]['inference_speed'].get('512x512', {}).get('mean_ms', 'N/A')} ms)")
    print(f"- Smallest model: {smallest_model[0]} ({smallest_model[1]['total_parameters']:,} params)")
    
    print(f"\n🎯 Ready for clinical deployment and validation!")

if __name__ == "__main__":
    main()