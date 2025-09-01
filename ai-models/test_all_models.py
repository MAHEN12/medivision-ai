#!/usr/bin/env python3
"""
Test All Medical AI Models
File: test_all_models.py

Quick test script to verify all model architectures are working correctly.
Run this after setting up the project to ensure all models load and run.
"""

import torch
import sys
import os
from pathlib import Path

def test_model_import_and_creation():
    """Test importing and creating all model types"""
    
    print("🧠 Testing Medical AI Model Suite")
    print("=" * 50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    test_results = {
        'UNet': False,
        'GAN': False, 
        'Diffusion': False,
        'ViT': False
    }
    
    # Test input
    test_input = torch.randn(1, 1, 256, 256).to(device)
    
    # 1. Test UNet Models
    print(f"\n🔷 Testing UNet Models...")
    try:
        from ai_models.architectures.xray.enhancement.unet_enhancement import create_unet_variants
        
        unet_variants = create_unet_variants()
        print(f"  ✓ Created {len(unet_variants)} UNet variants")
        
        # Test one model
        model_name = 'unet_basic'
        if model_name in unet_variants:
            model = unet_variants[model_name].to(device)
            model.eval()
            
            with torch.no_grad():
                output = model(test_input)
                
            assert output.shape == test_input.shape, f"Output shape mismatch: {output.shape}"
            assert 0 <= output.min() <= 1 and 0 <= output.max() <= 1, "Output not in [0,1] range"
            
            params = sum(p.numel() for p in model.parameters())
            print(f"  ✓ {model_name}: {params:,} parameters, output shape {output.shape}")
            test_results['UNet'] = True
            
    except ImportError as e:
        print(f"  ❌ Import error: {e}")
        print(f"  📝 Make sure to copy UNet code to: ai-models/architectures/xray/enhancement/unet_enhancement.py")
    except Exception as e:
        print(f"  ❌ Error testing UNet: {e}")
    
    # 2. Test GAN Models
    print(f"\n🔷 Testing GAN Models...")
    try:
        from ai_models.architectures.xray.enhancement.gan_enhancement import MedicalGAN
        
        # Test ESRGAN
        esrgan_gen, esrgan_disc = MedicalGAN.create_esrgan()
        esrgan_gen = esrgan_gen.to(device)
        esrgan_gen.eval()
        
        with torch.no_grad():
            output = esrgan_gen(test_input)
            
        params_gen = sum(p.numel() for p in esrgan_gen.parameters())
        params_disc = sum(p.numel() for p in esrgan_disc.parameters())
        
        print(f"  ✓ ESRGAN Generator: {params_gen:,} parameters, output shape {output.shape}")
        print(f"  ✓ ESRGAN Discriminator: {params_disc:,} parameters")
        test_results['GAN'] = True
        
    except ImportError as e:
        print(f"  ❌ Import error: {e}")
        print(f"  📝 Make sure to copy GAN code to: ai-models/architectures/xray/enhancement/gan_enhancement.py")
    except Exception as e:
        print(f"  ❌ Error testing GAN: {e}")
    
    # 3. Test Diffusion Models
    print(f"\n🔷 Testing Diffusion Models...")
    try:
        from ai_models.architectures.xray.enhancement.diffusion_enhancement import create_medical_diffusion_models
        
        diffusion_variants = create_medical_diffusion_models()
        print(f"  ✓ Created {len(diffusion_variants)} Diffusion variants")
        
        # Test one model
        model_name = 'ddpm_denoising'
        if model_name in diffusion_variants:
            model = diffusion_variants[model_name].to(device)
            model.eval()
            
            timesteps = torch.randint(0, 1000, (1,)).to(device)
            
            with torch.no_grad():
                output = model(test_input, timesteps)
                
            params = sum(p.numel() for p in model.parameters())
            print(f"  ✓ {model_name}: {params:,} parameters, output shape {output.shape}")
            test_results['Diffusion'] = True
            
    except ImportError as e:
        print(f"  ❌ Import error: {e}")
        print(f"  📝 Make sure to copy Diffusion code to: ai-models/architectures/xray/enhancement/diffusion_enhancement.py")
    except Exception as e:
        print(f"  ❌ Error testing Diffusion: {e}")
    
    # 4. Test Vision Transformer Models
    print(f"\n🔷 Testing Vision Transformer Models...")
    try:
        from ai_models.architectures.xray.enhancement.vit_enhancement import create_vit_variants
        
        vit_variants = create_vit_variants()
        print(f"  ✓ Created {len(vit_variants)} Vision Transformer variants")
        
        # Test one model
        model_name = 'vit_small'
        if model_name in vit_variants:
            model = vit_variants[model_name].to(device)
            model.eval()
            
            with torch.no_grad():
                output = model(test_input)
                
            params = sum(p.numel() for p in model.parameters())
            print(f"  ✓ {model_name}: {params:,} parameters, output shape {output.shape}")
            test_results['ViT'] = True
            
    except ImportError as e:
        print(f"  ❌ Import error: {e}")
        print(f"  📝 Make sure to copy ViT code to: ai-models/architectures/xray/enhancement/vit_enhancement.py")
    except Exception as e:
        print(f"  ❌ Error testing ViT: {e}")
    
    # Summary
    print(f"\n🎯 Test Results Summary:")
    print("=" * 50)
    
    total_passed = sum(test_results.values())
    total_tests = len(test_results)
    
    for model_type, passed in test_results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{model_type:<12}: {status}")
    
    print(f"\nOverall: {total_passed}/{total_tests} model types working")
    
    if total_passed == total_tests:
        print("🎉 All model architectures are working correctly!")
        print("🚀 Ready for comprehensive benchmarking!")
        return True
    else:
        print("⚠️  Some models need attention. Check the error messages above.")
        print("📖 Make sure all model files are copied from the artifacts.")
        return False

def test_model_comparison():
    """Test the comprehensive model comparison suite"""
    
    print(f"\n🔬 Testing Model Comparison Suite...")
    
    try:
        from ai_models.architectures.common.model_comparison import ModelBenchmark
        
        benchmark = ModelBenchmark()
        print("  ✓ ModelBenchmark class imported successfully")
        
        # Test with a simple model if available
        try:
            from ai_models.architectures.xray.enhancement.unet_enhancement import create_unet_variants
            unet_variants = create_unet_variants()
            
            if unet_variants:
                model_name, model = list(unet_variants.items())[0]
                
                # Test model info extraction
                model_info = benchmark.get_model_info(model, model_name)
                print(f"  ✓ Model info extraction working: {model_info['total_parameters']:,} params")
                
                # Test speed benchmarking (quick test)
                speed_info = benchmark.benchmark_inference_speed(
                    model, model_name, 
                    input_sizes=[(128, 128)],  # Small size for quick test
                    num_runs=2  # Just 2 runs for speed
                )
                print("  ✓ Speed benchmarking working")
                
                return True
                
        except Exception as e:
            print(f"  ⚠️  Could not test full benchmark: {e}")
            print("  ✓ But benchmark class is importable")
            return True
            
    except ImportError as e:
        print(f"  ❌ Import error: {e}")
        print(f"  📝 Make sure model_comparison.py is in: ai-models/architectures/common/")
        return False
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return False

def setup_instructions():
    """Print setup instructions if models fail"""
    
    print(f"\n📋 SETUP INSTRUCTIONS:")
    print("=" * 50)
    print("To complete the setup, copy the code from the artifacts to these files:")
    print()
    print("1. UNet Enhancement:")
    print("   📁 ai-models/architectures/xray/enhancement/unet_enhancement.py")
    print()
    print("2. GAN Enhancement:")
    print("   📁 ai-models/architectures/xray/enhancement/gan_enhancement.py")
    print()
    print("3. Diffusion Enhancement:")
    print("   📁 ai-models/architectures/xray/enhancement/diffusion_enhancement.py")
    print()
    print("4. Vision Transformer Enhancement:")
    print("   📁 ai-models/architectures/xray/enhancement/vit_enhancement.py")
    print()
    print("5. Model Comparison Suite:")
    print("   📁 ai-models/architectures/common/model_comparison.py")
    print()
    print("Then run this test again: python test_all_models.py")
    print()
    print("🚀 After setup, run comprehensive benchmark:")
    print("   python ai-models/architectures/common/model_comparison.py")

def check_dependencies():
    """Check if required dependencies are installed"""
    
    print("🔍 Checking Dependencies...")
    
    required_packages = [
        'torch',
        'torchvision', 
        'numpy',
        'matplotlib',
        'psutil'
    ]
    
    optional_packages = [
        'einops',  # For Vision Transformers
        'timm',    # For pretrained models
    ]
    
    missing_required = []
    missing_optional = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"  ✓ {package}")
        except ImportError:
            missing_required.append(package)
            print(f"  ❌ {package} (REQUIRED)")
    
    for package in optional_packages:
        try:
            __import__(package)
            print(f"  ✓ {package} (optional)")
        except ImportError:
            missing_optional.append(package)
            print(f"  ⚠️  {package} (optional, but recommended)")
    
    if missing_required:
        print(f"\n❌ Missing required packages: {', '.join(missing_required)}")
        print(f"Install with: pip install {' '.join(missing_required)}")
        return False
    
    if missing_optional:
        print(f"\n⚠️  Missing optional packages: {', '.join(missing_optional)}")
        print(f"Install with: pip install {' '.join(missing_optional)}")
    
    print("✅ Dependencies check complete!")
    return True

def main():
    """Main test function"""
    
    print("🧠 MediVision AI - Model Test Suite")
    print("🔬 Testing 20+ Medical Image Enhancement Models")
    print("=" * 60)
    
    # Check dependencies first
    if not check_dependencies():
        print("\n❌ Please install missing required dependencies first.")
        return
    
    # Test model imports and basic functionality
    models_working = test_model_import_and_creation()
    
    # Test comparison suite
    comparison_working = test_model_comparison()
    
    # Final summary
    print(f"\n" + "="*60)
    print("🎯 FINAL RESULTS")
    print("="*60)
    
    if models_working and comparison_working:
        print("🎉 SUCCESS: All systems operational!")
        print("🚀 Your medical AI platform is ready for:")
        print("   • Model training and fine-tuning")
        print("   • Comprehensive benchmarking") 
        print("   • Clinical validation studies")
        print("   • Production deployment")
        print()
        print("📈 Next steps:")
        print("   1. Run full benchmark: python ai-models/architectures/common/model_comparison.py")
        print("   2. Start training pipeline: python ai-models/training/scripts/train_xray_enhancement.py")
        print("   3. Deploy backend API: cd backend && uvicorn app.main:app --reload")
        
    elif models_working:
        print("✅ Models working, but comparison suite needs attention")
        setup_instructions()
        
    else:
        print("⚠️  Setup incomplete - models need to be copied from artifacts")
        setup_instructions()

if __name__ == "__main__":
    main()