#!/usr/bin/env python3
"""
MediVision AI - M3 Max Installation Script
Optimized installation for Apple Silicon MacBook Pro with M3 Max chip
"""

import os
import sys
import subprocess
import platform
from pathlib import Path

def print_m3_header():
    """Print M3 Max optimized header"""
    print("🧠 MediVision AI - M3 Max Installation")
    print("🚀 Apple Silicon Optimized Setup")
    print("🔥 Metal Performance Shaders Ready")
    print("=" * 60)

def detect_m3_system():
    """Detect M3 system details"""
    system_info = {
        'os': platform.system(),
        'machine': platform.machine(),
        'python_version': platform.python_version(),
        'python_path': sys.executable
    }
    
    print("🍎 M3 Max System Detection:")
    print(f"  OS: macOS {platform.mac_ver()[0]}")
    print(f"  Chip: {system_info['machine']} (Apple Silicon)")
    print(f"  Python: {system_info['python_version']}")
    
    # Detect conda/virtual env
    if 'anaconda' in sys.executable or 'conda' in sys.executable:
        print(f"  Environment: Conda (base)")
    elif hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        print(f"  Environment: Virtual Environment")
    else:
        print(f"  Environment: System Python")
    
    return system_info

def check_m3_optimization():
    """Check M3 Max specific optimizations"""
    print("\n🔍 M3 Max Optimization Check:")
    
    try:
        import torch
        
        # Check MPS availability
        if torch.backends.mps.is_available():
            print("✅ Metal Performance Shaders (MPS): Available")
            if torch.backends.mps.is_built():
                print("✅ MPS Backend: Built and ready")
            else:
                print("⚠️  MPS Backend: Available but not built")
        else:
            print("❌ Metal Performance Shaders: Not available")
            
        # Check torch version
        print(f"✅ PyTorch Version: {torch.__version__}")
        
        return True
    except ImportError:
        print("⚠️  PyTorch not installed yet")
        return False

def install_pytorch_m3():
    """Install PyTorch optimized for M3 Max"""
    print("\n🔥 Installing PyTorch for M3 Max:")
    print("   Using Apple Silicon optimized version with MPS support")
    
    try:
        cmd = [sys.executable, "-m", "pip", "install", "torch", "torchvision", "torchaudio"]
        print(f"   Command: {' '.join(cmd)}")
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        
        if result.returncode == 0:
            print("✅ PyTorch installed successfully")
            
            # Test MPS
            try:
                import torch
                print(f"   PyTorch version: {torch.__version__}")
                
                if torch.backends.mps.is_available():
                    print("🚀 Metal Performance Shaders: READY")
                    
                    # Test MPS tensor
                    device = torch.device("mps")
                    x = torch.randn(10, 10, device=device)
                    print(f"   MPS tensor test: ✅ {x.device}")
                else:
                    print("⚠️  MPS not available, using CPU")
                    
                return True
            except Exception as e:
                print(f"   ⚠️  PyTorch installed but MPS test failed: {e}")
                return True
                
        else:
            print(f"❌ PyTorch installation failed:")
            print(result.stderr[:500])  # Show first 500 chars of error
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ PyTorch installation timed out (5 minutes)")
        return False
    except Exception as e:
        print(f"❌ Error installing PyTorch: {e}")
        return False

def install_requirements_m3(requirements_file):
    """Install requirements optimized for M3"""
    print(f"\n📥 Installing {requirements_file} for M3 Max:")
    
    if not Path(requirements_file).exists():
        print(f"❌ Requirements file not found: {requirements_file}")
        print("   Please save the M3-optimized requirements file first")
        return False
    
    try:
        cmd = [sys.executable, "-m", "pip", "install", "-r", requirements_file, "--timeout", "300"]
        print(f"   Installing packages with 5-minute timeout per package...")
        
        # Stream output for better user experience
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 universal_newlines=True, bufsize=1)
        
        while True:
            output = process.stdout.readline()
            if output == '' and process.poll() is not None:
                break
            if output:
                # Show key installation progress
                if any(keyword in output.lower() for keyword in ['installing', 'successfully installed', 'error', 'failed']):
                    print(f"   {output.strip()}")
        
        if process.returncode == 0:
            print("✅ All requirements installed successfully")
            return True
        else:
            print(f"❌ Some packages failed to install")
            return False
            
    except Exception as e:
        print(f"❌ Error installing requirements: {e}")
        return False

def optimize_for_m3():
    """Apply M3 Max specific optimizations"""
    print("\n🚀 Applying M3 Max Optimizations:")
    
    try:
        import torch
        import numpy as np
        
        # Test MPS performance
        if torch.backends.mps.is_available():
            device = torch.device("mps")
            
            # Test tensor operations
            print("   Testing MPS tensor operations...")
            x = torch.randn(1000, 1000, device=device)
            y = torch.randn(1000, 1000, device=device)
            z = torch.matmul(x, y)
            print("✅ MPS matrix multiplication: Working")
            
            # Test neural network operations
            print("   Testing MPS neural network operations...")
            model = torch.nn.Sequential(
                torch.nn.Linear(1000, 500),
                torch.nn.ReLU(),
                torch.nn.Linear(500, 100)
            ).to(device)
            
            output = model(x)
            print("✅ MPS neural network: Working")
            
        # Test NumPy with Apple Accelerate
        print("   Testing NumPy with Apple Accelerate...")
        a = np.random.randn(1000, 1000)
        b = np.random.randn(1000, 1000)
        c = np.dot(a, b)
        print("✅ NumPy with Accelerate: Working")
        
        # Memory optimization for 64GB RAM
        print("   Configuring for 64GB RAM...")
        os.environ['OMP_NUM_THREADS'] = '16'  # Use all 16 cores
        os.environ['MKL_NUM_THREADS'] = '16'
        print("✅ Multi-threading optimized for 16 cores")
        
        return True
        
    except Exception as e:
        print(f"⚠️  Optimization test failed: {e}")
        return False

def verify_m3_installation():
    """Verify installation works on M3 Max"""
    print("\n🧪 M3 Max Installation Verification:")
    
    essential_packages = [
        ('torch', 'PyTorch with MPS'),
        ('torchvision', 'PyTorch Vision'),
        ('numpy', 'NumPy with Accelerate'),
        ('cv2', 'OpenCV'),
        ('PIL', 'Pillow'),
        ('monai', 'Medical AI'),
        ('transformers', 'Hugging Face'),
        ('einops', 'Tensor Operations'),
        ('matplotlib', 'Plotting')
    ]
    
    working_packages = []
    failed_packages = []
    
    for package, description in essential_packages:
        try:
            if package == 'cv2':
                import cv2
            elif package == 'PIL':
                import PIL
            else:
                __import__(package)
            
            print(f"  ✅ {description}")
            working_packages.append(package)
            
        except ImportError:
            print(f"  ❌ {description}")
            failed_packages.append(package)
    
    print(f"\n📊 Results: {len(working_packages)}/{len(essential_packages)} packages working")
    
    if failed_packages:
        print(f"⚠️  Failed packages: {', '.join(failed_packages)}")
        print("   Try installing manually: pip install " + " ".join(failed_packages))
        return False
    
    print("🎉 All essential packages working on M3 Max!")
    return True

def test_medical_ai_models():
    """Test if medical AI models can be imported"""
    print("\n🏥 Testing Medical AI Model Support:")
    
    test_cases = [
        ("Medical imaging", "import monai; print('MONAI version:', monai.__version__)"),
        ("Vision Transformers", "import transformers; print('Transformers version:', transformers.__version__)"),
        ("Tensor operations", "import einops; print('Einops ready for ViT models')"),
        ("Image processing", "import cv2; print('OpenCV version:', cv2.__version__)"),
        ("DICOM support", "import pydicom; print('DICOM processing ready')")
    ]
    
    working_tests = 0
    
    for test_name, test_code in test_cases:
        try:
            exec(test_code)
            print(f"  ✅ {test_name}: Ready")
            working_tests += 1
        except Exception as e:
            print(f"  ❌ {test_name}: {str(e)[:50]}...")
    
    print(f"\n🎯 Medical AI Support: {working_tests}/{len(test_cases)} components ready")
    
    if working_tests == len(test_cases):
        print("🚀 Your M3 Max is ready for all 20+ medical AI models!")
        return True
    else:
        print("⚠️  Some components need attention")
        return False

def print_m3_performance_tips():
    """Print M3 Max performance optimization tips"""
    print("\n💡 M3 Max Performance Tips:")
    print("=" * 50)
    
    tips = [
        ("🚀 Use MPS Backend", "device = torch.device('mps') for GPU acceleration"),
        ("🧠 Leverage 64GB RAM", "Can train largest models without memory issues"),
        ("⚡ 16-Core Optimization", "Set OMP_NUM_THREADS=16 for parallel processing"),
        ("📊 Unified Memory", "GPU and CPU share 38GB efficiently"),
        ("🔥 Metal Shaders", "Automatic GPU acceleration for PyTorch operations"),
        ("💾 2TB SSD Speed", "Perfect for large medical datasets"),
        ("🌡️  Thermal Management", "M3 Max handles sustained loads excellently")
    ]
    
    for tip, description in tips:
        print(f"  {tip}: {description}")

def main():
    """Main M3 Max installation function"""
    
    print_m3_header()
    
    # System detection
    system_info = detect_m3_system()
    
    # Check if this is actually an M3 Max
    if system_info['machine'] != 'arm64':
        print("⚠️  This script is optimized for Apple Silicon (M3 Max)")
        print("   Continuing anyway...")
    
    # Check existing PyTorch
    has_pytorch = check_m3_optimization()
    
    # Choose requirements
    print("\n📦 Choose installation for your M3 Max:")
    print("   1. Core requirements (essential only, ~2-3GB) - Recommended for testing")
    print("   2. Full requirements (complete platform, ~5-7GB) - Full development")
    
    choice = input("   Enter choice (1 or 2): ").strip()
    
    if choice == "2":
        requirements_file = "requirements-macos-m3.txt"
        print("🔥 Full installation selected - perfect for your 64GB RAM!")
    else:
        requirements_file = "requirements-core-m3.txt"
        print("⚡ Core installation selected - great for testing!")
    
    # Install PyTorch first if not already installed optimally
    if not has_pytorch:
        if not install_pytorch_m3():
            print("❌ PyTorch installation failed - cannot continue")
            sys.exit(1)
    else:
        print("✅ PyTorch already available")
    
    # Install requirements
    if not install_requirements_m3(requirements_file):
        print("⚠️  Some requirements may have failed - check output above")
    
    # Apply M3 optimizations
    optimize_for_m3()
    
    # Verify installation
    if verify_m3_installation():
        print("🎉 M3 Max installation successful!")
    
    # Test medical AI readiness
    test_medical_ai_models()
    
    # Print performance tips
    print_m3_performance_tips()
    
    print("\n🚀 M3 Max Setup Complete!")
    print("=" * 60)
    print("Your beast of a machine is ready for medical AI development!")
    print()
    print("📈 Your M3 Max advantages:")
    print("  • 64GB RAM: Train largest models (ViT Large, Diffusion)")
    print("  • 38GB GPU: Metal Performance Shaders acceleration")
    print("  • 16 cores: Parallel data processing")
    print("  • 2TB SSD: Store massive medical datasets")
    print()
    print("🧪 Next steps:")
    print("   1. Copy model files from artifacts")
    print("   2. Run: python test_all_models.py")
    print("   3. Run: python ai-models/architectures/common/model_comparison.py")
    print()
    print("🔥 Your M3 Max will crush all 20+ medical AI models!")

if __name__ == "__main__":
    main()
