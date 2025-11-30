import importlib

libs = ["torch", "flask", "numpy", "pandas", "scipy","tensorflow"]

for lib in libs:
    try:
        module = importlib.import_module(lib)
        version = getattr(module, "__version__", "Unknown")
        print(f"{lib}: {version}")
    except ImportError:
        print(f"{lib}: Not installed")
# Version Should Match For Smooth running 
#python 3.11.4
# torch: 2.9.0
# tqdm: 4.66.4
# flask: 3.1.0
# numpy: 2.0.2
# pandas: 2.2.2
# scipy: 1.15.2
# tensorflow: 2.20.0