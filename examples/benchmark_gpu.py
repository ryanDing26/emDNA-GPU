import torch
import logging
from emdna_gpu.core import DNAStructure
from emdna_gpu.minimizer import EnergyMinimizer

logger = logging.getLogger(__name__)

def benchmark_gpu_performance():
    """Benchmark GPU vs CPU performance"""
    import time
    
    logger.info("=== GPU Performance Benchmark ===")
    
    sizes = [100, 500, 1000]
    
    for n_bp in sizes:
        print(f"\nDNA size: {n_bp} bp")
        
        # GPU timing
        if torch.cuda.is_available():
            dna_gpu = DNAStructure(n_bp=n_bp, device=torch.device("cuda"))
            minimizer_gpu = EnergyMinimizer(dna_gpu)
            
            start = time.time()
            results_gpu = minimizer_gpu.minimize_torch(method="adam")
            gpu_time = time.time() - start
            
            print(f"GPU time: {gpu_time:.3f} seconds")
        
        # CPU timing
        dna_cpu = DNAStructure(n_bp=n_bp, device=torch.device("cpu"))
        minimizer_cpu = EnergyMinimizer(dna_cpu)
        
        start = time.time()
        results_cpu = minimizer_cpu.minimize_torch(method="adam")
        cpu_time = time.time() - start
        
        print(f"CPU time: {cpu_time:.3f} seconds")
        
        if torch.cuda.is_available():
            print(f"Speedup: {cpu_time/gpu_time:.2f}x")

def main():
    benchmark_gpu_performance()

if __name__ == "__main__":
    main()