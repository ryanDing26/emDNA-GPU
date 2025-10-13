def run_full_benchmark(force_constants_file=None, step_parameters_file=None):
    """Run comprehensive benchmark with file parsing and all optimizers."""
    
    # Test configuration
    sequences = [
        "AAAACCCGGGTTT",  # 13 bp
        "ATCGATCGATCG",   # 12 bp  
        "GCGCGCGCGCGC",   # 12 bp
    ]
    
    print("\n" + "="*80)
    print("COMPREHENSIVE TETRAMER DNA OPTIMIZATION")
    print("="*80)
    
    # Initialize model (will parse files if provided)
    model = TetramerDNAModel(
        force_constants_file=force_constants_file,
        step_parameters_file=step_parameters_file,
        use_gpu=torch.cuda.is_available()
    )
    
    # Test each sequence
    for sequence in sequences:
        print(f"\n{'='*60}")
        print(f"Sequence: {sequence}")
        print(f"Length: {len(sequence)} bp, {len(sequence)-1} steps, {6*(len(sequence)-1)} DOF")
        print(f"{'='*60}")
        
        # Test different boundary conditions
        test_cases = [
            ("FREE", BoundaryCondition.FREE, DNAConstraints()),
            ("PULLING", BoundaryCondition.PULLING, DNAConstraints(
                force=np.array([0.0, 0.0, 10.0]),  # 10 pN stretching
                torque=np.array([0.0, 0.0, 1.0]),   # 1 pN·nm twisting
            )),
        ]
        
        for test_name, boundary, constraints in test_cases:
            print(f"\n{test_name} Boundary Condition:")
            print("-" * 40)
            
            # Test all optimizers
            optimizers = [
                ("L-BFGS (PyTorch/GPU)", model.optimize_lbfgs_torch),
                ("CG (PyTorch/GPU)", model.optimize_cg_torch),
                ("CG (SciPy/Hybrid)", model.optimize_cg_scipy),
            ]
            
            for opt_name, opt_func in optimizers:
                try:
                    print(f"\n{opt_name}:")
                    w_opt, energy, elapsed_time, iterations = opt_func(
                        sequence, boundary, constraints, max_iter=500
                    )
                    
                    # Calculate statistics
                    avg_twist = np.rad2deg(np.mean(w_opt[2::6]))
                    avg_rise = np.mean(w_opt[5::6])
                    total_extension = np.sum(w_opt[5::6])
                    
                    print(f"  Energy: {energy:.6f}")
                    print(f"  Time: {elapsed_time:.3f}s")
                    print(f"  Iterations: {iterations}")
                    print(f"  Avg twist: {avg_twist:.1f}°, rise: {avg_rise:.2f}Å")
                    print(f"  Total extension: {total_extension:.1f}Å")
                    
                except Exception as e:
                    print(f"  Error: {e}")

def example_usage():
    """Example of how to use the model with custom parameters."""
    
    print("\n" + "="*80)
    print("EXAMPLE USAGE")
    print("="*80)
    
    # Example 1: Load from files
    print("\n1. Loading parameters from Cohen2017 files:")
    print("-" * 40)
    
    # Assuming you have the files saved locally
    model = TetramerDNAModel(
        force_constants_file="force.txt",
        step_parameters_file="step.txt",
        use_gpu=True
    )
    
    # Example 2: Use specific boundary conditions
    print("\n2. Different boundary conditions:")
    print("-" * 40)
    
    model = TetramerDNAModel(use_gpu=torch.cuda.is_available())
    sequence = "ACTGATCGTACATCTAGTCAGTCATGCACTATCCATAGGATAGATAGATACGATCAGACTCGACGTATCGATCGATCGATCGATCGTCGATCGTCGATCGAGATCGATCGACTAGCTAGCTACTAGCAG"
    
    # Free relaxation
    print("\nFree DNA:")
    constraints = DNAConstraints()
    w_opt, energy, time_elapsed, iters = model.optimize_cg_torch(
        sequence, BoundaryCondition.FREE, constraints, max_iter=200
    )
    print(f"Energy: {energy:.4f}, Time: {time_elapsed:.2f}s")
    
    # DNA stretching
    print("\nStretched DNA (50 pN):")
    constraints = DNAConstraints(force=np.array([0, 0, 50]))
    w_opt, energy, time_elapsed, iters = model.optimize_cg_torch(
        sequence, BoundaryCondition.PULLING, constraints, max_iter=200
    )
    total_extension = np.sum(w_opt[5::6])
    print(f"Energy: {energy:.4f}, Extension: {total_extension:.1f}Å")
    
    # Frozen steps (protein binding)
    print("\nProtein-bound DNA (frozen steps 3-5):")
    constraints = DNAConstraints(frozen_steps=[3, 4, 5])
    w_opt, energy, time_elapsed, iters = model.optimize_cg_torch(
        sequence, BoundaryCondition.FREE, constraints, max_iter=200
    )
    print(f"Energy: {energy:.4f}")

if __name__ == "__main__":
    # Suppress warnings
    warnings.filterwarnings('ignore')
    # Show example usage
    example_usage()
    
    # If you have the Cohen2017 files, provide paths here:
    force_file = "force.txt"
    step_file = "step.txt"
    run_full_benchmark(force_file, step_file)
    
    # Otherwise run with default parameters:
    # run_full_benchmark()