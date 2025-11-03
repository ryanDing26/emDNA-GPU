"""
MINIMAL EXAMPLE 2: Protein Binding Test
========================================
Complete self-contained test with generated data
Run: python test_protein_binding.py
"""

import numpy as np
import torch
from pathlib import Path

from emdna.config import device, dtype
from emdna.dna_model import TetramerDNAModel
from emdna.protein_binding.config import ProteinBindingConfig, CollectionType
from emdna.protein_binding.protein_binding import create_protein_binding_minimizer


def generate_test_data():
    """Generate all test data files"""
    
    print("Generating test data files...")
    
    # Create test directory
    test_dir = Path("./protein_binding_test")
    test_dir.mkdir(exist_ok=True)
    
    # 1. Base DNA parameters (30 bp = 29 steps, B-DNA)
    n_steps = 29
    base_params = np.zeros((n_steps, 6))
    base_params[:, 2] = np.deg2rad(34.3)  # Twist
    base_params[:, 5] = 3.4               # Rise (Angstroms)
    
    base_file = test_dir / "base_dna.txt"
    np.savetxt(base_file, base_params, 
               header="tilt roll twist shift slide rise (tilt/roll/twist in radians)",
               fmt="%.6f")
    print(f"  ✓ Created {base_file}")
    
    # 2. Protein-bound DNA parameters (10 bp = 9 steps)
    protein_steps = 9
    protein_params = np.zeros((protein_steps, 6))
    protein_params[:, 0] = np.deg2rad(2.0)   # Tilt
    protein_params[:, 1] = np.deg2rad(5.0)   # Roll (bending toward protein)
    protein_params[:, 2] = np.deg2rad(38.0)  # Twist (overwound)
    protein_params[:, 4] = 0.2               # Slide
    protein_params[:, 5] = 3.2               # Rise (compressed)
    
    protein_file = test_dir / "protein_bound.txt"
    np.savetxt(protein_file, protein_params,
               header="tilt roll twist shift slide rise",
               fmt="%.6f")
    print(f"  ✓ Created {protein_file}")
    
    # 3. Configuration file
    config_file = test_dir / "config.txt"
    with open(config_file, 'w') as f:
        f.write("""# Protein Binding Test Configuration
# ====================================

# Boundary condition type
collection_type = EEDR

# DNA sequence (30 bp)
base_sequence = ACGTACGTACGTACGTACGTACGTACGTAC

# Parameter files
base_params_file = protein_binding_test/base_dna.txt
protein_params_file = protein_binding_test/protein_bound.txt

# Optional: Force constants and step parameters
# force_constants_file = protein_binding_test/force.txt
# step_parameters_file = protein_binding_test/step.txt

# Binding information
protein_binding_sites = {10}

# Ramping
binding_ramp_sampling = 20

# Output
output_dir = protein_binding_test/output
save_intermediate = true
""")
    print(f"  ✓ Created {config_file}")
    
    return test_dir, base_file, protein_file, config_file


def test_minimal_protein_binding():
    """Test 1: Minimal protein binding with direct setup"""
    
    print("\n" + "="*60)
    print("TEST 1: Minimal Protein Binding (Direct Setup)")
    print("="*60)
    
    # Generate data
    test_dir, base_file, protein_file, _ = generate_test_data()
    
    # Load parameters
    print("\n1. Loading DNA parameters...")
    base_params = np.loadtxt(base_file)
    protein_params = np.loadtxt(protein_file)
    print(f"   Base DNA:    {base_params.shape[0]} steps")
    print(f"   Protein DNA: {protein_params.shape[0]} steps")
    
    # Create model
    print("\n2. Creating DNA model...")
    model = TetramerDNAModel("force.txt", "step.txt", True)
    
    # Configure
    print("\n3. Setting up protein binding...")
    sequence = "ACGTACGTACGTACGTACGTACGTACGTAC"  # 30 bp
    config = ProteinBindingConfig(
        collection_type=CollectionType.CLAMPED,
        base_sequence=sequence,
        base_params=base_params,
        protein_params=protein_params,
        protein_binding_sites=[10],  # Bind at position 10
        ramp_sampling=10,             # Just 10 steps for quick test
        output_dir=test_dir / "output_test1",
        save_intermediate=True
    )
    
    print(f"   Sequence: {len(sequence)} bp")
    print(f"   Binding site: position {config.protein_binding_sites[0]}")
    print(f"   Ramp steps: {config.ramp_sampling}")
    
    # Run
    print("\n4. Running protein binding ramp minimization...")
    minimizer = create_protein_binding_minimizer(config, model)
    success = minimizer.binding_ramp_minimization()
    
    # Results
    print("\n" + "="*60)
    print("RESULTS:")
    print("="*60)
    
    if success:
        print("Status: SUCCESS ✓")
        print(f"\nEnergy evolution:")
        print(f"  Initial: {minimizer.energies[0]:.6f}")
        print(f"  Final:   {minimizer.energies[-1]:.6f}")
        print(f"  Change:  {minimizer.energies[-1] - minimizer.energies[0]:+.6f}")
        print(f"\nNote: Each ramp step optimizes to MINIMUM energy for that ramp level.")
        print(f"      Overall trend depends on how constrained the protein-bound state is.")
        
        print(f"\nOptimization stats:")
        print(f"  Avg gradient norm: {np.mean(minimizer.grad_norms):.6e}")
        print(f"  Avg iterations:    {np.mean(minimizer.iterations):.1f}")
        
        # Check output files
        output_dir = config.output_dir
        files_created = list(output_dir.glob("*"))
        print(f"\nOutput files ({len(files_created)}):")
        for f in files_created:
            size_kb = f.stat().st_size / 1024
            print(f"  - {f.name} ({size_kb:.1f} KB)")
        
        return True
    else:
        print("Status: FAILED ✗")
        return False


def test_multi_protein_binding():
    """Test 2: Multiple protein binding sites"""
    
    print("\n\n" + "="*60)
    print("TEST 2: Multi-Protein Binding")
    print("="*60)
    
    test_dir = Path("./protein_binding_test")
    
    # Load parameters
    base_params = np.loadtxt(test_dir / "base_dna.txt")
    protein_params = np.loadtxt(test_dir / "protein_bound.txt")
    
    # Longer sequence to fit two proteins
    sequence = "ACGTACGT" * 8  # 64 bp
    base_params_long = np.tile(base_params[0], (63, 1))  # 63 steps
    
    print("\n1. Setting up two proteins...")
    model = TetramerDNAModel("force.txt", "step.txt", True)
    
    config = ProteinBindingConfig(
        collection_type=CollectionType.CLAMPED,
        base_sequence=sequence,
        base_params=base_params_long,
        protein_params=protein_params,
        protein_binding_sites=[10, 40],  # Two binding sites
        ramp_sampling=15,
        output_dir=test_dir / "output_test2"
    )
    
    print(f"   Sequence: {len(sequence)} bp")
    print(f"   Binding sites: {config.protein_binding_sites}")
    
    # Run
    print("\n2. Running optimization...")
    minimizer = create_protein_binding_minimizer(config, model)
    success = minimizer.binding_ramp_minimization()
    
    print("\n" + "="*60)
    print("RESULTS:")
    print("="*60)
    
    if success:
        print("Status: SUCCESS ✓")
        print(f"Final energy: {minimizer.energies[-1]:.6f}")
        return True
    else:
        print("Status: FAILED ✗")
        return False


def test_pulling_force():
    """Test 3: Protein binding under pulling force"""
    
    print("\n\n" + "="*60)
    print("TEST 3: Pulling Force")
    print("="*60)
    
    test_dir = Path("./protein_binding_test")
    
    # Load parameters
    base_params = np.loadtxt(test_dir / "base_dna.txt")
    protein_params = np.loadtxt(test_dir / "protein_bound.txt")
    
    sequence = "ACGTACGTACGTACGTACGTACGTACGTAC"
    
    print("\n1. Setting up pulling force simulation...")
    model = TetramerDNAModel("force.txt", "step.txt", True)
    
    pulling_force = np.array([0.0, 0.0, 8.0])  # 8 pN in z-direction
    
    config = ProteinBindingConfig(
        collection_type=CollectionType.PULLING,
        base_sequence=sequence,
        base_params=base_params,
        protein_params=protein_params,
        protein_binding_sites=[10],
        pulling_force=pulling_force,
        ramp_sampling=12,
        output_dir=test_dir / "output_test3"
    )
    
    print(f"   Pulling force: {pulling_force} pN")
    
    # Run
    print("\n2. Running optimization...")
    minimizer = create_protein_binding_minimizer(config, model)
    success = minimizer.binding_ramp_minimization()
    
    print("\n" + "="*60)
    print("RESULTS:")
    print("="*60)
    
    if success:
        print("Status: SUCCESS ✓")
        print(f"Final energy: {minimizer.energies[-1]:.6f}")
        return True
    else:
        print("Status: FAILED ✗")
        return False


def test_from_config_file():
    """Test 4: Load from configuration file with force/step parameter files"""
    
    print("\n\n" + "="*60)
    print("TEST 4: Load from Config File (with force/step files)")
    print("="*60)
    
    test_dir = Path("./protein_binding_test")
    config_file = test_dir / "config.txt"
    
    print(f"\n1. Loading configuration from {config_file}...")
    
    from protein_binding import load_config_from_file
    
    try:
        config = load_config_from_file(str(config_file))
        print(f"   ✓ Loaded configuration")
        print(f"   Collection type: {config.collection_type.name}")
        print(f"   Sequence length: {len(config.base_sequence)} bp")
        print(f"   Binding sites: {config.protein_binding_sites}")
        print(f"   Ramp sampling: {config.ramp_sampling}")
        
        # Create model with force/step files if specified in config
        print("\n2. Creating DNA model...")
        force_file = test_dir / "force.txt" if (test_dir / "force.txt").exists() else None
        step_file = test_dir / "step.txt" if (test_dir / "step.txt").exists() else None
        
        if force_file and step_file:
            print(f"   Using force constants: {force_file.name}")
            print(f"   Using step parameters: {step_file.name}")
            model = TetramerDNAModel("force.txt", "step.txt", True)
        else:
            print("   Using default parameters")
            model = TetramerDNAModel("force.txt", "step.txt", True)
        
        # Run
        print("\n3. Running optimization...")
        minimizer = create_protein_binding_minimizer(config, model)
        success = minimizer.binding_ramp_minimization()
        
        print("\n" + "="*60)
        print("RESULTS:")
        print("="*60)
        
        if success:
            print("Status: SUCCESS ✓")
            return True
        else:
            print("Status: FAILED ✗")
            return False
            
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_analyze_results():
    """Test 5: Analyze saved results"""
    
    print("\n\n" + "="*60)
    print("TEST 5: Analyze Results")
    print("="*60)
    
    test_dir = Path("./protein_binding_test/output_test1")
    
    if not test_dir.exists():
        print(f"\n✗ Output directory not found: {test_dir}")
        print("  Run test 1 first!")
        return False
    
    print("\n1. Loading results...")
    
    # Statistics
    stats_file = test_dir / "protein_binding_stats.txt"
    if stats_file.exists():
        stats = np.loadtxt(stats_file, skiprows=1)
        energies = stats[:, 0]
        grad_norms = stats[:, 1]
        
        print(f"\n   Energy statistics:")
        print(f"   - Initial: {energies[0]:.6f}")
        print(f"   - Final:   {energies[-1]:.6f}")
        print(f"   - Min:     {energies.min():.6f}")
        print(f"   - Max:     {energies.max():.6f}")
        
        print(f"\n   Gradient statistics:")
        print(f"   - Mean:    {grad_norms.mean():.6e}")
        print(f"   - Final:   {grad_norms[-1]:.6e}")
    
    # Trajectory
    traj_file = test_dir / "protein_binding_trajectory.npy"
    if traj_file.exists():
        traj = np.load(traj_file)
        print(f"\n   Trajectory shape: {traj.shape}")
        print(f"   ({traj.shape[0]} ramp steps, {traj.shape[1]} bp steps, {traj.shape[2]} params)")
        
        # Analyze twist evolution
        twist = traj[:, :, 2]  # All twists over time
        print(f"\n   Twist evolution:")
        print(f"   - Initial mean: {np.rad2deg(twist[0].mean()):.2f}°")
        print(f"   - Final mean:   {np.rad2deg(twist[-1].mean()):.2f}°")
        print(f"   - Change:       {np.rad2deg(twist[-1].mean() - twist[0].mean()):+.2f}°")
    
    # Final configuration
    final_file = test_dir / "protein_binding_final.npy"
    if final_file.exists():
        final = np.load(final_file)
        print(f"\n   Final configuration: {final.shape}")
        
        # Check binding site (should be modified)
        binding_site = 10
        binding_params = final[binding_site:binding_site+9]  # 9 protein steps
        
        print(f"\n   Binding site (steps {binding_site}-{binding_site+8}):")
        print(f"   - Mean twist: {np.rad2deg(binding_params[:, 2].mean()):.2f}°")
        print(f"   - Mean rise:  {binding_params[:, 5].mean():.2f} Å")
    
    print("\n✓ Analysis complete")
    return True


if __name__ == "__main__":
    """Run all protein binding tests"""
    
    print("\n" + "="*70)
    print(" PROTEIN BINDING RAMP MINIMIZATION TESTS")
    print("="*70)
    
    tests = [
        ("Minimal Protein Binding", test_minimal_protein_binding),
        ("Multi-Protein Binding", test_multi_protein_binding),
        ("Pulling Force", test_pulling_force),
        ("Config File", test_from_config_file),
        ("Analyze Results", test_analyze_results),
    ]
    
    results = {}
    
    for name, test_func in tests:
        try:
            passed = test_func()
            results[name] = "PASS" if passed else "FAIL"
        except Exception as e:
            print(f"\n✗ EXCEPTION in {name}:")
            import traceback
            traceback.print_exc()
            results[name] = "ERROR"
    
    # Summary
    print("\n\n" + "="*70)
    print(" SUMMARY")
    print("="*70)
    for name, result in results.items():
        status = "✓" if result == "PASS" else "✗"
        print(f"{status} {name:30s} {result}")
    print("="*70 + "\n")