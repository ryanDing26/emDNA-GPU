"""
MINIMAL EXAMPLE 1: Basic DNA Optimization
==========================================
Self-contained test - no external files needed
Run: python test_basic_optimization.py
"""

import torch
import numpy as np
from pathlib import Path

# Assumes these are in same directory or on path
from emdna.config import device, dtype
from emdna.dna_model import TetramerDNAModel
from emdna.constraints import BoundaryCondition, ConstraintMethod, DNAConstraints


def test_basic_optimization():
    """Test 1: Simple DNA optimization with no constraints"""
    
    print("\n" + "="*60)
    print("TEST 1: Basic Free DNA Optimization")
    print("="*60)
    
    # Create model
    print("\n1. Creating DNA model...")
    model = TetramerDNAModel("force.txt", "step.txt", True)
    
    # Simple sequence
    sequence = "ACGTACGTACGT"  # 12 bp = 11 steps
    print(f"   Sequence: {sequence} ({len(sequence)} bp)")
    
    # Build system
    print("\n2. Building system matrices...")
    K, w0 = model.build_system_matrices(sequence)
    print(f"   Stiffness matrix: {K.shape}")
    print(f"   Equilibrium params: {w0.shape}")
    
    # Perturb slightly from equilibrium
    print("\n3. Creating perturbed initial guess...")
    w_init = w0.clone() + 0.1 * torch.randn_like(w0)
    
    # Optimize
    print("\n4. Optimizing with L-BFGS...")
    constraints = DNAConstraints()
    
    w_opt, energy, time, iters = model.optimize_lbfgs_torch(
        sequence=sequence,
        boundary=BoundaryCondition.FREE,
        constraints=constraints,
        max_iter=100
    )
    
    # Results
    print("\n" + "="*60)
    print("RESULTS:")
    print("="*60)
    print(f"Final energy:     {energy:.6f}")
    print(f"Optimization time: {time:.3f} seconds")
    print(f"Iterations:        {iters}")
    print(f"Parameter shape:   {w_opt.shape}")
    
    # Check convergence
    deviation = np.linalg.norm(w_opt - w0.cpu().numpy())
    print(f"\nDeviation from equilibrium: {deviation:.6e}")
    
    if deviation < 0.1:
        print("✓ PASS: Converged near equilibrium")
        return True
    else:
        print("✗ FAIL: Did not converge to equilibrium")
        return False


def test_frozen_steps():
    """Test 2: Optimization with frozen steps"""
    
    print("\n\n" + "="*60)
    print("TEST 2: Frozen Steps")
    print("="*60)
    
    # Create model
    print("\n1. Creating DNA model...")
    model = TetramerDNAModel("force.txt", "step.txt", True)
    
    sequence = "ACGTACGTACGTACGT"  # 16 bp = 15 steps
    print(f"   Sequence: {sequence}")
    
    # Freeze middle steps
    frozen_steps = [5, 6, 7]
    print(f"   Frozen steps: {frozen_steps}")
    
    # Build system
    K, w0 = model.build_system_matrices(sequence)
    
    # Create initial guess with deviation
    w_init = w0.clone() + 0.2 * torch.randn_like(w0)
    
    # Store original frozen values
    frozen_mask = torch.zeros(len(w0), dtype=torch.bool, device=device)
    for step_idx in frozen_steps:
        frozen_mask[step_idx*6:(step_idx+1)*6] = True
    
    original_frozen = w_init[frozen_mask].clone()
    
    # Optimize
    print("\n2. Optimizing with frozen steps...")
    constraints = DNAConstraints(frozen_steps=frozen_steps)
    
    w_opt, energy, time, iters = model.optimize_lbfgs_torch(
        sequence=sequence,
        boundary=BoundaryCondition.FREE,
        constraints=constraints,
        max_iter=100
    )
    
    # Check frozen parameters didn't move
    w_opt_tensor = torch.tensor(w_opt, device=device, dtype=dtype)
    final_frozen = w_opt_tensor[frozen_mask]
    drift = torch.norm(final_frozen - original_frozen).item()
    
    print("\n" + "="*60)
    print("RESULTS:")
    print("="*60)
    print(f"Final energy: {energy:.6f}")
    print(f"Iterations:   {iters}")
    print(f"Frozen parameter drift: {drift:.6e}")
    
    if drift < 1e-6:
        print("✓ PASS: Frozen parameters didn't move")
        return True
    else:
        print("✗ FAIL: Frozen parameters drifted!")
        print(f"  Expected drift < 1e-6, got {drift:.6e}")
        return False


def test_boundary_conditions():
    """Test 3: Different boundary conditions"""
    
    print("\n\n" + "="*60)
    print("TEST 3: Boundary Conditions")
    print("="*60)
    
    model = TetramerDNAModel("force.txt", "step.txt", True)
    sequence = "ACGTACGT"  # 8 bp = 7 steps
    
    results = {}
    
    # Test FREE
    print("\n1. Testing FREE boundary...")
    constraints = DNAConstraints()
    w_free, E_free, t, i = model.optimize_lbfgs_torch(
        sequence, BoundaryCondition.FREE, constraints
    )
    results['FREE'] = E_free
    print(f"   Energy: {E_free:.6f}")
    
    # Test CLAMPED
    print("\n2. Testing CLAMPED boundary...")
    constraints = DNAConstraints(
        target_distance=23.8,  # 7 steps * 3.4 Angstrom
        constraint_method=ConstraintMethod.PENALTY
    )
    w_clamp, E_clamp, t, i = model.optimize_lbfgs_torch(
        sequence, BoundaryCondition.CLAMPED, constraints
    )
    results['CLAMPED'] = E_clamp
    print(f"   Energy: {E_clamp:.6f}")
    
    # Test PULLING
    print("\n3. Testing PULLING boundary...")
    constraints = DNAConstraints(
        force=np.array([0, 0, 5.0])  # 5 pN pulling force
    )
    w_pull, E_pull, t, i = model.optimize_lbfgs_torch(
        sequence, BoundaryCondition.PULLING, constraints
    )
    results['PULLING'] = E_pull
    print(f"   Energy: {E_pull:.6f}")
    
    print("\n" + "="*60)
    print("RESULTS:")
    print("="*60)
    for bc, energy in results.items():
        print(f"{bc:12s}: {energy:12.6f}")
    
    # FREE should have lowest energy
    if results['FREE'] <= min(results.values()):
        print("\n✓ PASS: FREE has lowest energy (expected)")
        return True
    else:
        print("\n✗ FAIL: FREE doesn't have lowest energy")
        return False


def test_cg_optimizer():
    """Test 4: Conjugate Gradient optimizer"""
    
    print("\n\n" + "="*60)
    print("TEST 4: CG Optimizer")
    print("="*60)
    
    model = TetramerDNAModel("force.txt", "step.txt", True)
    sequence = "ACGTACGT"
    
    print("\n1. Optimizing with CG...")
    constraints = DNAConstraints()
    
    w_opt, energy, time, iters = model.optimize_cg_torch(
        sequence=sequence,
        boundary=BoundaryCondition.FREE,
        constraints=constraints,
        max_iter=200
    )
    
    print("\n" + "="*60)
    print("RESULTS:")
    print("="*60)
    print(f"Final energy: {energy:.6f}")
    print(f"Time:         {time:.3f} seconds")
    print(f"Iterations:   {iters}")
    
    # Should converge to minimum energy (not zero, just optimized)
    # Check that it actually optimized from initial guess
    K, w0 = model.build_system_matrices(sequence)
    initial_energy = model.elastic_energy(
        torch.tensor(w0, device=device, dtype=dtype) + 0.1 * torch.randn_like(w0),
        K, w0, None
    ).item()
    
    if energy < initial_energy:
        print(f"\n✓ PASS: CG optimized energy")
        print(f"   Initial: {initial_energy:.6f}")
        print(f"   Final:   {energy:.6f}")
        print(f"   Reduction: {initial_energy - energy:.6f}")
        return True
    else:
        print(f"\n✗ FAIL: CG did not reduce energy")
        return False


if __name__ == "__main__":
    """Run all tests"""
    
    print("\n" + "="*70)
    print(" BASIC DNA OPTIMIZATION TESTS")
    print("="*70)
    
    tests = [
        ("Basic Optimization", test_basic_optimization),
        ("Frozen Steps", test_frozen_steps),
        ("Boundary Conditions", test_boundary_conditions),
        ("CG Optimizer", test_cg_optimizer),
    ]
    
    results = {}
    
    for name, test_func in tests:
        try:
            passed = test_func()
            results[name] = "PASS" if passed else "FAIL"
        except Exception as e:
            print(f"\n✗ EXCEPTION in {name}: {e}")
            results[name] = f"ERROR: {e}"
    
    # Summary
    print("\n\n" + "="*70)
    print(" SUMMARY")
    print("="*70)
    for name, result in results.items():
        status = "✓" if result == "PASS" else "✗"
        print(f"{status} {name:30s} {result}")
    print("="*70 + "\n")