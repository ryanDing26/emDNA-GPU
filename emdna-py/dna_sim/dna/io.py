import pandas as pd
from constants import COMPLEMENT
from dna_structure import DNAStructure

# I/O functions
def read_x3dna_params(filename: str) -> DNAStructure:
    """Read x3DNA parameter file (simplified)"""
    df = pd.read_csv(filename, sep=r'\s+', comment='#', skiprows=2,
                     names=['step', 'shear', 'stretch', 'stagger', 'buckle', 
                           'proptw', 'opening', 'shift', 'slide', 'rise', 
                           'tilt', 'roll', 'twist'])
    
    # Extract sequence from step column
    sequence = ''.join(df['step'].str[0]) + df['step'].iloc[-1][2]
    
    # Get step parameters (skip first row with zeros)
    params = df[['shift', 'slide', 'rise', 'tilt', 'roll', 'twist']].values[1:]
    
    return DNAStructure(sequence=sequence, params=params)


def write_x3dna_params(dna: DNAStructure, filename: str = None) -> str:
    """Write x3DNA format (simplified)"""
    lines = [f"{dna.n_bp} # base pairs", "0 # ***local base-pair & step parameters***"]
    
    # Header
    cols = ['#', 'Shear', 'Stretch', 'Stagger', 'Buckle', 'Prop-Tw', 
            'Opening', 'Shift', 'Slide', 'Rise', 'Tilt', 'Roll', 'Twist']
    lines.append('  '.join(f"{c:>11}" for c in cols))
    
    # Parameters (first row zeros, then actual params)
    seq = dna.sequence or 'A' * dna.n_bp
    for i in range(dna.n_bp):
        if i < len(seq):
            step = f"{seq[i]}-{COMPLEMENT.get(seq[i], 'N')}"
        else:
            step = "A-T"
        
        if i == 0:
            vals = [step] + ['0.0000'] * 12
        else:
            p = dna.params[i-1]
            vals = [step] + ['0.0000'] * 6  # Base params
            vals += [f"{x:.5f}" for x in p]  # Step params
        
        lines.append('  '.join(f"{v:>11}" for v in vals))
    
    output = '\n'.join(lines)
    if filename:
        with open(filename, 'w') as f:
            f.write(output)
    return output