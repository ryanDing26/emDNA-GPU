import numpy as np

class SequenceAnalyzer:
    """Analyzes sequence-dependent properties"""
    
    # Dinucleotide step parameters (Olson et al., 2001)
    STEP_PARAMS = {
        "AA": {"twist": 35.1, "roll": -8.4, "tilt": 0.0},
        "AT": {"twist": 31.5, "roll": -2.5, "tilt": 0.0},
        "AG": {"twist": 31.9, "roll": -6.1, "tilt": 0.0},
        "AC": {"twist": 31.2, "roll": -8.6, "tilt": 0.0},
        "TA": {"twist": 36.0, "roll": -11.0, "tilt": 0.0},
        "TT": {"twist": 35.1, "roll": -8.4, "tilt": 0.0},
        "TG": {"twist": 34.5, "roll": -9.0, "tilt": 0.0},
        "TC": {"twist": 35.0, "roll": -7.4, "tilt": 0.0},
        "GA": {"twist": 35.0, "roll": -7.4, "tilt": 0.0},
        "GT": {"twist": 31.2, "roll": -8.6, "tilt": 0.0},
        "GG": {"twist": 33.6, "roll": -8.8, "tilt": 0.0},
        "GC": {"twist": 34.4, "roll": -10.1, "tilt": 0.0},
        "CA": {"twist": 34.5, "roll": -9.0, "tilt": 0.0},
        "CT": {"twist": 31.9, "roll": -6.1, "tilt": 0.0},
        "CG": {"twist": 29.8, "roll": -11.1, "tilt": 0.0},
        "CC": {"twist": 33.6, "roll": -8.8, "tilt": 0.0},
    }
    
    @classmethod
    def get_sequence_params(cls, sequence: str) -> np.ndarray:
        """Get sequence-dependent step parameters"""
        n_steps = len(sequence) - 1
        params = np.zeros((n_steps, 6))
        
        for i in range(n_steps):
            dinuc = sequence[i:i+2].upper()
            if dinuc in cls.STEP_PARAMS:
                step = cls.STEP_PARAMS[dinuc]
                params[i, 0] = step["twist"]
                params[i, 1] = step["roll"]
                params[i, 2] = step["tilt"]
                params[i, 3] = 3.4  # Default rise
            else:
                # Use default B-DNA parameters
                params[i, 0] = 34.3
                params[i, 1] = 0.0
                params[i, 2] = 0.0
                params[i, 3] = 3.4
        
        return params