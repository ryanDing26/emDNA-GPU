# =====================================================================
# Loop Formation Analysis
# =====================================================================

class LoopAnalyzer:
    """Analyze DNA loop formation and topology"""
    
    def __init__(self, structure):
        self.structure = structure
        
    def find_loops(self, contact_distance: float = 10.0) -> List[Tuple[int, int]]:
        """
        Find potential loops based on spatial proximity
        
        Args:
            contact_distance: Distance threshold for loop contacts
            
        Returns:
            List of (i, j) pairs forming loops
        """
        positions = self.structure.positions.cpu().numpy()
        
        # Compute pairwise distances
        distances = cdist(positions, positions)
        
        # Find contacts (excluding neighbors)
        loops = []
        for i in range(len(positions) - 10):  # Min loop size
            for j in range(i + 10, len(positions)):
                if distances[i, j] < contact_distance:
                    loops.append((i, j))
        
        return loops
    
    def compute_loop_energy(self, loop_start: int, loop_end: int) -> float:
        """
        Compute energy of a DNA loop
        
        Args:
            loop_start: Start base pair index
            loop_end: End base pair index
            
        Returns:
            Loop formation energy
        """
        # Extract loop segment
        loop_positions = self.structure.positions[loop_start:loop_end+1]
        
        # Compute bending energy
        wlc = WormLikeChainModel()
        bending_energy = wlc.compute_bending_energy(loop_positions)
        
        # Compute torsional energy
        loop_length = loop_end - loop_start
        expected_twist = loop_length * 34.3  # degrees
        actual_twist = torch.sum(self.structure.step_params[loop_start:loop_end, 0])
        torsional_energy = 0.026 * (actual_twist - expected_twist)**2
        
        # Total loop energy
        total_energy = bending_energy + torsional_energy
        
        return total_energy.item()
    
    def compute_writhe(self) -> float:
        """
        Compute writhe of closed DNA curve
        
        Returns:
            Writhe number
        """
        positions = self.structure.positions.cpu().numpy()
        n = len(positions)
        
        writhe = 0.0
        
        # Gauss integral for writhe
        for i in range(n-1):
            for j in range(i+2, min(i+50, n-1)):  # Local computation
                r1 = positions[i]
                r2 = positions[i+1]
                r3 = positions[j]
                r4 = positions[j+1]
                
                # Vectors
                r13 = r3 - r1
                r14 = r4 - r1
                r23 = r3 - r2
                r24 = r4 - r2
                
                # Gauss integrand
                n1 = np.cross(r13, r14)
                n2 = np.cross(r14, r24)
                n3 = np.cross(r24, r23)
                n4 = np.cross(r23, r13)
                
                omega = 0
                for n in [n1, n2, n3, n4]:
                    if np.linalg.norm(n) > 1e-10:
                        omega += np.arctan2(
                            np.linalg.norm(n),
                            np.dot(r13, n) + 1e-10
                        )
                
                writhe += omega / (4 * np.pi)
        
        return writhe