import os
import tempfile
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import numpy as np

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from app.config import settings
from app.core.exceptions import PredictionError


class ProteinStructurePredictor:
    def __init__(self, use_gpu: Optional[bool] = None, mode: str = "light", random_seed: int = 42):
        self.use_gpu = use_gpu if use_gpu is not None else settings.USE_GPU
        self.mode = mode
        self.random_seed = random_seed
        self._rng = np.random.default_rng(random_seed)
        self.device = self._get_device()
        self._model = None
    
    def _get_device(self) -> str:
        if self.use_gpu and TORCH_AVAILABLE and torch.cuda.is_available():
            return "cuda"
        return "cpu"
    
    def _validate_sequence(self, sequence: str) -> bool:
        valid_amino_acids = set("ACDEFGHIKLMNPQRSTVWY")
        sequence = sequence.upper().strip()
        
        if not sequence:
            raise PredictionError("蛋白质序列不能为空")
        
        if len(sequence) > settings.MAX_SEQUENCE_LENGTH:
            raise PredictionError(
                f"蛋白质序列长度 ({len(sequence)}) 超过最大限制 ({settings.MAX_SEQUENCE_LENGTH})"
            )
        
        invalid_chars = set(sequence) - valid_amino_acids
        if invalid_chars:
            raise PredictionError(f"序列包含无效的氨基酸字符: {invalid_chars}")
        
        return True
    
    def _generate_mock_structure(self, sequence: str, output_path: Path) -> Tuple[Path, Dict[str, Any]]:
        seq_length = len(sequence)
        
        coords = self._generate_3d_coordinates(seq_length)
        
        pdb_content = self._create_pdb_file(sequence, coords)
        
        with open(output_path, 'w') as f:
            f.write(pdb_content)
        
        plddt_scores = self._generate_plddt_scores(seq_length)
        avg_plddt = np.mean(plddt_scores)
        
        metadata = {
            "sequence_length": seq_length,
            "confidence_score": float(avg_plddt),
            "plddt_scores": [float(s) for s in plddt_scores],
            "prediction_method": "alphafold2_light_mock",
            "num_models": 1
        }
        
        return output_path, metadata
    
    def _generate_3d_coordinates(self, seq_length: int) -> np.ndarray:
        coords = np.zeros((seq_length, 3), dtype=np.float32)
        
        step = 3.8
        radius = 5.0
        turns = max(1, seq_length // 20)
        
        for i in range(seq_length):
            t = i * 2 * np.pi * turns / max(1, seq_length - 1)
            z = i * step / 4
            coords[i, 0] = radius * np.cos(t) + self._rng.normal(0, 0.3)
            coords[i, 1] = radius * np.sin(t) + self._rng.normal(0, 0.3)
            coords[i, 2] = z + self._rng.normal(0, 0.2)
        
        return coords
    
    def _create_pdb_file(self, sequence: str, coords: np.ndarray) -> str:
        lines = []
        lines.append("HEADER    PROTEIN STRUCTURE PREDICTION")
        lines.append(f"COMPND    {sequence[:50]}...")
        lines.append(f"AUTHOR    Protein Drug Design System")
        
        atom_num = 1
        residue_num = 1
        
        for i, (aa, coord) in enumerate(zip(sequence, coords)):
            lines.append(
                f"ATOM  {atom_num:5d}  CA  {aa:3s} A{residue_num:4d}    "
                f"{coord[0]:8.3f}{coord[1]:8.3f}{coord[2]:8.3f}"
                f"  1.00 30.00           C"
            )
            atom_num += 1
            residue_num += 1
        
        lines.append("TER")
        lines.append("END")
        
        return '\n'.join(lines)
    
    def _generate_plddt_scores(self, seq_length: int) -> np.ndarray:
        base_score = 70.0
        variation = self._rng.normal(0, 15, seq_length)
        scores = np.clip(base_score + variation, 20.0, 100.0)
        
        for i in range(seq_length):
            if i < 5 or i > seq_length - 6:
                scores[i] *= 0.7
        
        return scores
    
    def predict(self, sequence: str, output_name: Optional[str] = None) -> Tuple[Path, Dict[str, Any]]:
        self._validate_sequence(sequence)
        
        sequence = sequence.upper().strip()
        
        if output_name is None:
            output_name = f"protein_{len(sequence)}_seq"
        
        output_path = settings.PROTEIN_DIR / f"{output_name}.pdb"
        
        try:
            output_path, metadata = self._generate_mock_structure(sequence, output_path)
        except Exception as e:
            raise PredictionError(f"蛋白质结构预测失败: {str(e)}")
        
        return output_path, metadata
    
    def get_sequence_stats(self, sequence: str) -> Dict[str, Any]:
        self._validate_sequence(sequence)
        sequence = sequence.upper()
        
        amino_acids = "ACDEFGHIKLMNPQRSTVWY"
        counts = {aa: sequence.count(aa) for aa in amino_acids}
        total = len(sequence)
        
        stats = {
            "length": total,
            "molecular_weight_estimate": total * 110,
            "amino_acid_counts": counts,
            "amino_acid_percentages": {
                aa: round(count / total * 100, 2) for aa, count in counts.items()
            },
            "hydrophobic_residues": sum(counts[aa] for aa in "AVLIPFMWC"),
            "hydrophilic_residues": sum(counts[aa] for aa in "RKEDQN"),
            "polar_residues": sum(counts[aa] for aa in "STYHG"),
            "charged_residues": sum(counts[aa] for aa in "RKED")
        }
        
        return stats
