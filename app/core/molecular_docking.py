import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List
import re
import numpy as np

try:
    from rdkit import Chem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

from app.config import settings
from app.core.exceptions import DockingError


class MolecularDocking:
    def __init__(
        self,
        vina_executable: Optional[str] = None,
        cpu: Optional[int] = None,
        exhaustiveness: Optional[int] = None,
        random_seed: int = 42
    ):
        self.vina_executable = vina_executable or settings.VINA_EXECUTABLE
        self.cpu = cpu or settings.VINA_CPU
        self.exhaustiveness = exhaustiveness or settings.VINA_EXHAUSTIVENESS
        self.random_seed = random_seed
        self._rng = np.random.default_rng(random_seed)
        
        self._vina_available = self._check_vina_availability()
    
    def _check_vina_availability(self) -> bool:
        if self.vina_executable is None:
            return False
        
        try:
            result = subprocess.run(
                [self.vina_executable, "--help"],
                capture_output=True,
                text=True,
                timeout=5
            )
            return result.returncode == 0
        except (subprocess.SubprocessError, FileNotFoundError):
            return False
    
    def prepare_protein(
        self,
        pdb_path: Path,
        output_path: Optional[Path] = None
    ) -> Path:
        if output_path is None:
            output_path = pdb_path.with_suffix(".pdbqt")
        
        pdb_content = self._read_pdb_file(pdb_path)
        pdbqt_content = self._convert_pdb_to_pdbqt_protein(pdb_content)
        
        with open(output_path, 'w') as f:
            f.write(pdbqt_content)
        
        return output_path
    
    def _read_pdb_file(self, pdb_path: Path) -> str:
        with open(pdb_path, 'r') as f:
            return f.read()
    
    def _convert_pdb_to_pdbqt_protein(self, pdb_content: str) -> str:
        lines = pdb_content.split('\n')
        pdbqt_lines = []
        
        for line in lines:
            if line.startswith("ATOM") or line.startswith("HETATM"):
                atom_type = self._get_protein_atom_type(line)
                pdbqt_line = line[:66] + f"{atom_type:>2}"
                pdbqt_lines.append(pdbqt_line)
            elif line.startswith("TER"):
                pdbqt_lines.append("TER")
            elif line.startswith("END"):
                pdbqt_lines.append("END")
            elif not line.startswith("REMARK") and not line.startswith("CONECT"):
                pdbqt_lines.append(line)
        
        return '\n'.join(pdbqt_lines)
    
    def _get_protein_atom_type(self, pdb_line: str) -> str:
        atom_name = pdb_line[12:16].strip()
        
        if atom_name.startswith("C"):
            return "C"
        elif atom_name.startswith("N"):
            return "N"
        elif atom_name.startswith("O"):
            return "O"
        elif atom_name.startswith("S"):
            return "S"
        elif atom_name.startswith("P"):
            return "P"
        elif atom_name.startswith("H"):
            return "H"
        else:
            return "A"
    
    def create_vina_config(
        self,
        protein_pdbqt: Path,
        ligand_pdbqt: Path,
        output_pdbqt: Path,
        center: Tuple[float, float, float],
        size: Tuple[float, float, float],
        exhaustiveness: Optional[int] = None,
        num_modes: int = 9
    ) -> Path:
        config_content = f"""receptor = {protein_pdbqt}
ligand = {ligand_pdbqt}
out = {output_pdbqt}
center_x = {center[0]:.3f}
center_y = {center[1]:.3f}
center_z = {center[2]:.3f}
size_x = {size[0]:.3f}
size_y = {size[1]:.3f}
size_z = {size[2]:.3f}
exhaustiveness = {exhaustiveness or self.exhaustiveness}
num_modes = {num_modes}
cpu = {self.cpu}
"""
        
        config_path = settings.DOCKING_DIR / "vina_config.txt"
        with open(config_path, 'w') as f:
            f.write(config_content)
        
        return config_path
    
    def run_docking(
        self,
        protein_pdb_path: Path,
        ligand_pdbqt_path: Path,
        center: Tuple[float, float, float],
        size: Tuple[float, float, float],
        exhaustiveness: Optional[int] = None,
        num_modes: int = 9,
        output_name: Optional[str] = None
    ) -> Dict[str, Any]:
        if output_name is None:
            output_name = f"docking_{protein_pdb_path.stem}_{ligand_pdbqt_path.stem}"
        
        protein_pdbqt = self.prepare_protein(protein_pdb_path)
        
        output_pdbqt = settings.DOCKING_DIR / f"{output_name}_out.pdbqt"
        
        config_path = self.create_vina_config(
            protein_pdbqt=protein_pdbqt,
            ligand_pdbqt=ligand_pdbqt_path,
            output_pdbqt=output_pdbqt,
            center=center,
            size=size,
            exhaustiveness=exhaustiveness,
            num_modes=num_modes
        )
        
        if self._vina_available and self.vina_executable:
            return self._run_real_vina(config_path, output_pdbqt, center, size)
        else:
            return self._run_mock_docking(
                output_pdbqt, config_path, center, size, num_modes
            )
    
    def _run_real_vina(
        self,
        config_path: Path,
        output_pdbqt: Path,
        center: Tuple[float, float, float],
        size: Tuple[float, float, float]
    ) -> Dict[str, Any]:
        try:
            result = subprocess.run(
                [self.vina_executable, "--config", str(config_path)],
                capture_output=True,
                text=True,
                timeout=3600
            )
            
            if result.returncode != 0:
                raise DockingError(f"Vina 对接失败: {result.stderr}")
            
            docking_results = self._parse_vina_output(result.stdout)
            
            return {
                "status": "completed",
                "binding_affinity": docking_results[0]["affinity"] if docking_results else None,
                "rmsd_lb": docking_results[0]["rmsd_lb"] if docking_results else None,
                "rmsd_ub": docking_results[0]["rmsd_ub"] if docking_results else None,
                "all_poses": docking_results,
                "pose_file": str(output_pdbqt) if output_pdbqt.exists() else None,
                "config_file": str(config_path),
                "center_x": center[0],
                "center_y": center[1],
                "center_z": center[2],
                "size_x": size[0],
                "size_y": size[1],
                "size_z": size[2],
                "vina_output": result.stdout
            }
            
        except subprocess.TimeoutExpired:
            raise DockingError("Vina 对接超时")
        except Exception as e:
            raise DockingError(f"Vina 对接执行失败: {str(e)}")
    
    def _run_mock_docking(
        self,
        output_pdbqt: Path,
        config_path: Path,
        center: Tuple[float, float, float],
        size: Tuple[float, float, float],
        num_modes: int
    ) -> Dict[str, Any]:
        base_affinity = -8.5 + self._rng.normal(0, 1.5)
        
        all_poses = []
        for i in range(min(num_modes, 9)):
            affinity = base_affinity + i * 0.5 + self._rng.normal(0, 0.2)
            all_poses.append({
                "mode": i + 1,
                "affinity": round(affinity, 2),
                "rmsd_lb": round(i * 1.2 + self._rng.normal(0, 0.3), 2),
                "rmsd_ub": round(i * 1.5 + self._rng.normal(0, 0.4), 2)
            })
        
        mock_pdbqt = self._generate_mock_pdbqt_output(center)
        with open(output_pdbqt, 'w') as f:
            f.write(mock_pdbqt)
        
        return {
            "status": "completed",
            "binding_affinity": all_poses[0]["affinity"],
            "rmsd_lb": all_poses[0]["rmsd_lb"],
            "rmsd_ub": all_poses[0]["rmsd_ub"],
            "all_poses": all_poses,
            "pose_file": str(output_pdbqt),
            "config_file": str(config_path),
            "center_x": center[0],
            "center_y": center[1],
            "center_z": center[2],
            "size_x": size[0],
            "size_y": size[1],
            "size_z": size[2],
            "is_mock": True,
            "note": "使用模拟对接结果。安装 AutoDock Vina 可获得真实对接结果。"
        }
    
    def _generate_mock_pdbqt(self, center: Tuple[float, float, float]) -> str:
        lines = []
        lines.append("REMARK  VINA RESULT")
        
        num_atoms = 20
        for i in range(num_atoms):
            x = center[0] + self._rng.uniform(-3, 3)
            y = center[1] + self._rng.uniform(-3, 3)
            z = center[2] + self._rng.uniform(-3, 3)
            
            atom_names = ["C", "C", "C", "N", "O", "C", "C", "O", "N", "C",
                         "C", "C", "C", "O", "N", "C", "C", "C", "S", "O"]
            atom_name = atom_names[i % len(atom_names)]
            atom_type = atom_name
            
            lines.append(
                f"ATOM  {i+1:5d}  {atom_name:2}  LIG A   1    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}"
                f"  1.00  0.00          {atom_type:>2}"
            )
        
        lines.append("TER")
        lines.append("END")
        
        return '\n'.join(lines)
    
    def _generate_mock_pdbqt_output(self, center: Tuple[float, float, float]) -> str:
        lines = []
        
        for mode in range(3):
            affinity = -8.5 - mode * 0.5
            rmsd_lb = mode * 1.0
            rmsd_ub = mode * 1.5
            
            lines.append(f"REMARK VINA RESULT:   {affinity:>6.2f}      {rmsd_lb:>6.2f}      {rmsd_ub:>6.2f}")
            lines.append("REMARK  2 active torsions:")
            lines.append("REMARK  status: ('A' for Active; 'I' for Inactive)")
            lines.append("REMARK    1  A    between atoms: _1  and  _7")
            lines.append("REMARK    2  A    between atoms: _7  and  _13")
            lines.append("REMARK                            x       y       z     vdW  Elec       q    Type")
            lines.append("REMARK                         _______ _______ _______ _____ _____    ______ ____")
            
            num_atoms = 20
            for i in range(num_atoms):
                x = center[0] + self._rng.uniform(-3, 3) + mode * 0.5
                y = center[1] + self._rng.uniform(-3, 3) + mode * 0.3
                z = center[2] + self._rng.uniform(-3, 3) + mode * 0.4
                
                atom_names = ["C", "C", "C", "N", "O", "C", "C", "O", "N", "C",
                             "C", "C", "C", "O", "N", "C", "C", "C", "S", "O"]
                charges = [0.0, 0.0, 0.0, -0.5, -0.4, 0.0, 0.0, -0.4, -0.5, 0.0,
                          0.0, 0.0, 0.0, -0.4, -0.5, 0.0, 0.0, 0.0, 0.0, -0.4]
                
                atom_name = atom_names[i % len(atom_names)]
                charge = charges[i % len(charges)]
                atom_type = atom_name
                
                lines.append(
                    f"ROOT\n" if i == 0 else "" +
                    f"ATOM  {i+1:5d}  {atom_name:2}  LIG A   1    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}"
                    f"  1.00  0.00    {charge:>7.4f} {atom_type:>2}"
                )
            
            lines.append("ENDROOT")
            lines.append("TORSDOF 0")
        
        return '\n'.join(lines)
    
    def _parse_vina_output(self, output: str) -> List[Dict[str, Any]]:
        results = []
        
        pattern = r"^\s*(\d+)\s+(-?\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)"
        
        for line in output.split('\n'):
            match = re.match(pattern, line)
            if match:
                mode = int(match.group(1))
                affinity = float(match.group(2))
                rmsd_lb = float(match.group(3))
                rmsd_ub = float(match.group(4))
                
                results.append({
                    "mode": mode,
                    "affinity": affinity,
                    "rmsd_lb": rmsd_lb,
                    "rmsd_ub": rmsd_ub
                })
        
        return results
    
    def get_affinity_summary(self, docking_result: Dict[str, Any]) -> Dict[str, Any]:
        all_poses = docking_result.get("all_poses", [])
        
        if not all_poses:
            return {}
        
        affinities = [p["affinity"] for p in all_poses]
        
        summary = {
            "best_affinity": min(affinities),
            "worst_affinity": max(affinities),
            "average_affinity": round(np.mean(affinities), 2),
            "std_affinity": round(np.std(affinities), 2),
            "num_poses": len(all_poses)
        }
        
        best_pose = all_poses[0]
        if best_pose["affinity"] <= -9.0:
            summary["binding_quality"] = "excellent"
        elif best_pose["affinity"] <= -7.0:
            summary["binding_quality"] = "good"
        elif best_pose["affinity"] <= -5.0:
            summary["binding_quality"] = "moderate"
        else:
            summary["binding_quality"] = "weak"
        
        return summary
