from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
import numpy as np
import re

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

from app.config import settings
from app.core.exceptions import AnalysisError


class BindingSiteAnalyzer:
    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        self._rng = np.random.default_rng(random_seed)
    
    def parse_pdb_coordinates(self, pdb_path: Path) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        coordinates = []
        residues = []
        
        with open(pdb_path, 'r') as f:
            for line in f:
                if line.startswith("ATOM"):
                    try:
                        x = float(line[30:38].strip())
                        y = float(line[38:46].strip())
                        z = float(line[46:54].strip())
                        
                        coordinates.append([x, y, z])
                        
                        residue_name = line[17:20].strip()
                        residue_num = int(line[22:26].strip())
                        chain_id = line[21:22].strip()
                        atom_name = line[12:16].strip()
                        
                        residues.append({
                            "residue_name": residue_name,
                            "residue_number": residue_num,
                            "chain_id": chain_id,
                            "atom_name": atom_name,
                            "coordinates": [x, y, z]
                        })
                    except (ValueError, IndexError):
                        continue
        
        return np.array(coordinates), residues
    
    def find_potential_pockets(
        self,
        pdb_path: Path,
        num_pockets: int = 3
    ) -> List[Dict[str, Any]]:
        coordinates, residues = self.parse_pdb_coordinates(pdb_path)
        
        if len(coordinates) == 0:
            raise AnalysisError("无法从 PDB 文件中读取坐标")
        
        pockets = self._find_pockets_by_clustering(coordinates, residues, num_pockets)
        
        return pockets
    
    def _find_pockets_by_clustering(
        self,
        coordinates: np.ndarray,
        residues: List[Dict[str, Any]],
        num_pockets: int
    ) -> List[Dict[str, Any]]:
        ca_coords = []
        ca_residues = []
        
        for i, res in enumerate(residues):
            if res["atom_name"] == "CA":
                ca_coords.append(coordinates[i])
                ca_residues.append(res)
        
        if len(ca_coords) < num_pockets:
            num_pockets = max(1, len(ca_coords) // 10)
        
        ca_coords = np.array(ca_coords)
        
        pockets = []
        
        surface_residues = self._identify_surface_residues(ca_coords, ca_residues)
        
        clusters = self._simple_clustering(surface_residues, num_pockets)
        
        for cluster in clusters:
            if len(cluster) > 0:
                cluster_coords = np.array([r["coordinates"] for r in cluster])
                center = np.mean(cluster_coords, axis=0)
                
                nearby_residues = self._get_residues_near_center(
                    residues, coordinates, center, radius=10.0
                )
                
                pocket_info = self._analyze_pocket_properties(nearby_residues, center)
                pockets.append(pocket_info)
        
        pockets.sort(key=lambda x: x.get("pocket_score", 0), reverse=True)
        
        return pockets[:num_pockets]
    
    def _identify_surface_residues(
        self,
        ca_coords: np.ndarray,
        ca_residues: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        surface_residues = []
        
        for i, res in enumerate(ca_residues):
            coord = ca_coords[i]
            distances = np.linalg.norm(ca_coords - coord, axis=1)
            nearby_count = np.sum(distances < 8.0)
            
            if nearby_count < 15:
                surface_residues.append(res)
        
        if not surface_residues:
            return ca_residues
        
        return surface_residues
    
    def _simple_clustering(
        self,
        residues: List[Dict[str, Any]],
        num_clusters: int
    ) -> List[List[Dict[str, Any]]]:
        if len(residues) < num_clusters:
            return [residues]
        
        coords = np.array([r["coordinates"] for r in residues])
        
        indices = self._rng.choice(len(residues), num_clusters, replace=False)
        centers = coords[indices]
        
        for _ in range(10):
            clusters = [[] for _ in range(num_clusters)]
            
            for i, res in enumerate(residues):
                distances = np.linalg.norm(centers - coords[i], axis=1)
                closest = np.argmin(distances)
                clusters[closest].append(res)
            
            for i, cluster in enumerate(clusters):
                if cluster:
                    cluster_coords = np.array([r["coordinates"] for r in cluster])
                    centers[i] = np.mean(cluster_coords, axis=0)
        
        return [c for c in clusters if len(c) > 0]
    
    def _get_residues_near_center(
        self,
        all_residues: List[Dict[str, Any]],
        all_coords: np.ndarray,
        center: np.ndarray,
        radius: float = 10.0
    ) -> List[Dict[str, Any]]:
        nearby_residues = []
        residue_set = set()
        
        for i, res in enumerate(all_residues):
            coord = all_coords[i]
            distance = np.linalg.norm(coord - center)
            
            if distance <= radius:
                residue_key = (res["chain_id"], res["residue_number"], res["residue_name"])
                if residue_key not in residue_set:
                    residue_set.add(residue_key)
                    nearby_residues.append({
                        "residue_name": res["residue_name"],
                        "residue_number": res["residue_number"],
                        "chain_id": res["chain_id"],
                        "distance_from_center": distance
                    })
        
        return nearby_residues
    
    def _analyze_pocket_properties(
        self,
        residues: List[Dict[str, Any]],
        center: np.ndarray
    ) -> Dict[str, Any]:
        hydrophobic_aas = {"ALA", "VAL", "LEU", "ILE", "PHE", "PRO", "TRP", "MET", "CYS"}
        hydrophilic_aas = {"ARG", "LYS", "ASP", "GLU", "GLN", "ASN"}
        polar_aas = {"SER", "THR", "TYR", "HIS", "GLY"}
        acidic_aas = {"ASP", "GLU"}
        basic_aas = {"ARG", "LYS", "HIS"}
        aromatic_aas = {"PHE", "TYR", "TRP", "HIS"}
        
        residue_counts = {}
        hydrophobic_count = 0
        hydrophilic_count = 0
        polar_count = 0
        acidic_count = 0
        basic_count = 0
        aromatic_count = 0
        
        for res in residues:
            aa = res["residue_name"]
            residue_counts[aa] = residue_counts.get(aa, 0) + 1
            
            if aa in hydrophobic_aas:
                hydrophobic_count += 1
            elif aa in hydrophilic_aas:
                hydrophilic_count += 1
            elif aa in polar_aas:
                polar_count += 1
            
            if aa in acidic_aas:
                acidic_count += 1
            elif aa in basic_aas:
                basic_count += 1
            
            if aa in aromatic_aas:
                aromatic_count += 1
        
        total_residues = len(residues)
        
        if total_residues > 0:
            hydrophobicity = hydrophobic_count / total_residues
            polarity = (hydrophilic_count + polar_count) / total_residues
        else:
            hydrophobicity = 0.5
            polarity = 0.5
        
        volume_estimate = total_residues * 150
        
        pocket_score = self._calculate_pocket_score(
            total_residues, hydrophobicity, aromatic_count, acidic_count, basic_count
        )
        
        druggability_score = self._calculate_druggability_score(
            pocket_score, hydrophobicity, total_residues
        )
        
        return {
            "center_x": float(center[0]),
            "center_y": float(center[1]),
            "center_z": float(center[2]),
            "radius": 10.0,
            "volume": volume_estimate,
            "residues": residues,
            "num_residues": total_residues,
            "amino_acid_composition": residue_counts,
            "hydrophobic_count": hydrophobic_count,
            "hydrophilic_count": hydrophilic_count,
            "polar_count": polar_count,
            "acidic_count": acidic_count,
            "basic_count": basic_count,
            "aromatic_count": aromatic_count,
            "hydrophobicity": round(hydrophobicity, 3),
            "polarity": round(polarity, 3),
            "pocket_score": round(pocket_score, 3),
            "druggability_score": round(druggability_score, 3)
        }
    
    def _calculate_pocket_score(
        self,
        num_residues: int,
        hydrophobicity: float,
        aromatic_count: int,
        acidic_count: int,
        basic_count: int
    ) -> float:
        score = 0.0
        
        if num_residues >= 20:
            score += 0.3
        elif num_residues >= 10:
            score += 0.15
        
        if hydrophobicity >= 0.4 and hydrophobicity <= 0.7:
            score += 0.2
        elif hydrophobicity > 0.7:
            score += 0.1
        
        if aromatic_count >= 3:
            score += 0.15
        elif aromatic_count >= 1:
            score += 0.05
        
        charge_balance = min(acidic_count, basic_count) / max(acidic_count + basic_count, 1)
        score += charge_balance * 0.2
        
        return min(score, 1.0)
    
    def _calculate_druggability_score(
        self,
        pocket_score: float,
        hydrophobicity: float,
        num_residues: int
    ) -> float:
        druggability = pocket_score * 0.6
        
        if hydrophobicity >= 0.35 and hydrophobicity <= 0.65:
            druggability += 0.2
        elif hydrophobicity > 0.65:
            druggability += 0.1
        
        if num_residues >= 25:
            druggability += 0.2
        elif num_residues >= 15:
            druggability += 0.1
        
        return min(druggability, 1.0)
    
    def analyze_binding_site(
        self,
        pdb_path: Path,
        center: Optional[Tuple[float, float, float]] = None,
        radius: float = 10.0
    ) -> Dict[str, Any]:
        coordinates, residues = self.parse_pdb_coordinates(pdb_path)
        
        if center is None:
            pockets = self.find_potential_pockets(pdb_path, num_pockets=1)
            if not pockets:
                raise AnalysisError("无法找到潜在的结合位点")
            pocket = pockets[0]
        else:
            center_np = np.array(center)
            nearby_residues = self._get_residues_near_center(
                residues, coordinates, center_np, radius
            )
            pocket = self._analyze_pocket_properties(nearby_residues, center_np)
            pocket["radius"] = radius
        
        pocket["analysis_method"] = "pocket_detection"
        
        return pocket
    
    def get_recommended_grid_box(
        self,
        binding_site: Dict[str, Any],
        padding: float = 5.0
    ) -> Dict[str, Any]:
        center_x = binding_site["center_x"]
        center_y = binding_site["center_y"]
        center_z = binding_site["center_z"]
        
        base_size = binding_site.get("radius", 10.0) * 2 + padding * 2
        
        size = max(base_size, 20.0)
        size = min(size, 30.0)
        
        return {
            "center_x": center_x,
            "center_y": center_y,
            "center_z": center_z,
            "size_x": size,
            "size_y": size,
            "size_z": size,
            "recommended_exhaustiveness": 8 if binding_site.get("druggability_score", 0) > 0.5 else 16
        }
