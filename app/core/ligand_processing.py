import os
from pathlib import Path
from typing import Optional, Dict, Any, List
import numpy as np

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors, Draw, Lipinski
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

from app.config import settings
from app.core.exceptions import LigandError, ValidationError


class LigandProcessor:
    def __init__(self):
        if not RDKIT_AVAILABLE:
            raise ImportError(
                "RDKit 未安装。请安装 RDKit: pip install rdkit-pypi"
            )
    
    def validate_smiles(self, smiles: str) -> bool:
        if not smiles or not smiles.strip():
            raise ValidationError("SMILES 字符串不能为空")
        
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValidationError(f"无效的 SMILES 字符串: {smiles}")
        
        return True
    
    def smiles_to_mol(self, smiles: str) -> Any:
        self.validate_smiles(smiles)
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise LigandError(f"无法从 SMILES 创建分子: {smiles}")
        return mol
    
    def add_hydrogens(self, mol: Any) -> Any:
        return Chem.AddHs(mol)
    
    def generate_conformer(
        self, 
        mol: Any, 
        num_conformers: int = 1,
        random_seed: int = 42
    ) -> Any:
        mol = self.add_hydrogens(mol)
        
        params = AllChem.ETKDGv3()
        params.randomSeed = random_seed
        params.pruneRmsThresh = 0.5
        
        ids = AllChem.EmbedMultipleConfs(
            mol, 
            numConfs=num_conformers,
            params=params
        )
        
        if not ids:
            raise LigandError("无法生成分子构象")
        
        if num_conformers > 1:
            AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=1000)
        else:
            AllChem.MMFFOptimizeMolecule(mol)
        
        return mol
    
    def calculate_properties(self, mol: Any) -> Dict[str, Any]:
        properties = {}
        
        properties["molecular_weight"] = round(Descriptors.MolWt(mol), 2)
        properties["logp"] = round(Descriptors.MolLogP(mol), 2)
        properties["hba"] = Lipinski.NumHAcceptors(mol)
        properties["hbd"] = Lipinski.NumHDonors(mol)
        properties["rotatable_bonds"] = Lipinski.NumRotatableBonds(mol)
        properties["tpsa"] = round(Descriptors.TPSA(mol), 2)
        properties["heavy_atoms"] = Lipinski.HeavyAtomCount(mol)
        properties["ring_count"] = Lipinski.NumRings(mol)
        properties["aromatic_atoms"] = Lipinski.NumAromaticAtoms(mol)
        
        formula = self._get_molecular_formula(mol)
        properties["formula"] = formula
        
        lipinski_violations = 0
        if properties["molecular_weight"] > 500:
            lipinski_violations += 1
        if properties["logp"] > 5:
            lipinski_violations += 1
        if properties["hba"] > 10:
            lipinski_violations += 1
        if properties["hbd"] > 5:
            lipinski_violations += 1
        
        properties["lipinski_violations"] = lipinski_violations
        properties["is_drug_like"] = lipinski_violations <= 1
        
        return properties
    
    def _get_molecular_formula(self, mol: Any) -> str:
        atom_counts = {}
        for atom in mol.GetAtoms():
            symbol = atom.GetSymbol()
            atom_counts[symbol] = atom_counts.get(symbol, 0) + 1
        
        formula_parts = []
        for symbol in ["C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"]:
            if symbol in atom_counts:
                count = atom_counts[symbol]
                if count == 1:
                    formula_parts.append(symbol)
                else:
                    formula_parts.append(f"{symbol}{count}")
                del atom_counts[symbol]
        
        for symbol, count in sorted(atom_counts.items()):
            if count == 1:
                formula_parts.append(symbol)
            else:
                formula_parts.append(f"{symbol}{count}")
        
        return "".join(formula_parts)
    
    def save_as_sdf(
        self, 
        mol: Any, 
        output_path: Path,
        include_properties: bool = True
    ) -> Path:
        writer = Chem.SDWriter(str(output_path))
        if include_properties:
            for conf_id in range(mol.GetNumConformers()):
                writer.write(mol, confId=conf_id)
        else:
            writer.write(mol)
        writer.close()
        
        return output_path
    
    def save_as_pdbqt(
        self,
        mol: Any,
        output_path: Path,
        flexible: bool = True
    ) -> Path:
        mol = Chem.AddHs(mol, addCoords=True)
        
        pdb_block = Chem.MolToPDBBlock(mol)
        
        pdbqt_content = self._convert_pdb_to_pdbqt(pdb_block, mol, flexible)
        
        with open(output_path, 'w') as f:
            f.write(pdbqt_content)
        
        return output_path
    
    def _convert_pdb_to_pdbqt(
        self, 
        pdb_block: str, 
        mol: Any,
        flexible: bool = True
    ) -> str:
        lines = pdb_block.split('\n')
        pdbqt_lines = []
        
        atom_types = self._assign_atom_types(mol)
        
        for i, line in enumerate(lines):
            if line.startswith("ATOM") or line.startswith("HETATM"):
                atom_idx = int(line[6:11].strip()) - 1
                
                atom_type = atom_types.get(atom_idx, "A")
                
                if flexible and self._is_rotatable_bond_atom(mol, atom_idx):
                    branch_info = " "
                else:
                    branch_info = " "
                
                pdbqt_line = line[:66] + f"{atom_type:>2}" + branch_info
                pdbqt_lines.append(pdbqt_line)
            elif line.startswith("TER"):
                pdbqt_lines.append("TER")
            elif line.startswith("END"):
                pdbqt_lines.append("END")
            else:
                pdbqt_lines.append(line)
        
        return '\n'.join(pdbqt_lines)
    
    def _assign_atom_types(self, mol: Any) -> Dict[int, str]:
        atom_types = {}
        
        for i, atom in enumerate(mol.GetAtoms()):
            symbol = atom.GetSymbol()
            hybridization = atom.GetHybridization()
            aromatic = atom.GetIsAromatic()
            
            if symbol == "C":
                if aromatic:
                    atom_types[i] = "A"
                elif hybridization == Chem.HybridizationType.SP3:
                    atom_types[i] = "C"
                else:
                    atom_types[i] = "C"
            elif symbol == "N":
                if aromatic:
                    atom_types[i] = "A"
                elif hybridization == Chem.HybridizationType.SP3:
                    atom_types[i] = "N"
                else:
                    atom_types[i] = "N"
            elif symbol == "O":
                atom_types[i] = "O"
            elif symbol == "S":
                atom_types[i] = "S"
            elif symbol == "P":
                atom_types[i] = "P"
            elif symbol in ["F", "Cl", "Br", "I"]:
                atom_types[i] = "H"
            else:
                atom_types[i] = "A"
        
        return atom_types
    
    def _is_rotatable_bond_atom(self, mol: Any, atom_idx: int) -> bool:
        atom = mol.GetAtomWithIdx(atom_idx)
        for bond in atom.GetBonds():
            if not bond.IsInRing() and bond.GetBondType() == Chem.BondType.SINGLE:
                begin_atom = bond.GetBeginAtom()
                end_atom = bond.GetEndAtom()
                if (begin_atom.GetAtomicNum() > 1 and 
                    end_atom.GetAtomicNum() > 1):
                    return True
        return False
    
    def process_ligand(
        self,
        smiles: str,
        name: Optional[str] = None,
        num_conformers: int = 1
    ) -> Dict[str, Any]:
        self.validate_smiles(smiles)
        
        mol = self.smiles_to_mol(smiles)
        
        mol = self.generate_conformer(mol, num_conformers=num_conformers)
        
        properties = self.calculate_properties(mol)
        
        if name is None:
            name = f"ligand_{properties['molecular_weight']:.0f}"
        
        sdf_path = settings.LIGAND_DIR / f"{name}.sdf"
        self.save_as_sdf(mol, sdf_path)
        
        pdbqt_path = settings.LIGAND_DIR / f"{name}.pdbqt"
        self.save_as_pdbqt(mol, pdbqt_path)
        
        result = {
            "name": name,
            "smiles": smiles,
            "properties": properties,
            "sdf_file": str(sdf_path),
            "pdbqt_file": str(pdbqt_path),
            "conformer_count": num_conformers
        }
        
        return result
    
    def get_molecule_2d_image(
        self,
        mol: Any,
        size: tuple = (300, 300)
    ) -> Any:
        mol_2d = Chem.Mol(Chem.MolToSmiles(mol))
        AllChem.Compute2DCoords(mol_2d)
        
        img = Draw.MolToImage(mol_2d, size=size)
        return img
