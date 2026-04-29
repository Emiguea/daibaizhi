from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
from datetime import datetime


class ProteinCreate(BaseModel):
    name: str = Field(..., description="蛋白质名称", min_length=1, max_length=200)
    sequence: str = Field(..., description="氨基酸序列", min_length=1)


class ProteinResponse(BaseModel):
    id: int
    name: str
    sequence: str
    sequence_length: int
    prediction_method: str
    prediction_status: str
    confidence_score: Optional[float] = None
    plddt_scores: Optional[List[float]] = None
    created_at: datetime
    updated_at: datetime
    
    class Config:
        from_attributes = True


class ProteinListResponse(BaseModel):
    id: int
    name: str
    sequence_length: int
    prediction_status: str
    confidence_score: Optional[float] = None
    created_at: datetime
    
    class Config:
        from_attributes = True


class LigandCreate(BaseModel):
    name: str = Field(..., description="配体名称", min_length=1, max_length=200)
    smiles: str = Field(..., description="SMILES 字符串", min_length=1)


class LigandResponse(BaseModel):
    id: int
    name: str
    smiles: str
    molecular_weight: Optional[float] = None
    formula: Optional[str] = None
    logp: Optional[float] = None
    hba: Optional[int] = None
    hbd: Optional[int] = None
    conformer_count: int
    created_at: datetime
    
    class Config:
        from_attributes = True


class LigandListResponse(BaseModel):
    id: int
    name: str
    molecular_weight: Optional[float] = None
    formula: Optional[str] = None
    created_at: datetime
    
    class Config:
        from_attributes = True


class DockingCreate(BaseModel):
    protein_id: int = Field(..., description="蛋白质 ID")
    ligand_id: int = Field(..., description="配体 ID")
    center_x: Optional[float] = Field(None, description="网格中心 X 坐标")
    center_y: Optional[float] = Field(None, description="网格中心 Y 坐标")
    center_z: Optional[float] = Field(None, description="网格中心 Z 坐标")
    size_x: Optional[float] = Field(20.0, description="网格 X 方向大小")
    size_y: Optional[float] = Field(20.0, description="网格 Y 方向大小")
    size_z: Optional[float] = Field(20.0, description="网格 Z 方向大小")
    exhaustiveness: Optional[int] = Field(8, description="搜索详尽度")
    num_modes: Optional[int] = Field(9, description="输出构象数")


class DockingResponse(BaseModel):
    id: int
    protein_id: int
    ligand_id: int
    binding_affinity: Optional[float] = None
    rmsd_lb: Optional[float] = None
    rmsd_ub: Optional[float] = None
    center_x: Optional[float] = None
    center_y: Optional[float] = None
    center_z: Optional[float] = None
    status: str
    error_message: Optional[str] = None
    created_at: datetime
    
    class Config:
        from_attributes = True


class DockingListResponse(BaseModel):
    id: int
    protein_id: int
    ligand_id: int
    binding_affinity: Optional[float] = None
    status: str
    created_at: datetime
    
    class Config:
        from_attributes = True


class BindingSiteCreate(BaseModel):
    protein_id: int = Field(..., description="蛋白质 ID")
    center_x: Optional[float] = Field(None, description="结合位点中心 X 坐标")
    center_y: Optional[float] = Field(None, description="结合位点中心 Y 坐标")
    center_z: Optional[float] = Field(None, description="结合位点中心 Z 坐标")
    radius: Optional[float] = Field(10.0, description="搜索半径")


class BindingSiteResponse(BaseModel):
    id: int
    protein_id: int
    center_x: float
    center_y: float
    center_z: float
    radius: Optional[float] = None
    volume: Optional[float] = None
    pocket_score: Optional[float] = None
    druggability_score: Optional[float] = None
    hydrophobicity: Optional[float] = None
    num_residues: Optional[int] = None
    residues: Optional[List[Dict[str, Any]]] = None
    amino_acid_composition: Optional[Dict[str, int]] = None
    analysis_method: str
    created_at: datetime
    
    class Config:
        from_attributes = True


class SequenceStatsResponse(BaseModel):
    length: int
    molecular_weight_estimate: int
    amino_acid_counts: Dict[str, int]
    amino_acid_percentages: Dict[str, float]
    hydrophobic_residues: int
    hydrophilic_residues: int
    polar_residues: int
    charged_residues: int


class LigandPropertiesResponse(BaseModel):
    molecular_weight: float
    logp: float
    hba: int
    hbd: int
    rotatable_bonds: int
    tpsa: float
    heavy_atoms: int
    ring_count: int
    aromatic_atoms: int
    formula: str
    lipinski_violations: int
    is_drug_like: bool


class GridBoxResponse(BaseModel):
    center_x: float
    center_y: float
    center_z: float
    size_x: float
    size_y: float
    size_z: float
    recommended_exhaustiveness: int


class AffinitySummaryResponse(BaseModel):
    best_affinity: float
    worst_affinity: float
    average_affinity: float
    std_affinity: float
    num_poses: int
    binding_quality: str
    all_poses: List[Dict[str, Any]]


class PredictionStatusResponse(BaseModel):
    id: int
    status: str
    confidence_score: Optional[float] = None
    pdb_file: Optional[str] = None
    message: Optional[str] = None
