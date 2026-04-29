from datetime import datetime
from sqlalchemy import String, Text, Float, Integer, DateTime, ForeignKey, JSON
from sqlalchemy.orm import Mapped, mapped_column, relationship
from typing import Optional, List
from app.database import Base


class Protein(Base):
    __tablename__ = "proteins"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    sequence: Mapped[str] = mapped_column(Text, nullable=False)
    sequence_length: Mapped[int] = mapped_column(Integer, nullable=False)
    
    pdb_file: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    prediction_method: Mapped[str] = mapped_column(String(50), default="alphafold2_light")
    prediction_status: Mapped[str] = mapped_column(String(50), default="pending")
    
    confidence_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    plddt_scores: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    docking_results: Mapped[List["DockingResult"]] = relationship(
        "DockingResult", back_populates="protein"
    )
    binding_sites: Mapped[List["BindingSiteAnalysis"]] = relationship(
        "BindingSiteAnalysis", back_populates="protein"
    )


class Ligand(Base):
    __tablename__ = "ligands"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    smiles: Mapped[str] = mapped_column(Text, nullable=False)
    molecular_weight: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    formula: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    
    sdf_file: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    pdbqt_file: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    
    conformer_count: Mapped[int] = mapped_column(Integer, default=1)
    logp: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    hba: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    hbd: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    
    docking_results: Mapped[List["DockingResult"]] = relationship(
        "DockingResult", back_populates="ligand"
    )


class DockingResult(Base):
    __tablename__ = "docking_results"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    protein_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("proteins.id"), nullable=False
    )
    ligand_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("ligands.id"), nullable=False
    )
    
    binding_affinity: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    rmsd_lb: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    rmsd_ub: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    
    pose_file: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    config_file: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    
    center_x: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    center_y: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    center_z: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    size_x: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    size_y: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    size_z: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    
    exhaustiveness: Mapped[int] = mapped_column(Integer, default=8)
    num_modes: Mapped[int] = mapped_column(Integer, default=9)
    
    status: Mapped[str] = mapped_column(String(50), default="pending")
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    
    protein: Mapped["Protein"] = relationship("Protein", back_populates="docking_results")
    ligand: Mapped["Ligand"] = relationship("Ligand", back_populates="docking_results")


class BindingSiteAnalysis(Base):
    __tablename__ = "binding_site_analyses"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    protein_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("proteins.id"), nullable=False
    )
    
    center_x: Mapped[float] = mapped_column(Float, nullable=False)
    center_y: Mapped[float] = mapped_column(Float, nullable=False)
    center_z: Mapped[float] = mapped_column(Float, nullable=False)
    
    radius: Mapped[Optional[float]] = mapped_column(Float, default=10.0)
    volume: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    
    pocket_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    druggability_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    
    residues: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    amino_acid_composition: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    hydrophobicity: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    
    analysis_method: Mapped[str] = mapped_column(String(50), default="pocket_detection")
    
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    
    protein: Mapped["Protein"] = relationship("Protein", back_populates="binding_sites")
