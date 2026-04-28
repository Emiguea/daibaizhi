from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from typing import List

from app.database import get_session
from app.models import Ligand
from app.api.schemas import (
    LigandCreate,
    LigandResponse,
    LigandListResponse,
    LigandPropertiesResponse
)
from app.core.ligand_processing import LigandProcessor
from app.core.exceptions import LigandError, ValidationError

router = APIRouter(prefix="/ligands", tags=["ligands"])

try:
    processor = LigandProcessor()
    RDKIT_AVAILABLE = True
except ImportError:
    processor = None
    RDKIT_AVAILABLE = False


@router.post("/", response_model=LigandResponse, status_code=status.HTTP_201_CREATED)
async def create_ligand(
    ligand_data: LigandCreate,
    session: AsyncSession = Depends(get_session)
):
    if not RDKIT_AVAILABLE or processor is None:
        raise HTTPException(
            status_code=503,
            detail="RDKit 未安装，无法处理配体"
        )
    
    try:
        processor.validate_smiles(ligand_data.smiles)
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    
    try:
        result = processor.process_ligand(
            smiles=ligand_data.smiles,
            name=ligand_data.name,
            num_conformers=1
        )
    except LigandError as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    properties = result["properties"]
    
    ligand = Ligand(
        name=ligand_data.name,
        smiles=ligand_data.smiles,
        molecular_weight=properties.get("molecular_weight"),
        formula=properties.get("formula"),
        sdf_file=result.get("sdf_file"),
        pdbqt_file=result.get("pdbqt_file"),
        conformer_count=result.get("conformer_count", 1),
        logp=properties.get("logp"),
        hba=properties.get("hba"),
        hbd=properties.get("hbd")
    )
    
    session.add(ligand)
    await session.commit()
    await session.refresh(ligand)
    
    return ligand


@router.get("/", response_model=List[LigandListResponse])
async def list_ligands(
    skip: int = 0,
    limit: int = 100,
    session: AsyncSession = Depends(get_session)
):
    result = await session.execute(
        select(Ligand)
        .order_by(Ligand.created_at.desc())
        .offset(skip)
        .limit(limit)
    )
    ligands = result.scalars().all()
    return ligands


@router.get("/{ligand_id}", response_model=LigandResponse)
async def get_ligand(
    ligand_id: int,
    session: AsyncSession = Depends(get_session)
):
    result = await session.execute(
        select(Ligand).where(Ligand.id == ligand_id)
    )
    ligand = result.scalar_one_or_none()
    
    if ligand is None:
        raise HTTPException(status_code=404, detail="配体不存在")
    
    return ligand


@router.post("/calculate-properties", response_model=LigandPropertiesResponse)
async def calculate_properties(
    ligand_data: LigandCreate
):
    if not RDKIT_AVAILABLE or processor is None:
        raise HTTPException(
            status_code=503,
            detail="RDKit 未安装，无法计算分子性质"
        )
    
    try:
        processor.validate_smiles(ligand_data.smiles)
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    
    try:
        mol = processor.smiles_to_mol(ligand_data.smiles)
        properties = processor.calculate_properties(mol)
        return LigandPropertiesResponse(**properties)
    except LigandError as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/{ligand_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_ligand(
    ligand_id: int,
    session: AsyncSession = Depends(get_session)
):
    from pathlib import Path
    
    result = await session.execute(
        select(Ligand).where(Ligand.id == ligand_id)
    )
    ligand = result.scalar_one_or_none()
    
    if ligand is None:
        raise HTTPException(status_code=404, detail="配体不存在")
    
    if ligand.sdf_file:
        sdf_path = Path(ligand.sdf_file)
        if sdf_path.exists():
            sdf_path.unlink()
    
    if ligand.pdbqt_file:
        pdbqt_path = Path(ligand.pdbqt_file)
        if pdbqt_path.exists():
            pdbqt_path.unlink()
    
    await session.delete(ligand)
    await session.commit()
