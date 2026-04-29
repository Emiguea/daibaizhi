from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from typing import List
from pathlib import Path
import uuid

from app.database import get_session
from app.models import Protein
from app.api.schemas import (
    ProteinCreate,
    ProteinResponse,
    ProteinListResponse,
    SequenceStatsResponse,
    PredictionStatusResponse
)
from app.core.protein_prediction import ProteinStructurePredictor
from app.core.exceptions import PredictionError, ValidationError

router = APIRouter(prefix="/proteins", tags=["proteins"])

predictor = ProteinStructurePredictor()


@router.post("/", response_model=ProteinResponse, status_code=status.HTTP_201_CREATED)
async def create_protein(
    protein_data: ProteinCreate,
    session: AsyncSession = Depends(get_session)
):
    try:
        predictor._validate_sequence(protein_data.sequence)
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    
    sequence = protein_data.sequence.upper().strip()
    sequence_length = len(sequence)
    
    protein = Protein(
        name=protein_data.name,
        sequence=sequence,
        sequence_length=sequence_length,
        prediction_method="alphafold2_light",
        prediction_status="pending"
    )
    
    session.add(protein)
    await session.commit()
    await session.refresh(protein)
    
    return protein


@router.get("/", response_model=List[ProteinListResponse])
async def list_proteins(
    skip: int = 0,
    limit: int = 100,
    session: AsyncSession = Depends(get_session)
):
    result = await session.execute(
        select(Protein)
        .order_by(Protein.created_at.desc())
        .offset(skip)
        .limit(limit)
    )
    proteins = result.scalars().all()
    return proteins


@router.get("/{protein_id}", response_model=ProteinResponse)
async def get_protein(
    protein_id: int,
    session: AsyncSession = Depends(get_session)
):
    result = await session.execute(
        select(Protein).where(Protein.id == protein_id)
    )
    protein = result.scalar_one_or_none()
    
    if protein is None:
        raise HTTPException(status_code=404, detail="蛋白质不存在")
    
    return protein


@router.post("/{protein_id}/predict", response_model=PredictionStatusResponse)
async def predict_structure(
    protein_id: int,
    session: AsyncSession = Depends(get_session)
):
    result = await session.execute(
        select(Protein).where(Protein.id == protein_id)
    )
    protein = result.scalar_one_or_none()
    
    if protein is None:
        raise HTTPException(status_code=404, detail="蛋白质不存在")
    
    protein.prediction_status = "running"
    await session.commit()
    
    try:
        output_name = f"protein_{protein_id}_{uuid.uuid4().hex[:8]}"
        pdb_path, metadata = predictor.predict(protein.sequence, output_name)
        
        protein.pdb_file = str(pdb_path)
        protein.prediction_status = "completed"
        protein.confidence_score = metadata.get("confidence_score")
        protein.plddt_scores = metadata.get("plddt_scores")
        
        await session.commit()
        await session.refresh(protein)
        
        return PredictionStatusResponse(
            id=protein.id,
            status=protein.prediction_status,
            confidence_score=protein.confidence_score,
            pdb_file=protein.pdb_file,
            message="结构预测完成"
        )
        
    except PredictionError as e:
        protein.prediction_status = "failed"
        await session.commit()
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/analyze-sequence", response_model=SequenceStatsResponse)
async def analyze_sequence(
    protein_data: ProteinCreate
):
    try:
        stats = predictor.get_sequence_stats(protein_data.sequence)
        return SequenceStatsResponse(**stats)
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.delete("/{protein_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_protein(
    protein_id: int,
    session: AsyncSession = Depends(get_session)
):
    result = await session.execute(
        select(Protein).where(Protein.id == protein_id)
    )
    protein = result.scalar_one_or_none()
    
    if protein is None:
        raise HTTPException(status_code=404, detail="蛋白质不存在")
    
    if protein.pdb_file:
        pdb_path = Path(protein.pdb_file)
        if pdb_path.exists():
            pdb_path.unlink()
    
    await session.delete(protein)
    await session.commit()
