from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from typing import List, Optional
from pathlib import Path

from app.database import get_session
from app.models import BindingSiteAnalysis, Protein
from app.api.schemas import (
    BindingSiteCreate,
    BindingSiteResponse,
    GridBoxResponse
)
from app.core.binding_site_analysis import BindingSiteAnalyzer
from app.core.exceptions import AnalysisError

router = APIRouter(prefix="/binding-sites", tags=["binding-sites"])

analyzer = BindingSiteAnalyzer()


@router.post("/", response_model=BindingSiteResponse, status_code=status.HTTP_201_CREATED)
async def analyze_binding_site(
    site_data: BindingSiteCreate,
    session: AsyncSession = Depends(get_session)
):
    protein_result = await session.execute(
        select(Protein).where(Protein.id == site_data.protein_id)
    )
    protein = protein_result.scalar_one_or_none()
    
    if protein is None:
        raise HTTPException(status_code=404, detail="蛋白质不存在")
    
    if protein.prediction_status != "completed" or not protein.pdb_file:
        raise HTTPException(
            status_code=400,
            detail="蛋白质结构预测未完成，无法分析结合位点"
        )
    
    try:
        pdb_path = Path(protein.pdb_file)
        
        if site_data.center_x is not None and site_data.center_y is not None and site_data.center_z is not None:
            center = (site_data.center_x, site_data.center_y, site_data.center_z)
            analysis_result = analyzer.analyze_binding_site(pdb_path, center, site_data.radius or 10.0)
        else:
            pockets = analyzer.find_potential_pockets(pdb_path, num_pockets=1)
            if not pockets:
                raise HTTPException(status_code=400, detail="无法找到潜在的结合位点")
            analysis_result = pockets[0]
        
    except AnalysisError as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    binding_site = BindingSiteAnalysis(
        protein_id=site_data.protein_id,
        center_x=analysis_result["center_x"],
        center_y=analysis_result["center_y"],
        center_z=analysis_result["center_z"],
        radius=analysis_result.get("radius"),
        volume=analysis_result.get("volume"),
        pocket_score=analysis_result.get("pocket_score"),
        druggability_score=analysis_result.get("druggability_score"),
        residues=analysis_result.get("residues"),
        amino_acid_composition=analysis_result.get("amino_acid_composition"),
        hydrophobicity=analysis_result.get("hydrophobicity"),
        analysis_method=analysis_result.get("analysis_method", "pocket_detection")
    )
    
    session.add(binding_site)
    await session.commit()
    await session.refresh(binding_site)
    
    return binding_site


@router.post("/find-pockets", response_model=List[BindingSiteResponse])
async def find_all_pockets(
    protein_id: int,
    num_pockets: int = 3,
    session: AsyncSession = Depends(get_session)
):
    protein_result = await session.execute(
        select(Protein).where(Protein.id == protein_id)
    )
    protein = protein_result.scalar_one_or_none()
    
    if protein is None:
        raise HTTPException(status_code=404, detail="蛋白质不存在")
    
    if protein.prediction_status != "completed" or not protein.pdb_file:
        raise HTTPException(
            status_code=400,
            detail="蛋白质结构预测未完成，无法分析结合位点"
        )
    
    try:
        pdb_path = Path(protein.pdb_file)
        pockets = analyzer.find_potential_pockets(pdb_path, num_pockets=num_pockets)
    except AnalysisError as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    binding_sites = []
    for pocket in pockets:
        binding_site = BindingSiteAnalysis(
            protein_id=protein_id,
            center_x=pocket["center_x"],
            center_y=pocket["center_y"],
            center_z=pocket["center_z"],
            radius=pocket.get("radius"),
            volume=pocket.get("volume"),
            pocket_score=pocket.get("pocket_score"),
            druggability_score=pocket.get("druggability_score"),
            residues=pocket.get("residues"),
            amino_acid_composition=pocket.get("amino_acid_composition"),
            hydrophobicity=pocket.get("hydrophobicity"),
            analysis_method="pocket_detection"
        )
        binding_sites.append(binding_site)
    
    for bs in binding_sites:
        session.add(bs)
    await session.commit()
    
    results = []
    for bs in binding_sites:
        await session.refresh(bs)
        results.append(bs)
    
    return results


@router.get("/", response_model=List[BindingSiteResponse])
async def list_binding_sites(
    protein_id: Optional[int] = None,
    skip: int = 0,
    limit: int = 100,
    session: AsyncSession = Depends(get_session)
):
    query = select(BindingSiteAnalysis).order_by(BindingSiteAnalysis.created_at.desc())
    
    if protein_id:
        query = query.where(BindingSiteAnalysis.protein_id == protein_id)
    
    query = query.offset(skip).limit(limit)
    
    result = await session.execute(query)
    binding_sites = result.scalars().all()
    return binding_sites


@router.get("/{site_id}", response_model=BindingSiteResponse)
async def get_binding_site(
    site_id: int,
    session: AsyncSession = Depends(get_session)
):
    result = await session.execute(
        select(BindingSiteAnalysis).where(BindingSiteAnalysis.id == site_id)
    )
    binding_site = result.scalar_one_or_none()
    
    if binding_site is None:
        raise HTTPException(status_code=404, detail="结合位点不存在")
    
    return binding_site


@router.get("/{site_id}/grid-box", response_model=GridBoxResponse)
async def get_recommended_grid_box(
    site_id: int,
    padding: float = 5.0,
    session: AsyncSession = Depends(get_session)
):
    result = await session.execute(
        select(BindingSiteAnalysis).where(BindingSiteAnalysis.id == site_id)
    )
    binding_site = result.scalar_one_or_none()
    
    if binding_site is None:
        raise HTTPException(status_code=404, detail="结合位点不存在")
    
    site_data = {
        "center_x": binding_site.center_x,
        "center_y": binding_site.center_y,
        "center_z": binding_site.center_z,
        "radius": binding_site.radius or 10.0,
        "druggability_score": binding_site.druggability_score
    }
    
    grid_box = analyzer.get_recommended_grid_box(site_data, padding=padding)
    return GridBoxResponse(**grid_box)


@router.delete("/{site_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_binding_site(
    site_id: int,
    session: AsyncSession = Depends(get_session)
):
    result = await session.execute(
        select(BindingSiteAnalysis).where(BindingSiteAnalysis.id == site_id)
    )
    binding_site = result.scalar_one_or_none()
    
    if binding_site is None:
        raise HTTPException(status_code=404, detail="结合位点不存在")
    
    await session.delete(binding_site)
    await session.commit()
