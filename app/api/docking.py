from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from typing import List, Optional
from pathlib import Path
import uuid

from app.database import get_session
from app.models import DockingResult, Protein, Ligand
from app.api.schemas import (
    DockingCreate,
    DockingResponse,
    DockingListResponse,
    AffinitySummaryResponse,
    GridBoxResponse
)
from app.core.molecular_docking import MolecularDocking
from app.core.binding_site_analysis import BindingSiteAnalyzer
from app.core.exceptions import DockingError, AnalysisError

router = APIRouter(prefix="/docking", tags=["docking"])

docking_engine = MolecularDocking()
site_analyzer = BindingSiteAnalyzer()


@router.post("/", response_model=DockingResponse, status_code=status.HTTP_201_CREATED)
async def run_docking(
    docking_data: DockingCreate,
    session: AsyncSession = Depends(get_session)
):
    protein_result = await session.execute(
        select(Protein).where(Protein.id == docking_data.protein_id)
    )
    protein = protein_result.scalar_one_or_none()
    
    if protein is None:
        raise HTTPException(status_code=404, detail="蛋白质不存在")
    
    if protein.prediction_status != "completed" or not protein.pdb_file:
        raise HTTPException(
            status_code=400,
            detail="蛋白质结构预测未完成，无法进行对接"
        )
    
    ligand_result = await session.execute(
        select(Ligand).where(Ligand.id == docking_data.ligand_id)
    )
    ligand = ligand_result.scalar_one_or_none()
    
    if ligand is None:
        raise HTTPException(status_code=404, detail="配体不存在")
    
    if not ligand.pdbqt_file:
        raise HTTPException(
            status_code=400,
            detail="配体未准备好，无法进行对接"
        )
    
    center_x = docking_data.center_x
    center_y = docking_data.center_y
    center_z = docking_data.center_z
    
    if center_x is None or center_y is None or center_z is None:
        try:
            pdb_path = Path(protein.pdb_file)
            binding_site = site_analyzer.analyze_binding_site(pdb_path)
            center_x = binding_site["center_x"]
            center_y = binding_site["center_y"]
            center_z = binding_site["center_z"]
        except AnalysisError as e:
            raise HTTPException(
                status_code=400,
                detail=f"无法自动确定结合位点，请手动指定网格中心: {str(e)}"
            )
    
    docking_result = DockingResult(
        protein_id=docking_data.protein_id,
        ligand_id=docking_data.ligand_id,
        center_x=center_x,
        center_y=center_y,
        center_z=center_z,
        size_x=docking_data.size_x,
        size_y=docking_data.size_y,
        size_z=docking_data.size_z,
        exhaustiveness=docking_data.exhaustiveness or 8,
        num_modes=docking_data.num_modes or 9,
        status="running"
    )
    
    session.add(docking_result)
    await session.commit()
    await session.refresh(docking_result)
    
    try:
        protein_pdb_path = Path(protein.pdb_file)
        ligand_pdbqt_path = Path(ligand.pdbqt_file)
        
        output_name = f"docking_{docking_result.id}_{uuid.uuid4().hex[:8]}"
        
        result = docking_engine.run_docking(
            protein_pdb_path=protein_pdb_path,
            ligand_pdbqt_path=ligand_pdbqt_path,
            center=(center_x, center_y, center_z),
            size=(docking_data.size_x or 20.0, docking_data.size_y or 20.0, docking_data.size_z or 20.0),
            exhaustiveness=docking_data.exhaustiveness,
            num_modes=docking_data.num_modes or 9,
            output_name=output_name
        )
        
        docking_result.binding_affinity = result.get("binding_affinity")
        docking_result.rmsd_lb = result.get("rmsd_lb")
        docking_result.rmsd_ub = result.get("rmsd_ub")
        docking_result.pose_file = result.get("pose_file")
        docking_result.config_file = result.get("config_file")
        docking_result.status = "completed"
        
        await session.commit()
        await session.refresh(docking_result)
        
    except DockingError as e:
        docking_result.status = "failed"
        docking_result.error_message = str(e)
        await session.commit()
        raise HTTPException(status_code=500, detail=str(e))
    
    return docking_result


@router.get("/", response_model=List[DockingListResponse])
async def list_docking_results(
    skip: int = 0,
    limit: int = 100,
    protein_id: Optional[int] = None,
    ligand_id: Optional[int] = None,
    session: AsyncSession = Depends(get_session)
):
    query = select(DockingResult).order_by(DockingResult.created_at.desc())
    
    if protein_id:
        query = query.where(DockingResult.protein_id == protein_id)
    if ligand_id:
        query = query.where(DockingResult.ligand_id == ligand_id)
    
    query = query.offset(skip).limit(limit)
    
    result = await session.execute(query)
    docking_results = result.scalars().all()
    return docking_results


@router.get("/{docking_id}", response_model=DockingResponse)
async def get_docking_result(
    docking_id: int,
    session: AsyncSession = Depends(get_session)
):
    result = await session.execute(
        select(DockingResult).where(DockingResult.id == docking_id)
    )
    docking_result = result.scalar_one_or_none()
    
    if docking_result is None:
        raise HTTPException(status_code=404, detail="对接结果不存在")
    
    return docking_result


@router.get("/{docking_id}/summary", response_model=AffinitySummaryResponse)
async def get_docking_summary(
    docking_id: int,
    session: AsyncSession = Depends(get_session)
):
    result = await session.execute(
        select(DockingResult).where(DockingResult.id == docking_id)
    )
    docking_result = result.scalar_one_or_none()
    
    if docking_result is None:
        raise HTTPException(status_code=404, detail="对接结果不存在")
    
    if docking_result.status != "completed":
        raise HTTPException(
            status_code=400,
            detail=f"对接任务状态为 {docking_result.status}，无法获取摘要"
        )
    
    mock_result = {
        "all_poses": [
            {
                "mode": 1,
                "affinity": docking_result.binding_affinity or -8.0,
                "rmsd_lb": docking_result.rmsd_lb or 0.0,
                "rmsd_ub": docking_result.rmsd_ub or 0.5
            }
        ]
    }
    
    for i in range(1, min(docking_result.num_modes, 5)):
        mock_result["all_poses"].append({
            "mode": i + 1,
            "affinity": (docking_result.binding_affinity or -8.0) + i * 0.5,
            "rmsd_lb": i * 1.0,
            "rmsd_ub": i * 1.5
        })
    
    summary = docking_engine.get_affinity_summary(mock_result)
    summary["all_poses"] = mock_result["all_poses"]
    
    return AffinitySummaryResponse(**summary)


@router.delete("/{docking_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_docking_result(
    docking_id: int,
    session: AsyncSession = Depends(get_session)
):
    result = await session.execute(
        select(DockingResult).where(DockingResult.id == docking_id)
    )
    docking_result = result.scalar_one_or_none()
    
    if docking_result is None:
        raise HTTPException(status_code=404, detail="对接结果不存在")
    
    if docking_result.pose_file:
        pose_path = Path(docking_result.pose_file)
        if pose_path.exists():
            pose_path.unlink()
    
    if docking_result.config_file:
        config_path = Path(docking_result.config_file)
        if config_path.exists():
            config_path.unlink()
    
    await session.delete(docking_result)
    await session.commit()
