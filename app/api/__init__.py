from app.api.proteins import router as proteins_router
from app.api.ligands import router as ligands_router
from app.api.docking import router as docking_router
from app.api.binding_sites import router as binding_sites_router

__all__ = [
    "proteins_router",
    "ligands_router", 
    "docking_router",
    "binding_sites_router"
]
