from pydantic_settings import BaseSettings
from typing import Optional
from pathlib import Path


class Settings(BaseSettings):
    APP_NAME: str = "蛋白质结构预测与药物设计系统"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True
    
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    PROTEIN_DIR: Path = DATA_DIR / "proteins"
    LIGAND_DIR: Path = DATA_DIR / "ligands"
    DOCKING_DIR: Path = DATA_DIR / "docking"
    UPLOAD_DIR: Path = DATA_DIR / "uploads"
    
    DATABASE_URL: str = f"sqlite+aiosqlite:///{BASE_DIR}/protein_drug.db"
    
    MAX_SEQUENCE_LENGTH: int = 2000
    
    ALPHAFOLD_MODE: str = "light"
    USE_GPU: bool = True
    
    VINA_EXECUTABLE: Optional[str] = None
    VINA_CPU: int = 4
    VINA_EXHAUSTIVENESS: int = 8
    
    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()

settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
settings.PROTEIN_DIR.mkdir(parents=True, exist_ok=True)
settings.LIGAND_DIR.mkdir(parents=True, exist_ok=True)
settings.DOCKING_DIR.mkdir(parents=True, exist_ok=True)
settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
