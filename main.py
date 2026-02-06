"""
Bone Resorption Analyzer - FastAPI Backend
Análise de reabsorção óssea com YOLOv8 Segmentation
"""

import os
import io
import base64
import math
from typing import Optional, List
from enum import Enum

import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from ultralytics import YOLO

# ============= Configuration =============
WEIGHTS_PATH = os.getenv("YOLO_WEIGHTS_PATH", "best.pt")
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

# ============= Models =============
class CalibrationMode(str, Enum):
    none = "none"
    mm_per_pixel = "mm_per_pixel"
    two_points = "two_points"

class IndexMode(str, Enum):
    max_vertical_height = "max_vertical_height"

class TwoPointsCalibration(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    real_mm: float

class ModelInfo(BaseModel):
    name: str
    weights: str
    conf: float

class CalibrationInfo(BaseModel):
    mode: str
    mm_per_pixel: Optional[float]

class GlobalResults(BaseModel):
    area_pixels: int
    area_mm2: Optional[float]
    linear_index_pixels: int
    linear_index_mm: Optional[float]

class MolarResult(BaseModel):
    molar_id: str
    area_pixels: int
    area_mm2: Optional[float]
    linear_index_pixels: int
    linear_index_mm: Optional[float]
    confidence_mean: float

class Artifacts(BaseModel):
    overlay_png_base64: str
    mask_png_base64: str

class AnalysisResponse(BaseModel):
    model: ModelInfo
    calibration: CalibrationInfo
    global_results: GlobalResults
    per_molar: List[MolarResult]
    artifacts: Artifacts

# ============= App Initialization =============
app = FastAPI(
    title="Bone Resorption Analyzer API",
    description="API para análise de reabsorção óssea com YOLOv8",
    version="1.0.0"
)

# CORS - permitir frontend Lovable
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Em produção, especifique o domínio do frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Carregar modelo YOLOv8
model = None

@app.on_event("startup")
async def load_model():
    global model
    try:
        if os.path.exists(WEIGHTS_PATH):
            model = YOLO(WEIGHTS_PATH)
            print(f"✅ Modelo carregado: {WEIGHTS_PATH}")
        else:
            print(f"⚠️ Weights não encontrado: {WEIGHTS_PATH}")
            print("   Usando modelo base yolov8n-seg.pt")
            model = YOLO("yolov8n-seg.pt")
    except Exception as e:
        print(f"❌ Erro ao carregar modelo: {e}")
        model = YOLO("yolov8n-seg.pt")

# ============= Helper Functions =============

def validate_file(file: UploadFile) -> None:
    """Valida tipo e tamanho do arquivo"""
    ext = file.filename.split(".")[-1].lower() if file.filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Formato não suportado. Use: {ALLOWED_EXTENSIONS}")

def calculate_mm_per_pixel(two_points: TwoPointsCalibration) -> float:
    """Calcula mm/pixel a partir de dois pontos"""
    distance_pixels = math.sqrt(
        (two_points.x2 - two_points.x1) ** 2 + 
        (two_points.y2 - two_points.y1) ** 2
    )
    if distance_pixels == 0:
        raise HTTPException(400, "Pontos de calibração idênticos")
    return two_points.real_mm / distance_pixels

def calculate_linear_index(mask: np.ndarray) -> int:
    """Calcula índice linear (altura máxima vertical da máscara)"""
    if mask.sum() == 0:
        return 0
    
    # Para cada coluna x, encontrar altura da máscara
    max_height = 0
    for x in range(mask.shape[1]):
        column = mask[:, x]
        if column.any():
            y_indices = np.where(column > 0)[0]
            height = y_indices.max() - y_indices.min()
            max_height = max(max_height, height)
    
    return int(max_height)

def separate_molars(mask: np.ndarray) -> List[dict]:
    """Separa componentes conectados e identifica molares"""
    # Encontrar componentes conectados
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    
    molars = []
    for i in range(1, num_labels):  # Ignorar background (label 0)
        component_mask = (labels == i).astype(np.uint8)
        area = stats[i, cv2.CC_STAT_AREA]
        centroid_x = centroids[i][0]
        
        # Calcular índice linear para este componente
        linear_index = calculate_linear_index(component_mask)
        
        molars.append({
            "mask": component_mask,
            "area_pixels": int(area),
            "linear_index_pixels": int(linear_index),
            "centroid_x": centroid_x
        })
    
    # Ordenar por posição x (esquerda para direita)
    molars.sort(key=lambda m: m["centroid_x"])
    
    # Atribuir IDs (M1, M2, M3)
    molar_ids = ["M1", "M2", "M3"]
    for i, molar in enumerate(molars[:3]):
        molar["molar_id"] = molar_ids[i] if i < len(molar_ids) else f"M{i+1}"
    
    return molars[:3]  # Retornar no máximo 3 molares

def create_overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Cria overlay com máscara colorida sobre a imagem original"""
    overlay = image.copy()
    
    # Cor vermelha semi-transparente para a máscara
    red_mask = np.zeros_like(image)
    red_mask[:, :, 2] = 255  # Canal vermelho
    
    # Aplicar máscara
    alpha = 0.4
    mask_3c = np.stack([mask, mask, mask], axis=2)
    overlay = np.where(mask_3c > 0, 
                       cv2.addWeighted(overlay, 1-alpha, red_mask, alpha, 0),
                       overlay)
    
    return overlay

def image_to_base64(image: np.ndarray) -> str:
    """Converte imagem numpy para base64 PNG"""
    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()

def mask_to_base64(mask: np.ndarray) -> str:
    """Converte máscara binária para base64 PNG"""
    # Normalizar para 0-255
    mask_img = (mask * 255).astype(np.uint8)
    pil_image = Image.fromarray(mask_img)
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()

# ============= API Endpoints =============

@app.get("/")
async def root():
    return {
        "name": "Bone Resorption Analyzer API",
        "version": "1.0.0",
        "status": "online",
        "model_loaded": model is not None
    }

@app.get("/health")
async def health():
    return {"status": "healthy", "model": WEIGHTS_PATH}

@app.post("/api/analyze", response_model=AnalysisResponse)
async def analyze(
    file: UploadFile = File(...),
    conf: float = Form(0.25),
    calibration_mode: CalibrationMode = Form(CalibrationMode.none),
    mm_per_pixel: Optional[float] = Form(None),
    two_points: Optional[str] = Form(None),
    index_mode: IndexMode = Form(IndexMode.max_vertical_height)
):
    """
    Endpoint principal de análise de reabsorção óssea.
    
    - **file**: Imagem JPG/PNG (máx 10MB)
    - **conf**: Limiar de confiança (default 0.25)
    - **calibration_mode**: "none", "mm_per_pixel", ou "two_points"
    - **mm_per_pixel**: Valor de calibração (se calibration_mode="mm_per_pixel")
    - **two_points**: JSON com coordenadas (se calibration_mode="two_points")
    - **index_mode**: Modo de cálculo do índice linear
    """
    global model
    
    if model is None:
        raise HTTPException(500, "Modelo não carregado")
    
    # Validar arquivo
    validate_file(file)
    
    # Ler imagem
    contents = await file.read()
    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(400, "Arquivo excede 10MB")
    
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if image is None:
        raise HTTPException(400, "Não foi possível ler a imagem")
    
    # Calcular mm_per_pixel se necessário
    final_mm_per_pixel: Optional[float] = None
    
    if calibration_mode == CalibrationMode.mm_per_pixel:
        if mm_per_pixel is None:
            raise HTTPException(400, "mm_per_pixel é obrigatório para este modo")
        final_mm_per_pixel = mm_per_pixel
    
    elif calibration_mode == CalibrationMode.two_points:
        if two_points is None:
            raise HTTPException(400, "two_points é obrigatório para este modo")
        import json
        try:
            tp_data = json.loads(two_points)
            tp = TwoPointsCalibration(**tp_data)
            final_mm_per_pixel = calculate_mm_per_pixel(tp)
        except Exception as e:
            raise HTTPException(400, f"Erro ao processar two_points: {e}")
    
    # Inferência YOLOv8
    results = model(image, conf=conf)
    
    # Criar máscara combinada
    combined_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    confidences = []
    
    for result in results:
        if result.masks is not None:
            for i, mask in enumerate(result.masks.data):
                # Redimensionar máscara para tamanho original
                mask_np = mask.cpu().numpy()
                mask_resized = cv2.resize(mask_np, (image.shape[1], image.shape[0]))
                combined_mask = np.maximum(combined_mask, (mask_resized > 0.5).astype(np.uint8))
                
                # Coletar confiança
                if result.boxes is not None and i < len(result.boxes.conf):
                    confidences.append(float(result.boxes.conf[i]))
    
    # Calcular métricas globais
    area_pixels = int(combined_mask.sum())
    linear_index_pixels = calculate_linear_index(combined_mask)
    
    area_mm2 = area_pixels * (final_mm_per_pixel ** 2) if final_mm_per_pixel else None
    linear_index_mm = linear_index_pixels * final_mm_per_pixel if final_mm_per_pixel else None
    
    # Separar por molar
    molar_components = separate_molars(combined_mask)
    per_molar = []
    
    for molar in molar_components:
        molar_area_mm2 = molar["area_pixels"] * (final_mm_per_pixel ** 2) if final_mm_per_pixel else None
        molar_linear_mm = molar["linear_index_pixels"] * final_mm_per_pixel if final_mm_per_pixel else None
        
        per_molar.append(MolarResult(
            molar_id=molar["molar_id"],
            area_pixels=molar["area_pixels"],
            area_mm2=molar_area_mm2,
            linear_index_pixels=molar["linear_index_pixels"],
            linear_index_mm=molar_linear_mm,
            confidence_mean=sum(confidences) / len(confidences) if confidences else 0.0
        ))
    
    # Criar artefatos visuais
    overlay = create_overlay(image, combined_mask)
    
    return AnalysisResponse(
        model=ModelInfo(
            name="yolov8-seg",
            weights=os.path.basename(WEIGHTS_PATH),
            conf=conf
        ),
        calibration=CalibrationInfo(
            mode=calibration_mode.value,
            mm_per_pixel=final_mm_per_pixel
        ),
        global_results=GlobalResults(
            area_pixels=area_pixels,
            area_mm2=area_mm2,
            linear_index_pixels=linear_index_pixels,
            linear_index_mm=linear_index_mm
        ),
        per_molar=per_molar,
        artifacts=Artifacts(
            overlay_png_base64=f"data:image/png;base64,{image_to_base64(overlay)}",
            mask_png_base64=f"data:image/png;base64,{mask_to_base64(combined_mask)}"
        )
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
