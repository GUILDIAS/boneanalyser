# 🦴 Bone Resorption Analyzer - Backend

Backend FastAPI para análise de reabsorção óssea usando YOLOv8 Segmentation.

## 📋 Requisitos

- Python 3.10+
- Modelo YOLOv8 treinado (arquivo `.pt`)

## 🚀 Instalação Local

```bash
# 1. Criar ambiente virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou: venv\Scripts\activate  # Windows

# 2. Instalar dependências
pip install -r requirements.txt

# 3. Colocar o arquivo de weights
# Copie seu arquivo best.pt (ou yolov8n.pt) para a pasta backend/

# 4. Executar servidor
python main.py
# ou
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

O servidor estará disponível em: http://localhost:8000

## 🐳 Deploy com Docker

```bash
# Build da imagem
docker build -t bone-analyzer .

# Executar container
docker run -p 8000:8000 -e YOLO_WEIGHTS_PATH=best.pt bone-analyzer
```

## ☁️ Deploy no Railway

1. Crie uma conta em [railway.app](https://railway.app)
2. Conecte seu repositório GitHub
3. Configure as variáveis de ambiente:
   - `YOLO_WEIGHTS_PATH`: caminho para o arquivo .pt
4. O Railway detectará automaticamente o Dockerfile

## ☁️ Deploy no Render

1. Crie uma conta em [render.com](https://render.com)
2. Novo Web Service → Conectar repositório
3. Configure:
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. Adicione variáveis de ambiente

## 📡 API Endpoints

### `GET /`
Status da API e modelo

### `GET /health`
Health check

### `POST /api/analyze`
Análise de imagem

**Parâmetros (form-data):**
| Campo | Tipo | Obrigatório | Descrição |
|-------|------|-------------|-----------|
| file | File | ✅ | Imagem JPG/PNG (máx 10MB) |
| conf | float | ❌ | Limiar de confiança (default: 0.25) |
| calibration_mode | string | ❌ | "none", "mm_per_pixel", ou "two_points" |
| mm_per_pixel | float | ❌ | Valor de calibração |
| two_points | string | ❌ | JSON com coordenadas |
| index_mode | string | ❌ | "max_vertical_height" |

**Resposta:**
```json
{
  "model": { "name": "yolov8-seg", "weights": "best.pt", "conf": 0.25 },
  "calibration": { "mode": "none", "mm_per_pixel": null },
  "global_results": {
    "area_pixels": 12345,
    "area_mm2": null,
    "linear_index_pixels": 89,
    "linear_index_mm": null
  },
  "per_molar": [
    {
      "molar_id": "M1",
      "area_pixels": 4500,
      "area_mm2": null,
      "linear_index_pixels": 45,
      "linear_index_mm": null,
      "confidence_mean": 0.92
    }
  ],
  "artifacts": {
    "overlay_png_base64": "data:image/png;base64,...",
    "mask_png_base64": "data:image/png;base64,..."
  }
}
```

## 🔗 Conectar ao Frontend Lovable

Após o deploy, copie a URL do seu backend e atualize o frontend com:

```
API_URL=https://seu-backend.railway.app
```
