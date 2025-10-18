"""
API FastAPI para el chatbot del menú del restaurante
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import os
from datetime import datetime

from rag_pipeline import get_rag_pipeline, RAGPipeline

# Configuración de la aplicación
app = FastAPI(
    title="Restaurant Menu Chatbot API",
    description="API para consultar el menú del restaurante usando RAG con Gemini",
    version="1.0.0"
)

# Configurar CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Modelos de datos
class QuestionRequest(BaseModel):
    question: str
    include_sources: Optional[bool] = True

class Source(BaseModel):
    content: str
    relevance_score: Optional[float] = None

class QuestionResponse(BaseModel):
    question: str
    answer: str
    sources: Optional[List[str]] = None
    timestamp: str

class HealthResponse(BaseModel):
    status: str
    message: str
    rag_initialized: bool
    timestamp: str

class ErrorResponse(BaseModel):
    error: str
    detail: str
    timestamp: str

# Variable global para el pipeline
rag_pipeline: Optional[RAGPipeline] = None


@app.on_event("startup")
async def startup_event():
    """Evento que se ejecuta al iniciar la aplicación"""
    global rag_pipeline
    
    try:
        print("=" * 50)
        print("🚀 Iniciando Restaurant Menu Chatbot API")
        print("=" * 50)
        
        # Obtener el pipeline RAG
        rag_pipeline = get_rag_pipeline(data_dir="./data")
        
        # Inicializar el pipeline
        rag_pipeline.initialize(force_recreate_db=False)
        
        print("=" * 50)
        print("✅ API iniciada correctamente")
        print("📍 Documentación: http://localhost:8000/docs")
        print("=" * 50)
        
    except Exception as e:
        print(f"❌ Error al inicializar el sistema RAG: {str(e)}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Evento que se ejecuta al cerrar la aplicación"""
    print("👋 Cerrando Restaurant Menu Chatbot API")


@app.get("/", response_model=dict)
async def root():
    """Endpoint raíz con información de la API"""
    return {
        "name": "Restaurant Menu Chatbot API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "ask": "/ask",
            "stats": "/stats",
            "docs": "/docs",
            "redoc": "/redoc"
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Endpoint de health check para verificar el estado de la API
    
    Returns:
        Estado de la API y del sistema RAG
    """
    is_ready = rag_pipeline is not None and rag_pipeline.is_ready()
    
    if not is_ready:
        return HealthResponse(
            status="degraded",
            message="El sistema RAG no está completamente inicializado",
            rag_initialized=False,
            timestamp=datetime.now().isoformat()
        )
    
    return HealthResponse(
        status="healthy",
        message="API funcionando correctamente. Sistema RAG operativo.",
        rag_initialized=True,
        timestamp=datetime.now().isoformat()
    )


@app.post("/ask", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest):
    """
    Endpoint principal para hacer preguntas sobre el menú
    
    Args:
        request: Objeto con la pregunta del usuario
        
    Returns:
        Respuesta generada por el sistema RAG con fuentes opcionales
    """
    # Verificar que el pipeline está inicializado
    if rag_pipeline is None or not rag_pipeline.is_ready():
        raise HTTPException(
            status_code=503,
            detail="El sistema RAG no está inicializado. Por favor, intenta más tarde."
        )
    
    try:
        # Obtener respuesta del sistema RAG
        answer = rag_pipeline.ask(request.question)
        
        # Obtener fuentes si se solicitan
        sources = None
        if request.include_sources:
            docs = rag_pipeline.get_relevant_docs(request.question)
            sources = [doc.page_content[:150] + "..." for doc in docs[:3]]
        
        return QuestionResponse(
            question=request.question,
            answer=answer,
            sources=sources,
            timestamp=datetime.now().isoformat()
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error al procesar la pregunta: {str(e)}"
        )


@app.get("/stats")
async def get_stats():
    """
    Endpoint para obtener estadísticas del sistema
    
    Returns:
        Estadísticas básicas del sistema
    """
    if rag_pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="El sistema RAG no está inicializado"
        )
    
    return {
        "status": "operational",
        "rag_ready": rag_pipeline.is_ready(),
        "data_directory": rag_pipeline.data_dir,
        "chroma_directory": rag_pipeline.chroma_dir,
        "collection_name": rag_pipeline.collection_name,
        "timestamp": datetime.now().isoformat()
    }


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Manejador global de excepciones"""
    return {
        "error": "Internal Server Error",
        "detail": str(exc),
        "timestamp": datetime.now().isoformat()
    }


if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "=" * 50)
    print("🚀 Iniciando servidor FastAPI")
    print("=" * 50)
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )