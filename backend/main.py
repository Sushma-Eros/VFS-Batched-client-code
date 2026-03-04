from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import os
import sys
import torch

# Check if CUDA is available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}") 
 
# Add your router
sys.path.append(os.path.dirname(__file__))                                
from face_swap.api import (
    router, 
    start_cleanup_service,
    stop_cleanup_service
)
 
# === FastAPI app
app = FastAPI()
 
# === CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
 
# === Include router
app.include_router(router)

@app.on_event("startup")
async def startup():
    """Initialize all services on startup"""
    print("[STARTUP] Initializing services...")
    
    # Face detector will be initialized lazily when needed (not during startup)
    # This allows the server to start even if Triton server is unavailable
    print("ℹ️  Face detector will be initialized on first use")
    
    # Start cleanup service
    try:
        start_cleanup_service()
        print("✅ Cleanup service started")
    except Exception as e:
        print(f"❌ Cleanup service failed: {e}")
    
    print("[STARTUP] All services initialized successfully")

@app.on_event("shutdown")
async def shutdown():
    """Close connections on shutdown"""
    print("[SHUTDOWN] Closing connections...")
    
    stop_cleanup_service()
    print("✅ Cleanup service stopped")
    
    print("[SHUTDOWN] Shutdown complete")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        timeout_keep_alive=1200,
    )