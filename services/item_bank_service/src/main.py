"""Item Bank Service (M1 Scaffold).

This service manages the item pool, active 3PL calibrations,
and media attachments stored in MinIO.
"""
from fastapi import FastAPI

app = FastAPI(title="MasteryLoop Item Bank Service", version="0.1.0-M1")

@app.get("/health")
def health_check():
    """Simple health check endpoint for container monitoring."""
    return {"service": "item_bank_service", "status": "healthy", "version": "0.1.0-M1"}

@app.get("/items/count")
def get_item_count():
    """Placeholder endpoint reporting item bank readiness."""
    return {"message": "Item bank service scaffold ready for M2"}
