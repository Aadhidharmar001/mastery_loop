"""Learner API Service (M1 Scaffold).

This service is the front door for learners during assessment sessions.
In M3, it will drive the test session lifecycle and return personalised study paths.
"""
from fastapi import FastAPI

app = FastAPI(title="MasteryLoop Learner API", version="0.1.0-M1")

@app.get("/health")
def health_check():
    """Simple health check endpoint for container monitoring."""
    return {"service": "learner_api", "status": "healthy", "version": "0.1.0-M1"}

@app.get("/session/ping")
def session_ping():
    """Placeholder endpoint for learner session lifecycle."""
    return {"message": "Learner API scaffold ready for adaptive session handling in M3"}
