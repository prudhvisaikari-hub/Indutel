from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm

from app.auth.security import create_access_token, verify_password
from app.config import settings

router = APIRouter(prefix="/auth", tags=["auth"])

# Simple in‑memory admin credentials (development only)
ADMIN_USERNAME = settings.admin_username
ADMIN_PASSWORD = "admin123"  # default password; replace via env in production

@router.post("/login")
async def login(form_data: OAuth2PasswordRequestForm = Depends()):
    """Authenticate user and return a JWT access token.

    For production, replace the simple check with a real user database.
    """
    if form_data.username != ADMIN_USERNAME:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Incorrect username")
    # Here we compare the provided password with the stored admin password.
    # In a real application, store a hashed password and use verify_password.
    if form_data.password != ADMIN_PASSWORD:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Incorrect password")
    access_token = create_access_token(data={"sub": ADMIN_USERNAME})
    return {"access_token": access_token, "token_type": "bearer"}
