"""
认证工具模块
"""
from datetime import datetime, timedelta, timezone
from typing import Optional, Dict
from jose import JWTError, jwt
from loguru import logger
from src.core.config import config


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """创建访问令牌"""
    to_encode = data.copy()
    
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(minutes=config.auth.access_token_expire_minutes)
    
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, config.auth.secret_key, algorithm=config.auth.algorithm)
    
    return encoded_jwt


def verify_token(token: str) -> Optional[Dict]:
    """验证令牌"""
    if not config.auth.enabled:
        return {"username": "anonymous"}
    
    try:
        payload = jwt.decode(token, config.auth.secret_key, algorithms=[config.auth.algorithm])
        username: str = payload.get("sub")
        if username is None:
            return None
        return {"username": username}
    except JWTError as e:
        logger.debug(f"令牌验证失败: {e}")
        return None
