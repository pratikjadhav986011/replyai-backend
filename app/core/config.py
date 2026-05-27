from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    groq_api_key: str
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: str = "chrome-extension://,http://localhost:3000"

    class Config:
        env_file = ".env"
        # Allow extra env vars (e.g. legacy GEMINI_API_KEY) without crashing
        extra = "ignore"


settings = Settings()
