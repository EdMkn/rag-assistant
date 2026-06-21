from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    mistral_api_key: str
    database_url: str
    collection_name: str = "documents"
    embedding_model: str = "mistral-embed"
    chat_model: str = "mistral-small-latest"
    top_k: int = 4

    model_config = SettingsConfigDict(env_file=".env")


settings = Settings()