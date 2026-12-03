from pydantic import BaseModel, ConfigDict, Field, field_validator


class SupportTicket(BaseModel):
    """Validated support ticket used for the Pydantic practice task."""

    model_config = ConfigDict(str_strip_whitespace=True)

    ticket_id: str = Field(min_length=3)
    email: str
    priority: int = Field(ge=1, le=5)
    tags: list[str] = Field(default_factory=list)

    @field_validator("email")
    @classmethod
    def validate_email_shape(cls, value: str) -> str:
        if "@" not in value or value.startswith("@") or value.endswith("@"):
            raise ValueError("email must contain a valid-looking @ separator")
        return value.lower()

    @field_validator("tags")
    @classmethod
    def normalize_tags(cls, values: list[str]) -> list[str]:
        return [tag.strip().lower() for tag in values if tag.strip()]
