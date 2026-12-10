from datetime import date
from typing import Annotated, Literal, TypedDict
from pydantic import BaseModel, Field, StringConstraints, model_validator

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Money = Annotated[float, Field(ge=0, le=1_000_000, allow_inf_nan=False)]


class Plan(BaseModel):
    goal: NonEmpty = Field(description="Ціль користувача")
    steps: list[NonEmpty] = Field(min_length=1, max_length=5, description="Кроки з очікуваним інструментом")


class ReplanDecision(BaseModel):
    action: Literal["continue", "replan", "finish"] = Field(description="Подальша дія")
    updated_steps: list[NonEmpty] | None = Field(default=None, min_length=1, max_length=5, description="Нові залишкові кроки для replan")
    reasoning: NonEmpty = Field(description="Пояснення рішення для користувача")

    @model_validator(mode="after")
    def validate_steps(self) -> "ReplanDecision":
        if (self.action == "replan") != (self.updated_steps is not None):
            raise ValueError("updated_steps потрібні лише для replan")
        return self


class SearchArgs(BaseModel):
    query: NonEmpty = Field(description="Короткий запит українською з містом і темою, наприклад квитки до музеїв Парижа на визначений час")


class BudgetArgs(BaseModel):
    nights: int = Field(ge=1, le=365, description="Кількість ночей проживання")
    nightly_eur: Money = Field(description="Вартість проживання за одну ніч у євро")
    daily_eur: Money = Field(default=0, description="Витрати в євро за день. У розрахунку днів стільки ж, скільки ночей")
    transport_eur: Money = Field(default=0, description="Загальна разова вартість транспорту в євро")


class BookingArgs(BaseModel):
    hotel: NonEmpty = Field(description="Назва готелю для симуляції бронювання")
    check_in: date = Field(description="Дата заїзду у форматі РРРР-ММ-ДД")
    nights: int = Field(ge=1, le=365, description="Кількість ночей проживання")
    total_eur: Money = Field(description="Загальна вартість бронювання за всі ночі в євро")


class Approval(BaseModel):
    action: Literal["approve", "reject", "edit"]
    booking: BookingArgs | None = None

    @model_validator(mode="after")
    def validate_booking(self) -> "Approval":
        if (self.action == "edit") != (self.booking is not None):
            raise ValueError("Параметри booking потрібні лише для edit")
        return self


class ToolRequest(TypedDict):
    name: str
    args: dict[str, object]


class StepResult(TypedDict):
    step: str
    tool: str | None
    status: Literal["ok", "error", "rejected"]
    detail: str


class State(BaseModel):
    messages: list[str]
    goal: str = ""
    plan: list[str] = Field(default_factory=list)
    current_step: int = 0
    results: list[StepResult] = Field(default_factory=list)
    completed: bool = False

    @property
    def user_request(self) -> str:
        return self.messages[0]
