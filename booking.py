import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Literal

from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, Field

from schemas import Approval, BookingArgs


class BookingRequest(BaseModel):
    """
    Запропонуй локальну симуляцію бронювання готелю з підтвердженням людини.
    """

    model_config = ConfigDict(title="book_hotel")
    booking: BookingArgs = Field(description="Погоджувані параметри локального бронювання")


BOOKING_TOOL = convert_to_openai_tool(BookingRequest)
BOOKING_TOOL_NAME = BOOKING_TOOL["function"]["name"]


def approve_booking(args: dict[str, object], booking_id: str, record_booking: Callable[[str, BookingArgs], str]) -> tuple[Literal["ok", "rejected"], str]:
    # Старі checkpoints можуть містити параметри без вкладеного booking.
    proposed = BookingArgs.model_validate(args.get("booking", args))
    approval = Approval.model_validate(interrupt({
        "tool": BOOKING_TOOL_NAME,
        "booking": proposed.model_dump(mode="json"),
        "actions": ["approve", "reject", "edit"]
    }))
    if approval.action == "reject":
        return "rejected", "Оператор відхилив бронювання."

    detail = record_booking(booking_id, approval.booking or proposed)
    if approval.action == "edit":
        detail = "Оператор погодив оновлені параметри. " + detail
    return "ok", detail



def make_booker(db_path: Path) -> Callable[[str, BookingArgs], str]:
    def record_booking(booking_id: str, booking: BookingArgs) -> str:
        # Стабільний ідентифікатор запобігає дублюванню після перезапуску.
        with closing(sqlite3.connect(db_path)) as conn, conn:
            conn.execute("CREATE TABLE IF NOT EXISTS bookings (id TEXT PRIMARY KEY, details TEXT NOT NULL)")
            conn.execute(
                "INSERT INTO bookings VALUES (?, ?) ON CONFLICT(id) DO NOTHING",
                (booking_id, booking.model_dump_json()),
            )
            row = conn.execute("SELECT details FROM bookings WHERE id = ?", (booking_id,)).fetchone()
        return f"Симуляція бронювання {booking_id} — {row[0]}"

    return record_booking
