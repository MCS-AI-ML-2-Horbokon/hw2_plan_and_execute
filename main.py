import argparse
import json
import sys
from pathlib import Path
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from agent import build_graph, make_model
from booking import make_booker
from schemas import Approval, State
from sessions import get_last_session, remember_session
from tools import make_tools

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Агент планування подорожей")
    parser.add_argument("--thread-id", help="Явно вибрати сесію")
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start")
    start.add_argument("query")
    start.add_argument("--pause-after-step", action="store_true")
    commands.add_parser("status")
    commands.add_parser("resume")
    approval = commands.add_parser("approve")
    approval.add_argument("action", choices=["approve", "reject", "edit"])
    approval.add_argument("--booking-file", type=Path, help="JSON-файл із параметрами для edit")
    args = parser.parse_args()

    decision = None
    if args.command == "approve":
        try:
            booking = json.loads(args.booking_file.read_text(encoding="utf-8-sig")) if args.booking_file else None
            decision = Approval.model_validate({
                "action": args.action,
                "booking": booking
            })
        except (ValueError, OSError) as exc:
            parser.error(str(exc))

    db = ROOT / "agent_state.db"
    thread_id: str | None = args.thread_id
    with SqliteSaver.from_conn_string(str(db)) as saver:
        if args.command == "start":
            thread_id = thread_id or uuid4().hex
        elif thread_id is None:
            thread_id = get_last_session(saver.conn)
            if thread_id is None:
                parser.error("Спочатку запустіть start або вкажіть --thread-id наявної сесії.")

        config: RunnableConfig = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 40
        }
        if args.command == "status":
            checkpoint = saver.get_tuple(config)
            if not checkpoint:
                parser.error("Сесію не знайдено.")
            values = checkpoint.checkpoint["channel_values"]
            state = {key: values[key] for key in State.model_fields if key in values}
            print(json.dumps({
                "thread_id": thread_id,
                **state
            }, ensure_ascii=False, indent=2))
            return

        graph = build_graph(make_model(), make_tools(ROOT / "chroma_db"), make_booker(db), saver)
        snapshot = graph.get_state(config)
        approved_action_pending = any(entry.interrupts for entry in snapshot.tasks)

        if args.command == "start":
            if snapshot.values:
                parser.error("Цей thread_id вже існує. Для нового запиту оберіть інший.")
            initial = State(messages=[args.query])
            remember_session(saver.conn, thread_id)
            graph.invoke(initial.model_dump(), config, durability="sync",
                         interrupt_after=["executor"] if args.pause_after_step else None)
        elif args.command == "resume":
            if approved_action_pending:
                parser.error("Агент очікує рішення. Використайте approve.")
            if not snapshot.next:
                parser.error("У сесії немає кроків для відновлення.")
            graph.invoke(None, config, durability="sync")
        else:
            if not approved_action_pending:
                parser.error("У сесії немає дії, що очікує підтвердження.")
            assert decision is not None
            graph.invoke(Command(resume=decision.model_dump(mode="json")), config, durability="sync")

        snapshot = graph.get_state(config)
        pending = [entry.value for task in snapshot.tasks for entry in task.interrupts]
        print(json.dumps({
            "thread_id": thread_id,
            "state": snapshot.values,
            "next": snapshot.next,
            "interrupts": pending
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    main()
