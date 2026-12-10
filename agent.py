import os
from collections.abc import Callable
from typing import Literal, cast

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.func import task
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Checkpointer
from pydantic import ValidationError

from booking import BOOKING_TOOL, BOOKING_TOOL_NAME, approve_booking
from schemas import BookingArgs, Plan, ReplanDecision, State, StepResult, ToolRequest

MAX_STEPS = 12


def make_model() -> ChatOpenAI:
    return ChatOpenAI(
        model="openai/gpt-6-luna",
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
        use_responses_api=False,
        extra_body={
            "reasoning": {"effort": "low"},
            "provider": {"require_parameters": True}
        },
        timeout=60,
    )


def build_graph(
    model: ChatOpenAI,
    tools: dict[str, BaseTool],
    book: Callable[[str, BookingArgs], str],
    checkpointer: Checkpointer,
) -> CompiledStateGraph:
    planner_model = model.with_structured_output(Plan, method="json_schema")
    replanner_model = model.with_structured_output(ReplanDecision, method="json_schema")
    executor_model = model.bind_tools([*tools.values(), BOOKING_TOOL])
    tool_descriptions = "\n".join(f"{name}: {item.description}" for name, item in tools.items())

    tool_descriptions += f"\n{BOOKING_TOOL_NAME}: {BOOKING_TOOL['function']['description']}"

    def planner(state: State) -> dict[str, object]:
        plan = cast(Plan, planner_model.invoke([
            ("system", "Сформулюй ціль і кроки туристичного плану українською. Зроби до 5 конкретних кроків. "
             "Охопи всі частини запиту, включно з маршрутом по днях, якщо він потрібен. "
             "У кожному кроці вкажи очікуваний інструмент, якщо потрібен. Бронюй лише на явний запит. "
             f"Доступні інструменти:\n{tool_descriptions}"),
            ("human", state.user_request),
        ]))
        return {
            "goal": plan.goal,
            "plan": plan.steps,
            "messages": [
                *state.messages, "План — " + " | ".join(plan.steps),
            ]
        }

    # LangGraph повторно входить у вузол після interrupt, а результат task бере з checkpoint.
    @task
    def choose_tool(state: State, step: str) -> ToolRequest | str:
        response = executor_model.invoke([
            ("system", "Виконай поточний крок плану. Обери один інструмент або дай короткий текстовий "
             "результат українською, якщо для кроку достатньо вже отриманих даних.\n"
             "search_knowledge — довідкові поради про міста, музеї та транспорт. Сформулюй короткий "
             "україномовний запит із містом і темою. База містить загальні поради.\n"
             "calculate_budget — обчислення бюджету. Передай розцінки в євро та кількість ночей. "
             "Нічні й добові витрати множаться на кількість ночей, транспорт додається один раз.\n"
             "book_hotel — локальна симуляція лише на явний запит про бронювання. Передай назву "
             "готелю, дату заїзду, кількість ночей і загальну суму з запиту або попередніх результатів. "
             "Якщо обов’язкових даних бракує, назви їх у текстовому результаті. Виклик запропонує "
             "бронювання на підтвердження людиною."),
            ("human", f"Запит: {state.user_request}\nКрок: {step}\n"
             f"Попередні результати: {state.results}"),
        ])
        if response.tool_calls:
            call = response.tool_calls[0]
            return {
                "name": call["name"],
                "args": call["args"]
            }
        return response.text or "Модель не повернула результат кроку."

    def executor(state: State, config: RunnableConfig) -> dict[str, object]:
        index = state.current_step
        step = state.plan[index]
        request = choose_tool(state, step).result()
        result: StepResult = {
            "step": step,
            "tool": None,
            "status": "ok",
            "detail": ""
        }
        if isinstance(request, str):
            result["detail"] = request
        else:
            name = request["name"]
            result["tool"] = name
            try:
                if name == BOOKING_TOOL_NAME:
                    thread_id = config["configurable"]["thread_id"]
                    booking_id = f"{thread_id}:{len(state.results)}"
                    result["status"], result["detail"] = approve_booking(request["args"], booking_id, book)
                elif name in tools:
                    result["detail"] = str(tools[name].invoke(request["args"]))
                else:
                    result.update(status="error", detail=f"Невідомий інструмент {name}")
            except ValidationError as exc:
                result.update(status="error", detail=f"Некоректні параметри інструмента: {exc}")
        return {
            "current_step": index + 1,
            "results": [*state.results, result]
        }

    def replanner(state: State) -> dict[str, object]:
        last = state.results[-1]
        if last["status"] == "rejected":
            return {
                "completed": True,
                "messages": [*state.messages, last["detail"]]
            }
        if len(state.results) >= MAX_STEPS:
            return {
                "completed": True,
                "messages": [*state.messages, "Досягнуто ліміту кроків."]
            }

        remaining = state.plan[state.current_step:]
        decision = cast(ReplanDecision, replanner_model.invoke([
            ("system", "Оціни виконані кроки. Оновлені кроки й пояснення формулюй українською. continue — лише якщо залишилися актуальні кроки, "
             "replan — заміни залишкові кроки, finish — якщо ціль досягнута або виконання "
             "неможливе. Якщо оператор змінив параметри бронювання, вважай погоджені параметри ціллю. "
             "Не повторюй успішне бронювання. Для finish підсумуй фактичний результат "
             "українською в полі reasoning, спираючись на результати інструментів. "
             "Для запиту на маршрут включи в reasoning розклад по днях, якщо даних уже вистачає. "
             "Якщо бракує даних і їх ще можна отримати, поверни replan."),
            ("human", f"Запит: {state.user_request}\nЦіль: {state.goal}\n"
             f"Результати: {state.results}\nЗалишок: {remaining}"),
        ]))
        if decision.action == "replan":
            return {"plan": state.plan[:state.current_step] + (decision.updated_steps or [])}
        if decision.action == "finish" or not remaining:
            return {
                "completed": True,
                "messages": [*state.messages, decision.reasoning]
            }
        return {}

    def route(state: State) -> Literal["executor", "__end__"]:
        return END if state.completed else "executor"

    graph = StateGraph(State)
    graph.add_node("planner", planner)
    graph.add_node("executor", executor)
    graph.add_node("replanner", replanner)
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", "replanner")
    graph.add_conditional_edges("replanner", route)
    return graph.compile(checkpointer=checkpointer)
