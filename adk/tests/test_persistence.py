import asyncio

import pytest
import sqlalchemy.ext.asyncio
from a2a.server.context import ServerCallContext
from a2a.server.tasks import DatabaseTaskStore
from a2a.types import Task, TaskState, TaskStatus
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.types import Command, interrupt
from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from bat.config import PersistenceConfig, PostgresConfig, SqliteConfig
from bat.persistence import _task_store, init_checkpointer


def test_no_database_is_memory():
    saver = asyncio.run(init_checkpointer(PersistenceConfig()))

    assert isinstance(saver, InMemorySaver)


def test_postgres_is_a_set_up_pool(monkeypatch):
    events = []

    async def open(pool):
        events.append(f"open {pool.conninfo}")

    async def setup(saver):
        events.append("setup")

    monkeypatch.setattr(AsyncConnectionPool, "open", open)
    monkeypatch.setattr(AsyncPostgresSaver, "setup", setup)

    postgres = PostgresConfig(url="postgresql://db")
    persistence = PersistenceConfig(postgres=postgres)
    saver = asyncio.run(init_checkpointer(persistence))

    assert isinstance(saver, AsyncPostgresSaver)
    assert isinstance(saver.conn, AsyncConnectionPool)
    assert events == ["open postgresql://db", "setup"]


def test_postgres_tasks_share_the_checkpointer_driver():
    postgres = PostgresConfig(url="postgresql://db/a")
    persistence = PersistenceConfig(postgres=postgres)
    store = _task_store(persistence)

    assert isinstance(store, DatabaseTaskStore)
    assert store.engine.url.drivername == "postgresql+psycopg"


@pytest.mark.parametrize(
    ("schema_name", "created", "options"),
    [
        (None, [], None),
        (
            "netops.cannes",
            ['CREATE SCHEMA IF NOT EXISTS "netops.cannes"'],
            '-c search_path="netops.cannes"',
        ),
    ],
)
def test_postgres_schema_name_is_the_search_path(
    monkeypatch, schema_name, created, options
):
    executed, connect_args = [], []
    engine = sqlalchemy.ext.asyncio.create_async_engine

    class Connection:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc_info):
            pass

        async def execute(self, query):
            executed.append(query.as_string())

    async def connect(url, autocommit):
        return Connection()

    async def nothing(self):
        pass

    def create_async_engine(url, **kwargs):
        connect_args.append(kwargs["connect_args"])
        return engine(url, **kwargs)

    monkeypatch.setattr(AsyncConnection, "connect", connect)
    monkeypatch.setattr(AsyncConnectionPool, "open", nothing)
    monkeypatch.setattr(AsyncPostgresSaver, "setup", nothing)
    monkeypatch.setattr(
        sqlalchemy.ext.asyncio, "create_async_engine", create_async_engine
    )

    postgres = PostgresConfig(url="postgresql://db", schema_name=schema_name)
    persistence = PersistenceConfig(postgres=postgres)
    saver = asyncio.run(init_checkpointer(persistence))
    _task_store(persistence)

    assert executed == created
    assert saver.conn.kwargs.get("options") == options
    assert connect_args[0].get("options") == options


def _confirm_graph(checkpointer):
    def confirm(state: MessagesState):
        return {"messages": [AIMessage(interrupt("Deploy?"))]}

    builder = StateGraph(MessagesState)
    builder.add_node(confirm)
    builder.add_edge(START, "confirm")
    return builder.compile(checkpointer=checkpointer)


def test_sqlite_resumes_every_paused_conversation_after_a_restart(tmp_path):
    sqlite = SqliteConfig(file=str(tmp_path / "a.db"))
    persistence = PersistenceConfig(sqlite=sqlite)

    async def send(thread, message):
        # A new checkpointer per message: the agent restarts in between.
        saver = await init_checkpointer(persistence)
        config = {"configurable": {"thread_id": thread}}
        try:
            return await _confirm_graph(saver).ainvoke(message, config)
        finally:
            await saver.conn.close()

    async def main():
        asked = [
            await send(thread, {"messages": [HumanMessage("deploy")]})
            for thread in ("a", "b")
        ]
        answered = [
            await send(thread, Command(resume=f"yes {thread}"))
            for thread in ("a", "b")
        ]
        return asked, answered

    asked, answered = asyncio.run(main())

    assert [r["__interrupt__"][0].value for r in asked] == ["Deploy?"] * 2
    assert [r["messages"][-1].text for r in answered] == ["yes a", "yes b"]


def test_sqlite_tasks_are_kept_in_the_checkpoints_file(tmp_path):
    sqlite = SqliteConfig(file=str(tmp_path / "a.db"))
    persistence = PersistenceConfig(sqlite=sqlite)
    paused = TaskStatus(state=TaskState.TASK_STATE_INPUT_REQUIRED)
    context = ServerCallContext()

    async def main():
        saver = await init_checkpointer(persistence)
        before, after = _task_store(persistence), _task_store(persistence)
        try:
            task = Task(id="t", context_id="c", status=paused)
            await before.save(task, context)
            return await after.get("t", context)
        finally:
            await before.engine.dispose()
            await after.engine.dispose()
            await saver.conn.close()

    task = asyncio.run(main())

    assert (task.context_id, task.status.state) == ("c", paused.state)
