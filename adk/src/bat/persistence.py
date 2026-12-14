from a2a.server.tasks import DatabaseTaskStore, InMemoryTaskStore, TaskStore
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from .config import PersistenceConfig


async def init_checkpointer(
    persistence: PersistenceConfig,
) -> BaseCheckpointSaver[str]:
    """The checkpointer of config.yaml's `persistence`. Call it in the loop
    that serves the agent: the Postgres pool and the SQLite connection are
    bound to it. It creates postgres' `schema_name`: BATAgentServer's task
    store creates its `tasks` table there on the first request and relies on
    the schema existing."""
    saver: BaseCheckpointSaver[str]
    if persistence.sqlite:
        # Imported here: they come with the `bat-adk[sqlite]` extra.
        import aiosqlite
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        saver = AsyncSqliteSaver(aiosqlite.connect(persistence.sqlite.file))
        await saver.setup()
    elif persistence.postgres:
        # Imported here: they come with the `bat-adk[postgres]` extra.
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        from psycopg import AsyncConnection, sql
        from psycopg.rows import dict_row
        from psycopg_pool import AsyncConnectionPool

        schema_name = persistence.postgres.schema_name
        search_path = {}
        if schema_name:
            async with await AsyncConnection.connect(
                persistence.postgres.url, autocommit=True
            ) as conn:
                await conn.execute(
                    sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(
                        sql.Identifier(schema_name)
                    )
                )
            search_path = {"options": f'-c search_path="{schema_name}"'}
        pool = AsyncConnectionPool(
            persistence.postgres.url,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
                **search_path,
            },
            # replaces the connections a Postgres restart broke
            check=AsyncConnectionPool.check_connection,
            open=False,
        )
        await pool.open()
        saver = AsyncPostgresSaver(pool)
        await saver.setup()
    else:
        saver = InMemorySaver()
    return saver


def _task_store(persistence: PersistenceConfig) -> TaskStore:
    """Where A2A tasks are kept: with `postgres` or `sqlite`, in the
    checkpoints' database; otherwise in memory."""
    store: TaskStore
    # sqlalchemy is imported here: it comes with the postgres or sqlite extra.
    if persistence.sqlite:
        from sqlalchemy.ext.asyncio import create_async_engine

        url = f"sqlite+aiosqlite:///{persistence.sqlite.file}"
        store = DatabaseTaskStore(create_async_engine(url))
    elif persistence.postgres:
        from sqlalchemy.engine import make_url
        from sqlalchemy.ext.asyncio import create_async_engine

        postgres = make_url(persistence.postgres.url).set(
            drivername="postgresql+psycopg"
        )
        schema_name = persistence.postgres.schema_name
        search_path = {}
        if schema_name:
            search_path = {"options": f'-c search_path="{schema_name}"'}
        store = DatabaseTaskStore(
            create_async_engine(postgres, connect_args=search_path)
        )
    else:
        store = InMemoryTaskStore()
    return store


async def _close_persistence(checkpointer: object, store: TaskStore) -> None:
    """Close what `init_checkpointer` and `_task_store` opened: an open
    connection can keep the process from exiting."""
    # the savers keep their connection or pool in `conn`
    connection = getattr(checkpointer, "conn", None)
    if connection is not None:
        await connection.close()
    if isinstance(store, DatabaseTaskStore):
        await store.engine.dispose()
