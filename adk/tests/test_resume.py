import asyncio

from a2a.helpers import new_message, new_text_part
from a2a.types import (
    StreamResponse,
    TaskState,
    TaskStatus,
    TaskStatusUpdateEvent,
)

from bat.a2a_stream import RemoteTaskContext, _read_agent_response


def test_message_only_remote_reply_uses_the_shared_reply_converter():
    async def stream():
        yield StreamResponse(message=new_message([new_text_part("Done")]))

    reply = asyncio.run(
        _read_agent_response(
            stream(), RemoteTaskContext(context_id="context"), lambda _: None
        )
    )

    assert reply.text == "Done"


def test_status_only_remote_question_preserves_task_identity():
    async def stream():
        yield StreamResponse(
            status_update=TaskStatusUpdateEvent(
                task_id="remote-task",
                context_id="remote-context",
                status=TaskStatus(
                    state=TaskState.TASK_STATE_INPUT_REQUIRED,
                    message=new_message([new_text_part("Continue?")]),
                ),
            )
        )

    reply = asyncio.run(
        _read_agent_response(
            stream(), RemoteTaskContext(context_id="context"), lambda _: None
        )
    )

    assert reply.text == "Continue?"
    assert reply.session.context_id == "remote-context"
    assert reply.session.task_id == "remote-task"
