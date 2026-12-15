from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from hermes_lcm.lifecycle_state import LifecycleStateStore


def test_concurrent_reads_preserve_conversation_identity(tmp_path):
    store = LifecycleStateStore(tmp_path / "lifecycle.db")
    ids = [f"conversation-{i}" for i in range(8)]
    start = Barrier(len(ids))

    def read(conversation_id):
        start.wait(timeout=10)
        for _ in range(250):
            state = store.get_by_conversation(conversation_id)
            assert state is not None
            assert state.conversation_id == conversation_id

    try:
        for key in ids:
            store.bind_session(key, conversation_id=key)
        with ThreadPoolExecutor(max_workers=len(ids)) as pool:
            list(pool.map(read, ids))
    finally:
        store.close()
