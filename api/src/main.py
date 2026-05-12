"""FastAPI application — gateway to the LangGraph agent graph with SSE streaming."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from .graph.builder import build_graph
from .settings import settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Singleton graph instance
_graph = None

# In-memory session event queues (single-user demo, no persistence needed)
_session_queues: dict[str, asyncio.Queue] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup/shutdown lifecycle."""
    global _graph
    logger.info("Building agent graph...")
    _graph = build_graph()
    logger.info("Agent graph ready")
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="BI Multi-Agent Platform API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class ChatResponse(BaseModel):
    session_id: str
    status: str


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "ok",
        "cube_url": settings.cube_api_url,
        "osrm_url": settings.osrm_base_url,
        "graph_ready": _graph is not None,
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Initiate a chat session.

    Returns a session_id immediately. Client should then connect to
    GET /api/stream/{session_id} for SSE events.
    """
    session_id = req.session_id or str(uuid.uuid4())

    if _graph is None:
        raise HTTPException(status_code=503, detail="Graph not initialized")

    # Create event queue for this session
    queue: asyncio.Queue = asyncio.Queue()
    _session_queues[session_id] = queue

    # Kick off graph execution in background
    asyncio.create_task(_run_graph(session_id, req.message, queue))

    return ChatResponse(session_id=session_id, status="streaming")


@app.get("/api/stream/{session_id}")
async def stream(session_id: str):
    """SSE endpoint — streams agent node events for a session."""

    async def event_generator():
        # Wait for session queue to be available (up to 10s)
        queue = _session_queues.get(session_id)
        if not queue:
            for _ in range(100):
                await asyncio.sleep(0.1)
                queue = _session_queues.get(session_id)
                if queue:
                    break

        if not queue:
            yield {"event": "error", "data": json.dumps({"message": "Session not found"})}
            return

        try:
            while True:
                item = await asyncio.wait_for(queue.get(), timeout=120.0)
                if item is None:
                    # Sentinel: stream complete
                    yield {"event": "done", "data": json.dumps({"status": "complete"})}
                    break
                yield {"event": item["event"], "data": json.dumps(item["data"])}
        except asyncio.TimeoutError:
            yield {"event": "error", "data": json.dumps({"message": "Stream timeout"})}
        finally:
            _session_queues.pop(session_id, None)

    return EventSourceResponse(event_generator())


async def _run_graph(session_id: str, message: str, queue: asyncio.Queue):
    """Execute the agent graph and stream events to the session queue."""
    trace_id = str(uuid.uuid4())
    log_path = Path(settings.log_path) / f"run-{trace_id}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    initial_state = {
        "user_query": message,
        "session_id": session_id,
        # Orchestrator output
        "execution_plan": None,
        "intent": "",
        "metric_spec": None,
        # DAG execution state
        "current_step_id": "",
        "completed_steps": [],
        "step_results": [],
        "pending_data_requests": [],
        # Shared context
        "artifact_summary": {},
        # Legacy fields
        "raw_data": None,
        "analysis": None,
        # Final output
        "narrative": None,
        # Observability
        "errors": [],
        "confidence": 1.0,
        "stream_events": [],
        "iteration_count": 0,
    }

    config = {"configurable": {"thread_id": session_id}}

    try:
        # Track which events we've already sent (stream_events is append-only)
        events_sent = 0

        async for state_snapshot in _graph.astream(initial_state, config, stream_mode="values"):
            # Stream any new events
            all_events = state_snapshot.get("stream_events", [])
            new_events = all_events[events_sent:]
            events_sent = len(all_events)

            for event in new_events:
                await queue.put({
                    "event": "node_event",
                    "data": event,
                })
                # Log event
                _log_event(log_path, trace_id, event)

            # If narrative is ready, stream the final result
            narrative = state_snapshot.get("narrative")
            if narrative:
                await queue.put({
                    "event": "result",
                    "data": {
                        "summary": narrative.get("summary", ""),
                        "insight_cards": narrative.get("insight_cards", []),
                        "provenance": narrative.get("provenance", {}),
                        "confidence": state_snapshot.get("confidence", 0.0),
                    },
                })

    except Exception as e:
        logger.error(f"[{session_id}] Graph execution error: {e}")
        await queue.put({
            "event": "error",
            "data": {"message": str(e), "trace_id": trace_id},
        })
    finally:
        # Send sentinel to close the stream
        await queue.put(None)
        logger.info(f"[{session_id}] Graph execution complete. Trace: {trace_id}")


def _log_event(log_path: Path, trace_id: str, event: dict):
    """Append event to JSONL log file."""
    try:
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "trace_id": trace_id,
            **event,
        }
        with open(log_path, "a") as f:
            f.write(json.dumps(log_entry) + "\n")
    except Exception:
        pass  # Logging should never break the pipeline
