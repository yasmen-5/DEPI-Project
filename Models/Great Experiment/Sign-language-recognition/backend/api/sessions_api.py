"""
Session management API endpoints.
"""
from fastapi import APIRouter, Request, HTTPException

router = APIRouter(prefix="/api/sessions", tags=["Sessions"])


@router.post("")
def create_session(request: Request):
    """Create a new isolated recognition session."""
    mgr = request.app.state.session_manager
    sid = mgr.create_session()
    return {"session_id": sid}


@router.get("/{session_id}")
def get_session(session_id: str, request: Request):
    """Retrieve session details and active model graphs."""
    mgr = request.app.state.session_manager
    session = mgr.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    return session.to_dict()


@router.delete("/{session_id}")
def delete_session(session_id: str, request: Request):
    """Terminate an active session and purge its buffers."""
    mgr = request.app.state.session_manager
    ok = mgr.terminate_session(session_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"terminated": session_id}
