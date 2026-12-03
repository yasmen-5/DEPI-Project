"""
ESL Processing Platform - Main FastAPI Application.

A minimal, modular, model-independent video processing and inference platform.
"""
import os
import sys
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv

load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

from backend.registry.loader import load_models, ModelRegistry
from backend.sessions.session_manager import SessionManager
from backend.processing.sequence_interpreter import SequenceInterpreter
from backend.config.models import MODELS
from backend.config.storage import FRONTEND_DIST_ROOT, KARSL_ASSET_DIR

# Routers
from backend.api.health import router as health_router
from backend.api.models_api import router as models_router
from backend.api.sessions_api import router as sessions_router
from backend.api.recognition_api import router as recognition_router
from backend.api.evaluation_api import router as evaluation_router
from backend.api.learning_api import (
    restore_custom_video_model,
    router as learning_router,
)
from backend.api.gemini_api import router as gemini_router
from backend.api.sign_videos_api import (
    VIDEO_DATASET_ROOTS,
    router as sign_videos_router,
)
from backend.services.gemini_service import GeminiEvaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("esl_platform")


def init_app_state(app: FastAPI):
    """Initialize application state (model registry, session manager, configs)."""
    if getattr(app.state, "_initialized", False):
        return
    model_configs = {
        cfg["id"]: cfg
        for cfg in MODELS
        if isinstance(cfg, dict) and cfg.get("enabled", True) and "id" in cfg
    }
    configured_ids = set(model_configs)
    startup_model_id = os.environ.get("ESL_STARTUP_MODEL", "karsl502").strip()
    if startup_model_id not in configured_ids:
        logger.warning(
            "ESL_STARTUP_MODEL=%r is not an enabled model; falling back to the default.",
            startup_model_id,
        )
        startup_model_id = "karsl502" if "karsl502" in configured_ids else next(
            iter(model_configs), ""
        )

    registry = load_models(
        lazy=True,
        startup_model_ids={startup_model_id} if startup_model_id else set(),
    )
    session_manager = SessionManager(max_idle_seconds=3600)
    app.state.model_registry = registry
    app.state.session_manager = session_manager
    app.state.sequence_interpreter = SequenceInterpreter()
    app.state.gemini_evaluator = GeminiEvaluator()
    app.state.model_configs = model_configs
    app.state.startup_model_id = startup_model_id
    app.state.active_model_ids = {startup_model_id} if startup_model_id else set()
    app.state._initialized = True
    restore_custom_video_model(app)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle: Initialize models and session manager."""
    import asyncio
    logger.info("Initializing ESL Processing Platform...")
    init_app_state(app)
    logger.info(
        "Platform ready. Registered models: %s; initially selected models: %s.",
        len(app.state.model_registry),
        sorted(app.state.active_model_ids) or "all",
    )

    async def _periodic_cleanup():
        while True:
            await asyncio.sleep(300)  # every 5 minutes
            try:
                cleaned = app.state.session_manager.cleanup_expired()
                if cleaned > 0:
                    logger.info(f"Cleaned up {cleaned} expired session(s).")
            except Exception as e:
                logger.error(f"Error in session cleanup task: {e}")

    cleanup_task = asyncio.create_task(_periodic_cleanup())
    try:
        yield
    finally:
        cleanup_task.cancel()
        try:
            await cleanup_task
        except asyncio.CancelledError:
            pass

    logger.info("Shutting down ESL Processing Platform...")
    karsl_model = app.state.model_registry.get("karsl502")
    if karsl_model is not None:
        try:
            karsl_model.close()
        except Exception:
            logger.exception("Could not close the KArSL-502 model resources.")
    from backend.media.landmark_extractor import close_detector
    app.state.session_manager.close_all()
    close_detector()


app = FastAPI(
    title="ESL Processing Platform",
    description="Model-Independent Video Processing and Inference Platform",
    version="2.0.0",
    lifespan=lifespan,
)

# Initialize defaults immediately so state is available even outside lifespan
init_app_state(app)

# Enable CORS for frontend development and production
allowed_origins_env = os.environ.get("ALLOWED_ORIGINS", "*")
allowed_origins = [o.strip() for o in allowed_origins_env.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routers
app.include_router(health_router)
app.include_router(models_router)
app.include_router(sessions_router)
app.include_router(recognition_router)
app.include_router(evaluation_router)
app.include_router(learning_router)
app.include_router(gemini_router)
app.include_router(sign_videos_router)

# Mount frontend production build if available
frontend_dist = str(FRONTEND_DIST_ROOT)
KARSL_ASSET_DIR = str(KARSL_ASSET_DIR)


class NoCacheStaticFiles(StaticFiles):
    """StaticFiles that never lets the browser cache the HTML shell.

    Prevents the 'old UI after rebuild' problem: index.html is always
    revalidated, while hashed /assets/* files remain freely cacheable.
    """

    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        if "text/html" in response.headers.get("content-type", ""):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
        return response


def _served_bundle_names() -> list:
    import glob
    return [os.path.basename(p) for p in glob.glob(os.path.join(frontend_dist, "assets", "index-*.js"))]


def check_frontend_freshness() -> bool:
    """Build the frontend when any build input is newer than the served bundle."""
    dist_index = os.path.join(frontend_dist, "index.html")
    frontend_dir = os.path.join(PROJECT_ROOT, "frontend")
    newest_input = 0
    excluded_dirs = {"node_modules", "dist", ".git", ".vite", "coverage"}
    for root, dirs, files in os.walk(frontend_dir):
        dirs[:] = [directory for directory in dirs if directory not in excluded_dirs]
        for f in files:
            newest_input = max(newest_input, os.path.getmtime(os.path.join(root, f)))

    stale = not os.path.exists(dist_index) or newest_input > os.path.getmtime(dist_index)
    if stale:
        logger.info("Frontend build is missing or stale; running `npm run build` in frontend/.")
        import subprocess

        try:
            subprocess.run("npm run build", cwd=frontend_dir, check=True, shell=True)
        except FileNotFoundError as e:
            raise RuntimeError("Cannot build the frontend: npm was not found on PATH.") from e
        except subprocess.CalledProcessError as e:
            raise RuntimeError("Frontend build failed; refusing to serve a stale frontend.") from e

        if not os.path.exists(dist_index):
            raise RuntimeError("Frontend build completed without producing frontend/dist/index.html.")
        if newest_input > os.path.getmtime(dist_index):
            raise RuntimeError("Frontend build is still older than its source files.")

    logger.info(f"Frontend build is fresh. Serving bundles: {_served_bundle_names()}")
    return True


# Build before mounting so even a clean checkout without frontend/dist can be served.
check_frontend_freshness()

if os.path.isdir(KARSL_ASSET_DIR):
    app.mount(
        "/api/karsl/assets",
        StaticFiles(directory=KARSL_ASSET_DIR),
        name="karsl_assets",
    )
    logger.info("Serving KArSL dataset assets from the outer platform data directory.")

for dataset_id, dataset_root in VIDEO_DATASET_ROOTS:
    if dataset_root.is_dir():
        app.mount(
            f"/api/sign-video-assets/{dataset_id}",
            StaticFiles(directory=str(dataset_root)),
            name=f"sign_video_assets_{dataset_id}",
        )
        logger.info("Serving sign-video examples from dataset %s.", dataset_id)

if os.path.exists(frontend_dist):
    app.mount("/", NoCacheStaticFiles(directory=frontend_dist, html=True), name="frontend")
    logger.info(f"Mounted frontend from: {frontend_dist} — bundles: {_served_bundle_names()}")


def _free_port(port: int, host: str = "127.0.0.1"):
    """Kill any stale process still listening on the target port."""
    import subprocess
    import time
    try:
        out = subprocess.check_output(["netstat", "-ano"], text=True, stderr=subprocess.DEVNULL)
    except Exception as e:
        logger.error(f"Could not inspect port {port}: {e}")
        return
    for line in out.splitlines():
        if f"{host}:{port}" in line and "LISTENING" in line:
            try:
                pid = int(line.split()[-1])
            except (ValueError, IndexError):
                continue
            if pid and pid != os.getpid():
                logger.warning(
                    f"Port {port} is held by stale process PID {pid} — terminating it "
                    "so this run serves the CURRENT build."
                )
                subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
                time.sleep(1)


if __name__ == "__main__":
    import uvicorn
    _free_port(8000)
    # reload=False: reload spawns a supervisor+worker on Windows and leaves
    # zombie processes that keep serving the old build on port 8000.
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)
