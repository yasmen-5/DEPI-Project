"""
Model loader and registry.

Discovers, imports, and registers user-supplied recognition models configured in
`backend/config/models.py`.

Ensures:
  - Every enabled model is visible in the registry.
  - Models can be loaded on demand without blocking application startup.
  - Failures in one model do not prevent other models from loading.
  - An empty configuration loads smoothly with zero models.
"""
import os
import sys
import importlib.util
import inspect
import logging
import threading
import time
from typing import Callable, Dict, Optional, List, Set

from backend.registry.interface import RecognitionModel
from backend.config.models import MODELS
from backend.config.storage import PROJECT_ROOT as STORAGE_PROJECT_ROOT

logger = logging.getLogger(__name__)

PROJECT_ROOT = str(STORAGE_PROJECT_ROOT)


class ModelRegistry:
    """Registry for loaded models and models that can be loaded on demand."""

    def __init__(self):
        self._models: Dict[str, RecognitionModel] = {}
        self._loaders: Dict[str, Callable[[], RecognitionModel]] = {}
        self._load_locks: Dict[str, threading.Lock] = {}
        self._load_locks_lock = threading.Lock()

    def register(self, model: RecognitionModel) -> None:
        self._models[model.model_id] = model
        logger.info(f"Registered recognition model: {model.model_id}")

    def register_lazy(
        self,
        model_id: str,
        loader: Callable[[], RecognitionModel],
        config: Optional[Dict] = None,
        input_type: str = "individual_frame",
    ) -> None:
        """Register a model description without importing or initializing its weights."""
        self._loaders[model_id] = loader
        self.register(UnloadedRecognitionModel(
            model_id=model_id,
            load_error="Select this model to load its weights.",
            config=config,
            input_type=input_type,
            status="not_loaded",
        ))

    def ensure_loaded(self, model_id: str) -> Optional[RecognitionModel]:
        """Load a lazily registered model once; retain explicit failures for the API."""
        model = self._models.get(model_id)
        if model is None or getattr(model, "is_ready", True):
            return model

        loader = self._loaders.get(model_id)
        if loader is None:
            return model

        with self._load_locks_lock:
            load_lock = self._load_locks.setdefault(model_id, threading.Lock())
        with load_lock:
            model = self._models.get(model_id)
            if model is None or getattr(model, "is_ready", True):
                return model

            started = time.perf_counter()
            try:
                loaded_model = loader()
                loaded_model.load_duration_ms = round(
                    (time.perf_counter() - started) * 1000.0, 2
                )
                self.register(loaded_model)
                return loaded_model
            except Exception as error:
                duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
                logger.exception("Could not load recognition model '%s'.", model_id)
                failed_model = UnloadedRecognitionModel(
                    model_id=model_id,
                    load_error=str(error),
                    config=getattr(model, "config", {}),
                    input_type=getattr(model, "_input_type", "individual_frame"),
                    status="load_failed",
                    failure_type=classify_model_load_error(error),
                )
                failed_model.load_duration_ms = duration_ms
                self.register(failed_model)
                return failed_model

    def unregister(self, model_id: str) -> bool:
        if model_id in self._models:
            del self._models[model_id]
            self._loaders.pop(model_id, None)
            logger.info(f"Unregistered recognition model: {model_id}")
            return True
        return False

    def get(self, model_id: str) -> Optional[RecognitionModel]:
        return self._models.get(model_id)

    def all(self) -> Dict[str, RecognitionModel]:
        return dict(self._models)

    def ids(self) -> List[str]:
        return list(self._models.keys())

    def __len__(self) -> int:
        return len(self._models)


class UnloadedRecognitionModel(RecognitionModel):
    """
    Placeholder adapter for an enabled model in `backend/config/models.py` whose
    weights are not trained yet or failed to load. Keeps the model visible in
    GET /api/models while returning a clear ERROR prediction if invoked.
    """

    is_ready: bool = False

    def __init__(
        self,
        model_id: str,
        load_error: str,
        config: Optional[Dict] = None,
        input_type: str = "individual_frame",
        status: str = "unavailable",
        failure_type: Optional[str] = None,
    ):
        super().__init__(config)
        self._model_id = model_id
        self.load_error = load_error
        self._input_type = input_type
        self.load_status = status
        self.failure_type = failure_type

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def input_spec(self):
        spec = super().input_spec
        spec.input_type = self._input_type
        return spec

    def predict(self, model_input):
        from backend.registry.interface import Prediction
        return Prediction.error(self._model_id, f"Model not loaded: {self.load_error}")


def _register_unloaded(
    registry: ModelRegistry,
    cfg: Dict,
    error_msg: str,
    status: str = "unavailable",
    failure_type: Optional[str] = None,
) -> None:
    model_id = cfg.get("id")
    if not model_id:
        return
    placeholder = UnloadedRecognitionModel(
        model_id=model_id,
        load_error=error_msg,
        config=cfg.get("config", {}),
        input_type=cfg.get("input", "individual_frame"),
        status=status,
        failure_type=failure_type,
    )
    registry.register(placeholder)


def classify_model_load_error(error: Exception) -> str:
    """Classify a model load failure without hiding its original message."""
    message = str(error).lower()
    if isinstance(error, ModuleNotFoundError):
        return "missing_dependency"
    if isinstance(error, ImportError):
        incompatibility_markers = (
            "cannot import name",
            "dll load failed",
            "undefined symbol",
            "compiled against",
            "version conflict",
            "operator ",
        )
        if any(marker in message for marker in incompatibility_markers):
            return "incompatible_framework"
        return "missing_dependency"
    if isinstance(error, FileNotFoundError):
        return "missing_checkpoint"

    missing_checkpoint_markers = (
        "no fine-tuned weights",
        "no trained weights",
        "missing fine-tuned weights",
        "missing trained weights",
        "missing checkpoint",
        "checkpoint not found",
        "weights not found",
    )
    if any(marker in message for marker in missing_checkpoint_markers):
        return "missing_checkpoint"

    incompatible_checkpoint_markers = (
        "size mismatch",
        "missing key(s)",
        "unexpected key(s)",
        "error(s) in loading state_dict",
        "incompatible checkpoint",
        "checkpoint is incompatible",
    )
    if any(marker in message for marker in incompatible_checkpoint_markers):
        return "incompatible_checkpoint"

    framework_markers = (
        "version conflict",
        "unsupported version",
        "compiled against",
        "undefined symbol",
        "dll load failed",
        "operator torchvision::",
    )
    if any(marker in message for marker in framework_markers):
        return "incompatible_framework"

    return "initialization_failed"


def _instantiate_model(cfg: Dict) -> RecognitionModel:
    model_id = cfg["id"]
    model_dir = os.path.join(PROJECT_ROOT, cfg["path"])
    entry_file = os.path.join(model_dir, cfg.get("entry_point", "model.py"))

    if not os.path.exists(entry_file):
        raise FileNotFoundError(f"Model entry point does not exist: {entry_file}")

    module_name = f"user_model_{model_id}"
    spec = importlib.util.spec_from_file_location(module_name, entry_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module specification from {entry_file}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    target_class = next(
        (
            obj for _, obj in inspect.getmembers(module, inspect.isclass)
            if issubclass(obj, RecognitionModel) and obj is not RecognitionModel
        ),
        None,
    )
    if target_class is None:
        raise TypeError(f"No RecognitionModel subclass found in {entry_file}")

    return target_class(cfg.get("config", {}))


def load_models(
    *,
    lazy: bool = False,
    startup_model_ids: Optional[Set[str]] = None,
) -> ModelRegistry:
    """
    Register enabled models from backend/config/models.py.

    By default, all models are loaded eagerly for compatibility with callers that
    expect the previous behavior. When lazy=True, only startup_model_ids are loaded;
    all other valid models are registered and loaded when explicitly selected.

    Returns:
        Populated ModelRegistry (including placeholders for models missing weights).
    """
    registry = ModelRegistry()

    if not MODELS:
        logger.info("No models registered in backend/config/models.py. Platform running in media-only mode.")
        return registry

    startup_model_ids = startup_model_ids or set()
    for cfg in MODELS:
        if not isinstance(cfg, dict):
            logger.warning(f"Invalid model config entry: {cfg}. Must be a dict.")
            continue

        if not cfg.get("enabled", True):
            logger.info(f"Model '{cfg.get('id')}' is disabled in configuration. Skipping.")
            continue

        model_id = cfg.get("id")
        rel_path = cfg.get("path")
        entry_point = cfg.get("entry_point", "model.py")

        if not model_id or not rel_path:
            logger.error(f"Model entry missing 'id' or 'path': {cfg}")
            continue

        model_dir = os.path.join(PROJECT_ROOT, rel_path)
        entry_file = os.path.join(model_dir, entry_point)

        if not os.path.exists(entry_file):
            msg = f"Model entry point does not exist: {entry_file}"
            logger.error(f"{msg} for model '{model_id}'")
            _register_unloaded(
                registry,
                cfg,
                msg,
                failure_type="initialization_failed",
            )
            continue

        if lazy and model_id not in startup_model_ids:
            registry.register_lazy(
                model_id,
                lambda model_cfg=dict(cfg): _instantiate_model(model_cfg),
                config=cfg.get("config", {}),
                input_type=cfg.get("input", "individual_frame"),
            )
            continue

        try:
            started = time.perf_counter()
            instance = _instantiate_model(cfg)
            instance.load_duration_ms = round(
                (time.perf_counter() - started) * 1000.0, 2
            )
            registry.register(instance)

        except Exception as e:
            logger.warning(f"Model '{model_id}' registered as unloaded ({e})")
            _register_unloaded(
                registry,
                cfg,
                str(e),
                status="load_failed",
                failure_type=classify_model_load_error(e),
            )

    return registry
