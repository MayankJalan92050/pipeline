from __future__ import annotations

import os
import shlex
import subprocess
import sys
import threading
import time
import logging
from typing import Optional
from pathlib import Path
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv

logger = logging.getLogger(__name__)
load_dotenv(Path(__file__).resolve().parent / ".env")

# ---------------------------------------------------------------------------
# Config — all existing env vars still respected
# ---------------------------------------------------------------------------
SGLANG_BASE_URL    = os.getenv("SGLANG_BASE_URL", "http://localhost:9000")
DEFAULT_MODEL_NAME = os.getenv("LOCAL_LLM_MODEL", "Qwen/Qwen3-32B-FP8")
SGLANG_AUTO_START = os.getenv("SGLANG_AUTO_START", "true").strip().lower() == "true"
SGLANG_HOST = os.getenv("SGLANG_HOST", "0.0.0.0")
SGLANG_PORT = int(os.getenv("SGLANG_PORT", urlparse(SGLANG_BASE_URL).port or "9000"))
SGLANG_START_TIMEOUT_SECONDS = int(os.getenv("SGLANG_START_TIMEOUT_SECONDS", "900"))
SGLANG_HEALTHCHECK_SECONDS = float(os.getenv("SGLANG_HEALTHCHECK_SECONDS", "2"))
SGLANG_START_COMMAND = os.getenv("SGLANG_START_COMMAND", "").strip()
SGLANG_EXTRA_ARGS = os.getenv("SGLANG_EXTRA_ARGS", "--quantization bitsandbytes --load-format bitsandbytes").strip()
DEFAULT_MAX_NEW_TOKENS = int(os.getenv("LOCAL_LLM_MAX_NEW_TOKENS", "512"))
DEFAULT_TEMPERATURE    = float(os.getenv("LOCAL_LLM_TEMPERATURE", "0.15"))
DEFAULT_DO_SAMPLE      = os.getenv("LOCAL_LLM_DO_SAMPLE", "false").strip().lower() == "true"

# Kept for import compatibility — no longer used at runtime
DEFAULT_LOCAL_FILES_ONLY = os.getenv("LOCAL_LLM_LOCAL_FILES_ONLY", "false").strip().lower() == "true"

_DEFAULT_WRAPPER      = None
_DEFAULT_WRAPPER_LOCK = threading.Lock()
_SGLANG_PROCESS: subprocess.Popen | None = None
_SGLANG_START_LOCK = threading.Lock()


def _strip_fences(text: str) -> str:
    """Remove markdown code fences and leftover think tags."""
    text = text.strip()
    if text.startswith("```"):
        parts = text.split("```")
        # parts[1] is the content between first pair of fences
        text = parts[1] if len(parts) > 1 else text
        if text.startswith("json"):
            text = text[4:]
    # Defensive: strip any stray thinking tags SGLang might leave
    if "</think>" in text:
        text = text.split("</think>", 1)[-1]
    return text.replace("<think>", "").replace("</think>", "").strip()


def _is_local_sglang_url(base_url: str) -> bool:
    parsed = urlparse(base_url)
    return parsed.hostname in {"localhost", "127.0.0.1", "0.0.0.0", "::1"}


def _sglang_health_url(base_url: str) -> str:
    return f"{base_url.rstrip()}/v1/models"


def _is_sglang_ready(base_url: str) -> bool:
    try:
        with httpx.Client(timeout=5) as client:
            response = client.get(_sglang_health_url(base_url.rstrip("/")))
        return response.status_code < 500
    except httpx.RequestError:
        return False


def _build_sglang_command(model_name: str) -> list[str]:
    if SGLANG_START_COMMAND:
        return shlex.split(SGLANG_START_COMMAND)

    command = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model_name,
        "--host",
        SGLANG_HOST,
        "--port",
        str(SGLANG_PORT),
    ]
    if SGLANG_EXTRA_ARGS:
        command.extend(shlex.split(SGLANG_EXTRA_ARGS))
    return command


def _start_sglang_server(base_url: str, model_name: str) -> None:
    global _SGLANG_PROCESS

    if not SGLANG_AUTO_START:
        raise RuntimeError(
            f"SGLang is not reachable at {base_url}. Set SGLANG_AUTO_START=true or start SGLang manually."
        )
    if not _is_local_sglang_url(base_url):
        raise RuntimeError(
            f"SGLang auto-start is only supported for local URLs. Current SGLANG_BASE_URL={base_url}"
        )

    with _SGLANG_START_LOCK:
        if _is_sglang_ready(base_url):
            return

        if _SGLANG_PROCESS is None or _SGLANG_PROCESS.poll() is not None:
            command = _build_sglang_command(model_name)
            logger.info("Starting SGLang server: %s", " ".join(shlex.quote(part) for part in command))
            _SGLANG_PROCESS = subprocess.Popen(
                command,
                cwd=os.getcwd(),
                stdout=None,
                stderr=None,
                start_new_session=True,
            )

        deadline = time.monotonic() + SGLANG_START_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            if _is_sglang_ready(base_url):
                logger.info("SGLang server is ready at %s", base_url)
                return

            if _SGLANG_PROCESS is not None and _SGLANG_PROCESS.poll() is not None:
                raise RuntimeError(
                    f"SGLang exited before becoming ready with code {_SGLANG_PROCESS.returncode}."
                )

            time.sleep(max(SGLANG_HEALTHCHECK_SECONDS, 0.5))

    raise TimeoutError(
        f"SGLang did not become ready at {base_url} within {SGLANG_START_TIMEOUT_SECONDS} seconds."
    )


def ensure_sglang_server(base_url: str = SGLANG_BASE_URL, model_name: str = DEFAULT_MODEL_NAME) -> None:
    base_url = base_url.rstrip("/")
    if _is_sglang_ready(base_url):
        return
    _start_sglang_server(base_url, model_name)


class LocalQwenChatModel:
    """
    Drop-in replacement for the HuggingFace wrapper.
    Delegates all inference to a running SGLang server so the
    public API (generate / generate_text / get_default_qwen_model)
    is unchanged everywhere else in the codebase.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        # --- kept for signature compatibility, ignored at runtime ---
        device_map: str = "auto",
        torch_dtype: str = "auto",
        local_files_only: bool = DEFAULT_LOCAL_FILES_ONLY,
    ) -> None:
        self.model_name = model_name
        self._base_url  = SGLANG_BASE_URL.rstrip("/")
        self._chat_url  = f"{self._base_url}/v1/chat/completions"
        # No load lock needed — server is already running
        self._generate_lock = threading.Lock()  # kept for compat; httpx is thread-safe

    # ------------------------------------------------------------------
    # Compatibility shim: callers that do _ensure_loaded() still work
    # ------------------------------------------------------------------
    def _ensure_loaded(self) -> None:
        """Ensure the local SGLang server is reachable, starting it when needed."""
        ensure_sglang_server(self._base_url, self.model_name)

    # ------------------------------------------------------------------
    # Core generate — same signature as the original
    # ------------------------------------------------------------------
    def generate(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        do_sample: bool = DEFAULT_DO_SAMPLE,
    ) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        payload: dict = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_new_tokens,
            # thinking mode OFF — avoids wasting tokens on <think> blocks
            "chat_template_kwargs": {"enable_thinking": False},
        }

        # Mirror do_sample behaviour from the original wrapper
        if do_sample:
            payload["temperature"] = max(temperature, 1e-6)
        else:
            payload["temperature"] = 0        # greedy
            payload["top_p"] = 1.0

        self._ensure_loaded()

        try:
            with httpx.Client(timeout=180) as client:
                resp = client.post(self._chat_url, json=payload)
                resp.raise_for_status()

            raw = resp.json()["choices"][0]["message"]["content"]
            return _strip_fences(raw)

        except httpx.HTTPStatusError as exc:
            logger.error("SGLang HTTP error %s: %s", exc.response.status_code, exc.response.text)
            raise
        except httpx.RequestError as exc:
            logger.error("SGLang connection error: %s", exc)
            raise


# ---------------------------------------------------------------------------
# Module-level helpers — identical signatures to the original
# ---------------------------------------------------------------------------

def get_default_qwen_model() -> LocalQwenChatModel:
    global _DEFAULT_WRAPPER

    if _DEFAULT_WRAPPER is not None:
        return _DEFAULT_WRAPPER

    with _DEFAULT_WRAPPER_LOCK:
        if _DEFAULT_WRAPPER is None:
            _DEFAULT_WRAPPER = LocalQwenChatModel()
    return _DEFAULT_WRAPPER


def generate_text(
    prompt: str,
    system_prompt: Optional[str] = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    do_sample: bool = DEFAULT_DO_SAMPLE,
) -> str:
    return get_default_qwen_model().generate(
        user_prompt=prompt,
        system_prompt=system_prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=do_sample,
    )


# ---------------------------------------------------------------------------
# Smoke-test (python model.py)
# ---------------------------------------------------------------------------
def main() -> None:
    import time

    prompts = [
        "Write a Python function to check if a string is a palindrome.",
        "Extract only ICD-10 codes from: Hypertension (Primary Dx); CKD stage 3.",
    ]
    for prompt in prompts:
        print("=" * 80)
        print(f"PROMPT: {prompt}")
        t0 = time.perf_counter()
        result = generate_text(prompt)
        elapsed = time.perf_counter() - t0
        print(result)
        print(f"[{elapsed:.2f}s]")


if __name__ == "__main__":
    main()