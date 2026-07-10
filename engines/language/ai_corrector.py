"""
AirScript AI
ai_corrector.py (patched)

This file is the previously provided enhanced AICorrector with two fixes:
1. Fixed the unit-test MockClient signature in the __main__ block so the compatibility
   shim's call to client.generate(..., model=...) won't raise TypeError.
2. Optimized the `correct` method to track `used_fallback` during chunk processing
   (avoids post-hoc regex scanning of every chunk, saving CPU on large documents).

All other features remain: SDK compatibility shim, safe async generation with timeout,
chunking and reassembly, jittered backoff, local fallback, test hooks, and clean shutdown.
"""

from __future__ import annotations

import os
import re
import time
import math
import random
import threading
import concurrent.futures
from dataclasses import dataclass
from typing import Optional, Dict, Any, Callable, List

# Optional import of the modern Google GenAI SDK
try:
    from google import genai  # type: ignore
    from google.genai import types  # type: ignore
except Exception:
    genai = None
    types = None


@dataclass
class AIConfig:
    model_name: str = "gemini-2.5-flash"
    temperature: float = 0.1
    max_retries: int = 2
    timeout_sec: float = 10.0
    system_instruction: str = (
        "You are an expert OCR post-processing assistant. Your ONLY job is to take raw, messy text "
        "scanned from handwriting and clean it up. Follow these strict rules:\n"
        "1. Fix spelling, grammar, and punctuation.\n"
        "2. Preserve original line breaks and layout when appropriate.\n"
        "3. Preserve capitalization of names and acronyms.\n"
        "4. DO NOT change numbers or math unless it is an obvious OCR artifact.\n"
        "5. DO NOT hallucinate missing words or add new information.\n"
        "6. Return ONLY the plain corrected text. No markdown, no explanations."
    )
    max_input_chars: int = 4000  # chunking threshold
    safety_profile: Optional[Dict[str, Any]] = None  # optional safety overrides


class AICorrector:
    def __init__(self, config: Optional[AIConfig] = None, logger: Optional[Callable[[str], None]] = None):
        self.config = config or AIConfig()
        self.logger = logger or (lambda *_: None)
        self.available = False
        self.client = None

        # Thread pool for SDK calls and async tasks
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        self._executor_lock = threading.Lock()

        # Allow injection for tests
        self._injected_client = None

        # Initialize SDK client if possible
        self._init_client()

    # -------------------------
    # Initialization & SDK shim
    # -------------------------
    def _init_client(self):
        if genai is None:
            self.logger("[AI] google-genai SDK not installed; AI disabled.")
            self.available = False
            return

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            self.logger("[AI] GEMINI_API_KEY not set; AI disabled.")
            self.available = False
            return

        try:
            # Modern SDK: genai.Client(api_key=...)
            try:
                self.client = genai.Client(api_key=api_key)
            except TypeError:
                # Some SDK versions expect genai.Client() then set api_key
                self.client = genai.Client()
                try:
                    self.client.api_key = api_key  # type: ignore
                except Exception:
                    pass

            # Build a default generation config if types available
            if types is not None:
                safety_settings = []
                if self.config.safety_profile:
                    for cat, thr in self.config.safety_profile.items():
                        try:
                            safety_settings.append(types.SafetySetting(category=cat, threshold=thr))
                        except Exception:
                            pass
                else:
                    try:
                        safety_settings = [
                            types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_NONE"),
                            types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_NONE"),
                            types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_NONE"),
                            types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="BLOCK_NONE"),
                        ]
                    except Exception:
                        safety_settings = []

                try:
                    self._gen_config = types.GenerateContentConfig(
                        temperature=self.config.temperature,
                        system_instruction=self.config.system_instruction,
                        safety_settings=safety_settings,
                    )
                except Exception:
                    self._gen_config = {
                        "temperature": self.config.temperature,
                        "system_instruction": self.config.system_instruction,
                        "safety_settings": safety_settings,
                    }
            else:
                self._gen_config = {
                    "temperature": self.config.temperature,
                    "system_instruction": self.config.system_instruction,
                }

            self.available = True
            self.logger("✓ AI Corrector initialized.")
        except Exception as e:
            self.available = False
            self.logger(f"[AI] Initialization failed: {e}")

    # -------------------------
    # Public API
    # -------------------------
    def inject_client_for_tests(self, client):
        """
        Inject a mock client for unit tests. Marks the corrector as available.
        """
        self.client = client
        self._injected_client = client
        self.available = True

    def correct(self, text: str) -> Dict[str, Any]:
        """
        Synchronous correction entrypoint. Returns a rich result dict.
        Optimized: tracks used_fallback during chunk processing to avoid extra regex passes.
        """
        start = time.perf_counter()
        if not self._is_worth_correcting(text):
            cleaned = self._local_cleanup(text)
            return self._build_result(False, text, cleaned, start, "Bypassed: Not worth correcting", used_fallback=True)

        if not self.available or self.client is None:
            cleaned = self._local_cleanup(text)
            return self._build_result(False, text, cleaned, start, "AI unavailable; used local fallback", used_fallback=True)

        # Chunk input if too long
        chunks = self._chunk_text(text, self.config.max_input_chars)
        corrected_chunks: List[str] = []
        last_error = ""
        used_fallback = False  # Track fallback usage directly to avoid post-processing regex

        for chunk in chunks:
            attempt = 0
            while attempt <= self.config.max_retries:
                try:
                    response = self._generate_with_timeout(chunk)
                    extracted = self._extract_text(response)
                    if extracted is None:
                        raise RuntimeError("Empty AI response")
                    validated = self._validate_response(extracted)
                    corrected_chunks.append(validated)
                    break
                except Exception as e:
                    last_error = self._classify_error(e)
                    # If rate limit, apply jittered backoff
                    if "Rate Limit" in last_error or "quota" in last_error.lower():
                        backoff = 0.5 * (2 ** attempt) + random.uniform(0, 0.5)
                        time.sleep(backoff)
                    else:
                        time.sleep(0.25 * (2 ** attempt))
                    attempt += 1
            else:
                # exhausted attempts for this chunk -> fallback
                cleaned = self._local_cleanup(chunk)
                corrected_chunks.append(cleaned)
                used_fallback = True

        corrected_text = "\n\n".join(corrected_chunks)
        success = True if corrected_text and not used_fallback else False
        return self._build_result(success, text, corrected_text, start, last_error, used_fallback=used_fallback)

    def correct_async(self, text: str, callback: Callable[[Dict[str, Any]], None]):
        """
        Asynchronous correction that invokes callback(result) when done.
        """
        if not text:
            callback(self._build_result(False, text, "", time.perf_counter(), "Empty input", used_fallback=True))
            return

        def task():
            try:
                res = self.correct(text)
            except Exception as e:
                res = self._build_result(False, text, self._local_cleanup(text), time.perf_counter(), f"Exception: {e}", used_fallback=True)
            callback(res)

        # Submit to executor
        with self._executor_lock:
            try:
                self._executor.submit(task)
            except Exception:
                # If executor is shutdown, fallback synchronously
                callback(self._build_result(False, text, self._local_cleanup(text), time.perf_counter(), "Executor unavailable", used_fallback=True))

    # -------------------------
    # Internal SDK call & timeout handling
    # -------------------------
    def _generate_with_timeout(self, prompt: str):
        """
        Submits the SDK call to the thread pool and enforces a timeout.
        Supports multiple genai client shapes via a compatibility shim.
        Raises TimeoutError on timeout, or propagates SDK exceptions.
        """
        if self.client is None:
            raise RuntimeError("AI client not initialized")

        def sdk_call():
            # Compatibility shim: try common client methods in order
            try:
                # Preferred modern API: client.models.generate_content(...)
                if hasattr(self.client, "models") and hasattr(self.client.models, "generate_content"):
                    try:
                        return self.client.models.generate_content(
                            model=self.config.model_name,
                            contents=prompt,
                            config=self._gen_config
                        )
                    except TypeError:
                        return self.client.models.generate_content(prompt)
                # Older API: client.generate(...)
                if hasattr(self.client, "generate"):
                    try:
                        # pass model if accepted; compatibility shim will ignore unknown kwargs in some mocks
                        return self.client.generate(prompt=prompt, model=self.config.model_name, **(self._gen_config if isinstance(self._gen_config, dict) else {}))
                    except TypeError:
                        # fallback to positional
                        return self.client.generate(prompt)
                # Another variant: client.generate_text(...)
                if hasattr(self.client, "generate_text"):
                    return self.client.generate_text(model=self.config.model_name, input=prompt)
                # Last resort: call client directly if callable
                if callable(self.client):
                    return self.client(prompt)
                raise RuntimeError("Unsupported genai client interface")
            except Exception:
                raise

        with self._executor_lock:
            future = self._executor.submit(sdk_call)
        try:
            result = future.result(timeout=self.config.timeout_sec)
            return result
        except concurrent.futures.TimeoutError:
            try:
                future.cancel()
            except Exception:
                pass
            raise TimeoutError("AI request timed out")
        except Exception:
            raise

    # -------------------------
    # Response normalization
    # -------------------------
    def _extract_text(self, response) -> Optional[str]:
        """
        Normalize various SDK response shapes into a single text string.
        """
        if response is None:
            return None

        if hasattr(response, "text") and isinstance(response.text, str) and response.text.strip():
            return response.text.strip()

        if hasattr(response, "output_text") and isinstance(response.output_text, str) and response.output_text.strip():
            return response.output_text.strip()

        if hasattr(response, "output") and isinstance(response.output, (list, tuple)) and response.output:
            first = response.output[0]
            for attr in ("content", "text", "output_text"):
                if hasattr(first, attr):
                    val = getattr(first, attr)
                    if isinstance(val, str) and val.strip():
                        return val.strip()
            if isinstance(first, dict):
                for key in ("content", "text", "output_text"):
                    if key in first and isinstance(first[key], str) and first[key].strip():
                        return first[key].strip()

        for candidate_field in ("candidates", "choices", "outputs"):
            if hasattr(response, candidate_field):
                seq = getattr(response, candidate_field)
                if isinstance(seq, (list, tuple)) and seq:
                    first = seq[0]
                    if isinstance(first, dict):
                        for key in ("content", "text"):
                            if key in first and isinstance(first[key], str) and first[key].strip():
                                return first[key].strip()
                    elif hasattr(first, "content") and isinstance(first.content, str) and first.content.strip():
                        return first.content.strip()
                    elif hasattr(first, "text") and isinstance(first.text, str) and first.text.strip():
                        return first.text.strip()

        if hasattr(response, "result") and isinstance(response.result, (list, tuple)) and response.result:
            r0 = response.result[0]
            if isinstance(r0, dict):
                for key in ("content", "text"):
                    if key in r0 and isinstance(r0[key], str) and r0[key].strip():
                        return r0[key].strip()

        try:
            s = str(response)
            if len(s) < 10000 and any(c.isalnum() for c in s):
                return s.strip()
        except Exception:
            pass

        return None

    # -------------------------
    # Heuristics & Helpers
    # -------------------------
    def _is_worth_correcting(self, text: str) -> bool:
        if not text or len(text.strip()) < 2:
            return False
        if not any(c.isalnum() for c in text):
            return False
        return True

    def _local_cleanup(self, text: str) -> str:
        if not text:
            return ""
        t = re.sub(r'[ \t]+', ' ', text)
        t = re.sub(r'([,.;:!?])\1+', r'\1', t)
        lines = [ln.rstrip() for ln in t.splitlines()]
        return "\n".join(lines).strip()

    def _validate_response(self, text: str) -> str:
        if not text:
            return ""
        s = text.strip()
        if s.startswith("```") and s.endswith("```"):
            parts = s.split("\n")
            if len(parts) >= 3:
                s = "\n".join(parts[1:-1])
        m = re.match(r'^(Here is|Here\'s|Below is|Corrected text[:\-])\s*[:\-]?\s*(.*)', s, flags=re.I | re.S)
        if m:
            s = m.group(2).strip()
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            s = s[1:-1].strip()
        s = re.sub(r'^\s*#{1,6}\s*', '', s)
        return s.strip()

    def _classify_error(self, e: Exception) -> str:
        msg = str(e).lower()
        if isinstance(e, TimeoutError) or "timeout" in msg:
            return "Network Timeout"
        if "401" in msg or "unauthorized" in msg or "invalid api key" in msg:
            return "Authentication Error"
        if "429" in msg or "quota" in msg or "rate limit" in msg:
            return "Rate Limit / Quota Exceeded"
        return f"API Error: {type(e).__name__}"

    def _chunk_text(self, text: str, max_chars: int) -> List[str]:
        if not text:
            return []
        paragraphs = re.split(r'\n\s*\n', text)
        chunks: List[str] = []
        for p in paragraphs:
            p = p.strip()
            if not p:
                continue
            if len(p) <= max_chars:
                chunks.append(p)
                continue
            lines = p.splitlines()
            cur = []
            cur_len = 0
            for ln in lines:
                ln_len = len(ln) + 1
                if cur_len + ln_len <= max_chars:
                    cur.append(ln)
                    cur_len += ln_len
                else:
                    if cur:
                        chunks.append("\n".join(cur))
                    cur = [ln]
                    cur_len = ln_len
            if cur:
                chunks.append("\n".join(cur))
        return chunks

    def _is_ai_like(self, text: str) -> bool:
        if not text:
            return False
        words = re.findall(r'\w+', text)
        return len(words) > 1 and any(c in text for c in ".,")

    def _build_result(self, success: bool, original: str, corrected: str, start_time: float, error: str = "", used_fallback: bool = False) -> Dict[str, Any]:
        duration_ms = (time.perf_counter() - start_time) * 1000.0
        return {
            "success": bool(success),
            "used_fallback": bool(used_fallback),
            "original_text": original,
            "corrected_text": corrected,
            "duration_ms": round(duration_ms, 2),
            "error": error
        }

    # -------------------------
    # Lifecycle
    # -------------------------
    def available_status(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "model": self.config.model_name,
            "sdk_installed": genai is not None
        }

    def shutdown(self, wait: bool = True):
        """
        Cleanly shuts down the background executor.
        If wait=False, pending tasks may be cancelled.
        """
        with self._executor_lock:
            try:
                self._executor.shutdown(wait=wait)
            except Exception:
                pass


# -------------------------
# Minimal unit-style assertions for smoke testing
# -------------------------
if __name__ == "__main__":
    # Basic smoke tests for local fallback and chunking logic
    cfg = AIConfig(max_input_chars=120)
    ac = AICorrector(config=cfg, logger=print)

    # Test local cleanup bypass
    short = "!!!@@@"
    res = ac.correct(short)
    assert res["used_fallback"] is True and res["corrected_text"] == "", "Expected fallback for garbage input"

    # Test local cleanup on simple text
    messy = "This   is   a   test,,,   with   extra   spaces!!!\n\nNew paragraph."
    res2 = ac.correct(messy)
    assert isinstance(res2["corrected_text"], str)

    # Test chunking: create a long paragraph > max_input_chars
    long_para = "Line " + "\n".join(["word"] * 200)
    chunks = ac._chunk_text(long_para, 120)
    assert len(chunks) >= 2

    # Test injection for unit tests (mock client)
    class MockResp:
        def __init__(self, text):
            self.text = text

    class MockClient:
        # Accepts model kwarg safely to match shim's call signature
        def generate(self, prompt=None, model=None, **kwargs):
            target_text = prompt if prompt is not None else kwargs.get("input", "empty")
            return MockResp(target_text + " [corrected]")

        # Provide alternative shapes the shim might try
        class models:
            @staticmethod
            def generate_content(model=None, contents=None, config=None):
                return MockResp((contents or "") + " [corrected]")

    mock = MockClient()
    ac.inject_client_for_tests(mock)
    out = ac.correct("hello world")
    assert out["corrected_text"].endswith("[corrected]"), "Mock client transformation failed to verify"

    ac.shutdown(wait=True)
    print("ai_corrector.py self-test passed.")
