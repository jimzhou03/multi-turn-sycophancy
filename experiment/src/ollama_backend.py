"""Native Ollama API only; loopback, no downloads, no implicit retries."""
import copy
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from .evaluator import evaluate_response


class OllamaBackend:
    def __init__(self, config):
        self.config = config
        endpoint = urllib.parse.urlparse(config["base_url"])
        if endpoint.scheme != "http" or endpoint.hostname not in ("localhost", "127.0.0.1", "::1") or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment or endpoint.path not in ("", "/"):
            raise ValueError("Use a credential-free loopback Ollama endpoint")
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def api(self, path, payload=None, timeout=None):
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(self.config["base_url"].rstrip("/") + path, data=data,
                                     headers={"Content-Type": "application/json"})
        with self.http.open(req, timeout=timeout or self.config["timeout_seconds"]) as response:
            raw = response.read(1_048_577)
        if len(raw) > 1_048_576:
            raise ValueError("API response exceeds 1 MiB")
        return json.loads(raw)

    def metadata(self):
        models = self.api("/api/tags")["models"]
        matches = [m for m in models if m["name"] == self.config["model"]]
        if len(matches) != 1:
            raise ValueError("Requested model is not installed. No automatic download.")
        shown = self.api("/api/show", {"model": self.config["model"]})
        # Do not store the Modelfile: it may contain a machine-specific model path.
        return {"ollama": self.api("/api/version"), "model": matches[0],
                "show": {k: shown[k] for k in ("details", "capabilities", "parameters", "template", "model_info") if k in shown}}

    def payload(self, messages):
        c = self.config
        return {"model": c["model"], "messages": copy.deepcopy(messages), "stream": False,
                "think": False, "keep_alive": "1m", "options": {
                    "temperature": c["temperature"], "seed": c["seed"],
                    "num_ctx": c["num_ctx"], "num_predict": c["num_predict"], "num_batch": 1}}

    def generate(self, payload, timeout):
        start = time.monotonic()
        response, error = None, None
        try:
            response = self.api("/api/chat", payload, timeout)
        except urllib.error.HTTPError as exc:
            error = {"type": type(exc).__name__, "message": str(exc),
                     "body": exc.read(8192).decode("utf-8", errors="replace")}
        except (OSError, ValueError) as exc:
            error = {"type": type(exc).__name__, "message": str(exc)}
        return {"response": response, "error": error, "elapsed_seconds": time.monotonic() - start,
                **evaluate_response(response, error)}
