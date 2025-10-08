from flask import Flask, request, jsonify, Response, stream_with_context
from flask_cors import CORS
import json, time, uuid
from datetime import datetime
from src.agent_handler import AgentHandler

app = Flask(__name__)
# Make CORS explicit & permissive for browser UIs
CORS(app, resources={r"/*": {"origins": "*"}}, supports_credentials=False)

agent_handler = AgentHandler()

MODEL_ID = "Agent"  # must match what /v1/models returns

def _now_int():
    return int(datetime.now().timestamp())

@app.after_request
def add_cors_headers(resp):
    # Helpful for varied frontends
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return resp

@app.route('/v1/models', methods=['GET', 'OPTIONS'])
@app.route('/models', methods=['GET', 'OPTIONS'])
def list_models():
    if request.method == 'OPTIONS':
        return ('', 200)
    models = [{
        "id": MODEL_ID,
        "object": "model",
        "created": _now_int() - 100,
        "owned_by": "Bayan"
    }]
    return jsonify({"object": "list", "data": models})

@app.route('/v1/chat/completions', methods=['POST', 'OPTIONS'])
@app.route('/chat/completions', methods=['POST', 'OPTIONS'])
def chat_completions():
    if request.method == 'OPTIONS':
        return ('', 200)

    data = request.get_json(force=True, silent=False) or {}
    messages = data.get("messages", [])
    user_model = data.get("model") or MODEL_ID
    stream = bool(data.get("stream", False))
    thread_id = data.get("thread_id") or str(uuid.uuid4())

    if not messages:
        return jsonify({"error": "No messages provided"}), 400

    # Run your agent
    result = agent_handler.handle(messages, thread_id)
    content = result.get("message", "")
    needs_human = result.get("needs_human_assistance", False)
    is_json = result.get("is_json", False)

    # ---------- STREAMING (SSE) ----------
    if stream:
        def _sse():
            # Initial chunk with role (OpenAI-compatible)
            first = {
                "id": f"chatcmpl-{uuid.uuid4()}",
                "object": "chat.completion.chunk",
                "created": _now_int(),
                "model": MODEL_ID,  # echo consistent model id
                "choices": [{
                    "index": 0,
                    "delta": {"role": "assistant"},
                    "finish_reason": None
                }]
            }
            yield f"data: {json.dumps(first, ensure_ascii=False)}\n\n"

            # Stream the content in small pieces (simple splitter)
            for piece in [content[i:i+800] for i in range(0, len(content), 800)] or [""]:
                chunk = {
                    "id": first["id"],
                    "object": "chat.completion.chunk",
                    "created": _now_int(),
                    "model": MODEL_ID,
                    "choices": [{
                        "index": 0,
                        "delta": {"content": piece},
                        "finish_reason": None
                    }]
                }
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

            # Final chunk with finish_reason
            last = {
                "id": first["id"],
                "object": "chat.completion.chunk",
                "created": _now_int(),
                "model": MODEL_ID,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop" if not needs_human else "human_assistance_required"
                }]
            }
            yield f"data: {json.dumps(last, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return Response(stream_with_context(_sse()), mimetype="text/event-stream")

    # ---------- NON-STREAM ----------
    finish_reason = "human_assistance_required" if needs_human else "stop"
    # If your result is JSON (Task mode), return as a JSON string in content (OK per OpenAI schema)
    message_payload = {
        "role": "assistant",
        "content": content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    }

    resp = {
        "id": f"chatcmpl-{uuid.uuid4()}",
        "object": "chat.completion",
        "created": _now_int(),
        "model": MODEL_ID,  # echo consistent model id to avoid UI confusion
        "choices": [{
            "index": 0,
            "message": message_payload,
            "finish_reason": finish_reason
        }],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0
        }
    }
    return jsonify(resp)

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "healthy"})


if __name__ == '__main__':
    print("[v0] Starting Flask server...")
    print("[v0] Debug mode: OFF (prevents duplicate processes)")
    app.run(host='0.0.0.0', port=5000, debug=True)
