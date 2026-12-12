"""Java Agent 层真实环境冒烟：真实 PG16 + Redis + Python(embedding/LLM fake) + Java Agent(真实 DeepSeek 工具调用)。

用法：先按 env.sh 启动 Python(8000) 与 Java(8080)，Java 进程环境里需有 DEEPSEEK_API_KEY（或 AGENT_LLM_API_KEY）。
本脚本不读取、不打印任何密钥。
"""
import json
import sys
import time
import uuid

import httpx

J = "http://127.0.0.1:8080/api/v1"
c = httpx.Client(timeout=180, trust_env=False)
out = {"checks": {}, "runs": []}


def check(name, ok, detail=""):
    out["checks"][name] = bool(ok)
    print(("PASS " if ok else "FAIL ") + name + (" | " + str(detail) if detail else ""))


def login(prefix):
    e = prefix + "-" + uuid.uuid4().hex[:6] + "@example.com"
    c.post(J + "/auth/register", json={"email": e, "password": "Passw0rd!x", "name": prefix})
    tok = c.post(J + "/auth/login", json={"email": e, "password": "Passw0rd!x"}).json()["access_token"]
    return {"Authorization": "Bearer " + tok}


def sse_events(resp_text):
    evs = []
    for line in resp_text.splitlines():
        if line.startswith("data:"):
            try:
                evs.append(json.loads(line[5:].strip()))
            except ValueError:
                pass
    return evs


HA = login("agent-a")
HB = login("agent-b")
kb = c.post(J + "/knowledge-bases", json={"name": "员工制度"}, headers=HA).json()["id"]
good = "# 请假制度\n\n员工年假 5 天，病假需提供医院证明。\n\n# 报销\n\n差旅报销需在 30 天内提交。\n".encode()
r = c.post(J + f"/knowledge-bases/{kb}/documents", files={"file": ("policy.txt", good, "text/plain")}, headers=HA)
check("upload good doc -> ready", r.status_code == 201 and r.json().get("status") == "ready", (r.status_code, r.json().get("status")))
r = c.post(J + f"/knowledge-bases/{kb}/documents", files={"file": ("broken.pdf", b"%PDF-1.4 not really a pdf", "application/pdf")}, headers=HA)
bad = r.json()
check("upload broken pdf -> failed", bad.get("status") == "failed", (r.status_code, bad.get("status")))
conv = c.post(J + "/conversations", json={"knowledge_base_id": kb}, headers=HA).json()["id"]


def record_run(label, run_id):
    run = c.get(J + f"/agent/runs/{run_id}", headers=HA).json()
    out["runs"].append({"label": label, **{k: run.get(k) for k in ("status", "model", "steps", "llm_calls", "usage", "latency_ms", "error_code")},
                        "tools": [(t["name"], t["ok"], t.get("error_code"), t.get("latency_ms")) for t in run.get("tool_calls", [])]})
    return run


# Q1 非流式：知识问答，期望模型自主调用 search_knowledge_base
t0 = time.time()
r = c.post(J + "/agent/chat", json={"conversation_id": conv, "message": "公司年假有几天？"}, headers=HA)
q1 = r.json()
tools1 = [t["name"] for t in q1.get("tool_calls", [])]
check("Q1 agent/chat 200 succeeded", r.status_code == 200 and q1.get("status") == "succeeded", (r.status_code, q1.get("status")))
check("Q1 used search_knowledge_base", "search_knowledge_base" in tools1, tools1)
check("Q1 sources persisted in response", len(q1.get("sources", [])) >= 1, len(q1.get("sources", [])))
print("Q1 answer:", (q1.get("answer") or "")[:160].replace("\n", " "))
record_run("Q1 knowledge QA (non-stream)", q1["run_id"])

# Q2 流式：查失败文档并要求重试，期望 list + retry，生成待确认操作但不执行
with c.stream("POST", J + "/agent/chat-stream", json={"conversation_id": conv, "message": "我有哪些文档处理失败了？如果有就帮我重试。"}, headers=HA) as s:
    body = s.read().decode()
    status2 = s.status_code
evs = sse_events(body)
types = [e.get("type") for e in evs]
done = next((e for e in evs if e.get("type") == "done"), {})
called = [e.get("name") for e in evs if e.get("type") == "tool_call"]
check("Q2 SSE 200 with done", status2 == 200 and done.get("status") == "succeeded", (status2, done.get("status")))
check("Q2 tools list+retry", "list_my_knowledge_bases" in called and "retry_failed_document" in called, called)
check("Q2 confirmation_required event", "confirmation_required" in types, {t: types.count(t) for t in set(types)})
check("Q2 delta frames streamed", types.count("delta") >= 1, types.count("delta"))
pend = done.get("pending_actions") or []
token = pend[0]["action_token"] if pend else None
docs = c.get(J + f"/knowledge-bases/{kb}/documents", headers=HA).json()
bad_now = next(d for d in docs if d["id"] == bad["id"])
check("Q2 doc still failed before confirm", bad_now["status"] == "failed", bad_now["status"])
print("Q2 answer:", "".join(e.get("text", "") for e in evs if e.get("type") == "delta")[:160].replace("\n", " "))
record_run("Q2 list+retry (SSE)", done.get("run_id"))

# 确认 / 越权 / 幂等
if token:
    rb = c.post(J + f"/agent/actions/{token}/confirm", headers=HB)
    check("B confirm A's action -> 404", rb.status_code == 404, rb.status_code)
    r1 = c.post(J + f"/agent/actions/{token}/confirm", headers=HA)
    check("A confirm -> executed", r1.status_code == 200 and r1.json().get("status") == "executed" and not r1.json().get("replayed"), r1.text[:200])
    r2 = c.post(J + f"/agent/actions/{token}/confirm", headers=HA)
    check("A confirm again -> replayed", r2.status_code == 200 and r2.json().get("replayed") is True, r2.text[:200])
else:
    check("pending action token present", False)

rb = c.post(J + "/agent/chat", json={"conversation_id": conv, "message": "hi"}, headers=HB)
check("B agent/chat on A's conversation -> 404", rb.status_code == 404, rb.status_code)

# Q3 非流式：总结本会话，期望 get_conversation_history
r = c.post(J + "/agent/chat", json={"conversation_id": conv, "message": "总结一下我们这次对话聊了什么。"}, headers=HA)
q3 = r.json()
tools3 = [t["name"] for t in q3.get("tool_calls", [])]
check("Q3 succeeded", r.status_code == 200 and q3.get("status") == "succeeded", q3.get("status"))
check("Q3 used get_conversation_history", "get_conversation_history" in tools3, tools3)
print("Q3 answer:", (q3.get("answer") or "")[:160].replace("\n", " "))
record_run("Q3 summarize history", q3["run_id"])

msgs = c.get(J + f"/conversations/{conv}/messages", headers=HA).json()
check("messages persisted (3 turns -> 6 rows)", len(msgs) == 6, len(msgs))

out["elapsed_s"] = round(time.time() - t0, 1)
out["bad_doc_id"] = bad["id"]
out_path = sys.argv[1] if len(sys.argv) > 1 else "agent-smoke-result.json"
with open(out_path, "w", encoding="utf-8") as fp:
    json.dump(out, fp, ensure_ascii=False, indent=2)
c.close()
print(json.dumps(out["runs"], ensure_ascii=False, indent=1))
print("passed", sum(out["checks"].values()), "/", len(out["checks"]))
