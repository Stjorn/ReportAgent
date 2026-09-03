from __future__ import annotations

import hashlib
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any

import requests

import report_writer
from app_settings import (
    MAX_REPORT_QUERIES,
    NL2SQL_CONNECT_TIMEOUT_SECONDS,
    NL2SQL_READ_TIMEOUT_SECONDS,
    REPORT_QUERY_CONCURRENCY,
)
from helper import (
    _get_llm_client,
    append_unique,
    build_report_user_input,
    build_traceability_appendix,
    format_query_results,
    guess_intent_with_regex,
    looks_like_empty_result,
    looks_like_error_result,
    resolve_relative_dates,
    summarize_result_text,
)
from state import GraphState
from template_planner import (
    DEFAULT_REGION,
    extract_request_context,
    plan_template_queries,
)

LOGGER = logging.getLogger(__name__)


def intent_analysis_node(state: GraphState) -> GraphState:
    """
    节点 1：意图分析。

    目标：
    - 判断当前请求属于 query / report / other 中的哪一类。

    实现策略：
    - 主路径：直接在节点内部调用 LLM 做意图判断。
    - 兜底路径：如果 LLM 连接失败、超时、返回异常，回退到本地正则规则。

    输出约束：
    - 最终只允许写回 query / report / other 三种 meaning。
    - 如果是 query，会直接生成一条待执行查询任务。
    - 如果是 other，会提前标记 done，由写作节点兜底返回。
    """
    new = dict(state)
    new["warnings"] = list(state.get("warnings") or [])
    new["errors"] = list(state.get("errors") or [])
    new["results"] = list(state.get("results") or [])
    new["plan"] = list(state.get("plan") or [])
    new["all_queries_snapshot"] = list(state.get("all_queries_snapshot") or [])
    new["query_tasks"] = list(state.get("query_tasks") or [])
    new["evidence_summary"] = list(state.get("evidence_summary") or [])
    new["outline"] = list(state.get("outline") or [])
    new["review_retry_counts"] = dict(state.get("review_retry_counts") or {})
    goal = (new.get("goal") or "").strip()
    meaning = "other"

    if goal:
        try:
            llm, model = _get_llm_client()
            system = (
                "你是一个意图分类器。"
                "请把用户请求分类为 query、report、other 三类之一。"
                "只输出 JSON，例如 {\"intent\": \"query\"}。"
                "规则：\n"
                "- report: 用户明确要求生成、撰写、输出报告、快报、周报、月报、简报等。\n"
                "- query: 用户是在查询某个指标、站点、时间段数据或统计结果。\n"
                "- other: 空输入、闲聊、或既不是报告也不是数据查询。\n"
            )
            payload = {
                "task": "classify_intent",
                "labels": ["query", "report", "other"],
                "fewshots": [
                    {"input": "生成今天的水情日报", "intent": "report"},
                    {"input": "帮我写一份本周雨情周报", "intent": "report"},
                    {"input": "查询昨天各站点最大雨量", "intent": "query"},
                    {"input": "三峡站今天最高水位是多少", "intent": "query"},
                    {"input": "你好", "intent": "other"},
                ],
                "user_input": goal,
            }
            resp = llm.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
                temperature=0,
                response_format={"type": "json_object"},
            )
            content = (resp.choices[0].message.content or "").strip()
            obj = json.loads(content)
            meaning = str(obj.get("intent") or "").strip().lower()
            if meaning not in {"query", "report", "other"}:
                raise RuntimeError(f"Invalid intent from LLM: {meaning}")
        except Exception as exc:
            LOGGER.warning("Intent LLM unavailable; using deterministic fallback: %s", exc.__class__.__name__)
            meaning = guess_intent_with_regex(goal)

    context = extract_request_context(goal)
    new["meaning"] = meaning
    new["report_type"] = context.get("report_type")
    new["region"] = context.get("region")

    if meaning == "query":
        query = resolve_relative_dates(f"请查询：{goal}", base=datetime.now())
        new["plan"] = [query]
        new["all_queries_snapshot"] = [query]
        new["outline"] = [goal]
        new["time"] = context.get("time")
    elif meaning == "report":
        new["time"] = context.get("time")
        if not new.get("region"):
            new["region"] = DEFAULT_REGION
    elif meaning == "other":
        new["done"] = True
        new["outline"] = ["暂不支持的请求类型"]

    return new


def template_query_and_split_node(state: GraphState) -> GraphState:
    """
    节点 2：模板选择和查询拆解。

    目标：
    - 仅在 report 场景下，把“写报告”转换成“先查哪些数据”。

    实现策略：
    - 如果当前不是 report，直接透传，不做修改。
    - 如果上游已经生成过 plan，就不重复规划，只补齐快照字段。
    - 如果还没有 plan，则调用本地模板规划函数：
      1. 选模板
      2. 结合模板正文和 schema 生成自然语言查询任务
      3. 对拆出的查询做相对时间归一化

    写回字段：
    - template_name: 选中的模板名称
    - time: 从规划阶段提取出的时间提示
    - plan: 后续要交给 NL2SQL 执行的查询队列
    - all_queries_snapshot: 查询任务全量快照
    - outline: 初始报告提纲，当前直接复用查询任务列表
    """
    new = dict(state)
    new["warnings"] = list(state.get("warnings") or [])
    new["errors"] = list(state.get("errors") or [])
    new["results"] = list(state.get("results") or [])
    new["plan"] = list(state.get("plan") or [])
    new["all_queries_snapshot"] = list(state.get("all_queries_snapshot") or [])
    new["query_tasks"] = list(state.get("query_tasks") or [])
    new["evidence_summary"] = list(state.get("evidence_summary") or [])
    new["outline"] = list(state.get("outline") or [])
    new["review_retry_counts"] = dict(state.get("review_retry_counts") or {})
    if new.get("meaning") != "report":
        return new

    if new.get("plan"):
        if not new.get("all_queries_snapshot"):
            new["all_queries_snapshot"] = list(new["plan"])
        if not new.get("outline"):
            new["outline"] = list(new["plan"])
        return new

    plan_obj = plan_template_queries(
        goal=new["goal"],
        report_type=new.get("report_type"),
        time=new.get("time"),
        region=new.get("region"),
    )
    LOGGER.debug("Report query plan created with %d queries", len(plan_obj.get("queries") or []))

    queries: list[str] = []
    for item in plan_obj.get("queries") or []:
        if isinstance(item, str) and item.strip():
            queries.append(resolve_relative_dates(item.strip(), base=datetime.now()))

    new["template_name"] = plan_obj.get("template_name")
    new["template_text"] = plan_obj.get("template_text")
    new["time"] = plan_obj.get("time")
    new["region"] = plan_obj.get("region")
    new["report_type"] = plan_obj.get("report_type")
    new["query_tasks"] = list(plan_obj.get("query_tasks") or [])
    new["plan"] = list(queries)
    new["all_queries_snapshot"] = list(queries)
    new["outline"] = list(plan_obj.get("outline") or queries)
    for warning in plan_obj.get("warnings") or []:
        append_unique(new["warnings"], warning)
    return new


def scheduler_node(state: GraphState) -> GraphState:
    """
    节点 3：调度器。

    目标：
    - 从 plan 中逐条取出查询，控制图按“单条查询 -> 单次执行”的节奏推进。

    实现策略：
    - 每次进入节点都把 iterations 加一，便于观察总轮次。
    - 如果 plan 非空：
      - 取队首一条写入 current_query
      - done=False
    - 如果 plan 为空：
      - current_query=None
      - done=True，后续可进入写作阶段

    这个节点本身不做查询，也不判断结果好坏，只负责发下一条任务。
    """
    new = dict(state)
    new["iterations"] += 1

    if new.get("plan"):
        batch_size = min(REPORT_QUERY_CONCURRENCY, len(new["plan"]))
        batch = [new["plan"].pop(0) for _ in range(batch_size)]
        new["current_queries"] = batch
        new["current_query"] = batch[0]
        new["pending_review_start"] = len(new.get("results") or [])
        new["done"] = False
    else:
        new["current_query"] = None
        new["current_queries"] = []
        new["done"] = True

    return new


def _nl2sql_session_id(state: GraphState, query: str) -> str:
    base = state.get("session_id") or "default"
    if state.get("meaning") != "report":
        return base
    digest = hashlib.sha256(f"{base}\0{query}".encode()).hexdigest()[:32]
    return f"report:{digest}"


def _execute_nl2sql_query(state: GraphState, query: str) -> dict[str, Any]:
    nl2sql_url = os.getenv("NL2SQL_URL", "http://localhost:8001/nl2sql")
    try:
        headers = {"Content-Type": "application/json"}
        service_api_key = os.getenv("NL2SQL_SERVICE_API_KEY")
        if service_api_key:
            headers["X-API-Key"] = service_api_key
        response = requests.post(
            nl2sql_url,
            json={"query": query, "session_id": _nl2sql_session_id(state, query)},
            headers=headers,
            timeout=(NL2SQL_CONNECT_TIMEOUT_SECONDS, NL2SQL_READ_TIMEOUT_SECONDS),
        )
        response.raise_for_status()
        data = response.json()
        result = data.get("output")
        if result is None:
            raise ValueError("NL2SQL 响应缺少 output")
        return {"query": query, "result": str(result), "transport_status": "ok"}
    except requests.Timeout:
        return {
            "query": query,
            "result": "NL2SQL 请求超时",
            "transport_status": "error",
            "error_type": "timeout",
        }
    except requests.RequestException as exc:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        return {
            "query": query,
            "result": f"NL2SQL 服务请求失败{f'（HTTP {status_code}）' if status_code else ''}",
            "transport_status": "error",
            "error_type": "http_error",
        }
    except (ValueError, TypeError) as exc:
        return {
            "query": query,
            "result": f"NL2SQL 响应格式错误：{exc}",
            "transport_status": "error",
            "error_type": "invalid_response",
        }


def nl2sql_node(state: GraphState) -> GraphState:
    """
    节点 4：执行 NL2SQL。

    目标：
    - 把当前的 current_query 交给现有 NL2SQL 服务执行。

    实现策略：
    - 如果 current_query 为空，直接透传。
    - 如果 current_query 有值：
      - 直接调用现有 NL2SQL 服务
      - 将结果以 {query, result} 的形式追加到 results
      - 清空 current_query

    这个节点只负责执行，不负责判断结果是否为空、异常或是否需要补查。
    这些工作交给节点 5 处理。
    """
    new = dict(state)
    queries = list(new.get("current_queries") or [])
    if not queries and new.get("current_query"):
        queries = [str(new["current_query"])]
    if not queries:
        return new
    worker_count = min(REPORT_QUERY_CONCURRENCY, len(queries))
    with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="report-query") as pool:
        items = list(pool.map(lambda query: _execute_nl2sql_query(new, query), queries))
    new["results"] = list(new.get("results") or []) + items
    new["current_query"] = None
    new["current_queries"] = []
    return new


def result_review_node(state: GraphState) -> GraphState:
    """
    节点 5：结果检查 / 归纳。

    目标：
    - 检查最新一条查询结果是否可用，并把结论沉淀为可追溯信息。

    实现策略：
    - 只检查 results 中最新追加的一条，避免重复扫描全部历史结果。
    - 主路径：在节点内部调用 LLM 判断状态。
    - 兜底路径：如果 LLM 连接失败、返回异常或解析失败，回退到本地启发式规则。
    - 根据结果文本判断状态：
      - ok: 可正常作为证据
      - empty: 像空结果 / 无数据
      - error: 像异常 / 失败信息
    - 无论状态如何，都会生成一条 evidence_summary 追加到状态中。
    - 如果是 empty 或 error：
      - 当前只记录 warnings / errors
      - 不自动生成补查 query，也不回插 plan
      - 等补查策略设计清楚后再扩展

    写回字段：
    - evidence_summary
    - warnings
    - errors
    - done
    """
    new = dict(state)
    results = new.get("results") or []
    if not results:
        return new

    pending_start = max(0, int(new.get("pending_review_start", len(results) - 1)))
    if len(results) - pending_start > 1:
        complete_results = list(results)
        working = new
        for end in range(pending_start + 1, len(complete_results) + 1):
            working["results"] = complete_results[:end]
            working["pending_review_start"] = end - 1
            working = result_review_node(working)
        working["results"] = complete_results
        working["pending_review_start"] = len(complete_results)
        working["done"] = not bool(working.get("plan"))
        return working

    latest = results[-1]
    query = (latest.get("query") or "").strip()
    result_text = latest.get("result") or ""

    status = "error" if latest.get("transport_status") == "error" else "ok"
    needs_follow_up = status == "error"
    follow_up_query = None
    try:
        if status == "error":
            raise RuntimeError("transport error")
        llm, model = _get_llm_client()
        system = (
            "你是一个查询结果检查器。"
            "请根据 query 和 result 判断结果状态，只能返回 ok、empty、error 三类之一。"
            "如果补充查询能解决空结果或口径问题，可给出一条完整、可独立执行的自然语言 follow_up_query。"
            "只输出 JSON，例如 "
            "{\"status\":\"ok\",\"needs_follow_up\":false,\"follow_up_query\":null}。"
        )
        payload = {
            "task": "review_query_result",
            "labels": ["ok", "empty", "error"],
            "fewshots": [
                {
                    "query": "请查询：2025-03-01各站点最大雨量",
                    "result": "站点A 32.1mm，站点B 28.4mm，站点C 25.0mm。",
                    "output": {"status": "ok", "needs_follow_up": False},
                },
                {
                    "query": "请查询：2025-03-01三峡站超警情况",
                    "result": "未查询到相关数据。",
                    "output": {"status": "empty", "needs_follow_up": True},
                },
                {
                    "query": "请查询：2025-03-01各站点流量",
                    "result": "Traceback: SQL execution failed due to timeout.",
                    "output": {"status": "error", "needs_follow_up": True},
                },
            ],
            "query": query,
            "result": result_text,
        }
        resp = llm.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = (resp.choices[0].message.content or "").strip()
        obj = json.loads(content)
        status = str(obj.get("status") or "").strip().lower()
        needs_follow_up = bool(obj.get("needs_follow_up", False))
        raw_follow_up = obj.get("follow_up_query")
        if isinstance(raw_follow_up, str) and raw_follow_up.strip():
            follow_up_query = resolve_relative_dates(raw_follow_up.strip(), base=datetime.now())
        if status not in {"ok", "empty", "error"}:
            raise RuntimeError(f"Invalid review status from LLM: {status}")
    except Exception as exc:
        LOGGER.warning("Result review LLM unavailable; using heuristic: %s", exc.__class__.__name__)
        if looks_like_error_result(result_text):
            status = "error"
        elif looks_like_empty_result(result_text):
            status = "empty"
        else:
            status = "ok"

    evidence_item = {
        "index": len(results),
        "evidence_id": f"E{len(results)}",
        "query": query,
        "status": status,
        "result": result_text,
        "supports_conclusion": status == "ok",
    }
    new.setdefault("evidence_summary", []).append(evidence_item)

    if status == "empty":
        append_unique(new.setdefault("warnings", []), f"查询“{query}”未返回有效数据。")
    elif status == "error":
        append_unique(new.setdefault("errors", []), f"查询“{query}”执行异常：{summarize_result_text(result_text)}")

    retry_counts = new.setdefault("review_retry_counts", {})
    retries = int(retry_counts.get(query, 0))
    queued_total = len(results) + len(new.get("plan") or [])
    if needs_follow_up and retries < 1 and queued_total < MAX_REPORT_QUERIES:
        retry_query = follow_up_query or (query if status == "error" else None)
        if retry_query and retry_query != new.get("current_query"):
            new.setdefault("plan", []).insert(0, retry_query)
            new.setdefault("all_queries_snapshot", []).append(retry_query)
            retry_counts[query] = retries + 1
            append_unique(new.setdefault("warnings", []), f"查询“{query}”已安排一次受限补查。")

    new["done"] = not bool(new.get("plan"))
    new["pending_review_start"] = len(results)
    return new


def write_report_node(state: GraphState) -> GraphState:
    """
    节点 6：最终输出。

    目标：
    - 在查询阶段结束后，把当前状态整理成用户可读的最终结果。

    分两种场景：
    - query:
      - 不调用写作模型
      - 直接把 results 格式化成查询汇总
    - report:
      - 调用 report_writer.generate 生成报告正文
      - 把 queries / outline / evidence_summary / warnings / errors 一起传入

    统一追加：
    - 无论 query 还是 report，最后都会追加 traceability appendix，
      用来明确哪些结论有证据、哪些查询失败、哪些地方有风险提示。
    """
    new = dict(state)
    if not new.get("done") or new.get("final_report"):
        return new

    meaning = (new.get("meaning") or "").lower()
    all_queries = new.get("all_queries_snapshot", [])
    all_results = new.get("results", [])

    if meaning == "query":
        body = format_query_results(all_results)
        appendix = build_traceability_appendix(new)
        new["final_report"] = body if not appendix else f"{body}\n\n{appendix}"
        return new

    if meaning != "report":
        new["final_report"] = "暂不支持该类型请求。当前仅支持直接查询和生成报告。"
        return new

    user_input = build_report_user_input(new["goal"], all_queries)
    try:
        report_body = report_writer.generate(
            user_input=user_input,
            external_query_results=all_results,
            template_name=new.get("template_name"),
            report_type=new.get("report_type"),
            time=new.get("time"),
            queries=all_queries,
            outline=new.get("outline"),
            evidence_summary=new.get("evidence_summary"),
            warnings=new.get("warnings"),
            errors=new.get("errors"),
        )
    except Exception as exc:
        append_unique(
            new.setdefault("errors", []),
            f"报告写作模型不可用：{exc.__class__.__name__}",
        )
        report_body = report_writer.generate_deterministic_fallback(
            user_input=user_input,
            external_query_results=all_results,
            outline=new.get("outline") or [],
            evidence_summary=new.get("evidence_summary") or [],
        )

    appendix = build_traceability_appendix(new)
    new["final_report"] = report_body if not appendix else f"{report_body}\n\n{appendix}"
    return new
