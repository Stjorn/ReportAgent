from __future__ import annotations

from typing import Any, TypedDict


class GraphState(TypedDict):
    """
    LangGraph 在节点之间传递的统一状态。

    字段说明：
    - goal: 用户原始输入。
    - session_id: 当前请求所属的会话，报告子查询据此派生独立会话。
    - plan: 尚未调度的查询队列，补查任务插入队首。
    - current_queries: 本轮派发给 NL2SQL 的一批查询，执行后清空。
    - current_query: 批次首条，供进度展示和兼容单条调用。
    - pending_review_start: results 中首条待复核结果的下标，从 0 开始。
    - results: 按派发顺序保存 query、result、transport_status，失败时另含 error_type。
    - iterations: 调度轮次计数，便于排查流程是否重复回环。
    - done: 是否已经没有剩余查询需要执行。
    - final_report: 最终输出文本；query 场景下是结果汇总，report 场景下是报告正文及附录。
    - all_queries_snapshot: 初始查询及随后追加的补查，记录顺序可能与实际执行顺序不同。
    - meaning: 意图分类结果，取值通常为 query / report / other。
    - template_name: 报告场景下选中的模板名称。
    - template_text: 选中模板的正文。
    - report_type: 用于选择模板和规划查询的报告类型，如日报、周报、月报。
    - region: 报告的统计区域，未指定时使用默认地区。
    - query_tasks: 规划阶段的章节目标、优先级等信息，实际调度以 plan 为准。
    - time: 从用户输入中提取到的时间提示。
    - errors: 查询或归纳阶段确认失败的问题列表。
    - warnings: 空结果、补查、口径风险等非致命提示。
    - evidence_summary: 每条结果的审核状态和原文；E1 对应 results[0]，依此类推。
    - outline: 报告提纲或查询任务纲要，供写作和最终展示使用。
    - review_retry_counts: 记录每条原始查询已经触发过几次补查，避免无限循环。
    """

    goal: str
    plan: list[str]
    current_query: str | None
    current_queries: list[str]
    pending_review_start: int
    results: list[dict[str, Any]]
    iterations: int
    done: bool
    final_report: str
    all_queries_snapshot: list[str]
    meaning: str | None
    template_name: str | None
    template_text: str | None
    report_type: str | None
    time: str | None
    region: str | None
    query_tasks: list[dict[str, Any]]
    errors: list[str]
    warnings: list[str]
    evidence_summary: list[dict[str, Any]]
    outline: list[str]
    review_retry_counts: dict[str, int]
    session_id: str
