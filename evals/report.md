# RAG Agent 检索质量评测报告

- 运行时间：2026-11-25 02:04 UTC
- 模式：离线（fake embedding / fake llm）（embedding_mode=fake, llm_mode=fake, rerank_mode=rrf, query_rewrite=离线未启用真实 LLM）
- 语料：13 篇文档 / 查询：34 条（标准 28 条 [可回答 22 / 不可回答 6]，错别字子集 6 条）
- top_k：5，chunk_size：800，chunk_overlap：100

## 检索质量（文档级，22 条标准可回答问题）

| 通道 | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | p50 (ms) | p95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 仅关键词通道 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 8.9 | 13.2 |
| 混合检索（向量 + 关键词 + RRF + 精排） | 0.500 | 0.909 | 1.000 | 0.725 | 0.795 | 14.3 | 20.0 |

## 分块策略消融（旧版段落硬切 vs 结构化递归分块）

| 策略 | 总块数 | 长文档块数 | 最大块长 | 跨章节拼接率 | 句中断裂率 | 长文档 Top-1 纯净章节命中率 |
| --- | --- | --- | --- | --- | --- | --- |
| 旧版段落硬切（legacy） | 16 | 4 | 798 | 0.125 | 1.000 | 0.000 |
| 结构化递归分块（recursive） | 17 | 5 | 666 | 0.000 | 0.000 | 0.500 |

## 条件受限改写消融（rewrite=off vs rewrite=on）

| 分组与开关 | Recall@1 | Recall@5 | MRR@5 | 不可回答零命中率 | 触发改写次数 | p50 (ms) | p95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 标准问题（关闭改写） | 0.500 | 1.000 | 0.725 | 0.000 | 0 | 14.5 | 21.7 |
| 标准问题（开启条件改写） | 0.500 | 1.000 | 0.725 | 0.000 | 0 | 14.3 | 20.0 |
| 错别字子集（关闭改写） | 0.500 | 1.000 | 0.646 | 0.000 | 0 | 14.8 | 16.4 |
| 错别字子集（开启条件改写） | 0.500 | 1.000 | 0.646 | 0.000 | 0 | 14.1 | 15.8 |

## 拒答可靠性与引用（标准问题）

| 指标 | 数值 | 说明 |
| --- | --- | --- |
| 关键词通道零命中率（不可回答） | 1.000 | 没有召回就没有可引用的内容，是拒答的前置条件 |
| 混合通道零命中率（不可回答） | 0.000 | 真实向量下，余弦相似度低于 RETRIEVAL_MIN_SIMILARITY 的候选不会返回 |
| 引用格式覆盖率（可回答） | 1.000 | 回答里是否带 [1] 引用标注 |

## 逐条明细

| ID | 分类 | 查询 | 改写后 | 期望文档 | 混合 Top-1 | 命中@5 | 延迟 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| q01 | baseline | 公司年假有多少天，可以结转吗？ | — | leave-policy.md | travel.md | ✅ | 12.2 |
| q02 | baseline | 病假需要什么证明？ | — | leave-policy.md | training.md | ✅ | 14.6 |
| q03 | baseline | 出差住宿标准和餐补是多少？ | — | expense-policy.md | expense-policy.md | ✅ | 14.3 |
| q04 | baseline | 报销流程走完多久打款？ | — | expense-policy.md | faq.md | ✅ | 13.2 |
| q05 | baseline | 新人入职要完成哪些培训？ | — | onboarding.md | training.md | ✅ | 20.0 |
| q06 | baseline | 密码长度要求是什么，生产库怎么访问？ | — | security-policy.md | security-policy.md | ✅ | 15.7 |
| q07 | baseline | 加班后调休怎么算？ | — | overtime.md | overtime.md | ✅ | 16.5 |
| q08 | baseline | 远程办公的核心会议时间是什么时候？ | — | remote-work.md | remote-work.md | ✅ | 20.1 |
| q09 | baseline | 绩效考核和奖金系数怎么挂钩？ | — | performance.md | performance.md | ✅ | 13.2 |
| q10 | baseline | 自评和绩效面谈的时间要求？ | — | performance.md | performance.md | ✅ | 16.7 |
| q11 | baseline | IT 工单多久响应？ | — | it-support.md | remote-work.md | ✅ | 14.5 |
| q12 | baseline | 学习补贴和认证考试怎么报销？ | — | training.md | engineering-handbook.md | ✅ | 13.2 |
| q13 | baseline | 出差申请和工作日志有什么要求？ | — | travel.md | it-support.md | ✅ | 16.4 |
| q14 | baseline | 每月几号发薪，工资条怎么发？ | — | salary.md | salary.md | ✅ | 14.3 |
| q15 | baseline | 门禁卡补办和停车位怎么申请？ | — | faq.md | engineering-handbook.md | ✅ | 12.4 |
| q16 | baseline | 社保和公积金的基数是怎样的？ | — | salary.md | faq.md | ✅ | 13.6 |
| q17 | baseline | 内部培训多久一次？ | — | training.md | training.md | ✅ | 14.4 |
| q18 | baseline | 出差报告和费用明细什么时候提交？ | — | travel.md | travel.md | ✅ | 12.8 |
| q19 | baseline | 公司期权的行权价怎么确定？ | — | （不可回答） | onboarding.md | — | 12.2 |
| q20 | baseline | 婚假和陪产假有多少天？ | — | （不可回答） | training.md | — | 11.9 |
| q21 | baseline | 公司有通勤班车吗？ | — | （不可回答） | leave-policy.md | — | 12.0 |
| q22 | baseline | 公司提供托育服务吗？ | — | （不可回答） | engineering-handbook.md | — | 11.9 |
| q23 | baseline | 办公室可以带宠物吗？ | — | （不可回答） | training.md | — | 10.6 |
| q24 | baseline | 有住房津贴或宿舍吗？ | — | （不可回答） | engineering-handbook.md | — | 14.8 |
| q25 | long_doc | 线上灰度发布分几个阶段，错误率超过多少会中止放量？ | — | engineering-handbook.md | it-support.md | ✅ | 13.4 |
| q26 | long_doc | 超过 100 万行的大表建索引有什么要求，破坏性删表怎么下线？ | — | engineering-handbook.md | engineering-handbook.md | ✅ | 17.9 |
| q27 | long_doc | P0 级故障要求几分钟内响应，复盘报告要在多久内完成？ | — | engineering-handbook.md | faq.md | ✅ | 12.3 |
| q28 | long_doc | 主值班人多久未确认高优告警会升级呼叫备值班人？ | — | engineering-handbook.md | engineering-handbook.md | ✅ | 14.1 |
| q29 | typo | 公司年价有多少天，可以节转吗？ | — | leave-policy.md | leave-policy.md | ✅ | 15.8 |
| q30 | typo | 出差住素标准和餐不多少？ | — | expense-policy.md | travel.md | ✅ | 14.2 |
| q31 | typo | 保销流程走完多久打宽？ | — | expense-policy.md | engineering-handbook.md | ✅ | 14.0 |
| q32 | typo | 加班后条休怎么算？ | — | overtime.md | overtime.md | ✅ | 12.3 |
| q33 | typo | 公司有通勒班车吗？ | — | （不可回答） | expense-policy.md | — | 13.1 |
| q34 | typo | 办公室可以代宠物吗？ | — | （不可回答） | faq.md | — | 11.6 |

## 结论

- 标准问题：混合检索 Recall@5 = 1.000，MRR@5 = 0.725；关键词通道 Recall@5 = 1.000。
- 分块消融：跨章节拼接率 0.125 → 0.000，句中断裂率 1.000 → 0.000，长文档 Top-1 纯净章节命中率 0.000 → 0.500。
- 条件改写消融：标准问题仅触发 0/28 次改写；错别字子集 Recall@1 0.500 → 0.500，Recall@5 1.000 → 1.000，不可回答零命中率 0.000 → 0.000。
- 离线模式用的是确定性伪向量（无语义），指标只反映管道行为；真实语义质量请配 EMBEDDING_API_KEY / LLM_API_KEY 后以 `EMBEDDING_MODE=real LLM_MODE=real` 复跑本评测。
