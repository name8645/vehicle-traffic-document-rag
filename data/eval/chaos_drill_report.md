# 故障注入演练报告

通过：6/6

| 故障场景 | 结果 | 关键行为 |
|---|---|---|
| llm_timeout_502 | PASS | {"status": 200, "degraded": true, "generation_source": "fallback"} |
| stream_interrupted | PASS | {"events": ["references", "delta", "error", "done"]} |
| vlm_vram_refusal | PASS | {"free_mb": 388, "behavior": "preload_rejected"} |
| vision_tool_exception | PASS | {"status": "failed", "data": null, "evidence_ids": [], "error_code": "RUNTIMEERROR", "error_message": "工具执行失败：RuntimeErr |
| index_not_ready | PASS | {"status": 503, "envelope": true} |
| delete_busy | PASS | {"meta_retained": true, "code": 409} |
