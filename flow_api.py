"""
流程图生成服务
使用与 policy_api 相同的知识库与向量检索逻辑，
根据用户问题返回 Mermaid 流程图代码。
"""

import io
import os
import re
import time
from typing import Optional, List, Tuple

from contextlib import asynccontextmanager, redirect_stdout, redirect_stderr

import ollama
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# 复用 policy_api 中的配置与检索逻辑
from policy_api import (  # type: ignore
    _open_vector_table_if_exists,
    _ensure_vector_table,
    retrieve_relevant_content,
    TOP_K,
)

# 与 policy_api 保持一致的 HuggingFace 镜像配置，避免外网超时
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_MIRROR", "https://hf-mirror.com")
os.environ.setdefault(
    "HUGGINGFACE_HUB_CACHE",
    os.path.join(os.path.expanduser("~"), ".cache", "huggingface"),
)
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "300")


FLOW_MODEL_NAME = os.environ.get(
    "FLOW_MODEL_NAME", "deepseek-r1:32b-qwen-distill-fp16"
)
FLOW_MODEL_MAX_ATTEMPTS = int(os.environ.get("FLOW_MODEL_MAX_ATTEMPTS", "4"))

_VECTOR_TABLE_CACHE = None


def _silent_call(func, *args, **kwargs):
    buffer_out = io.StringIO()
    buffer_err = io.StringIO()
    with redirect_stdout(buffer_out), redirect_stderr(buffer_err):
        return func(*args, **kwargs)


class FlowRequest(BaseModel):
    question: str
    top_k: Optional[int] = None


def _build_mermaid_prompt(question: str, relevant_chunks: List[str]) -> str:
    context = "\n\n".join(
        [f"【相关知识】{chunk}" for chunk in relevant_chunks]
    ) or "【相关知识】暂无可用知识"

    prompt = f"""你是一名高校政策信息梳理专家，需要把【相关知识】与用户问题整合为一段政策摘要以及对应的 Mermaid 信息图源码。
目标是帮助读者快速理解政策要点、角色分工、材料要求、关键时间节点等信息；如资料不完整，可结合高校常见做法做出合理补充，使整体叙述连贯完备。

请严格遵循：
1. 输出格式仅包含两部分：
   总结：若干条目或段落（可使用编号或换行），概括政策要点。
   ```mermaid
   flowchart TD
   ...
   ```
2. Mermaid 部分必须以 `flowchart TD` 开头，不得添加额外说明文字或 Markdown；除上述格式外不输出其它内容。
3. 可将政策信息拆分为主题模块或分节说明，节点使用简洁中文描述，可包含【对象】【条件】【材料】【责任主体】等提示。
4. 若缺少确切流程，可使用信息说明型节点（例：`A[申请条件：近两学期无挂科]`、`B[材料：个人总结、成绩单复印件]`），必要时结合常识补齐合乎情理的细节。
5. 可使用子图或分层结构，如 `subgraph` 或 `-->` 连接，体现主线逻辑，但无需强制形成完整审批链，只需逻辑清晰。
6. 变量名、箭头保持一致；不要输出“未知”“缺失”等字样，应给出最合理的推断说明。

【相关知识】
{context}

【用户问题】
{question}
"""
    return prompt


def _sanitize_mermaid(raw: str) -> str:
    """去除模型输出中的辅助标记，仅保留 Mermaid 源码。"""
    if not raw:
        return ""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.IGNORECASE)
    code_block = re.search(r"```mermaid([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if code_block:
        cleaned = code_block.group(1)
    cleaned = re.sub(r"```", "", cleaned)
    return cleaned.strip()


def _extract_summary_and_mermaid(raw: str) -> Tuple[str, str]:
    if not raw:
        return "", ""

    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.IGNORECASE).strip()

    mermaid_code = ""
    summary_part = cleaned

    code_block = re.search(r"```mermaid([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if code_block:
        mermaid_code = code_block.group(1).strip()
        summary_part = cleaned[: code_block.start()].strip()
    else:
        flowchart_match = re.search(r"(flowchart\s+TD[\s\S]*)", cleaned, flags=re.IGNORECASE)
        if flowchart_match:
            mermaid_code = flowchart_match.group(1).strip()
            summary_part = cleaned[: flowchart_match.start()].strip()

    summary_part = re.sub(r"^总结[:：]?", "", summary_part, flags=re.IGNORECASE).strip()
    summary_part = summary_part or "本事项暂无更多公开细则，请联系学院或学生处获取最新指南。"

    return summary_part, mermaid_code


def _validate_mermaid(code: str) -> Tuple[bool, str]:
    """对 Mermaid 代码做轻量语法校验，返回 (是否通过, 失败原因)。"""
    if not code.strip():
        return False, "输出为空"

    lines = [line for line in code.splitlines() if line.strip()]
    if not lines:
        return False, "未检测到有效内容"

    first_line = lines[0].strip().lower()
    if not first_line.startswith("flowchart"):
        return False, "首行必须以 flowchart 开头"

    if "```" in code:
        return False, "输出中包含 Markdown 代码块标记"

    brackets = [("(", ")"), ("[", "]"), ("{", "}"), ("`", "`")]
    for left, right in brackets:
        if code.count(left) != code.count(right):
            return False, f"符号 {left} 与 {right} 未成对出现"

    arrow_pattern = re.compile(r"--(>|\.|\||\*)")
    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith(("%%", "classDef", "linkStyle", "style")):
            continue
        if "--" in stripped and not arrow_pattern.search(stripped):
            return False, f"第 {idx} 行连线语法不正确"

    return True, ""


MERMAID_RETRY_GUIDE = (
    "请严格遵守输出格式：先给出“总结：”段落，随后输出 `flowchart TD` 开头的 Mermaid 源码。"
)


def _call_ollama_mermaid(question: str, relevant_chunks: List[str]) -> Tuple[str, str]:
    prompt = _build_mermaid_prompt(question, relevant_chunks)
    use_model = FLOW_MODEL_NAME.strip()
    messages = [{"role": "user", "content": prompt}]
    last_error = ""

    for attempt in range(1, FLOW_MODEL_MAX_ATTEMPTS + 1):
        try:
            response = ollama.chat(
                model=use_model,
                messages=messages,
                options={"temperature": 0.2},
            )
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"模型调用失败：{e}") from e

        raw_output = response.get("message", {}).get("content", "").strip()
        if not raw_output:
            last_error = "模型未返回任何内容"
            messages.append(
                {
                    "role": "user",
                    "content": "上次未返回任何内容，请仅输出合法的 Mermaid 源码。",
                }
            )
            continue

        summary_text, mermaid_code = _extract_summary_and_mermaid(raw_output)
        sanitized_code = _sanitize_mermaid(raw_output)
        if sanitized_code:
            mermaid_code = sanitized_code
        is_valid, reason = _validate_mermaid(mermaid_code)
        if is_valid:
            return summary_text, mermaid_code

        last_error = reason
        messages.append(
            {
                "role": "user",
                "content": (
                    f"⚠️ 上次输出未通过校验：{reason}。{MERMAID_RETRY_GUIDE}"
                ),
            }
        )

    raise HTTPException(
        status_code=502,
        detail=f"模型多次输出无效 Mermaid 代码：{last_error}",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """服务生命周期：启动时预加载向量表。"""
    global _VECTOR_TABLE_CACHE
    try:
        print("🚀 流程图服务启动：尝试复用向量库和嵌入模型…")
        preload_start = time.time()
        table = _silent_call(_ensure_vector_table)
        if table is not None:
            _VECTOR_TABLE_CACHE = table
            opened_table = _silent_call(_open_vector_table_if_exists)
            if opened_table is not None:
                _VECTOR_TABLE_CACHE = opened_table
        if table is not None:
            print("✅ 向量库已就绪，正在进行模型预热…")
            try:
                warmup_q = "流程图预热：请简述国家奖学金的办理步骤"
                _silent_call(retrieve_relevant_content, warmup_q, _VECTOR_TABLE_CACHE)
                print("✅ 嵌入模型预热完成")
            except Exception as warm_err:
                print(f"⚠️ 模型预热失败：{warm_err}")
        else:
            print("⚠️ 未发现向量库，调用时将仅使用模型自有知识")
        print(f"⏱️ 启动初始化耗时 {time.time() - preload_start:.2f}s")
    except Exception as e:
        print(f"⚠️ 启动阶段忽略错误：{e}")
    yield
    print("🛑 流程图服务停止")


app = FastAPI(title="Policy Flowchart API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/api/flowchart")
def generate_flowchart(data: FlowRequest):
    question = (data.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="question 不能为空")

    global TOP_K
    global _VECTOR_TABLE_CACHE
    original_top_k = TOP_K
    try:
        if data.top_k and isinstance(data.top_k, int) and data.top_k > 0:
            TOP_K = data.top_k

        if _VECTOR_TABLE_CACHE is None:
            table = _silent_call(_ensure_vector_table)
            if table is not None:
                _VECTOR_TABLE_CACHE = table
            opened_table = _silent_call(_open_vector_table_if_exists)
            if opened_table is not None:
                _VECTOR_TABLE_CACHE = opened_table

        table = _VECTOR_TABLE_CACHE
        relevant_chunks = (
            _silent_call(retrieve_relevant_content, question, table)
            if table is not None
            else []
        )
        summary_text, mermaid_code = _call_ollama_mermaid(question, relevant_chunks)
        return {"summary": summary_text, "mermaid": mermaid_code}
    finally:
        TOP_K = original_top_k


def main():
    port = int(os.environ.get("FLOW_API_PORT", "8898"))
    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()

