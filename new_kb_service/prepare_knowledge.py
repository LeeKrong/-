import json
import os
import re
from typing import Any, Iterable, List


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCE_JSON_DIR = os.environ.get(
    "SOURCE_JSON_DIR",
    os.path.join(os.path.dirname(BASE_DIR), "newdata"),
)
OUTPUT_TXT_PATH = os.environ.get(
    "OUTPUT_TXT_PATH",
    os.path.join(BASE_DIR, "data", "knowledge_base.txt"),
)


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return json.dumps(value, ensure_ascii=False, indent=2).strip()


def _load_json_file(file_path: str) -> Any:
    with open(file_path, "r", encoding="utf-8") as file:
        raw_text = file.read()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        sanitized_text = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", raw_text)
        try:
            return json.loads(sanitized_text)
        except json.JSONDecodeError:
            return _parse_text2text_pairs(raw_text)


def _decode_relaxed_json_string(value: str) -> str:
    return (
        value.replace(r"\/", "/")
        .replace(r"\"", '"')
        .replace(r"\\", "\\")
        .replace(r"\n", "\n")
        .replace(r"\r", "\r")
        .replace(r"\t", "\t")
    ).strip()


def _parse_text2text_pairs(raw_text: str) -> Any:
    instances: List[dict] = []
    pending_input = ""

    input_pattern = re.compile(r'^\s*"input"\s*:\s*"(.*)"\s*,?\s*$')
    output_pattern = re.compile(r'^\s*"output"\s*:\s*"(.*)"\s*,?\s*$')

    for line in raw_text.splitlines():
        input_match = input_pattern.match(line)
        if input_match:
            pending_input = _decode_relaxed_json_string(input_match.group(1))
            continue

        output_match = output_pattern.match(line)
        if output_match:
            instances.append(
                {
                    "input": pending_input,
                    "output": _decode_relaxed_json_string(output_match.group(1)),
                }
            )
            pending_input = ""

    if instances:
        return {"instances": instances}

    return {"content": raw_text}


def _iter_instances(payload: Any) -> Iterable[dict]:
    if isinstance(payload, dict) and isinstance(payload.get("instances"), list):
        for item in payload["instances"]:
            if isinstance(item, dict):
                yield item
        return

    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                yield item
        return

    if isinstance(payload, dict):
        yield payload


def _render_record(title: str, payload: Any) -> List[str]:
    sections: List[str] = [
        "=" * 40,
        title,
        "=" * 40,
    ]

    records = list(_iter_instances(payload))
    if not records:
        content = _normalize_text(payload)
        if content:
            sections.append(content)
        return sections

    for index, item in enumerate(records, start=1):
        question = _normalize_text(
            item.get("input")
            or item.get("question")
            or item.get("title")
            or item.get("prompt")
        )
        answer = _normalize_text(
            item.get("output")
            or item.get("answer")
            or item.get("content")
            or item.get("response")
        )

        if not question and not answer:
            fallback = _normalize_text(item)
            if fallback:
                sections.append(f"{index}. {fallback}")
            continue

        if question:
            sections.append(f"问题 {index}：{question}")
        if answer:
            sections.append(f"回答 {index}：{answer}")
        sections.append("")

    while sections and not sections[-1].strip():
        sections.pop()
    return sections


def build_knowledge_base() -> str:
    if not os.path.isdir(SOURCE_JSON_DIR):
        raise FileNotFoundError(f"JSON 知识源目录不存在：{SOURCE_JSON_DIR}")

    json_files = sorted(
        os.path.join(root, file_name)
        for root, _, files in os.walk(SOURCE_JSON_DIR)
        for file_name in files
        if file_name.lower().endswith(".json")
    )
    if not json_files:
        raise FileNotFoundError(f"未在目录中找到 JSON 文件：{SOURCE_JSON_DIR}")

    output_lines: List[str] = ["建筑知识库汇总", ""]
    for file_path in json_files:
        payload = _load_json_file(file_path)

        relative_name = os.path.relpath(file_path, SOURCE_JSON_DIR)
        title = os.path.splitext(relative_name)[0].replace("\\", "/")
        output_lines.extend(_render_record(title, payload))
        output_lines.append("")
        print(f"已汇总：{relative_name}")

    os.makedirs(os.path.dirname(OUTPUT_TXT_PATH), exist_ok=True)
    with open(OUTPUT_TXT_PATH, "w", encoding="utf-8") as file:
        file.write("\n".join(output_lines).strip() + "\n")

    return OUTPUT_TXT_PATH


if __name__ == "__main__":
    output_path = build_knowledge_base()
    print(f"知识库 TXT 已生成：{output_path}")
