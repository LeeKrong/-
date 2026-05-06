# 建筑知识库问答 API 文档

## 概述

本服务用于构建和查询建筑知识库，主要面向以下场景：

- 建筑学课程知识检索
- 建筑规范与构造问答
- 动态更新 `newdata` 目录中的 JSON 知识源
- 基于知识库的普通问答、流式问答与数字人联动输出

服务默认地址：

```text
http://10.138.50.151:8909
```

说明：

- 前端或局域网内其他机器访问时，优先使用：`http://10.138.50.151:8909`
- 在服务器本机上调试时，也可以继续使用：`http://127.0.0.1:8909`

默认核心目录关系：

```text
/home/user/huang/
├── newdata/
│   ├── *.json
│   └── 可继续新增子目录和 json 文件
└── new_kb_service/
    ├── architecture_knowledge_api.py
    ├── prepare_knowledge.py
    ├── data/
    │   └── knowledge_base.txt
    └── lancedb_vector_db/
```

---

## 跨域说明

服务已启用 CORS。

- 默认允许所有来源：`CORS_ALLOW_ORIGINS="*"`
- 如果设置为具体域名列表，则自动开启凭证模式

示例：

```bash
export CORS_ALLOW_ORIGINS="http://localhost:5173,https://your-frontend-domain.com"
```

---

## 接口总览

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/knowledge/files` | 获取知识源目录树 |
| GET | `/api/health` | 健康检查 |
| POST | `/api/build` | 从 `newdata` 生成 TXT 并重建向量库 |
| POST | `/api/knowledge/rebuild` | 兼容旧调用，等同于 `/api/build` |
| POST | `/api/upload_knowledge` | 上传 TXT 知识库文件 |
| POST | `/api/ask` | 普通问答，并同步返回数字人视频地址 |
| POST | `/api/ask/stream` | 流式问答 |

---

## 1. 获取知识源目录树

- 方法：`GET`
- 路径：`/api/knowledge/files`
- 作用：返回 `/home/user/huang/newdata` 的目录树和文件统计，供前端动态展示

请求示例：

```bash
curl -s http://10.138.50.151:8909/api/knowledge/files
```

返回示例：

```json
{
  "success": true,
  "source_dir": "/home/user/huang/newdata",
  "source_exists": true,
  "stats": {
    "total_files": 22,
    "json_files": 22
  },
  "tree": {
    "name": "newdata",
    "type": "directory",
    "path": "/home/user/huang/newdata",
    "relative_path": "",
    "children": [
      {
        "name": "accessible-facilities-specification.json",
        "type": "file",
        "path": "/home/user/huang/newdata/accessible-facilities-specification.json",
        "relative_path": "accessible-facilities-specification.json",
        "size": 49489
      }
    ]
  }
}
```

返回字段说明：

- `source_dir`：知识源目录绝对路径
- `source_exists`：知识源目录是否存在
- `stats.total_files`：目录中总文件数
- `stats.json_files`：JSON 文件数
- `tree`：递归目录树

---

## 2. 健康检查

- 方法：`GET`
- 路径：`/api/health`
- 作用：检查服务、知识库、向量库和模型状态

请求示例：

```bash
curl -s http://10.138.50.151:8909/api/health
```

返回示例：

```json
{
  "status": "ok",
  "source_json_dir": "/home/user/huang/newdata",
  "source_json_exists": true,
  "source_json_total_files": 22,
  "source_json_count": 22,
  "knowledge_path": "/home/user/huang/new_kb_service/data/knowledge_base.txt",
  "knowledge_exists": true,
  "vector_db_path": "/home/user/huang/new_kb_service/lancedb_vector_db",
  "vector_table_ready": true,
  "vector_table_exists": true,
  "ollama_model": "qwen2.5:7b",
  "embed_model": "BAAI/bge-m3",
  "vector_dimension": 1024,
  "chunk_size": 300,
  "chunk_overlap": 20,
  "top_k": 5
}
```

---

## 3. 重建知识库与向量库

- 方法：`POST`
- 路径：`/api/build`
- 作用：
  1. 扫描 `newdata`
  2. 生成 `data/knowledge_base.txt`
  3. 重建 `lancedb_vector_db`

这是推荐的默认构建入口。

请求示例：

```bash
curl -s -X POST http://10.138.50.151:8909/api/build
```

返回示例：

```json
{
  "success": true,
  "message": "已根据知识源目录完成 TXT 生成和向量库重建",
  "source_dir": "/home/user/huang/newdata",
  "source_stats": {
    "total_files": 22,
    "json_files": 22
  },
  "knowledge_txt_path": "/home/user/huang/new_kb_service/data/knowledge_base.txt",
  "prepare_time": "0.18s",
  "vector_build": {
    "success": true,
    "chunks": 5621,
    "message": "向量库重建完成，共 5621 个段落",
    "time_stats": {
      "text_split_time": "0.05s",
      "vectorization_time": "36.64s",
      "total_time": "36.69s"
    }
  },
  "total_time": "36.87s"
}
```

返回字段说明：

- `knowledge_txt_path`：生成后的 TXT 知识库路径
- `prepare_time`：JSON 转 TXT 耗时
- `vector_build`：向量库构建结果
- `total_time`：总耗时

---

## 4. 兼容重建接口

- 方法：`POST`
- 路径：`/api/knowledge/rebuild`
- 作用：兼容旧调用方式，内部等同于 `/api/build`

请求示例：

```bash
curl -s -X POST http://10.138.50.151:8909/api/knowledge/rebuild
```

---

## 5. 上传 TXT 知识库

- 方法：`POST`
- 路径：`/api/upload_knowledge`
- 作用：上传一个 `.txt` 文件，直接覆盖当前 `knowledge_base.txt`
- 注意：上传后不会自动向量化，仍需调用一次 `/api/build`

请求示例：

```bash
curl -s -X POST http://10.138.50.151:8909/api/upload_knowledge \
  -F "file=@knowledge_base.txt"
```

返回示例：

```json
{
  "success": true,
  "saved_path": "/home/user/huang/new_kb_service/data/knowledge_base.txt",
  "message": "上传成功，请调用 /api/build 重建向量库"
}
```

---

## 6. 普通问答

- 方法：`POST`
- 路径：`/api/ask`
- 作用：基于向量检索 + Ollama 进行建筑知识问答，并在文本回答生成后同步驱动数字人生成视频

数字人联动说明：

- 后端内部调用数字人服务：`http://127.0.0.1:9732/api/speak`
- 默认固定使用数字人角色：`建筑知识小助手`
- 返回给前端的是可直接播放的完整视频地址，例如：
  `http://10.138.50.151:9732/media/xxxx.mp4`

请求体：

```json
{
  "question": "住宅建筑常见的空间组织方式有哪些？",
  "top_k": 5,
  "model": "qwen2.5:7b"
}
```

字段说明：

- `question`：必填，用户问题
- `top_k`：可选，临时覆盖检索段落数量
- `model`：可选，临时指定模型

请求示例：

```bash
curl -s -X POST http://10.138.50.151:8909/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"住宅建筑常见的空间组织方式有哪些？"}'
```

返回示例：

```json
{
  "question": "住宅建筑常见的空间组织方式有哪些？",
  "relevant": [
    "问题 1：建筑空间的组合的形式...",
    "问题 19：建筑空间组合的形式..."
  ],
  "answer": "住宅建筑常见的空间组织方式包括走道式、套间式、单元式、混合式等...",
  "model": "qwen2.5:7b",
  "video_path": "http://10.138.50.151:9732/media/c3d4e5f6g7h8.mp4"
}
```

返回字段说明：

- `question`：原始问题
- `relevant`：知识库检索命中的相关片段
- `answer`：问答模型生成的文本答案
- `model`：当前使用的问答模型
- `video_path`：数字人生成的视频完整播放地址；若数字人生成失败，则可能为 `null`

---

## 7. 流式问答

- 方法：`POST`
- 路径：`/api/ask/stream`
- 作用：通过 SSE 返回流式回答，适合聊天前端

请求体：

```json
{
  "question": "住宅建筑常见的空间组织方式有哪些？",
  "top_k": 5,
  "model": "qwen2.5:7b",
  "history": [
    {
      "role": "user",
      "content": "什么是走道式组合？"
    },
    {
      "role": "assistant",
      "content": "走道式组合是..."
    }
  ]
}
```

请求示例：

```bash
curl -N -X POST http://10.138.50.151:8909/api/ask/stream \
  -H "Content-Type: application/json" \
  -d '{"question":"住宅建筑常见的空间组织方式有哪些？"}'
```

返回说明：

- 响应类型：`text/event-stream`
- 每段数据是 JSON 字符串

数据片段示例：

```json
{"content":"住宅建筑常见的空间组织方式包括...","done":false}
```

结束标记：

```json
{"content":"","done":true}
```

---

## 前端推荐调用流程

### 场景一：动态维护知识库

1. 页面加载时调用 `GET /api/knowledge/files`
2. 前端展示 `newdata` 的目录树
3. 用户新增、删除或调整 JSON 文件
4. 前端调用 `POST /api/build`
5. 服务自动完成：
   - `newdata -> knowledge_base.txt`
   - `knowledge_base.txt -> 向量库`
6. 构建完成后可进入问答

### 场景二：问答

1. 前端调用 `POST /api/ask`
2. 后端完成知识检索和文本回答
3. 后端同步调用数字人服务生成视频
4. 前端同时拿到：
   - 文本回答
   - 检索片段
   - `video_path` 视频地址
5. 前端可直接使用 `video_path` 播放数字人视频

如果仅需要文字流式输出，则调用 `POST /api/ask/stream`

---

## 常见状态码

| 状态码 | 含义 |
|---|---|
| 200 | 请求成功 |
| 400 | 参数错误，例如 `question` 为空、上传文件不是 `.txt` |
| 404 | 知识源目录或知识库文件不存在 |
| 500 | 服务内部错误，例如 TXT 生成失败、向量库构建失败、数字人联动失败 |

---

## 启动与测试

后台启动：

```bash
cd /home/user/huang/new_kb_service
chmod +x restart_arch_service.sh test_arch_api.sh
ARCH_CONDA_ENV=你的环境名 ./restart_arch_service.sh
```

手工启动：

```bash
source /home/user/anaconda3/etc/profile.d/conda.sh
conda activate 你的环境名
cd /home/user/huang/new_kb_service
nohup python architecture_knowledge_api.py > arch_api.log 2>&1 &
```

测试脚本：

```bash
cd /home/user/huang/new_kb_service
./test_arch_api.sh
```

手工测试：

```bash
curl -s http://10.138.50.151:8909/api/knowledge/files
curl -s -X POST http://10.138.50.151:8909/api/build
curl -s -X POST http://10.138.50.151:8909/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"住宅建筑常见的空间组织方式有哪些？"}'
```
