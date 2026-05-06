#!/bin/bash
set -e

API_BASE="${API_BASE:-http://127.0.0.1:8909}"

echo "== 健康检查 =="
curl -s "$API_BASE/api/health"
echo
echo

echo "== 知识源目录树 =="
curl -s "$API_BASE/api/knowledge/files"
echo
echo

echo "== 重新构建知识库与向量库 =="
curl -s -X POST "$API_BASE/api/build"
echo
echo

echo "== 普通问答 =="
curl -s -X POST "$API_BASE/api/ask" \
  -H "Content-Type: application/json" \
  -d '{"question":"住宅建筑常见的空间组织方式有哪些？"}'
echo
