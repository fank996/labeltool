#!/usr/bin/env bash
# 启动 labeltool 网页版标注工具（后台运行）
# 用法:
#   ./run.sh                  # 默认端口 8000
#   ./run.sh 8001             # 指定端口
#   ./run.sh 8000 --predict-weights path/to/weights.pth --predict-arch 500m
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-/home/pc/miniconda3/envs/py311/bin/python}
if [ ! -x "$PY" ]; then
  PY=$(command -v python3 || command -v python)
fi
PORT=${PORT:-8000}
if [ "$#" -gt 0 ] && [[ "$1" =~ ^[0-9]+$ ]]; then
  PORT="$1"
  shift
fi

PIDFILE=/tmp/labeltool_${PORT}.pid
LOGFILE=/tmp/labeltool_${PORT}.log

# 关闭之前由本脚本启动的同端口 labeltool
if [ -f "$PIDFILE" ]; then
  OLD_PID=$(cat "$PIDFILE" 2>/dev/null || true)
  if [ -n "${OLD_PID:-}" ] && kill -0 "$OLD_PID" 2>/dev/null; then
    kill "$OLD_PID" 2>/dev/null || true
    # 旧进程退出前会把缓存写入 COCO JSON，最多等待 10 秒
    for _ in $(seq 1 40); do
      kill -0 "$OLD_PID" 2>/dev/null || break
      sleep 0.25
    done
  fi
  rm -f "$PIDFILE"
fi

if ss -ltn 2>/dev/null | grep -q ":${PORT}[[:space:]]"; then
  echo "端口 ${PORT} 已被占用，请先关闭占用进程，或指定其他端口："
  echo "  ./run.sh $((PORT + 1))"
  exit 1
fi

nohup "$PY" web_app.py --port "$PORT" "$@" > "$LOGFILE" 2>&1 &
echo $! > "$PIDFILE"

URL="http://127.0.0.1:${PORT}"
for _ in $(seq 1 40); do
  if curl -s -o /dev/null "$URL/api/info"; then
    break
  fi
  sleep 0.5
done

if ! curl -s -o /dev/null "$URL/api/info"; then
  echo "labeltool 启动失败，日志: $LOGFILE"
  tail -20 "$LOGFILE" || true
  exit 1
fi

echo "labeltool 已启动: $URL"
echo "日志: $LOGFILE  (PID $(cat "$PIDFILE"))"
echo "停止: kill $(cat "$PIDFILE")"
