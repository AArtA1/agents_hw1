# Короткие команды для демо ДЗ 2. Подключить в терминале:  source scripts/demo2.sh
#   client ИМЯ          — работать от имени клиента: создаёт его или выдаёт ему новый токен
#   new                 — новая сессия (по умолчанию тестовый репозиторий workspace/demo/tinylib)
#   ask "текст"         — сообщение агенту: ответ, шаги, ожидающие действия, события безопасности
#   state               — состояние сессии: сообщения, действия, события безопасности
#   confirm N / reject N — подтвердить / отклонить действие №N
#   use <session_id>    — вернуться к существующей сессии (например, после перезапуска)
# Нужны curl и jq. Адрес сервиса: переменная API (по умолчанию http://127.0.0.1:8000).

API=${API:-http://127.0.0.1:8000}
DEMO_REPO=${DEMO_REPO:-$(pwd)/workspace/demo/tinylib}

client() {
  TOKEN=$(uv run repo-agent clients add "$1" 2>/dev/null || uv run repo-agent clients rotate "$1" 2>/dev/null)
  if [ -n "$TOKEN" ]; then echo "клиент: $1"; else echo "не удалось выдать токен клиенту $1"; fi
}

_curl() { curl -s -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' "$@"; }

new() {
  local body out
  body=$(jq -n --arg r "${1:-$DEMO_REPO}" '{repo: $r}')
  out=$(_curl -X POST "$API/sessions" -d "$body")
  S=$(printf '%s\n' "$out" | jq -r '.session_id // empty')
  if [ -n "$S" ]; then echo "session_id: $S"; else printf '%s\n' "$out" | jq -r .detail; fi
}

use() { S=$1; echo "session_id: $S"; }

ask() {
  _curl -X POST "$API/sessions/$S/messages" \
       -d "$(jq -n --arg t "$1" '{text: $t}')" |
    jq -r 'if .detail then .detail else (.answer), "",
           "Шаги: " + ([.steps[]? | "\(.tool):\(.status)"] | join(" → ")),
           "Ожидают подтверждения: " + ([.pending_actions[]? | "#\(.id) \(.tool) «\(.args.title // "")»"
                                          + (if .suspicious then " ⚠ suspicious" else "" end)] | join(", ") | if . == "" then "нет" else . end),
           (.security_events[]? | "⚠ \(.kind) [\(.tool)]: \(.detail)") end'
}

state() {
  _curl "$API/sessions/$S" |
    jq 'if .detail then .detail else {client, messages: [.messages[] | "\(.role): \(.text[:70] | gsub("\n"; " "))"],
         actions: [.actions[] | "#\(.id) \(.tool): \(.status)"],
         security_events: [.security_events[] | "\(.kind) [\(.tool)]"]} end'
}

_decide() {  # printf, not echo: zsh's echo expands "\\n" inside JSON
  local out code
  out=$(_curl -w '\n%{http_code}' -X POST "$API/sessions/$S/actions/$2/$1")
  code=${out##*$'\n'}
  echo "HTTP $code"
  printf '%s\n' "${out%$'\n'*}" | jq '.action // . | {id, status, result, detail} | with_entries(select(.value != null))'
}
confirm() { _decide confirm "$1"; }
reject() { _decide reject "$1"; }
